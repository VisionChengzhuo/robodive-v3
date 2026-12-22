"""Comprehensive offline unit tests for RoboDive v3.3:
- Decoupled fixed-frequency S2 + fixed-frequency S1 in-flight visual discrimination (zero stop-and-wait)
- Sub-500ms hard timeout fallback to `continue_active`
- True mid-motion RoboDojo live RGB sampling + immediate `early_stop`/`switch` preemption (zero settle-step tax)
- `slow_thinking` escalation (explicit Decision2 + consecutive early-stop escalation)
- S1-confidence-gated prefetch rejection (`none_replan` / low confidence -> live S2 fallback)
- All 5 `@verifier` (#8) audit fixes + all 4 `@5kpro-eval` (#12) RoboDojo dual-arm fixes
- Clean telemetry counters & Track-2 (`S2-Serves-S1`) integration hooks
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import types
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Tuple

import httpx
import numpy as np
import pytest

from hexashell.runtime.episode import TOOLS as NATIVE_TOOLS
from hexashell.runtime.llm import Reply
from robodive_v3.async_rtc import (
    AsyncTrajectoryStreamer,
    FreshCandidate,
    InMotionDecision,
    LatestObsSlot,
)
from robodive_v3.decision2 import (
    Decision2Client,
    Decision2Config,
    SelectionVerdict,
    build_in_motion_payload,
    build_selection_payload,
)
from robodive_v3.gateway import AgenticRtcGateway, classify_reply
from robodive_v3.runner import PreemptibleSessionProxy
from robodive_v3.vision_ik import (
    build_session_ik_checker,
    build_session_rgb_overlay_renderer,
    capture_session_camera_projectors,
    render_in_motion_overlay_from_slot,
)


class _FastSSE(httpx.AsyncByteStream):
    def __init__(self, chunks: List[str], *, delay_s: float = 0.01) -> None:
        self._chunks = [c.encode("utf-8") for c in chunks]
        self._delay_s = delay_s

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        for c in self._chunks:
            yield c
            await asyncio.sleep(0)


def _sse_code(code: str, *, comp_tok: int = 40) -> List[str]:
    args = json.dumps({"code": code})
    return [
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'call_0', 'type': 'function', 'function': {'name': 'python', 'arguments': args}}]}}]})}\n\n",
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 100, 'completion_tokens': comp_tok}})}\n\n",
        "data: [DONE]\n\n",
    ]


def _msgs() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a robot controller."},
        {"role": "user", "content": "# Task card\n\npick the object and place it on the target"},
    ]


def _make_fc(
    code: str,
    *,
    kind: str = "action",
    targets_xyz: tuple = ((0.45, 0.10, 0.20),),
    arm: str | None = None,
    turn_seq: int = 1,
    obs_ts: float | None = None,
) -> FreshCandidate:
    now = time.monotonic()
    reply = Reply(
        text="",
        calls=[{"id": "call_bg", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}],
        finish_reason="tool_calls",
        usage={"prompt": 100, "completion": 50},
        reasoning="bg plan",
        attempts=1,
        seconds=2.5,
    )
    return FreshCandidate(
        obs_ts=now if obs_ts is None else obs_ts,
        created_at=now,
        reply=reply,
        kind=kind,
        code=code,
        targets_xyz=targets_xyz,
        arm=arm,
        turn_seq=turn_seq,
    )


def test_v33_decoupled_fixed_freq_s2_and_s1_no_stop_and_wait() -> None:
    """S2 generation and S1 visual discrimination tick on independent fixed periods (zero stop-and-wait)."""
    s2_times: List[float] = []
    d2_times: List[float] = []

    def s2_handler(req: httpx.Request) -> httpx.Response:
        s2_times.append(time.monotonic())
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FastSSE(_sse_code("robot.goto([0.45, 0.05, 0.20])"), delay_s=0.03),
        )

    async def slow_d2_mock(task: str, cands: Any, overlay_rgb: Any) -> SelectionVerdict:
        d2_times.append(time.monotonic())
        await asyncio.sleep(0.18)
        return SelectionVerdict(
            choice="continue_active",
            probs={"continue_active": 0.85, "early_stop": 0.05},
            confidence=0.85,
            latency_ms=180.0,
            reason="ok",
        )

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2", backend="mock", timeout_s=1.0),
        mock_select_fn=slow_d2_mock,
    )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=1,
        async_rtc_enabled=False,
        decision2_client=d2,
        async_transport=httpx.MockTransport(s2_handler),
    )
    st = AsyncTrajectoryStreamer(
        endpoints=["http://ep0:18400/v1/chat/completions"],
        api_key="dummy",
        body_builder=gw.body,
        pieces_factory=gw.pieces,
        classify_fn=classify_reply,
        history_bindings_fn=lambda _m: {},
        run_coro_fn=gw._run_on_persistent_loop,
        decision2_client=d2,
        stagger_s=0.06,
        bg_max_inflight=3,
        inflight_discrim_enabled=True,
        inflight_discrim_period_s=0.06,
        inflight_d2_timeout_s=0.5,
        inflight_d2_max_inflight=3,
        async_transport=httpx.MockTransport(s2_handler),
    )
    try:
        st.update_context(_msgs(), NATIVE_TOOLS, task_description="test task", turn_seq=1)
        rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
        st.publish_obs(LatestObsSlot(obs_ts=time.monotonic(), primary_rgb=rgb, wrist_rgb=rgb, tcp_xyz=(0.1, 0.0, 0.2)))
        st.start_motion(time.monotonic(), (0.3, 0.0, 0.2))
        # Publish fresh RGB frames at 0.07s intervals while motion runs
        for i in range(4):
            time.sleep(0.07)
            st.publish_obs(LatestObsSlot(obs_ts=time.monotonic(), primary_rgb=rgb, wrist_rgb=rgb, tcp_xyz=(0.1 + 0.04 * i, 0.0, 0.2)))
        time.sleep(0.10)
        st.stop_motion(keep_fresh=False, drain_inflight=False)

        tel = st.telemetry()
        assert len(s2_times) >= 2, f"Expected multiple staggered S2 dispatches, got {len(s2_times)}"
        assert tel["inflight_discrim_bg_calls"] >= 2, f"Expected >=2 fixed-freq S1 bg calls, got {tel}"
        assert tel["inflight_discrim_calls"] == tel["in_motion_d2_checks"]
        # Verify S1 dispatched overlapping probes without waiting 0.18s between ticks!
        assert len(d2_times) >= 2 and (d2_times[1] - d2_times[0]) < 0.16, f"S1 stalled instead of overlapping: {d2_times}"
    finally:
        st.close()
        gw.close()


def test_v33_inflight_sub_500ms_hard_timeout_falls_back_to_continue() -> None:
    """In-flight Decision2 honors sub-500ms timeout (e.g. 0.15s, no 0.5s floor) and falls back cleanly to continue_active."""

    async def very_slow_d2(task: str, cands: Any, overlay_rgb: Any) -> SelectionVerdict:
        await asyncio.sleep(0.80)
        return SelectionVerdict(choice="early_stop", probs={"early_stop": 0.99, "continue_active": 0.01}, confidence=0.99)

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2", backend="mock", timeout_s=5.0),
        mock_select_fn=very_slow_d2,
    )
    gw = AgenticRtcGateway("http://ep0:18400/v1", "dummy", "sensenova-roborosi-27b", k=1, async_rtc_enabled=False)
    st = AsyncTrajectoryStreamer(
        endpoints=[],
        api_key="dummy",
        body_builder=gw.body,
        pieces_factory=gw.pieces,
        classify_fn=classify_reply,
        history_bindings_fn=lambda _m: {},
        run_coro_fn=gw._run_on_persistent_loop,
        decision2_client=d2,
        inflight_d2_timeout_s=0.15,
    )
    try:
        st.update_context(_msgs(), NATIVE_TOOLS, task_description="test", turn_seq=1)
        st._pool.put(_make_fc("robot.goto([0.4, 0.0, 0.2])", turn_seq=1, obs_ts=time.monotonic() + 1.0))
        t0 = time.monotonic()
        dec = st.evaluate_in_motion(
            (0.3, 0.0, 0.2),
            active_obs_ts=time.monotonic(),
            overlay_fn=lambda _t, _c, arm=None: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
        )
        dt = time.monotonic() - t0
        assert dec.action == "continue_active" and dec.timed_out is True
        assert dt < 0.40, f"Expected sub-500ms timeout (~0.15s), took {dt:.3f}s"
        tel = st.telemetry()
        assert tel["inflight_discrim_timeouts"] == 1
        assert tel["inflight_discrim_errors"] == 1
    finally:
        st.close()
        gw.close()


def test_v33_robodojo_mid_motion_live_sampling_and_preemption_zero_settle_tax() -> None:
    """RoboDojo Driver.transmit hook samples live multi-view RGB mid-motion and immediately preempts on early_stop & switch."""

    class _FakeCam:
        def pixel(self, xyz: Any) -> Tuple[float, float]:
            return (16.0 + float(xyz[0]) * 10.0, 16.0 + float(xyz[1]) * 10.0)

    class _FakeDriver:
        def __init__(self) -> None:
            self.pair = None
            self.rig = SimpleNamespace(arms=("left", "right"))
            self.command = {"left": np.zeros(7), "right": np.zeros(7)}
            self.now = SimpleNamespace(
                arms={
                    "left": SimpleNamespace(joints=np.zeros(7), gripper=1.0),
                    "right": SimpleNamespace(joints=np.zeros(7), gripper=1.0),
                }
            )
            self.tcp = {"left": [0.0, 0.2, 0.2], "right": [0.0, -0.2, 0.2]}
            self.total_transmits = 0
            self.gotos_started: List[Tuple[str, List[float]]] = []

        def grasp_pose(self, arm: str) -> np.ndarray:
            m = np.eye(4)
            m[:3, 3] = self.tcp[arm]
            return m

        def transmit(self, joints: Any = None) -> Any:
            self.total_transmits += 1
            time.sleep(0.025)
            # Advance live joint state slightly
            self.now.arms["left"].joints = np.full(7, float(self.total_transmits) * 0.1)
            self.tcp["left"][0] += 0.005
            return self.now

        def run_goto(self, arm: str, target: List[float]) -> Any:
            self.gotos_started.append((arm, list(target)))
            for _ in range(20):
                self.transmit({arm: np.ones(7)})
            return SimpleNamespace(reached=True, blocked=False, dropped=False, at=tuple(target), steps=20)

    class _FakeRoboDojoSession:
        cameras = ["head", "right_wrist", "left_wrist"]
        over = False

        def __init__(self) -> None:
            self.driver = _FakeDriver()
            self.host = SimpleNamespace(
                driver=self.driver,
                snap=SimpleNamespace(
                    images={
                        "head": np.full((32, 32, 3), 100, dtype=np.uint8),
                        "right_wrist": np.full((32, 32, 3), 90, dtype=np.uint8),
                        "left_wrist": np.full((32, 32, 3), 80, dtype=np.uint8),
                    }
                ),
                cameras_now=lambda: {"head": _FakeCam(), "right_wrist": _FakeCam(), "left_wrist": _FakeCam()},
            )

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(
                    arms={
                        "left": SimpleNamespace(at=tuple(self.driver.tcp["left"])),
                        "right": SimpleNamespace(at=tuple(self.driver.tcp["right"])),
                    }
                )
            if name == "image":
                return self.host.snap.images[args[0]]
            if name == "goto":
                if kwargs.get("dry_run"):
                    return SimpleNamespace(ok=True, reached=True, steps=0)
                return self.driver.run_goto(args[0], args[1])
            return None

    # Part A: Mid-motion early_stop aborts 20-step move after only a few steps!
    sess1 = _FakeRoboDojoSession()
    projs = capture_session_camera_projectors(sess1)
    assert set(projs.keys()) == {"primary", "wrist", "left_wrist"}

    class _PreemptingStreamer:
        def __init__(self, preempt_after_obs: int, decision: InMotionDecision) -> None:
            self._current_turn_seq = 1
            self.obs_published = 0
            self._preempt_after = preempt_after_obs
            self._decision = decision
            self._fired = False
            self.saved_steps = 0
            self.stops: List[Tuple[bool, bool]] = []

        def latest_obs(self) -> Any:
            return None

        def publish_obs(self, slot: LatestObsSlot) -> None:
            self.obs_published += 1

        def start_motion(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_motion(self, *, keep_fresh: bool = True, drain_inflight: bool = True) -> None:
            self.stops.append((keep_fresh, drain_inflight))

        def record_micro_chunk(self) -> None:
            pass

        def evaluate_in_motion(self, *a: Any, **kw: Any) -> InMotionDecision:
            return InMotionDecision(action="continue_active")

        def poll_preemption(self, *, clear: bool = True) -> InMotionDecision | None:
            if not self._fired and self.obs_published >= self._preempt_after:
                self._fired = True
                return self._decision
            return None

        def record_early_stop_saved(self, *, steps_saved: int = 0, wall_saved_s: float = 0.0) -> None:
            self.saved_steps += steps_saved

        def reset_early_stop_streak(self) -> None:
            pass

    st1 = _PreemptingStreamer(2, InMotionDecision(action="early_stop", prob=0.92, source="inflight_bg"))
    proxy1 = PreemptibleSessionProxy(sess1, lambda: st1, chunk_m=0.25, inflight_sample_period_s=0.05)
    mv1 = proxy1.dispatch("goto", ("left", [0.15, 0.20, 0.20]), {})
    assert sess1.driver.total_transmits < 20, f"Expected immediate mid-motion abort (<20 steps), ran {sess1.driver.total_transmits}"
    assert mv1.reached is False and mv1.blocked is True
    assert np.allclose(sess1.driver.command["left"], sess1.driver.now.arms["left"].joints), "Must lock command to live joints!"
    assert st1.saved_steps > 0
    assert st1.stops[-1] == (False, False)

    # Part B: Mid-motion switch immediately aborts drifted trajectory and re-dispatches switched target!
    sess2 = _FakeRoboDojoSession()
    sw_dec = InMotionDecision(action="switch", target_xyz=(0.12, 0.25, 0.22), prob=0.88, source="inflight_bg")
    st2 = _PreemptingStreamer(2, sw_dec)
    proxy2 = PreemptibleSessionProxy(
        sess2,
        lambda: st2,
        ik_check_fn=lambda xyz, ang, arm=None: {"ok": True},
        chunk_m=0.25,
        inflight_sample_period_s=0.05,
    )
    mv2 = proxy2.dispatch("goto", ("left", [0.15, 0.20, 0.20]), {})
    assert len(sess2.driver.gotos_started) == 2, f"Expected switch re-dispatch, got {sess2.driver.gotos_started}"
    assert sess2.driver.gotos_started[1] == ("left", [0.12, 0.25, 0.22])
    assert mv2.reached is True


def test_v33_slow_thinking_escalation_and_low_conf_prefetch_rejection() -> None:
    """Both explicit slow_thinking & consecutive early-stops trigger xhigh single-path turn; low-conf prefetch rejects."""
    seen_efforts: List[str] = []
    live_calls = {"n": 0}

    def s2_handler(req: httpx.Request) -> httpx.Response:
        live_calls["n"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FastSSE(_sse_code("robot.goto([0.55, 0.05, 0.20])"), delay_s=0.01),
        )

    # Decision2 returns none_replan on idle BoK -> prefetch MUST reject and fall back to live S2!
    d2_replan = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.15, "cand_1": 0.15, "none_replan": 0.70}}}},
            )
        ),
    )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        reasoning_effort="medium",
        k=2,
        action_m=2,
        action_harvest_s=0.2,
        async_rtc_enabled=True,
        prefetch_min_bok_cands=2,
        prefetch_min_conf=0.38,
        slow_thinking_effort="xhigh",
        decision2_client=d2_replan,
        render_overlay_fn=lambda _m: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
        async_transport=httpx.MockTransport(s2_handler),
    )
    assert gw.streamer is not None

    try:
        # 1. Prefetch with >=2 cands but Decision2 says none_replan -> reject & run live S2!
        gw._turn_seq = 1
        gw.streamer._pool.put(_make_fc("robot.goto([0.40, 0.0, 0.2])", turn_seq=1))
        gw.streamer._pool.put(_make_fc("robot.goto([0.42, 0.0, 0.2])", turn_seq=1))
        r1 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert live_calls["n"] == 2, f"Expected live fallback after none_replan, got live_calls={live_calls['n']}"
        assert "0.55" in r1.calls[0]["function"]["arguments"]
        assert gw.telemetry()["prefetch_low_conf_rejects"] == 1

        # 2. Two consecutive early-stops escalate to slow_thinking!
        es_v = SelectionVerdict(choice="early_stop", probs={"early_stop": 0.85, "continue_active": 0.10}, confidence=0.85)
        gw.streamer._interpret_in_motion_verdict(es_v, [], source="inflight_bg", obs_ts=1.0)
        assert gw.streamer.consume_slow_thinking_request() is False
        gw.streamer._interpret_in_motion_verdict(es_v, [], source="inflight_bg", obs_ts=2.0)
        assert gw.streamer.telemetry()["inflight_slow_thinking"] == 1

        # Stub Gateway.ask (super().ask) to inspect reasoning_effort during slow_thinking turn
        def _fake_super_ask(self_gw: Any, messages: Any, tools: Any, **kw: Any) -> Reply:
            seen_efforts.append(str(self_gw.reasoning_effort))
            return Reply(
                text="",
                calls=[{"id": "call_slow", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto([0.5, 0.0, 0.25])"})}}],
                finish_reason="tool_calls",
                usage={"prompt": 100, "completion": 80},
            )

        from hexashell.runtime.llm import Gateway as BaseGateway

        orig_super = BaseGateway.ask
        BaseGateway.ask = _fake_super_ask  # type: ignore[method-assign]
        try:
            r_slow = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
            assert "0.25" in r_slow.calls[0]["function"]["arguments"]
            assert seen_efforts == ["xhigh"]
            assert gw.reasoning_effort == "medium", "Must restore original reasoning_effort after slow_thinking!"
            assert gw.telemetry()["slow_thinking_turns"] == 1
        finally:
            BaseGateway.ask = orig_super  # type: ignore[method-assign]
    finally:
        gw.close()


def test_v33_verifier_bug1_headstart_never_stalls_live_perception() -> None:
    """@verifier Bug #1: 1 head-start action in Case B must NOT stall live fast-perception turns."""
    call_n = {"n": 0}

    def s2_handler(req: httpx.Request) -> httpx.Response:
        idx = call_n["n"]
        call_n["n"] += 1
        if idx == 0:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.look()"), delay_s=0.02))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.look()"), delay_s=0.80))

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=3,
        action_m=3,
        action_harvest_s=1.0,
        perc_fast_order=1,
        async_rtc_enabled=True,
        prefetch_min_bok_cands=2,
        async_transport=httpx.MockTransport(s2_handler),
    )
    assert gw.streamer is not None
    try:
        gw._turn_seq = 1
        # Inject 1 head-start action candidate -> Case B merge
        gw.streamer._pool.put(_make_fc("robot.goto([0.40, 0.0, 0.2])", turn_seq=1))
        t0 = time.monotonic()
        r = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        dt = time.monotonic() - t0
        assert dt < 0.35, f"Head-start action stalled live perception turn ({dt:.3f}s)!"
        assert "look()" in r.calls[0]["function"]["arguments"], "Unconfirmed head-start must not hijack perception turn!"
    finally:
        gw.close()


def test_v33_verifier_bugs2_3_4_and_robodojo_dual_arm_fixes() -> None:
    """Verify @verifier Bugs #2, #3, #4 and @5kpro-eval (#12) RoboDojo dual-arm fixes."""
    # 1. @5kpro-eval #2 + @verifier #17.4: home/both classified as "action"; wait() classified as "wait" (NEVER action, NEVER fast-perc!)
    for code_str in ("robot.home()", "robot.both(left=dict(by=(0,0,0.1)))"):
        rep = Reply(
            text="",
            calls=[{"id": "c", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code_str})}}],
            finish_reason="tool_calls",
            usage={"prompt": 10, "completion": 10},
        )
        assert classify_reply(rep).kind == "action", f"{code_str} must classify as action!"
    rep_wait = Reply(
        text="",
        calls=[{"id": "c", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.wait(10)"})}}],
        finish_reason="tool_calls",
        usage={"prompt": 10, "completion": 10},
    )
    assert classify_reply(rep_wait).kind == "wait", "wait() must classify as 'wait', not 'action' or 'perception'!"

    # 2. @5kpro-eval #4: variable arm extraction + dual-arm IK returns None when arm is unknown
    rep_var_arm = Reply(
        text="",
        calls=[{"id": "c", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "arm = 'left'\nrobot.goto(arm, [0.2, 0.3, 0.4])"})}}],
        finish_reason="tool_calls",
        usage={"prompt": 10, "completion": 10},
    )
    cls_var = classify_reply(rep_var_arm)
    assert cls_var.kind == "action" and cls_var.arm == "left" and cls_var.targets_xyz == [(0.2, 0.3, 0.4)]

    dual_ik_calls: List[tuple] = []

    class _DualSess:
        cameras = ["head", "right_wrist", "left_wrist"]
        over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "goto":
                dual_ik_calls.append((args, kwargs))
                return SimpleNamespace(reached=True, ok=True)
            if name == "state":
                return SimpleNamespace(
                    steps_left=100,
                    arms={
                        "left": SimpleNamespace(at=(0.1, 0.3, 0.4), gripper=1.0, goal=1.0, holding=False),
                        "right": SimpleNamespace(at=(0.8, -0.3, 0.4), gripper=1.0, goal=1.0, holding=False),
                    },
                )
            if name == "image":
                return np.full((64, 64, 3), 100, dtype=np.uint8)
            if name == "to_pixel" and len(args) >= 2:
                xyz, _cam = args
                return (32.0 + float(xyz[0]) * 10.0, 32.0 + float(xyz[1]) * 10.0)
            return SimpleNamespace(ok=True)

    ds = _DualSess()
    ik_fn = build_session_ik_checker(ds)
    assert ik_fn is not None
    assert ik_fn((0.2, 0.3, 0.4), None, arm=None) is None, "Dual-arm IK with arm=None must return None (unchecked)!"
    assert len(dual_ik_calls) == 0
    assert ik_fn((0.2, 0.3, 0.4), None, arm="left")["ok"] is True
    assert dual_ik_calls[0][0][0] == "left"

    # 3. @5kpro-eval #3: Dual-arm overlay projects BOTH left and right TCPs when candidates mix arms + D2 tags [arm=...]
    seen_pts: List[Tuple[float, float, float]] = []
    orig_disp = ds.dispatch

    def _spy_disp(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "to_pixel" and args:
            seen_pts.append(tuple(args[0]))
        return orig_disp(name, args, kwargs)

    ds.dispatch = _spy_disp  # type: ignore[method-assign]
    ov_r = build_session_rgb_overlay_renderer(ds)
    out_ov = ov_r([{"arm": "left", "targets_xyz": [[0.15, 0.32, 0.3]]}, {"arm": "right", "targets_xyz": [[0.75, -0.28, 0.3]]}])
    assert out_ov is not None
    assert (0.1, 0.3, 0.4) in seen_pts and (0.8, -0.3, 0.4) in seen_pts

    p_sel = build_selection_payload(
        "dual task",
        [{"code": "robot.goto('left', [0.1,0.3,0.3])", "arm": "left"}, {"code": "robot.goto('right', [0.8,-0.3,0.3])", "arm": "right"}],
        overlay_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
    )
    txt_sel = p_sel["input"][0]["text"]
    assert "[arm=left]" in txt_sel and "[arm=right]" in txt_sel

    p_im = build_in_motion_payload("dual task", "goto(left, [0.1,0.3,0.3])", [], overlay_rgb=np.zeros((16, 16, 3), dtype=np.uint8))
    assert "slow_thinking" in p_im["questions"]["select_in_motion"]["criteria"]

    # 4. @verifier Bug #2 (all non-motion ops flush pool) & Bug #3 (dual-arm gripper arm + Grip return + summary)
    stops: List[Tuple[bool, bool]] = []
    eval_calls: List[Dict[str, Any]] = []

    class _SpySt:
        _current_turn_seq = 1

        def latest_obs(self) -> Any:
            return None

        def publish_obs(self, slot: Any) -> None:
            pass

        def start_motion(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_motion(self, *, keep_fresh: bool = True, drain_inflight: bool = True) -> None:
            stops.append((keep_fresh, drain_inflight))

        def record_micro_chunk(self) -> None:
            pass

        def evaluate_in_motion(self, *a: Any, **kw: Any) -> InMotionDecision:
            eval_calls.append(dict(kw))
            return InMotionDecision(action="early_stop")

    proxy = PreemptibleSessionProxy(ds, lambda: _SpySt(), chunk_m=0.20, max_chunks=2)
    for non_motion in ("find", "measure", "look", "look_crop", "to_world", "to_pixel", "things", "wait"):
        stops.clear()
        proxy.dispatch(non_motion, (), {})
        assert stops == [(False, False)], f"{non_motion} failed to hard-flush stale bg pool!"
    for passive_ro in ("state", "image", "task", "camera"):
        stops.clear()
        proxy.dispatch(passive_ro, (), {})
        assert stops == [], f"Passive read-only {passive_ro} must preserve warm in-flight pool!"

    # Dual-arm gripper on left arm (call_idx=0 then call_idx=1 triggers between-call early_stop -> real Grip fields!)
    proxy.dispatch("gripper", ("left", "open"), {})
    grip_es = proxy.dispatch("gripper", ("left", "close"), {})
    assert eval_calls[-1]["arm"] == "left", f"Expected left arm, got {eval_calls[-1]}"
    assert "gripper(left" in eval_calls[-1]["active_summary"]
    for attr in ("arm", "opening", "width_m", "holding", "refused", "steps"):
        assert hasattr(grip_es, attr), f"Early-stop Grip missing attribute {attr!r}"
    assert grip_es.arm == "left" and grip_es.steps == 0 and grip_es.refused is True

    # 5. @verifier Bug #4: switch bookkeeping in dist > chunk_m counts between-call switch & passes updated angles/obs_ts to start_motion
    starts_meta: List[Tuple[float, Any, Any]] = []
    gotos_long: List[List[float]] = []

    class _LongSess:
        cameras = ["agentview", "wrist"]
        over = False
        tcp = [0.0, 0.0, 0.2]

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=tuple(self.tcp))
            if name == "image":
                return np.full((16, 16, 3), 80, dtype=np.uint8)
            if name == "goto":
                self.tcp = list(args[0])
                gotos_long.append(list(args[0]))
                return SimpleNamespace(reached=True, blocked=False, dropped=False, at=tuple(self.tcp), steps=1)
            return SimpleNamespace(ok=True)

    class _SwitchCountSt:
        _current_turn_seq = 1

        def latest_obs(self) -> Any:
            return None

        def publish_obs(self, slot: Any) -> None:
            pass

        def start_motion(self, obs_ts: float, target: Any, active_angles: Any = None, **kw: Any) -> None:
            starts_meta.append((obs_ts, target, active_angles))

        def stop_motion(self, **kw: Any) -> None:
            pass

        def record_micro_chunk(self) -> None:
            pass

        def evaluate_in_motion(self, *a: Any, between_call: bool = False, **kw: Any) -> InMotionDecision:
            if between_call:
                return InMotionDecision(action="switch", target_xyz=(0.50, 0.0, 0.2), angles=(85.0, 10.0, 0.0), obs_ts=999.5)
            # Midpoint switch should be suppressed because max_switches_per_goto=1 was already consumed by between-call switch!
            return InMotionDecision(action="switch", target_xyz=(0.90, 0.0, 0.2), angles=(70.0, 0.0, 0.0), obs_ts=1001.0)

    ls = _LongSess()
    p_long = PreemptibleSessionProxy(ls, lambda: _SwitchCountSt(), chunk_m=0.20, max_chunks=2, max_switches_per_goto=1)
    p_long.dispatch("goto", ([0.05, 0.0, 0.2],), {})  # call 0 (advances cell_motion_idx)
    gotos_long.clear()
    starts_meta.clear()
    p_long.dispatch("goto", ([0.45, 0.0, 0.2],), {"pitch": 90.0, "yaw": 0.0, "roll": 0.0})  # call 1: dist=0.40 > 0.20
    assert starts_meta[-1][0] == 999.5 and starts_meta[-1][2] == (85.0, 10.0, 0.0)
    assert gotos_long[-1] == [0.50, 0.0, 0.2], f"Midpoint switch should not exceed max_switches_per_goto=1: {gotos_long}"


def test_v33_hooks_and_early_stop_saved_telemetry() -> None:
    """Verify Track-2 (`S2-Serves-S1`) hooks (`register_motion_hook`, `prefetch_selector_fn`) and `inflight_early_stop_saved`."""
    hook_events: List[str] = []
    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        async_rtc_enabled=True,
        prefetch_selector_fn=lambda msgs, dl, stop=None: (
            Reply(
                text="",
                calls=[{"id": "mc_0", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto([0.33, 0.0, 0.2])"})}}],
                finish_reason="tool_calls",
                usage={"prompt": 10, "completion": 10},
            ),
            [],
        ),
    )
    assert gw.streamer is not None
    try:
        gw.streamer.register_motion_hook(
            on_start=lambda info, slot: hook_events.append(f"start:{info.get('active_summary', '')}"),
            on_obs=lambda slot: hook_events.append("obs"),
            on_stop=lambda kf, dr: hook_events.append(f"stop:{kf}:{dr}"),
        )
        gw.streamer.publish_obs(LatestObsSlot(obs_ts=time.monotonic(), primary_rgb=np.zeros((8, 8, 3), dtype=np.uint8)))
        gw.streamer.start_motion(time.monotonic(), (0.2, 0.0, 0.2), active_summary="goto([0.2,0,0.2])")
        gw.streamer.stop_motion(keep_fresh=False, drain_inflight=False)
        assert "obs" in hook_events and any(e.startswith("start:") for e in hook_events) and "stop:False:False" in hook_events

        # Episode-level early_stop_saved flag + wall_saved_s
        gw.streamer._interpret_in_motion_verdict(
            SelectionVerdict(choice="early_stop", probs={"early_stop": 0.9, "continue_active": 0.1}, confidence=0.9),
            [],
            source="inflight_bg",
            obs_ts=time.monotonic(),
        )
        gw.streamer.record_early_stop_saved(steps_saved=12, wall_saved_s=1.5)
        gw.streamer.set_episode_success_for_early_stop_saved(True)
        tel = gw.telemetry()
        assert tel["inflight_early_stops"] == 1
        assert tel["inflight_early_stop_saved"] == 1
        assert tel["inflight_early_stop_steps_saved"] == 12
        assert tel["wall_saved_s"] >= 1.5

        # prefetch_selector_fn hook short-circuits ask() cleanly
        r_mc = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 5.0)
        assert "0.33" in r_mc.calls[0]["function"]["arguments"]
    finally:
        gw.close()


@pytest.mark.skipif(
    not os.path.isfile("ops/v3/summarize.py"),
    reason="ops/v3/summarize.py not present in standalone public checkout",
)
def test_v33_summarize_aggregates_inflight_and_wall_saved_metrics(tmp_path) -> None:
    """Verify ops/v3/summarize.py cleanly aggregates v3.3 inflight_* + wall_saved_s counters."""
    import subprocess
    import sys

    ep = tmp_path / "run_v33" / "libero_object_t1_D05_s152"
    ep.mkdir(parents=True)
    (ep / "result.json").write_text(json.dumps({"task": "libero_object_t1_D05", "seed": 152, "success": True, "seconds": 80.0, "turns": 10}))
    (ep / "native_rtc_telemetry.json").write_text(
        json.dumps(
            {
                "native_rtc_turns": 10,
                "bg_stagger_requests": 20,
                "bg_fresh_candidates": 12,
                "in_motion_switches": 3,
                "in_motion_early_stops": 2,
                "inflight_discrim_calls": 14,
                "inflight_discrim_bg_calls": 11,
                "inflight_discrim_ok": 13,
                "inflight_discrim_timeouts": 1,
                "inflight_switches": 3,
                "inflight_early_stops": 2,
                "inflight_slow_thinking": 1,
                "inflight_early_stop_saved": 1,
                "prefetch_hits": 4,
                "prefetch_bok_hits": 4,
                "perc_fast_returns": 3,
                "overlap_saved_s": 12.0,
                "wall_saved_s": 15.5,
                "micro_chunks_executed": 10,
            }
        )
    )
    out_json = tmp_path / "sum.json"
    subprocess.run(
        [sys.executable, "ops/v3/summarize.py", "--run", f"V33={tmp_path / 'run_v33'}", "--out-json", str(out_json)],
        check=True,
    )
    row = json.loads(out_json.read_text())["runs"][0]
    assert row["inflight_discrim_calls"] == 14
    assert row["inflight_discrim_bg_calls"] == 11
    assert row["inflight_switches"] == 3
    assert row["inflight_early_stops"] == 2
    assert row["inflight_early_stop_saved"] == 1
    assert row["inflight_slow_thinking"] == 1
    assert row["prefetch_bok_hits"] == 4
    assert row["perc_fast_returns"] == 3
    assert row["wall_saved_s"] == 15.5


def test_v33_gate1_p1_1_2_stale_target_watermark_and_pure_bg_probes() -> None:
    """#17 P1 #1 & #2:
    - update_active_motion() advances motion_seq & clears stale pending preemption so old probes are discarded.
    - Pure bg probes never mutate counters/streak/pool before confirm_preemption().
    - Newer continue_active (T2) clears older unapplied early_stop (T1) and blocks late T1 from overriding T2."""
    gw = AgenticRtcGateway("http://ep0:18400/v1", "dummy", "sensenova-roborosi-27b", k=1, async_rtc_enabled=False)
    st = AsyncTrajectoryStreamer(
        endpoints=[],
        api_key="dummy",
        body_builder=gw.body,
        pieces_factory=gw.pieces,
        classify_fn=classify_reply,
        history_bindings_fn=lambda _m: {},
        run_coro_fn=gw._run_on_persistent_loop,
        inflight_discrim_enabled=False,
    )
    try:
        st.update_context(_msgs(), NATIVE_TOOLS, task_description="test", turn_seq=1)
        t_base = time.monotonic()
        st.start_motion(t_base + 0.1, (0.3, 0.0, 0.2))
        assert st._pool.put(_make_fc("robot.goto([0.4, 0.0, 0.2])", turn_seq=1, obs_ts=t_base + 1.0)) is True

        # 1. Pure bg interpretation (commit_state=False) does NOT mutate counters/streak/pool!
        es_v = SelectionVerdict(choice="early_stop", probs={"early_stop": 0.90, "continue_active": 0.05}, confidence=0.90)
        d1 = st._interpret_in_motion_verdict(es_v, [], source="inflight_bg", obs_ts=t_base + 2.0, commit_state=False)
        assert d1.action == "early_stop"
        assert st.telemetry()["inflight_early_stops"] == 0, "Unapplied bg probe must NOT increment early_stop counter!"
        assert len(st._pool) == 1, "Unapplied bg probe must NOT wipe pool!"
        assert st.consume_slow_thinking_request() is False

        # Simulate out-of-order watermark: T1 early_stop arrives, then T2 continue_active clears it!
        mseq = st._motion_seq
        with st._preempt_lock:
            st._pending_preempt_motion_seq = mseq
            st._pending_preempt_obs_ts = t_base + 2.0
            st._pending_preempt = d1
        # Newer T2 continue_active clears older T1 early_stop!
        with st._preempt_lock:
            assert (t_base + 5.0) > st._pending_preempt_obs_ts
            st._pending_preempt_obs_ts = t_base + 5.0
            st._pending_preempt = None
        assert st.poll_preemption(clear=False) is None

        # 2. update_active_motion() updates active target, increments motion_seq, and invalidates stale pending preemption
        with st._preempt_lock:
            st._pending_preempt = d1
        new_mseq = st.update_active_motion((0.45, 0.05, 0.25), (85.0, 5.0, 0.0), active_obs_ts=t_base + 6.0, active_summary="goto([0.45, 0.05, 0.25])")
        assert new_mseq == mseq + 1
        assert st._active_motion_info["target_xyz"] == (0.45, 0.05, 0.25)
        assert st.poll_preemption(clear=False) is None

        # 3. confirm_preemption commits counters/streak/pool-clear ONCE when actually applied!
        st.confirm_preemption(d1)
        assert st.telemetry()["inflight_early_stops"] == 1
        assert len(st._pool) == 0
    finally:
        st.close()
        gw.close()


def test_v33_gate1_p1_3_rejected_switch_never_aborts_as_early_stop() -> None:
    """#17 P1 #3: A rejected switch (IK unreachable or switch budget exhausted) must NEVER abort a valid move as early_stop."""

    class _FakeDriver:
        def __init__(self) -> None:
            self.pair = None
            self.rig = SimpleNamespace(arms=("left", "right"))
            self.command = {"left": np.zeros(7), "right": np.zeros(7)}
            self.now = SimpleNamespace(
                arms={
                    "left": SimpleNamespace(joints=np.zeros(7), gripper=1.0),
                    "right": SimpleNamespace(joints=np.zeros(7), gripper=1.0),
                }
            )
            self.transmits = 0

        def grasp_pose(self, arm: str) -> np.ndarray:
            m = np.eye(4)
            m[:3, 3] = (0.0, 0.2, 0.2)
            return m

        def transmit(self, joints: Any = None) -> Any:
            self.transmits += 1
            return self.now

        def run_goto(self, arm: str, target: List[float]) -> Any:
            for _ in range(6):
                self.transmit({arm: np.ones(7)})
            return SimpleNamespace(reached=True, blocked=False, dropped=False, at=tuple(target), steps=6)

    class _FakeSess:
        cameras = ["head", "right_wrist", "left_wrist"]
        over = False

        def __init__(self) -> None:
            self.driver = _FakeDriver()
            self.host = SimpleNamespace(driver=self.driver, snap=SimpleNamespace(images={}), cameras_now=lambda: {})

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(arms={"left": SimpleNamespace(at=(0.0, 0.2, 0.2)), "right": SimpleNamespace(at=(0.0, -0.2, 0.2))})
            if name == "goto":
                return self.driver.run_goto(args[0], args[1])
            return None

    class _BadSwitchSt:
        _current_turn_seq = 1
        confirmed = 0

        def latest_obs(self) -> Any:
            return None

        def publish_obs(self, slot: Any) -> None:
            pass

        def start_motion(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_motion(self, **kw: Any) -> None:
            pass

        def record_micro_chunk(self) -> None:
            pass

        def evaluate_in_motion(self, *a: Any, **kw: Any) -> InMotionDecision:
            return InMotionDecision(action="continue_active")

        def poll_preemption(self, *, clear: bool = True) -> InMotionDecision:
            return InMotionDecision(action="switch", target_xyz=(9.9, 9.9, 9.9), prob=0.9, source="inflight_bg")

        def confirm_preemption(self, dec: Any) -> None:
            self.confirmed += 1

        def reset_early_stop_streak(self) -> None:
            pass

    sess = _FakeSess()
    st = _BadSwitchSt()
    # IK rejects (9.9, 9.9, 9.9) -> move MUST finish all 6 steps uninterrupted!
    proxy = PreemptibleSessionProxy(
        sess,
        lambda: st,
        ik_check_fn=lambda xyz, ang, arm=None: {"ok": False},
        chunk_m=0.25,
        max_switches_per_goto=2,
    )
    mv = proxy.dispatch("goto", ("left", [0.15, 0.20, 0.20]), {})
    assert mv.reached is True and sess.driver.transmits == 6 and st.confirmed == 0


def test_v33_gate1_p1_4_5_6_7_wait_no_fast_return_prefetch_gate_early_stop_move_and_no_stale_rgb() -> None:
    """#17 P1 #4, #5, #6, #7 + P2 #16:
    - #4: Fast robot.wait() NEVER fast-returns ahead of slower goto() action!
    - #5: Prefetch never bypasses Decision2 when overlay is None or Decision2 ties (below margin) -> live S2 fallback!
    - #6: Chunk-boundary early_stop returns Move(reached=False, blocked=True, ok=False) (NOT intermediate reached=True!).
    - #7: publish_obs() never stamps fresh obs_ts onto stale recycled RGB/projectors!
    - #16: tool_choice='none' (compaction) never consumes slow_thinking_request!"""
    # P1 #4: Fast wait() vs slower goto()
    call_idx = {"n": 0}

    def handler_wait(req: httpx.Request) -> httpx.Response:
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.wait(5)"), delay_s=0.01))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.goto([0.4, 0.0, 0.2])"), delay_s=0.08))

    d2_tie = Decision2Client(
        Decision2Config(url="http://mock-d2", backend="mock", timeout_s=5.0),
        mock_select_fn=lambda _t, _c, _o: SelectionVerdict(
            choice="cand_0",
            probs={"cand_0": 0.45, "cand_1": 0.45, "none_replan": 0.10},
            confidence=0.45,
        ),
    )
    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=1,
        action_harvest_s=0.3,
        perc_fast_order=1,
        async_rtc_enabled=True,
        decision2_client=d2_tie,
        async_transport=httpx.MockTransport(handler_wait),
    )
    assert gw.streamer is not None
    try:
        r = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert "goto" in r.calls[0]["function"]["arguments"], "Fast wait() must NOT beat slower goto()!"

        # P1 #5a: Prefetch with >=2 cands and no overlay -> MUST reject and run live S2!
        gw._turn_seq = 5
        gw.streamer._pool.put(_make_fc("robot.goto([0.41, 0.0, 0.2])", turn_seq=5))
        gw.streamer._pool.put(_make_fc("robot.goto([0.42, 0.0, 0.2])", turn_seq=5))
        pref, hs = gw._try_consume_prefetch(_msgs(), time.monotonic() + 10.0)
        assert pref is None and hs == []
        assert gw.telemetry()["prefetch_low_conf_rejects"] == 1

        # P1 #5b: Prefetch with overlay but Decision2 tie (below margin) -> MUST reject and run live S2!
        gw._render_overlay_fn = lambda _m: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)}
        gw.streamer._pool.put(_make_fc("robot.goto([0.43, 0.0, 0.2])", turn_seq=5))
        gw.streamer._pool.put(_make_fc("robot.goto([0.44, 0.0, 0.2])", turn_seq=5))
        pref2, hs2 = gw._try_consume_prefetch(_msgs(), time.monotonic() + 10.0)
        assert pref2 is None and hs2 == []
        assert gw.telemetry()["prefetch_low_conf_rejects"] == 2

        # P1 #7: publish_obs with empty RGB does NOT advance obs_ts over stale frames!
        rgb1 = np.full((8, 8, 3), 50, dtype=np.uint8)
        gw.streamer.publish_obs(LatestObsSlot(obs_ts=100.0, primary_rgb=rgb1, projectors={"primary": lambda x: (1.0, 1.0)}))
        gw.streamer.publish_obs(LatestObsSlot(obs_ts=200.0, primary_rgb=None, wrist_rgb=None, left_wrist_rgb=None))
        assert gw.streamer.latest_obs().obs_ts == 100.0, "Empty RGB slot must NOT stamp fresh obs_ts on stale frames!"
        # Fresh RGB with projectors=None must NOT inherit old projectors!
        rgb2 = np.full((8, 8, 3), 90, dtype=np.uint8)
        gw.streamer.publish_obs(LatestObsSlot(obs_ts=201.0, primary_rgb=rgb2, projectors=None))
        assert gw.streamer.latest_obs().obs_ts == 201.0 and gw.streamer.latest_obs().projectors is None

        # P2 #16: tool_choice="none" must NOT consume pending slow_thinking_request!
        with gw.streamer._preempt_lock:
            gw.streamer._slow_thinking_requested = True
        from hexashell.runtime.llm import Gateway as BaseGateway

        orig_super = BaseGateway.ask
        BaseGateway.ask = lambda s, m, t, **k: Reply(text="summary", calls=[], finish_reason="stop", usage={"prompt": 5, "completion": 5})  # type: ignore[method-assign]
        try:
            gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 5.0, tool_choice="none")
            assert gw.streamer.consume_slow_thinking_request() is True, "tool_choice='none' must preserve slow_thinking_request!"
        finally:
            BaseGateway.ask = orig_super  # type: ignore[method-assign]
    finally:
        gw.close()

    # P1 #6: Chunk-boundary early_stop returns Move(reached=False, blocked=True, ok=False)
    class _ChunkSess:
        cameras = ["agentview", "wrist"]
        over = False
        tcp = [0.0, 0.0, 0.2]

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=tuple(self.tcp))
            if name == "image":
                return np.full((16, 16, 3), 80, dtype=np.uint8)
            if name == "goto":
                self.tcp = list(args[0])
                return SimpleNamespace(reached=True, ok=True, blocked=False, dropped=False, at=tuple(self.tcp), steps=10)
            return SimpleNamespace(ok=True)

    class _ChunkStopSt:
        _current_turn_seq = 1

        def latest_obs(self) -> Any:
            return None

        def publish_obs(self, slot: Any) -> None:
            pass

        def start_motion(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_motion(self, **kw: Any) -> None:
            pass

        def record_micro_chunk(self) -> None:
            pass

        def evaluate_in_motion(self, *a: Any, **kw: Any) -> InMotionDecision:
            return InMotionDecision(action="early_stop")

    p_chunk = PreemptibleSessionProxy(_ChunkSess(), lambda: _ChunkStopSt(), chunk_m=0.20, max_chunks=2)
    res_c = p_chunk.dispatch("goto", ([0.50, 0.0, 0.2],), {})
    assert res_c.reached is False and res_c.blocked is True and res_c.ok is False and res_c.steps == 10


def test_v33_gate1_final_kw_arm_switch_and_include_none_replan() -> None:
    """#23: keyword goto(arm='left', xyz=...) drops 'arm' kwarg on switch; live BoK sends include_none_replan=False while prefetch sends True."""
    # 1. Keyword arm="left" switch never passes duplicate arm kwarg
    dispatched: List[Tuple[tuple, dict]] = []

    class _KwDualSess:
        cameras = ["head", "right_wrist", "left_wrist"]
        over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(arms={"left": SimpleNamespace(at=(0.0, 0.2, 0.2)), "right": SimpleNamespace(at=(0.0, -0.2, 0.2))})
            if name == "image":
                return np.full((16, 16, 3), 80, dtype=np.uint8)
            if name == "goto":
                dispatched.append((args, dict(kwargs)))
                return SimpleNamespace(reached=True, ok=True, blocked=False, dropped=False, at=(0.12, 0.22, 0.22), steps=2)
            return SimpleNamespace(ok=True)

    class _KwSwSt:
        _current_turn_seq = 1

        def latest_obs(self) -> Any:
            return None

        def publish_obs(self, slot: Any) -> None:
            pass

        def start_motion(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_motion(self, **kw: Any) -> None:
            pass

        def record_micro_chunk(self) -> None:
            pass

        def reset_early_stop_streak(self) -> None:
            pass

        def evaluate_in_motion(self, *a: Any, between_call: bool = False, **kw: Any) -> InMotionDecision:
            if between_call:
                return InMotionDecision(action="switch", target_xyz=(0.12, 0.22, 0.22), obs_ts=5.0)
            return InMotionDecision(action="continue_active")

    p_kw = PreemptibleSessionProxy(_KwDualSess(), lambda: _KwSwSt(), chunk_m=0.20, max_chunks=2)
    p_kw.dispatch("goto", (), {"arm": "left", "xyz": [0.05, 0.2, 0.2]})
    dispatched.clear()
    p_kw.dispatch("goto", (), {"arm": "left", "xyz": [0.10, 0.2, 0.2]})
    assert len(dispatched) == 1
    assert dispatched[0][0] == ("left", [0.12, 0.22, 0.22])
    assert "arm" not in dispatched[0][1] and "xyz" not in dispatched[0][1]

    # 2. include_none_replan forwarded as False on live BoK and True on prefetch BoK
    seen_flags: List[bool] = []

    def d2_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        criteria = body["questions"]["select_idle"]["criteria"]
        seen_flags.append("none_replan" in criteria)
        return httpx.Response(200, json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.2, "cand_1": 0.8}}}})

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(d2_handler),
    )
    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=0.3,
        async_rtc_enabled=True,
        decision2_client=d2,
        render_overlay_fn=lambda _m: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
        async_transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.goto([0.4, 0.0, 0.2])"), delay_s=0.01))
        ),
    )
    assert gw.streamer is not None
    try:
        # Prefetch BoK -> include_none_replan=True
        gw._turn_seq = 1
        gw.streamer._pool.put(_make_fc("robot.goto([0.41, 0.0, 0.2])", turn_seq=1))
        gw.streamer._pool.put(_make_fc("robot.goto([0.42, 0.0, 0.2])", turn_seq=1))
        gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        # Live BoK -> include_none_replan=False
        gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert seen_flags == [True, False], f"Expected [True, False], got {seen_flags}"
    finally:
        gw.close()

import pytest as _pytest_v361


@_pytest_v361.fixture(autouse=True)
def _disable_v361_smart_k1_for_legacy_2msg_tests(monkeypatch):
    """Legacy v3.0-v3.3 unit tests use synthetic 2-message [system, user] fixtures to test K>1 racing."""
    monkeypatch.setenv("RTC_V361_SMART_K1", "0")
    monkeypatch.setenv("RTC_V373_TURN1_DEEP_ANCHOR", "0")
