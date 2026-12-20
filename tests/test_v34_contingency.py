"""RoboDive v3.4 integration tests for S2-Serves-S1 Speculative Contingency Multiple-Choice:
1. Continuous S2-precomputes-choices -> S1-instant-picks -> Execute & Speculate-Next pipeline
2. Seamless fallback to live parallel S2 BoK on S1 `none_replan`
3. Proxy flushes speculative contingency wave on ALL non-motion/perception tools + dual-arm `gripper`/`both`
4. Regression guard: 1 head-start action never stalls live perception turns
5. 8-option pure-RGB contingency trajectory projection overlay (`A..H`)
"""

from __future__ import annotations

import asyncio
import json
import time
import types
from typing import Any, AsyncIterator, Dict, List

import httpx
import numpy as np

from hexashell.runtime.episode import TOOLS as NATIVE_TOOLS
from hexashell.runtime.llm import Reply
from robodive_v3.async_rtc import FreshCandidate
from robodive_v3.decision2 import Decision2Client, Decision2Config
from robodive_v3.gateway import AgenticRtcGateway
from robodive_v3.runner import PreemptibleSessionProxy, build_arg_parser
from robodive_v3.vision_ik import build_session_contingency_overlay_renderer, render_contingency_overlay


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


def _sse_code(code: str, *, comp_tok: int = 35) -> List[str]:
    args = json.dumps({"code": code})
    return [
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'call_0', 'type': 'function', 'function': {'name': 'python', 'arguments': args}}]}}]})}\n\n",
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 100, 'completion_tokens': comp_tok}})}\n\n",
        "data: [DONE]\n\n",
    ]


def _msgs() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a robot controller."},
        {"role": "user", "content": "# Task\n\nComplete the manipulation goal cleanly."},
    ]


def test_v34_continuous_s2_precomputes_s1_instant_picks_pipeline() -> None:
    """Full pipeline: Turn 1 live S2 -> Motion 1 launches Wave 1 -> Turn 2 S1 instant pick (0 live S2!) ->
    Motion 2 launches Wave 2 -> Turn 3 S1 instant pick (0 live S2!)."""
    counts = {"live_s2": 0, "mc_s2": 0, "d2_mc": 0}

    def s2_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        last_c = body["messages"][-1]["content"]
        is_mc = isinstance(last_c, list) and any(
            isinstance(p, dict) and "Speculative Contingency Preparation" in str(p.get("text", ""))
            for p in last_c
        )
        if is_mc:
            counts["mc_s2"] += 1
            txt = str(last_c[0].get("text", ""))
            if "Option A" in txt:
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.goto([0.45, 0.05, 0.30])"), delay_s=0.01))
            if "Option B" in txt:
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.goto([0.46, 0.03, 0.22])"), delay_s=0.01))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.look()"), delay_s=0.01))
        counts["live_s2"] += 1
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.goto([0.42, 0.05, 0.20])"), delay_s=0.02))

    def d2_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "select_contingency" in body.get("questions", {}):
            counts["d2_mc"] += 1
            return httpx.Response(200, json={"answers": {"select_contingency": {"probabilities": {"opt_a": 0.82, "opt_b": 0.12, "none_replan": 0.06}}}})
        return httpx.Response(200, json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.70, "cand_1": 0.30}}}})

    class _FakeSess:
        def __init__(self) -> None:
            self.over = False
            self.tcp = [0.35, 0.05, 0.25]

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "image":
                return np.zeros((32, 32, 3), dtype=np.uint8)
            if name == "state":
                return types.SimpleNamespace(at=list(self.tcp))
            if name == "to_pixel":
                return (16.0, 16.0)
            if name == "goto":
                if kwargs.get("dry_run"):
                    return types.SimpleNamespace(reached=True, reach={"ok": True, "err_mm": 0.2})
                time.sleep(0.08)  # Simulate physical execution during which Wave B runs in parallel!
                self.tcp = list(args[0])
                return types.SimpleNamespace(ok=True, reached=True, blocked=False, dropped=False, at=list(self.tcp), steps=5)
            return types.SimpleNamespace(ok=True)

    sess = _FakeSess()
    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1beta/decisions", backend="decision2", timeout_s=4.0),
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
        mc_mode="adaptive",
        mc_min_b=2,
        mc_max_b=6,
        decision2_client=d2,
        render_overlay_fn=lambda _c: {"primary": np.zeros((32, 32, 3), dtype=np.uint8)},
        render_contingency_overlay_fn=build_session_contingency_overlay_renderer(sess),
        ik_check_fn=lambda xyz, ang=None, arm=None: {"ok": True, "err_mm": 0.2},
        async_transport=httpx.MockTransport(s2_handler),
    )
    proxy = PreemptibleSessionProxy(
        sess,
        lambda: gw.streamer,
        contingency_getter=lambda: gw.contingency_preparer,
        chunk_m=0.25,
        max_chunks=2,
    )
    try:
        # Turn 1: Live S2 generates initial goto
        r1 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.42" in r1.calls[0]["function"]["arguments"]
        live_after_t1 = counts["live_s2"]
        assert live_after_t1 == 2

        # Physical Motion 1 executes -> launches Wave 1 in parallel!
        proxy.dispatch("goto", ([0.42, 0.05, 0.20],), {})
        assert counts["mc_s2"] >= 2

        # Turn 2: S1 picks Option A with ZERO live S2 calls!
        r2 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert counts["live_s2"] == live_after_t1, "Turn 2 S1 hit must spend 0 live S2 calls!"
        assert "0.45" in r2.calls[0]["function"]["arguments"]

        # Physical Motion 2 (executing S1's picked option!) immediately launches Wave 2!
        proxy.dispatch("goto", ([0.45, 0.05, 0.30],), {})
        # Turn 3: S1 picks Option A AGAIN with ZERO live S2 calls!
        r3 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert counts["live_s2"] == live_after_t1, "Turn 3 chained S1 hit must spend 0 live S2 calls!"
        assert "0.45" in r3.calls[0]["function"]["arguments"]

        tel = gw.telemetry()
        assert tel["mc_mode"] == "adaptive"
        assert tel["mc_waves_started"] == 2
        assert tel["mc_rounds"] == 2
        assert tel["mc_hits"] == 2
        assert tel["mc_replans"] == 0
        assert tel["mc_hit_rate"] == 1.0
        assert tel["mc_branch_hist"]["nominal_success"] == 2
        assert tel["mc_wall_saved_s"] > 0.0
    finally:
        gw.close()


def test_v34_gateway_replan_falls_back_cleanly_to_live_s2_bok() -> None:
    """When S1 selects `none_replan`, gateway seamlessly falls back to live S2 BoK."""
    live_s2 = {"n": 0}

    def s2_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        last_c = body["messages"][-1]["content"]
        is_mc = isinstance(last_c, list) and any(
            isinstance(p, dict) and "Speculative Contingency Preparation" in str(p.get("text", ""))
            for p in last_c
        )
        if is_mc:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.goto([0.50, 0.0, 0.25])"), delay_s=0.01))
        live_s2["n"] += 1
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.goto([0.38, -0.04, 0.20])"), delay_s=0.02))

    def d2_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "select_contingency" in body.get("questions", {}):
            return httpx.Response(200, json={"answers": {"select_contingency": {"probabilities": {"opt_a": 0.15, "none_replan": 0.85}}}})
        return httpx.Response(200, json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.25, "cand_1": 0.75}}}})

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1beta/decisions", backend="decision2", timeout_s=4.0),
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
        mc_mode="fixed",
        mc_fixed_b=2,
        decision2_client=d2,
        render_overlay_fn=lambda _c: {"primary": np.zeros((24, 24, 3), dtype=np.uint8)},
        ik_check_fn=lambda xyz, ang=None, arm=None: {"ok": True},
        async_transport=httpx.MockTransport(s2_handler),
    )

    class _MinSess:
        over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "image":
                return np.zeros((24, 24, 3), dtype=np.uint8)
            if name == "state":
                return types.SimpleNamespace(at=[0.35, 0.0, 0.20])
            time.sleep(0.06)
            return types.SimpleNamespace(ok=True, reached=True, blocked=False, dropped=False, at=[0.38, -0.04, 0.20], steps=3)

    proxy = PreemptibleSessionProxy(_MinSess(), lambda: gw.streamer, contingency_getter=lambda: gw.contingency_preparer, chunk_m=0.25)
    try:
        gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert live_s2["n"] == 2
        proxy.dispatch("goto", ([0.38, -0.04, 0.20],), {})
        r2 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert live_s2["n"] == 4, "S1 none_replan must fall back to live S2 BoK!"
        assert "0.38" in r2.calls[0]["function"]["arguments"]
        tel = gw.telemetry()
        assert tel["mc_rounds"] == 1
        assert tel["mc_hits"] == 0
        assert tel["mc_replans"] == 1
        assert tel["mc_explicit_replans"] == 1
        assert tel["action_bok_ok"] >= 2
    finally:
        gw.close()


def test_v34_proxy_flushes_on_all_non_motion_ops_and_supports_dual_arm_gripper_and_both() -> None:
    """Any non-motion op invalidates speculative contingency; dual-arm `gripper`/`both` start waves cleanly."""
    class _DualSess:
        cameras = ("head", "right_wrist", "left_wrist")
        over = False

        def __init__(self) -> None:
            self.calls: List[str] = []

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            self.calls.append(name)
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            if name == "state":
                return types.SimpleNamespace(
                    arms={
                        "right": types.SimpleNamespace(at=[0.3, -0.1, 0.2]),
                        "left": types.SimpleNamespace(at=[0.3, 0.1, 0.2]),
                    }
                )
            return types.SimpleNamespace(ok=True, reached=True, holding=True, refused=False, steps=2)

    class _SpyPrep:
        enabled = True
        _current_turn_seq = 1

        def __init__(self) -> None:
            self.started: List[str] = []
            self.stopped = 0
            self.invalidated = 0
            self.outcomes: List[bool] = []

        def build_complexity_context(self, **kw: Any) -> Any:
            return kw

        def start_wave(self, slot: Any, ctx: Any, *, action_summary: str = "") -> int:
            self.started.append(ctx["op_name"])
            return 4

        def stop_wave(self, *, keep_ready: bool = True, drain_inflight: bool = True) -> None:
            self.stopped += 1

        def invalidate_wave(self) -> None:
            self.invalidated += 1

        def record_motion_outcome(self, *, success: bool = True, early_stopped: bool = False) -> None:
            self.outcomes.append(success)

    sess = _DualSess()
    prep = _SpyPrep()
    proxy = PreemptibleSessionProxy(sess, lambda: None, contingency_getter=lambda: prep, chunk_m=0.25)

    proxy.dispatch("gripper", ("left",), {"open": False})
    proxy.dispatch("both", (), {"left": {"xyz": [0.3, 0.1, 0.25]}, "right": {"xyz": [0.3, -0.1, 0.25]}})
    assert prep.started == ["gripper", "both"]
    assert prep.stopped == 2

    # Every non-motion PUBLIC op MUST invalidate speculative contingency so stdout is never bypassed!
    for op in ("find", "measure", "look", "to_world", "to_pixel", "state", "task", "image", "things"):
        prev_inv = prep.invalidated
        proxy.dispatch(op, (), {})
        assert prep.invalidated == prev_inv + 1, f"Non-motion op {op!r} must invalidate contingency wave!"


def test_v34_headstart_action_does_not_stall_perception_turn() -> None:
    """Regression test for Bug #1: 1 head-start action must NOT stall live fast-perception exit."""
    call_idx = {"n": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        i = call_idx["n"]
        call_idx["n"] += 1
        if i == 0:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.look()"), delay_s=0.01))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("robot.look()"), delay_s=0.80))

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=3,
        action_m=3,
        action_harvest_s=0.5,
        async_rtc_enabled=True,
        prefetch_min_bok_cands=2,
        perc_fast_order=1,
        async_transport=httpx.MockTransport(handler),
    )
    assert gw.streamer is not None
    try:
        gw._turn_seq = 1
        now = time.monotonic()
        fc = FreshCandidate(
            obs_ts=now,
            created_at=now,
            reply=Reply(
                text="",
                calls=[{"id": "c0", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto([0.4, 0.0, 0.2])"})}}],
                finish_reason="tool_calls",
                usage={"prompt": 50, "completion": 20},
                seconds=1.5,
            ),
            kind="action",
            code="robot.goto([0.4, 0.0, 0.2])",
            targets_xyz=((0.4, 0.0, 0.2),),
            turn_seq=1,
        )
        gw.streamer._pool.put(fc)
        t0 = time.monotonic()
        rep = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        el = time.monotonic() - t0
        assert el < 0.45, f"Live fast perception was stalled by head-start action ({el:.3f}s)!"
        assert "look()" in rep.calls[0]["function"]["arguments"]
    finally:
        gw.close()


def test_v34_contingency_overlay_renders_8_labeled_options_and_cli_mode() -> None:
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    opts = [
        {"option_id": chr(ord("A") + i), "targets_xyz": [[0.1 * (i + 1), 0.05 * i, 0.2]]}
        for i in range(8)
    ]
    out = render_contingency_overlay(
        base,
        lambda xyz: (10.0 + xyz[0] * 50.0, 10.0 + xyz[1] * 80.0),
        options=opts,
        start_xyz=(0.0, 0.0, 0.0),
        max_options=8,
    )
    assert out is not None
    arr = np.asarray(out)
    assert arr.shape == (64, 64, 3) and int(arr.sum()) > 0

    args = build_arg_parser().parse_args(["--mode", "v3_contingency", "--task", "t", "--seed", "0", "--out", "/tmp/x"])
    assert args.mode == "v3_contingency"
