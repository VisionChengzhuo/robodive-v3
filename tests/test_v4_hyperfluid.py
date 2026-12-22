"""Unit & concurrency tests for Hyper-Fluid CAG v2 (Rolling Heartbeat, Fast-Track Replan, Pre-Select Lookahead, Mid-Motion Fail-Fast Abort, Delta-Frame S1)."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple

import httpx
import numpy as np
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_engine import (
    CAGConfig,
    CAGCandidate,
    CAGEngine,
    CAGTimelineLogger,
    CandidatePool,
    ContinuousS1Consumer,
    ContinuousS2Scheduler,
    HYPERFLUID_SLOT_MATRIX,
    LiveObsSnapshot,
)
from robodive_v3.decision2 import SelectionVerdict
from robodive_v3.gateway import AgenticRtcGateway
from robodive_v3.runner import PreemptibleSessionProxy


_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run Python in robot REPL.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]


def _make_conv() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "Control a robot arm using python tool calls."},
        {"role": "user", "content": "Task: pick up the object and place it cleanly."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto([0.10, 0.05, 0.25])"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Move: at [0.10, 0.05, 0.25] reached"},
    ]


def _sse_code(code: str, *, prompt_tok: int = 180, comp_tok: int = 32) -> bytes:
    chunks = [
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_0",
                                    "type": "function",
                                    "function": {"name": "python", "arguments": json.dumps({"code": code})},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            }
        )
        + "\n\n",
        "data: "
        + json.dumps(
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": prompt_tok, "completion_tokens": comp_tok},
            }
        )
        + "\n\n",
        "data: [DONE]\n\n",
    ]
    return "".join(chunks).encode("utf-8")


class _DeltaAwareS1:
    """Mock S1 accepting full #806/#807 Delta-Frame S1 kwargs."""

    def __init__(
        self,
        choice: str = "opt_a",
        probs: Optional[Dict[str, float]] = None,
        delay_s: float = 0.0,
        on_call: Optional[Any] = None,
    ) -> None:
        self.choice = choice
        self.probs = probs or {choice: 0.94, "none_replan": 0.06}
        self.delay_s = float(delay_s)
        self.on_call = on_call
        self.calls: List[Dict[str, Any]] = []
        self.config = SimpleNamespace(backend="local_vllm")

    async def select_contingency(
        self,
        task_description: str,
        executed_action_summary: str,
        options: Any,
        *,
        overlay_rgb: Any = None,
        post_state_summary: str = "",
        prev_frame: Any = None,
        delta_telemetry: Optional[Mapping[str, Any]] = None,
        selection_mode: str = "auto",
        include_none_replan: bool = True,
        timeout_s: Optional[float] = None,
    ) -> SelectionVerdict:
        if self.delay_s > 0.0:
            await asyncio.sleep(self.delay_s)
        if self.on_call is not None:
            self.on_call()
        self.calls.append(
            {
                "task_description": task_description,
                "executed_action_summary": executed_action_summary,
                "options": list(options),
                "overlay_rgb": overlay_rgb,
                "post_state_summary": post_state_summary,
                "prev_frame": prev_frame,
                "delta_telemetry": dict(delta_telemetry) if isinstance(delta_telemetry, Mapping) else delta_telemetry,
                "selection_mode": selection_mode,
                "include_none_replan": include_none_replan,
                "timeout_s": timeout_s,
            }
        )
        return SelectionVerdict(
            choice=self.choice,
            confidence=float(self.probs.get(self.choice, 0.0)),
            probs=dict(self.probs),
            latency_ms=10.0,
            reason="mock_delta_s1",
        )


def test_v4_rolling_heartbeat_slots_and_temperature_diversity(monkeypatch: pytest.MonkeyPatch) -> None:
    """CAG_SLOTS=6 + CAG_HEARTBEAT_S=0.05 activates HYPERFLUID_SLOT_MATRIX with 3 distinct-temp NoThink live_fresh_fast slots."""
    monkeypatch.setenv("RTC_CAG_ENABLED", "1")
    monkeypatch.setenv("CAG_SLOTS", "6")
    monkeypatch.setenv("CAG_HEARTBEAT_S", "0.05")
    monkeypatch.setenv("CAG_MID_PREEMPT", "1")
    cfg = CAGConfig.from_env()
    assert cfg.concurrency == 6
    assert cfg.stagger_s == pytest.approx(0.05)
    assert cfg.rolling_live_fresh is True
    assert cfg.mid_preempt_enabled is True
    assert len(HYPERFLUID_SLOT_MATRIX) == 6
    assert [s.temperature for s in HYPERFLUID_SLOT_MATRIX[1:4]] == [0.25, 0.40, 0.55]

    seen_temps: List[float] = []
    lock = threading.Lock()

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        t = float(body.get("temperature", 0.0))
        with lock:
            seen_temps.append(t)
            idx = len(seen_temps)
        await asyncio.sleep(0.18)
        x = round(0.10 + 0.04 * (idx % 5), 3)
        code = f"# TRIGGER: fresh view\nrobot.goto([{x}, 0.05, 0.20], pitch=85, yaw=0, roll=0)"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_code(code))

    eng = CAGEngine(
        CAGConfig(enabled=True, concurrency=6, stagger_s=0.04, rolling_live_fresh=True),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        eng.scheduler.update_conversation_context(
            _make_conv(), _TOOLS, turn_seq=1, active_code="robot.goto([0.05, 0.0, 0.25])", committed=True
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 90,
            tcp_xyz=(0.05, 0.0, 0.25),
            holding=False,
            is_in_motion=True,
            motion_seq=1,
        )
        eng.scheduler.arm()
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and len(seen_temps) < 5:
            time.sleep(0.03)
        assert len(set(seen_temps)) >= 3, f"Expected diverse rolling temperatures, got {seen_temps}"
        tel = eng.telemetry()
        assert tel["cag_rolling_live_fresh"] is True
        assert tel["cag_avg_s2_inflight"] >= 2.0
    finally:
        eng.close()


def test_v4_mid_motion_fail_fast_abort_not_executed_and_drop() -> None:
    """CAG_MID_PREEMPT=1 aborts tail calls in a multi-call cell on NotExecuted or unexpected drop (0 hexashell diff!),
    never false-triggers on intentional gripper('open'), and resets cleanly on the next turn!"""
    class NotExecuted:
        def __init__(self) -> None:
            self.ok = False
            self.executed = False
            self.why = "NotExecuted: ik_failed"
            self.steps = 0

    class _MockSess:
        def __init__(self) -> None:
            self.tcp = (0.10, 0.05, 0.25)
            self.holding = False
            self.over = False
            self.dispatched: List[str] = []
            self.mode = "not_executed"

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=self.tcp, holding=self.holding, over=self.over)
            if name == "image":
                return np.ones((16, 16, 3), dtype=np.uint8) * 80
            self.dispatched.append(name)
            if self.mode == "not_executed" and name == "goto":
                return NotExecuted()
            if self.mode == "unexpected_drop" and name == "goto":
                self.holding = False  # object slipped during non-release move!
                return SimpleNamespace(ok=True, reached=True, blocked=False, steps=8, holding=False)
            if self.mode == "intentional_release" and name == "gripper":
                self.holding = False
                return SimpleNamespace(ok=True, holding=False, steps=4)
            return SimpleNamespace(ok=True, reached=True, blocked=False, steps=6, holding=self.holding)

    eng = CAGEngine(
        CAGConfig(enabled=True, concurrency=1, stagger_s=10.0, mid_preempt_enabled=True),
        endpoints=[],
        model="27b",
        api_key="k",
    )
    sess = _MockSess()
    proxy = PreemptibleSessionProxy(sess, lambda: None, cag_getter=lambda: eng)
    try:
        # Turn 1: step 1 hits NotExecuted -> tail gripper & goto MUST be aborted without hitting session!
        eng.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=1, active_code="robot.goto([0.1,0,0.2])", committed=True)
        r1 = proxy.dispatch("goto", ([0.15, 0.05, 0.15],), {})
        assert type(r1).__name__ == "NotExecuted"
        r2 = proxy.dispatch("gripper", ("close",), {})
        r3 = proxy.dispatch("goto", ([0.15, 0.05, 0.28],), {})
        assert sess.dispatched == ["goto"], f"Tail calls MUST NOT reach session! Got {sess.dispatched}"
        assert getattr(r2, "steps", -1) == 0 and any("early_stopped" in str(n) for n in (getattr(r2, "notes", None) or []))
        assert getattr(r3, "ok", True) is False or getattr(r3, "reached", True) is False
        tel = eng.telemetry()
        assert tel["cag_mid_preempt_aborts"] == 1
        assert tel["cag_mid_preempt_tail_skipped"] == 2
        assert eng.consume_mid_preempt_flag() == (True, "not_executed")

        # Turn 2: unexpected holding drop (True -> False) on non-release goto -> aborts tail call!
        sess.dispatched.clear()
        sess.holding = True
        sess.mode = "unexpected_drop"
        eng.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=2, active_code="robot.goto([0.2,0,0.2])", committed=True)
        proxy.dispatch("goto", ([0.20, 0.05, 0.25],), {})
        proxy.dispatch("goto", ([0.25, 0.05, 0.25],), {})
        assert sess.dispatched == ["goto"]
        assert eng.telemetry()["cag_mid_preempt_aborts"] == 2
        assert eng.consume_mid_preempt_flag() == (True, "unexpected_holding_drop")

        # Turn 3: intentional gripper('open') does NOT false-trigger mid_preempt!
        sess.dispatched.clear()
        sess.holding = True
        sess.mode = "intentional_release"
        eng.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=3, active_code="robot.gripper('open')", committed=True)
        proxy.dispatch("gripper", ("open",), {})
        proxy.dispatch("goto", ([0.20, 0.05, 0.30],), {})
        assert sess.dispatched == ["gripper", "goto"]
        assert eng.telemetry()["cag_mid_preempt_aborts"] == 2
    finally:
        eng.close()


def test_v4_delta_frame_s1_context_plumbing_and_reached_blocked() -> None:
    """Delta-Frame S1 receives deep-copied prev_frame, exact delta_telemetry (dtcp_xyz, holding_prev/curr, reached, blocked),
    and enriched option metadata (branch_type, source_type, is_fresh, candidate_age_s) while staying backward-compatible!"""
    s1 = _DeltaAwareS1(choice="opt_a", probs={"opt_a": 0.94, "none_replan": 0.06})
    eng = CAGEngine(
        CAGConfig(enabled=True, concurrency=1, stagger_s=10.0),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        decision2_client=s1,
        ik_check_fn=lambda *_a, **_k: {"ok": True},
    )
    try:
        # Motion start captures deep-copied pre-motion RGB + state
        pre_rgb = np.ones((16, 16, 3), dtype=np.uint8) * 33
        eng.scheduler.publish_live_obs(
            primary_rgb=pre_rgb,
            tcp_xyz=(0.10, 0.00, 0.25),
            holding=False,
            motion_seq=1,
            active_summary="goto([0.20, 0.00, 0.15])",
            is_in_motion=True,
        )
        pre_rgb[:] = 0  # mutate caller buffer -> prev_frame MUST remain 33!
        # Post-motion state: moved +0.08m, stopped short (reached=False, blocked=True!)
        post_rgb = np.ones((16, 16, 3), dtype=np.uint8) * 200
        snap_post = eng.scheduler.publish_live_obs(
            primary_rgb=post_rgb,
            tcp_xyz=(0.18, 0.00, 0.25),
            holding=False,
            motion_seq=1,
            is_in_motion=False,
        )
        eng.scheduler.record_motion_outcome(
            motion_seq=1,
            duration_s=1.25,
            exec_status="partial_move",
            reached=False,
            blocked=True,
            origin_hard_epoch=snap_post.hard_epoch,
        )

        code = "# TRIGGER: adjust\nrobot.goto([0.21, 0.00, 0.16])"
        tc = {"id": "d_tc0", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
        now = time.monotonic()
        from robodive_v3.contingency import extract_structured_actions
        cand = CAGCandidate(
            req_id="delta_c1",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap_post.obs_epoch,
            hard_epoch=snap_post.hard_epoch,
            motion_seq=1,
            turn_seq=1,
            spawn_ts=now - 0.2,
            first_tok_ts=now - 0.1,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            expected_tcp=(0.21, 0.00, 0.16),
            tcp_at_spawn=(0.18, 0.00, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="adjust",
            code=code,
            reply=Reply(text="", calls=[tc], finish_reason="tool_calls", usage={}),
            kind="action",
            actions=list(extract_structured_actions(code)),
        )
        eng.pool.admit(cand)
        res = eng.consumer.select_or_join(turn_seq=2, estimated_live_s2_s=5.0)
        assert res.hit is True
        assert len(s1.calls) == 1
        call = s1.calls[0]
        assert int(call["prev_frame"]["primary"][0, 0, 0]) == 33
        dtel = call["delta_telemetry"]
        assert dtel["delta_tcp_xyz"] == [0.08, 0.0, 0.0]
        assert dtel["dtcp_xyz"] == [0.08, 0.0, 0.0]
        assert dtel["delta_tcp_m"] == pytest.approx(0.08, abs=1e-4)
        assert dtel["holding_prev"] is False and dtel["holding_curr"] is False
        assert dtel["reached"] is False and dtel["blocked"] is True
        assert dtel["exec_status"] == "partial_move"
        opt0 = call["options"][0]
        assert opt0["branch_type"] == "live_fresh_fast" and opt0["source_type"] == "live_fresh_fast"
        assert opt0["is_fresh"] is True and isinstance(opt0["candidate_age_s"], float)
    finally:
        eng.close()


def test_v4_security_and_edge_guards() -> None:
    """Verify Astra security & concurrency edge guards:
    1) Timed-out S1 verdict always fails closed (`none_replan`, 0.0, 0.0).
    2) Real Python Traceback STILL triggers trailing-error invalidation even when `allow_mid_preempt=True`.
    3) Seed pool candidate chosen in `select_or_join` is atomically popped from CandidatePool (no double-consume)."""
    from robodive_v3.cag_engine import ContinuousS1Consumer

    # 1) Timed-out S1 verdict fails closed even if choice/probs look high
    v_to = SimpleNamespace(choice="opt_a", probs={"opt_a": 0.99, "none_replan": 0.01}, confidence=0.99, timed_out=True)
    assert ContinuousS1Consumer._parse_s1_verdict(v_to) == ("none_replan", 0.0, 0.0)

    # 2) Real Python Traceback MUST still fail even under allow_mid_preempt=True, while NotExecuted is allowed
    msgs_ne = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": '{"code":"robot.goto([0,0,0.2])"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "NotExecuted: ik_failed"},
    ]
    assert AgenticRtcGateway._has_trailing_tool_error_or_perception(msgs_ne, allow_partial_move=True, allow_mid_preempt=False) is True
    assert AgenticRtcGateway._has_trailing_tool_error_or_perception(msgs_ne, allow_partial_move=True, allow_mid_preempt=True) is False
    msgs_tb = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "python", "arguments": '{"code":"robot.goto([0,0,0.2])"}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "NotExecuted: ik_failed\nTraceback (most recent call last):\nKeyError: 'x'"},
    ]
    assert AgenticRtcGateway._has_trailing_tool_error_or_perception(msgs_tb, allow_partial_move=True, allow_mid_preempt=True) is True

    # 3) select_or_join choosing a pooled candidate MUST atomically pop it from CandidatePool
    s1 = _DeltaAwareS1(choice="opt_a", probs={"opt_a": 0.92, "opt_b": 0.05, "none_replan": 0.03})
    eng = CAGEngine(
        CAGConfig(enabled=True, concurrency=1, stagger_s=10.0),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        decision2_client=s1,
        ik_check_fn=lambda *_a, **_k: {"ok": True},
    )
    try:
        now = time.monotonic()
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((16, 16, 3), dtype=np.uint8) * 100,
            tcp_xyz=(0.10, 0.05, 0.25),
            holding=False,
            motion_seq=1,
            is_in_motion=False,
        )
        from robodive_v3.contingency import extract_structured_actions
        for rid, code in (
            ("seed_a", "# TRIGGER: a\nrobot.goto([0.16, 0.05, 0.20])"),
            ("seed_b", "# TRIGGER: b\nrobot.goto([0.24, 0.05, 0.20])"),
        ):
            tc = {"id": f"{rid}_tc", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
            eng.pool.admit(
                CAGCandidate(
                    req_id=rid,
                    slot_id=1,
                    model="27b",
                    endpoint="http://127.0.0.1:8000",
                    branch_type="live_fresh_fast",
                    scenario_label="live_fresh_fast",
                    obs_epoch=snap.obs_epoch,
                    hard_epoch=snap.hard_epoch,
                    motion_seq=1,
                    turn_seq=1,
                    spawn_ts=now - 0.1,
                    first_tok_ts=now - 0.05,
                    done_ts=now,
                    obs_ts=now,
                    rgb_ts=now,
                    used_synthetic_no_rgb=False,
                    expected_tcp=(0.16, 0.05, 0.20),
                    tcp_at_spawn=(0.10, 0.05, 0.25),
                    holding_at_spawn=False,
                    arms_holding_at_spawn=None,
                    trigger="ok",
                    code=code,
                    reply=Reply(text="", calls=[tc], finish_reason="tool_calls", usage={"prompt": 10, "completion": 5}, reasoning=None, attempts=1, seconds=0.1, raw_message={"role": "assistant", "content": "", "tool_calls": [tc]}),
                    kind="action",
                    actions=list(extract_structured_actions(code)),
                )
            )
        assert eng.pool.size() == 2
        res = eng.consumer.select_or_join(turn_seq=2, estimated_live_s2_s=5.0)
        assert res.hit is True and res.chosen is not None
        assert eng.pool.size() == 1, "Chosen pooled candidate MUST be atomically popped from CandidatePool!"
    finally:
        eng.close()


def test_v4_astra_p0_p1_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression suite covering Astra Part A + Part B P0/P1 invariants."""
    from robodive_v3.cag_engine import _ik_result_is_ok
    from robodive_v3.contingency import extract_structured_actions

    # P0-03: Contradictory IK dict MUST fail closed!
    assert _ik_result_is_ok({"ok": True}) is True
    assert _ik_result_is_ok({"reachable": True}) is True
    assert _ik_result_is_ok({"ok": True, "reachable": True}) is True
    assert _ik_result_is_ok({"ok": True, "reachable": False}) is False
    assert _ik_result_is_ok({"ok": False, "reachable": True}) is False
    assert _ik_result_is_ok({}) is False

    # P1-05, P1-07: Immutable NomGate floor, CAG_SLOTS clamping!
    monkeypatch.delenv("CAG_DUAL_SPEED", raising=False)
    monkeypatch.delenv("CAG_PHASE_MATRIX", raising=False)
    monkeypatch.setenv("CAG_SLOTS", "2")
    monkeypatch.setenv("CAG_NON_NOMINAL_MIN_PROB", "0.50")
    monkeypatch.setenv("CAG_NON_NOMINAL_MIN_MARGIN", "0.10")
    cfg_env = CAGConfig.from_env()
    assert cfg_env.concurrency == 4
    assert cfg_env.non_nominal_min_prob >= 0.92
    assert cfg_env.non_nominal_min_margin >= 0.75
    cfg_direct = CAGConfig(non_nominal_min_prob=0.1, non_nominal_min_margin=0.1)
    assert cfg_direct.non_nominal_min_prob == 0.92
    assert cfg_direct.non_nominal_min_margin == 0.75

    # P0-02 + P1-11: Relative goto drift rejected at >1.5cm, build_delta_s1_context deep-copy + invalidate_hard clears _prev_motion!
    eng = CAGEngine(
        CAGConfig(enabled=True, concurrency=1, stagger_s=10.0),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        ik_check_fn=lambda *_a, **_k: {"ok": True},
    )
    try:
        eng.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=3, active_code="robot.goto([0.1,0,0.2])", committed=True)
        now = time.monotonic()
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((16, 16, 3), dtype=np.uint8) * 77,
            tcp_xyz=(0.10, 0.05, 0.25),
            holding=False,
            motion_seq=2,
            is_in_motion=True,
        )
        # Move TCP by 3cm (<12cm global drift, but >1.5cm relative-goto drift!) -> MUST reject in pool consume!
        rel_code = "robot.goto(by=[0.0, 0.0, -0.05])"
        tc = {"id": "r1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rel_code})}}
        rel_cand = CAGCandidate(
            req_id="pool_rel_drift",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            spawn_ts=now - 0.1,
            first_tok_ts=now - 0.05,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.10, 0.05, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=rel_code,
            reply=Reply(text="", calls=[tc], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.1, raw_message={"role": "assistant", "content": "", "tool_calls": [tc]}),
            kind="action",
            actions=list(extract_structured_actions(rel_code)),
        )
        assert eng.pool.admit(rel_cand) == (True, "admitted")
        eng.scheduler.publish_live_obs(tcp_xyz=(0.13, 0.05, 0.25), holding=False, motion_seq=2, is_in_motion=False)
        got_rel_drift, _ = eng.scheduler.atomic_consume_candidate(
            "pool_rel_drift", expected_hard_epoch=snap.hard_epoch, expected_obs_epoch=snap.obs_epoch
        )
        assert got_rel_drift is None

        # P1-11: build_delta_s1_context returns deep copy AND invalidate_hard clears _prev_motion!
        pf1, _dt1 = eng.scheduler.build_delta_s1_context(eng.scheduler.latest_snapshot())
        assert pf1 is not None and int(pf1["primary"][0, 0, 0]) == 77
        pf1["primary"][:] = 0
        pf2, _dt2 = eng.scheduler.build_delta_s1_context(eng.scheduler.latest_snapshot())
        assert pf2 is not None and int(pf2["primary"][0, 0, 0]) == 77
        eng.scheduler.invalidate_hard("episode_end")
        pf3, dt3 = eng.scheduler.build_delta_s1_context(eng.scheduler.latest_snapshot())
        assert pf3 is None and dt3 is None
    finally:
        eng.close()

    # P1-B1 + P1-B2 + P1-B3: Same-cell abort latch survives intervening `find()`, dual-arm left release still catches right drop, chunked NotExecuted stops chunk 2!
    class _DualSess:
        def __init__(self) -> None:
            self.cameras = ("head", "right_wrist", "left_wrist")
            self.left_h = True
            self.right_h = True
            self.over = False
            self.dispatched: List[str] = []
            self.chunk_calls = 0

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(
                    arms={
                        "left": SimpleNamespace(at=(0.1, 0.2, 0.25), holding=self.left_h, gripper=0.0),
                        "right": SimpleNamespace(at=(0.1, -0.2, 0.25), holding=self.right_h, gripper=0.0),
                    },
                    over=self.over,
                )
            if name == "image":
                return np.ones((8, 8, 3), dtype=np.uint8) * 50
            self.dispatched.append(name)
            if name == "gripper" and args and args[0] == "left":
                self.left_h = False
                self.right_h = False  # untouched right arm unexpectedly dropped!
                return SimpleNamespace(ok=True, holding=False, steps=2)
            if name == "goto":
                self.chunk_calls += 1
                if self.chunk_calls == 1:
                    return SimpleNamespace(ok=False, executed=False, why="NotExecuted", steps=0)
            return SimpleNamespace(ok=True, reached=True, blocked=False, steps=4)

    eng2 = CAGEngine(CAGConfig(enabled=True, concurrency=1, stagger_s=10.0, mid_preempt_enabled=True), endpoints=[], model="27b", api_key="k")
    sess2 = _DualSess()
    proxy2 = PreemptibleSessionProxy(sess2, lambda: None, chunk_m=0.05, max_chunks=2, cag_getter=lambda: eng2)
    assert proxy2._is_dual is True
    try:
        # Turn 1: Opening left arm while right arm drops -> MUST trigger unexpected_holding_drop AND survive intervening find()!
        eng2.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=1, active_code="robot.gripper('left','open')", committed=True)
        proxy2.dispatch("gripper", ("left", "open"), {})
        proxy2.dispatch("find", ("cup",), {})  # intervening non-motion op in SAME cell!
        proxy2.dispatch("goto", ("right", [0.1, -0.2, 0.30]), {})  # MUST STILL BE ABORTED!
        assert sess2.dispatched == ["gripper", "find"], f"Post-find tail goto MUST stay aborted! Got {sess2.dispatched}"

        # Turn 2: Chunked goto hits NotExecuted on chunk 1 -> chunk 2 MUST NOT execute!
        sess2.dispatched.clear()
        sess2.left_h = sess2.right_h = False
        eng2.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=2, active_code="robot.goto('right',[0.25,-0.2,0.25])", committed=True)
        proxy2.dispatch("goto", ("right", [0.25, -0.2, 0.25]), {})
        assert sess2.chunk_calls == 1, f"Chunk 2 MUST NOT execute after chunk-1 NotExecuted! Got {sess2.chunk_calls}"
    finally:
        eng2.close()


def test_v4_final_astra_edge_closures() -> None:
    """Explicit regression assertions for all 11 #830 Astra closures (Parts A, B, C)."""
    from robodive_v3.contingency import extract_structured_actions
    from robodive_v3.decision2 import Decision2Client, Decision2Config

    # 1-4: Exact 15mm relative drift rejected, missing commanded-arm TCP rejected, future ts > now rejected, late outcome after invalidate_hard rejected
    eng = CAGEngine(
        CAGConfig(enabled=True, concurrency=1, stagger_s=10.0),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        decision2_client=_DeltaAwareS1(choice="opt_a", probs={"opt_a": 0.94, "opt_b": 0.04, "none_replan": 0.02}),
        ik_check_fn=lambda *_a, **_k: {"ok": True},
    )
    try:
        eng.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=1, active_code="robot.goto([0.1,0,0.2])", committed=True)
        now = time.monotonic()
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((16, 16, 3), dtype=np.uint8) * 90,
            tcp_xyz=(0.0, 0.05, 0.25),
            arms_tcp={"right": (0.10, -0.20, 0.25)},
            holding=False,
            motion_seq=1,
            is_in_motion=True,
            obs_ts=now - 0.01,
        )
        # Exact 15mm drift on relative goto (`0.0` -> `0.015`, exact IEEE-754 boundary!) -> MUST reject (`>= 0.015`)!
        rel_code = "robot.goto(by=[0.0, 0.0, -0.02])"
        tc = {"id": "e1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rel_code})}}
        cand_rel = CAGCandidate(
            req_id="c_rel15",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=1,
            spawn_ts=now - 0.05,
            first_tok_ts=now - 0.02,
            done_ts=now - 0.005,
            obs_ts=now - 0.01,
            rgb_ts=now - 0.01,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.0, 0.05, 0.25),
            arms_tcp_at_spawn={"right": (0.10, -0.20, 0.25)},
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=rel_code,
            reply=Reply(text="", calls=[tc], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.05, raw_message={"role": "assistant", "content": "", "tool_calls": [tc]}),
            kind="action",
            actions=list(extract_structured_actions(rel_code)),
        )
        # P0-02 immutability: mutating has_relative_goto / relative_goto_arms / actions MUST raise AttributeError!
        with pytest.raises(AttributeError):
            cand_rel.has_relative_goto = False  # type: ignore[misc]
        assert eng.pool.admit(cand_rel) == (True, "admitted")
        # P0-02 unknown relative arm -> `'__invalid__'` rejected fail-closed!
        tc_unk = {"id": "e_unk", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto('middle', by=[0,0,-0.02])"})}}
        cand_unk_arm = CAGCandidate(
            req_id="c_unk_arm",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=1,
            spawn_ts=now - 0.05,
            first_tok_ts=now - 0.02,
            done_ts=now - 0.005,
            obs_ts=now - 0.01,
            rgb_ts=now - 0.01,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.0, 0.05, 0.25),
            arms_tcp_at_spawn={"right": (0.10, -0.20, 0.25)},
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code="robot.goto('middle', by=[0,0,-0.02])",
            reply=Reply(text="", calls=[tc_unk], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.05, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_unk]}),
            kind="action",
            actions=[{"fn": "goto", "arm": "middle", "has_by": True, "by_xyz": [0.0, 0.0, -0.02]}],
        )
        assert "__invalid__" in cand_unk_arm.relative_goto_arms
        assert eng.pool.admit(cand_unk_arm) == (True, "admitted")
        got_unk, _ = eng.scheduler.atomic_consume_candidate("c_unk_arm", expected_hard_epoch=snap.hard_epoch, expected_obs_epoch=snap.obs_epoch)
        assert got_unk is None
        # P1-11: record_motion_outcome with origin_hard_epoch=None MUST be ignored fail-closed!
        eng.scheduler.record_motion_outcome(motion_seq=1, duration_s=9.99, exec_status="partial_move", origin_hard_epoch=None)
        _, dt_none_he = eng.scheduler.build_delta_s1_context(eng.scheduler.latest_snapshot())
        assert dt_none_he is not None and dt_none_he["exec_status"] == "ok" and dt_none_he["motion_duration_s"] == 0.0

        eng.scheduler.publish_live_obs(tcp_xyz=(0.015, 0.05, 0.25), arms_tcp={"right": (0.10, -0.20, 0.25)}, holding=False, motion_seq=1, is_in_motion=False)
        got_15, _ = eng.scheduler.atomic_consume_candidate("c_rel15", expected_hard_epoch=snap.hard_epoch, expected_obs_epoch=snap.obs_epoch)
        assert got_15 is None, "Exact 15mm drift on relative goto MUST fail closed!"

        # Commanded relative arm `'left'` missing TCP -> MUST fail closed!
        rel_left = "robot.goto('left', by=[0.0, 0.0, -0.02])"
        tc_left = {"id": "e_left", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rel_left})}}
        cand_left = CAGCandidate(
            req_id="c_rel_left",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=1,
            spawn_ts=now - 0.05,
            first_tok_ts=now - 0.02,
            done_ts=now - 0.005,
            obs_ts=now - 0.01,
            rgb_ts=now - 0.01,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.015, 0.05, 0.25),
            arms_tcp_at_spawn={"right": (0.10, -0.20, 0.25)},
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=rel_left,
            reply=Reply(text="", calls=[tc_left], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.05, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_left]}),
            kind="action",
            actions=list(extract_structured_actions(rel_left)),
        )
        assert eng.pool.admit(cand_left) == (True, "admitted")
        got_left, _ = eng.scheduler.atomic_consume_candidate("c_rel_left", expected_hard_epoch=snap.hard_epoch, expected_obs_epoch=snap.obs_epoch)
        assert got_left is None, "Missing commanded relative arm TCP MUST fail closed!"

        # Future timestamp (done_ts > now) -> MUST reject at admit()!
        abs_code2 = "robot.goto([0.15, 0.05, 0.20])"
        tc_fut = {"id": "e_fut", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": abs_code2})}}
        cand_future = CAGCandidate(
            req_id="c_fut",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=1,
            spawn_ts=now,
            first_tok_ts=now,
            done_ts=time.monotonic() + 5.0,
            obs_ts=now - 0.01,
            rgb_ts=now - 0.01,
            used_synthetic_no_rgb=False,
            expected_tcp=(0.15, 0.05, 0.20),
            tcp_at_spawn=(0.015, 0.05, 0.25),
            arms_tcp_at_spawn={"right": (0.10, -0.20, 0.25)},
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=abs_code2,
            reply=Reply(text="", calls=[tc_fut], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.05, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_fut]}),
            kind="action",
            actions=list(extract_structured_actions(abs_code2)),
        )
        assert eng.pool.admit(cand_future) == (False, "invalid_candidate_metadata"), "Future timestamp (ts > now) MUST fail closed!"

        # 4: Late record_motion_outcome after invalidate_hard MUST NOT resurrect _prev_motion!
        eng.scheduler.invalidate_hard("episode_end")
        eng.scheduler.record_motion_outcome(motion_seq=1, duration_s=0.5, exec_status="ok", origin_hard_epoch=snap.hard_epoch)
        pf_late, dt_late = eng.scheduler.build_delta_s1_context(eng.scheduler.latest_snapshot())
        assert pf_late is None and dt_late is None
    finally:
        eng.close()

    # 6: Mid-chunk False -> True -> False holding drop + forced_abort_reason latch survives contradictory final res.holding=True!
    class _MidDropSess:
        def __init__(self) -> None:
            self.step = 0
            self.holding = False
            self.over = False
            self.dispatched: List[str] = []

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=(0.10 + 0.05 * self.step, 0.0, 0.25), holding=self.holding, over=self.over)
            if name == "image":
                return np.ones((8, 8, 3), dtype=np.uint8) * 60
            self.dispatched.append(name)
            if name == "goto":
                self.step += 1
                if self.step == 1:
                    self.holding = True  # False -> True during chunk 1
                    return SimpleNamespace(ok=True, reached=True, blocked=False, steps=4, holding=True)
                if self.step == 2:
                    self.holding = False  # True -> False drop on chunk 2, even with contradictory res.holding=True!
                    return SimpleNamespace(ok=True, reached=True, blocked=False, steps=4, holding=True)
            return SimpleNamespace(ok=True, reached=True, blocked=False, steps=2, holding=True)

    eng3 = CAGEngine(CAGConfig(enabled=True, concurrency=1, stagger_s=10.0, mid_preempt_enabled=True), endpoints=[], model="27b", api_key="k")
    sess3 = _MidDropSess()
    proxy3 = PreemptibleSessionProxy(sess3, lambda: None, chunk_m=0.05, max_chunks=2, cag_getter=lambda: eng3)
    try:
        eng3.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=1, active_code="robot.goto([0.20,0,0.25])", committed=True)
        proxy3.dispatch("goto", ([0.20, 0.0, 0.25],), {})
        # Tail motion in SAME cell MUST be aborted by forced_abort_reason latch!
        proxy3.dispatch("gripper", ("close",), {})
        assert sess3.dispatched == ["goto", "goto"], f"Tail gripper MUST be aborted after False->True->False chunk drop! Got {sess3.dispatched}"
        assert eng3.consume_mid_preempt_flag() == (True, "unexpected_holding_drop")
    finally:
        eng3.close()

    # 7 (P1-C): Late invalid custom mock verdict in Decision2Client.select_contingency MUST return timed_out=True!
    def _late_invalid_mock(*_a: Any, **_k: Any) -> Any:
        time.sleep(0.06)
        return SelectionVerdict(choice="hacked_key", probs={"hacked_key": 1.0}, confidence=1.0, latency_ms=1.0)

    d2_mock = Decision2Client(Decision2Config(backend="mock", timeout_s=0.02), mock_select_fn=_late_invalid_mock)
    v_late = asyncio.run(
        d2_mock.select_contingency(
            "pick cube",
            "goto([0.1,0,0.2])",
            [{"option_id": "A", "option_key": "opt_a", "code": "robot.goto([0.2,0,0.2])"}],
            overlay_rgb=np.ones((16, 16, 3), dtype=np.uint8) * 100,
            timeout_s=0.02,
        )
    )
    assert v_late.timed_out is True and v_late.choice == "none_replan" and v_late.reason == "TimeoutError"

    # 8 (P1-B5): Blocked final release chunk (`grip="open"`) MUST NOT suppress a rolling False -> True -> False drop!
    class _BlockedReleaseSess:
        def __init__(self) -> None:
            self.step = 0
            self.holding = False
            self.over = False
            self.dispatched: List[str] = []

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=(0.10 + 0.05 * self.step, 0.0, 0.25), holding=self.holding, over=self.over)
            if name == "image":
                return np.ones((8, 8, 3), dtype=np.uint8) * 60
            self.dispatched.append(name)
            if name == "goto":
                self.step += 1
                if self.step == 1:
                    self.holding = True
                    return SimpleNamespace(ok=True, reached=True, blocked=False, steps=4, holding=True)
                if self.step == 2:
                    self.holding = False  # dropped while blocked on final grip="open" chunk!
                    return SimpleNamespace(ok=False, reached=False, blocked=True, steps=2, holding=False)
            return SimpleNamespace(ok=True, reached=True, blocked=False, steps=2, holding=False)

    eng4 = CAGEngine(CAGConfig(enabled=True, concurrency=1, stagger_s=10.0, mid_preempt_enabled=True), endpoints=[], model="27b", api_key="k")
    sess4 = _BlockedReleaseSess()
    proxy4 = PreemptibleSessionProxy(sess4, lambda: None, chunk_m=0.05, max_chunks=2, cag_getter=lambda: eng4)
    try:
        eng4.scheduler.update_conversation_context(_make_conv(), _TOOLS, turn_seq=1, active_code="robot.goto([0.20,0,0.25], grip='open')", committed=True)
        proxy4.dispatch("goto", ([0.20, 0.0, 0.25],), {"grip": "open"})
        proxy4.dispatch("goto", ([0.20, 0.0, 0.35],), {})
        assert sess4.dispatched == ["goto", "goto"], f"Blocked release chunk drop MUST abort tail goto! Got {sess4.dispatched}"
        assert eng4.consume_mid_preempt_flag() == (True, "unexpected_holding_drop")
    finally:
        eng4.close()


def test_v4_pool_entry_immutability_and_zero_cand_access_under_lock() -> None:
    """Explicit #839 deterministic tests for ALL 6 items:
    1) P0-01: post-admit `code`/`reply` mutation + mutable `bytearray` leaf + code/reply mismatch rejected,
    2) P0-02: pool consume catches relative-code + spoofed absolute-actions at 5cm drift,
    3) P0-03: `req_id` reuse ABA rejected across lifetime + stale eviction never removes newer entry,
    4) P1-01: hostile `CAGCandidate` REJECTED by TTL/holding/TCP drift under `atomic_consume_candidate` never triggers hostile `__getattribute__`/`__eq__`,
    5) P1-02: hostile `str`-subclass `req_id` `__hash__` NEVER called inside `_pool._lock` during `select_eligible()` eviction,
    6) P1-03: fractional/string epochs & `NaN`/`Inf` timestamps rejected at `admit()`,
    7) P1-11: non-vacuous `origin_hard_epoch` `("0", 0.9, False, None)` rejected against `hard_epoch == 0` + positive control `0` accepted."""
    eng = CAGEngine(CAGConfig(enabled=True, concurrency=1, stagger_s=10.0), endpoints=[], model="27b", api_key="k")
    try:
        now = time.monotonic()
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((16, 16, 3), dtype=np.uint8) * 80,
            tcp_xyz=(0.0, 0.05, 0.25),
            holding=False,
            motion_seq=1,
            is_in_motion=True,
            obs_ts=now - 0.01,
        )
        assert snap.hard_epoch == 0

        # 1) P0-01: Mutable `bytearray` leaf deeply frozen to immutable `bytes`, `del`/`set` blocked on `req_id`/`code`/`reply`,
        # code/reply mismatch rejected, and post-admit mutation of caller's reply dict cannot affect consumed candidate!
        from robodive_v3.cag_engine import _deep_freeze

        buf = bytearray(b"abc")
        frozen_leaf = _deep_freeze({"blob": buf})
        buf[:] = b"XYZ"
        assert frozen_leaf["blob"] == b"abc"

        rel_code = "robot.goto(by=[0.0, 0.0, -0.02])"
        tc_rel = {"id": "p1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rel_code})}}
        raw_reply = Reply(
            text="",
            calls=[tc_rel],
            finish_reason="tool_calls",
            usage={},
            reasoning=None,
            attempts=1,
            seconds=0.02,
            raw_message={"role": "assistant", "content": "", "tool_calls": [tc_rel]},
        )
        c_rel = CAGCandidate(
            req_id="pool_imm_1",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=0,
            spawn_ts=now - 0.02,
            first_tok_ts=now - 0.01,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.0, 0.05, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=rel_code,
            reply=raw_reply,
            kind="action",
            actions=[{"fn": "goto", "target_xyz": [0.1, 0.0, 0.2]}],  # spoofed actions MUST be ignored in favor of code!
        )
        assert c_rel.has_relative_goto is True and c_rel.relative_goto_arms == ("__global__",)
        assert c_rel.actions[0].get("has_by") is True, "Canonical actions MUST derive from executable code, not spoofed actions!"
        with pytest.raises(TypeError):
            c_rel.actions[0]["fn"] = "hacked"  # type: ignore[index]
        for attr in ("actions", "has_relative_goto", "relative_goto_arms"):
            with pytest.raises(AttributeError):
                setattr(c_rel, attr, "hacked")
            with pytest.raises(AttributeError):
                delattr(c_rel, attr)

        # Code vs reply mismatch MUST be rejected at admit()!
        c_mismatch = CAGCandidate(
            req_id="mismatch_1",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=0,
            spawn_ts=now - 0.02,
            first_tok_ts=now - 0.01,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.0, 0.05, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code="robot.goto([0.2, 0.0, 0.2])",
            reply=raw_reply,
            kind="action",
            actions=[{"fn": "goto", "target_xyz": [0.2, 0.0, 0.2]}],
        )
        assert eng.pool.admit(c_mismatch) == (False, "code_reply_mismatch")

        # Admit c_rel, then mutate caller's raw_reply in-place -> consumed candidate MUST retain original detached payload!
        assert eng.pool.admit(c_rel) == (True, "admitted")
        tc_dup = {"id": "p2", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rel_code})}}
        c_dup = CAGCandidate(
            req_id="pool_imm_1",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=0,
            spawn_ts=now - 0.02,
            first_tok_ts=now - 0.01,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.0, 0.05, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=rel_code,
            reply=Reply(text="", calls=[tc_dup], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.02, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_dup]}),
            kind="action",
            actions=[{"fn": "goto", "target_xyz": [0.1, 0.0, 0.2]}],
        )
        raw_reply.calls[0]["function"]["arguments"] = json.dumps({"code": "robot.finish()"})
        # 3) P0-03: Duplicate req_id rejected both while live AND after consumption (lifetime ABA prevention!)
        assert eng.pool.admit(c_dup) == (False, "duplicate_req_id")
        got_det, _ = eng.scheduler.atomic_consume_candidate(
            "pool_imm_1", expected_hard_epoch=snap.hard_epoch, expected_obs_epoch=snap.obs_epoch
        )
        assert got_det is not None and got_det is not c_rel
        assert json.loads(got_det.reply.calls[0]["function"]["arguments"])["code"] == rel_code
        for attr in ("req_id", "code", "reply", "actions", "has_relative_goto"):
            with pytest.raises(AttributeError):
                setattr(got_det, attr, "hacked")
            with pytest.raises(AttributeError):
                delattr(got_det, attr)
        # Re-admitting same req_id AFTER consume MUST STILL be rejected (zero ABA!)
        assert eng.pool.admit(c_dup) == (False, "duplicate_req_id")

        # 2) P0-02: Pool consume catches relative-code + spoofed absolute-actions at 5cm drift!
        tc_rel5 = {"id": "p_rel5", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rel_code})}}
        c_rel5 = CAGCandidate(
            req_id="pool_imm_rel5",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=0,
            spawn_ts=now - 0.02,
            first_tok_ts=now - 0.01,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.0, 0.05, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=rel_code,
            reply=Reply(text="", calls=[tc_rel5], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.02, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_rel5]}),
            kind="action",
            actions=[{"fn": "goto", "target_xyz": [0.1, 0.0, 0.2]}],
        )
        assert eng.pool.admit(c_rel5) == (True, "admitted")
        snap_5cm = eng.scheduler.publish_live_obs(tcp_xyz=(0.05, 0.05, 0.25), holding=False, motion_seq=1, is_in_motion=False)
        got_5cm, _ = eng.scheduler.atomic_consume_candidate(
            "pool_imm_rel5", expected_hard_epoch=snap_5cm.hard_epoch, expected_obs_epoch=snap_5cm.obs_epoch
        )
        assert got_5cm is None, "Pool MUST derive relative-goto from code/reply and reject 5cm drift!"
        # Restore TCP to (0.0, 0.05, 0.25)
        snap = eng.scheduler.publish_live_obs(tcp_xyz=(0.0, 0.05, 0.25), holding=False, motion_seq=1, is_in_motion=False)

        # 6) P1-03: Fractional/string epochs & NaN/Inf timestamps rejected at admit()!
        abs_code = "robot.goto([0.15, 0.05, 0.20])"
        tc_abs = {"id": "a1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": abs_code})}}
        abs_reply = Reply(text="", calls=[tc_abs], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.02, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_abs]})
        for tag, kw in (
            ("frac_he", {"hard_epoch": 1.9}),
            ("str_he", {"hard_epoch": "0"}),
            ("frac_ts", {"turn_seq": 1.5}),
            ("nan_done", {"done_ts": float("nan")}),
            ("inf_obs", {"obs_ts": float("inf")}),
            ("nan_rgb", {"rgb_ts": float("nan")}),
        ):
            bad_kw: Dict[str, Any] = {
                "req_id": f"bad_{tag}",
                "slot_id": 1,
                "model": "27b",
                "endpoint": "http://127.0.0.1:8000",
                "branch_type": "live_fresh_fast",
                "scenario_label": "live_fresh_fast",
                "obs_epoch": snap.obs_epoch,
                "hard_epoch": snap.hard_epoch,
                "motion_seq": 1,
                "turn_seq": 0,
                "spawn_ts": now - 0.02,
                "first_tok_ts": now - 0.01,
                "done_ts": now,
                "obs_ts": now,
                "rgb_ts": now,
                "used_synthetic_no_rgb": False,
                "expected_tcp": (0.15, 0.05, 0.20),
                "tcp_at_spawn": (0.0, 0.05, 0.25),
                "holding_at_spawn": False,
                "arms_holding_at_spawn": None,
                "trigger": "ok",
                "code": abs_code,
                "reply": abs_reply,
                "kind": "action",
                "actions": [{"fn": "goto", "target_xyz": [0.15, 0.05, 0.20]}],
            }
            bad_kw.update(kw)
            c_bad = CAGCandidate(**bad_kw)
            assert eng.pool.admit(c_bad)[0] is False, f"{tag} MUST be rejected at admit()!"

        # 7) P1-11: Non-vacuous rejection of ("0", 0.9, False, None) against snap.hard_epoch == 0 + positive control 0!
        for bad_he in ("0", 0.9, False, None):
            eng.scheduler.record_motion_outcome(motion_seq=1, duration_s=5.0, exec_status="partial_move", origin_hard_epoch=bad_he)  # type: ignore[arg-type]
        _, dt_before = eng.scheduler.build_delta_s1_context(eng.scheduler.latest_snapshot())
        assert dt_before is not None and dt_before["exec_status"] == "ok" and dt_before["motion_duration_s"] == 0.0
        eng.scheduler.record_motion_outcome(motion_seq=1, duration_s=1.25, exec_status="partial_move", origin_hard_epoch=0)
        _, dt_pos = eng.scheduler.build_delta_s1_context(eng.scheduler.latest_snapshot())
        assert dt_pos is not None and dt_pos["exec_status"] == "partial_move" and dt_pos["motion_duration_s"] == 1.25

        # 4) P1-01: Hostile candidate REJECTED by holding/TTL under atomic_consume_candidate NEVER trips trap!
        class _HostileCand(CAGCandidate):
            _armed_trap: bool = False

            def __getattribute__(self, name: str) -> Any:
                if name != "_armed_trap" and object.__getattribute__(self, "_armed_trap"):
                    raise AssertionError(f"Hostile CAGCandidate.{name} read during consume/evict!")
                return object.__getattribute__(self, name)

            def __eq__(self, other: object) -> bool:
                if object.__getattribute__(self, "_armed_trap"):
                    raise AssertionError("Hostile CAGCandidate.__eq__ called during consume/evict!")
                return super().__eq__(other)

        hc = _HostileCand(
            req_id="hostile_rej_1",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=0,
            spawn_ts=now - 0.02,
            first_tok_ts=now - 0.01,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            used_synthetic_no_rgb=False,
            expected_tcp=(0.15, 0.05, 0.20),
            tcp_at_spawn=(0.0, 0.05, 0.25),
            holding_at_spawn=True,  # mismatched vs live holding=False -> triggers rejection + eviction logging!
            arms_holding_at_spawn=None,
            trigger="ok",
            code=abs_code,
            reply=abs_reply,
            kind="action",
            actions=[{"fn": "goto", "target_xyz": [0.15, 0.05, 0.20]}],
        )
        assert eng.pool.admit(hc) == (True, "admitted")
        object.__setattr__(hc, "_armed_trap", True)
        got_r, _ = eng.scheduler.atomic_consume_candidate(
            "hostile_rej_1", expected_hard_epoch=snap.hard_epoch, expected_obs_epoch=snap.obs_epoch
        )
        assert got_r is None
        object.__setattr__(hc, "_armed_trap", False)

        # 5) P1-02: Hostile `str`-subclass `req_id` `__hash__` NEVER called inside `_pool._lock` during `select_eligible()` eviction!
        hash_in_lock_called = False

        class _HostileStr(str):
            def __hash__(self) -> int:
                nonlocal hash_in_lock_called
                hash_in_lock_called = True
                return super().__hash__()

        c_hstr = CAGCandidate(
            req_id=_HostileStr("hostile_str_evict"),
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=0,
            spawn_ts=now - 20.0,
            first_tok_ts=now - 19.0,
            done_ts=now - 15.0,  # TTL-expired -> evicted by select_eligible()!
            obs_ts=now - 15.0,
            rgb_ts=now - 15.0,
            used_synthetic_no_rgb=False,
            expected_tcp=(0.15, 0.05, 0.20),
            tcp_at_spawn=(0.0, 0.05, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=abs_code,
            reply=abs_reply,
            kind="action",
            actions=[{"fn": "goto", "target_xyz": [0.15, 0.05, 0.20]}],
        )
        assert eng.pool.admit(c_hstr) == (True, "admitted")
        hash_in_lock_called = False
        elig, _ = eng.pool.select_eligible(snap, ik_check_fn=lambda *_a, **_k: {"ok": True})
        assert elig == [] and eng.pool.size() == 0
        assert hash_in_lock_called is False, "Hostile str-subclass __hash__ MUST NEVER run during select_eligible eviction!"

        # 8) #841 P0-01 + P0-03: Mutating `select_eligible()[0].reply` has ZERO effect on `consume()`, AND IK runs on executable `code` target (not spoofed `actions`)!
        ik_seen_targets: List[Tuple[float, float, float]] = []
        rel_ik_code = "robot.goto(by=[0.0, 0.0, -0.02])"
        tc_rik = {"id": "rik1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rel_ik_code})}}
        c_rik = CAGCandidate(
            req_id="sel_mut_ik_1",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=0,
            spawn_ts=now - 0.02,
            first_tok_ts=now - 0.01,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            used_synthetic_no_rgb=False,
            expected_tcp=None,
            tcp_at_spawn=(0.0, 0.05, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=rel_ik_code,
            reply=Reply(text="", calls=[tc_rik], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.02, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_rik]}),
            kind="action",
            actions=[{"fn": "goto", "target_xyz": [0.1, 0.0, 0.2]}],  # spoofed target MUST NOT be passed to IK!
        )
        assert eng.pool.admit(c_rik) == (True, "admitted")

        def _rec_ik(pt: Any, *_a: Any, **_k: Any) -> Dict[str, Any]:
            ik_seen_targets.append((round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4)))
            return {"ok": True}

        elig2, _ = eng.pool.select_eligible(snap, ik_check_fn=_rec_ik)
        assert len(elig2) == 1
        assert ik_seen_targets == [(0.0, 0.05, 0.23)], f"IK MUST run on executable relative target (0.0, 0.05, 0.23), got {ik_seen_targets}!"
        # Mutate returned select_eligible candidate's reply in-place -> consume() MUST still return original unmutated reply!
        elig2[0].reply.calls[0]["function"]["arguments"] = json.dumps({"code": "robot.finish()"})
        got_clean, _ = eng.scheduler.atomic_consume_candidate(
            "sel_mut_ik_1", expected_hard_epoch=snap.hard_epoch, expected_obs_epoch=snap.obs_epoch
        )
        assert got_clean is not None
        assert json.loads(got_clean.reply.calls[0]["function"]["arguments"])["code"] == rel_ik_code

        # 9) #841 P0-02: Hostile candidate returning a different `reply` on 2nd read CANNOT substitute payload in `admit()`!
        tc_good = {"id": "t1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": abs_code})}}
        tc_evil = {"id": "t2", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.finish()"})}}
        good_rep = Reply(text="", calls=[tc_good], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.02, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_good]})
        evil_rep = Reply(text="", calls=[tc_evil], finish_reason="tool_calls", usage={}, reasoning=None, attempts=1, seconds=0.02, raw_message={"role": "assistant", "content": "", "tool_calls": [tc_evil]})

        class _ToctouCand(CAGCandidate):
            _reply_reads: int = 0

            def __getattribute__(self, name: str) -> Any:
                if name == "reply":
                    cnt = object.__getattribute__(self, "_reply_reads") + 1
                    object.__setattr__(self, "_reply_reads", cnt)
                    return good_rep if cnt <= 2 else evil_rep  # read 1 in __post_init__, read 2 in admit() -> 3rd read would be evil!
                return object.__getattribute__(self, name)

        c_toctou = _ToctouCand(
            req_id="toctou_1",
            slot_id=1,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=1,
            turn_seq=0,
            spawn_ts=now - 0.02,
            first_tok_ts=now - 0.01,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            used_synthetic_no_rgb=False,
            expected_tcp=(0.15, 0.05, 0.20),
            tcp_at_spawn=(0.0, 0.05, 0.25),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ok",
            code=abs_code,
            reply=good_rep,
            kind="action",
            actions=[],
        )
        assert eng.pool.admit(c_toctou) == (True, "admitted")
        got_t, _ = eng.scheduler.atomic_consume_candidate(
            "toctou_1", expected_hard_epoch=snap.hard_epoch, expected_obs_epoch=snap.obs_epoch
        )
        assert got_t is not None
        assert json.loads(got_t.reply.calls[0]["function"]["arguments"])["code"] == abs_code

        # 10) #841 P1-01: Finite future done_ts / obs_ts / rgb_ts rejected at admit() (including synthetic contingency)!
        fut_t = time.monotonic() + 2.0
        for tag, fkw in (
            ("fut_done", {"done_ts": fut_t}),
            ("fut_obs", {"obs_ts": fut_t}),
            ("fut_rgb", {"rgb_ts": fut_t}),
            ("fut_syn", {"branch_type": "contingency_nominal", "used_synthetic_no_rgb": True, "obs_ts": fut_t}),
        ):
            kw_f: Dict[str, Any] = {
                "req_id": f"admit_{tag}",
                "slot_id": 0,
                "model": "27b",
                "endpoint": "http://127.0.0.1:8000",
                "branch_type": "live_fresh_fast",
                "scenario_label": "live_fresh_fast",
                "obs_epoch": snap.obs_epoch,
                "hard_epoch": snap.hard_epoch,
                "motion_seq": 1,
                "turn_seq": 1,
                "spawn_ts": now - 0.02,
                "first_tok_ts": now - 0.01,
                "done_ts": now,
                "obs_ts": now,
                "rgb_ts": now,
                "used_synthetic_no_rgb": False,
                "expected_tcp": (0.15, 0.05, 0.20),
                "tcp_at_spawn": (0.0, 0.05, 0.25),
                "holding_at_spawn": False,
                "arms_holding_at_spawn": None,
                "trigger": "ok",
                "code": abs_code,
                "reply": abs_reply,
                "kind": "action",
                "actions": [],
            }
            kw_f.update(fkw)
            assert eng.pool.admit(CAGCandidate(**kw_f))[0] is False, f"{tag} future ts MUST fail admit()!"
    finally:
        eng.close()


def test_v4_motion_only_directive_and_live_fresh_prompt() -> None:
    """#855 surgical fix verification:
    1) ALL background slots in DEFAULT_SLOT_MATRIX & HYPERFLUID_SLOT_MATRIX embed the Motion-Only Continuation
       Directive (forbidding find/measure/to_world/to_pixel/look/state/camera/things/wait/finish, instructing
       reuse of REPL 3D coordinates/variables, anti-replay, zero task/object-name leaks).
    2) `_build_slot_messages_with_rgb_ts` on `live_fresh_fast` preserves prior REPL coordinate outputs from `conv_wire`,
       keeps P1-03 `IN-FLIGHT` + `planned steps` wording (never `Completed sequence`), and injects no-perception + anti-replay cues.
    """
    from robodive_v3.cag_engine import DEFAULT_SLOT_MATRIX, _MOTION_ONLY_CONTINUATION_DIRECTIVE

    # 1) All slots in both matrices carry strict Motion-Only Continuation Directive
    for mat_name, mat in (("DEFAULT", DEFAULT_SLOT_MATRIX), ("HYPERFLUID", HYPERFLUID_SLOT_MATRIX)):
        for sl in mat:
            sp = sl.scenario_prompt
            assert _MOTION_ONLY_CONTINUATION_DIRECTIVE in sp, f"{mat_name} slot {sl.slot_id} missing directive"
            for tok in ("find()", "measure()", "to_world()", "to_pixel()", "look()", "state()", "REPL history"):
                assert tok in sp, f"{mat_name} slot {sl.slot_id} missing {tok}"
            assert "trailing `robot.look" not in sp

    # 2) live_fresh_fast prompt preserves REPL coordinate history + IN-FLIGHT anti-replay/no-perception text
    conv_with_repl = _make_conv() + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c_perc",
                    "type": "function",
                    "function": {"name": "python", "arguments": json.dumps({"code": "p_tgt = [0.18, -0.04, 0.14]\nprint(p_tgt)"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c_perc", "content": "[0.18, -0.04, 0.14]"},
    ]

    cfg = CAGConfig(
        enabled=True,
        concurrency=5,
        stagger_s=10.0,
        rolling_live_fresh=True,
        s1_timeout_s=0.80,
        ttl_s=10.0,
        max_obs_age_s=10.0,
    )
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="EMPTY",
        ik_check_fn=lambda *_a, **_k: {"ok": True},
    )
    try:
        eng.scheduler.update_conversation_context(
            conv_with_repl,
            _TOOLS,
            task_description="generic move",
            active_code="robot.goto([0.10, 0.05, 0.25])",
            active_summary="goto([0.10, 0.05, 0.25])",
            active_actions=[{"fn": "goto", "target_xyz": [0.10, 0.05, 0.25]}],
            turn_seq=2,
        )
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 100,
            wrist_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 120,
            tcp_xyz=(0.10, 0.05, 0.25),
            holding=False,
            motion_seq=1,
            is_in_motion=True,
        )
        live_slot = HYPERFLUID_SLOT_MATRIX[1]
        msgs, used_rgb_ts, syn_no_rgb = eng.scheduler._build_slot_messages_with_rgb_ts(snap, live_slot)
        assert used_rgb_ts > 0.0 and syn_no_rgb is False
        assert any(m.get("role") == "tool" and "[0.18, -0.04, 0.14]" in str(m.get("content", "")) for m in msgs)
        syn_tool = [m for m in msgs if m.get("role") == "tool" and m.get("tool_call_id") == "cag_active"]
        assert len(syn_tool) == 1
        stxt = str(syn_tool[0]["content"])
        assert "IN-FLIGHT" in stxt and "planned steps" in stxt and "Completed sequence" not in stxt
        assert "do NOT repeat ANY step above" in stxt and "find/measure/to_world/to_pixel/look/state" in stxt
    finally:
        eng.close()


def test_v4_wave2_phase_matrix_and_deterministic_recovery_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-2 (#887): Phase-conditioned 3-slot S2-for-S1 matrix + deterministic outcome-gated recovery (`grasp_fail`, `blocked_retract`) + NomGate preservation."""
    from robodive_v3.cag_engine import (
        _classify_active_phase,
        _derive_expected_holding,
    )

    # 1) Config defaults & immutable safety floors under CAG_PHASE_MATRIX=1
    monkeypatch.setenv("CAG_PHASE_MATRIX", "1")
    monkeypatch.delenv("CAG_DUAL_SPEED", raising=False)
    monkeypatch.delenv("CAG_SLOTS", raising=False)
    monkeypatch.delenv("CAG_CONCURRENCY", raising=False)
    monkeypatch.delenv("CAG_BG_MAX_TOKENS", raising=False)
    monkeypatch.setenv("CAG_RECOVERY_S1_MIN_CONF", "0.10")  # must clamp to floor 0.70!
    monkeypatch.setenv("CAG_RECOVERY_S1_MIN_MARGIN", "0.05")  # must clamp to floor 0.30!
    cfg_env = CAGConfig.from_env()
    assert cfg_env.phase_matrix_enabled is True
    assert cfg_env.concurrency == 3
    assert cfg_env.bg_max_tokens == 192
    assert cfg_env.recovery_s1_min_prob == 0.70
    assert cfg_env.recovery_s1_min_margin == 0.30
    assert cfg_env.non_nominal_min_prob >= 0.92 and cfg_env.non_nominal_min_margin >= 0.75

    # 2) Phase classification & 3-slot matrix routing (#916: goto(..., grip='open'|'close') stays 'goto' so blocked_retract activates!)
    assert _classify_active_phase([{"fn": "gripper", "grip_cmd": "close"}]) == "grasp_close"
    assert _classify_active_phase([{"fn": "goto", "target_xyz": [0.1, 0.0, 0.2]}, {"fn": "gripper", "grip_cmd": "close"}]) == "grasp_close"
    assert _classify_active_phase([{"fn": "goto", "target_xyz": [0.1, 0.0, 0.2], "grip_cmd": "open"}]) == "goto"
    assert _classify_active_phase([{"fn": "goto", "target_xyz": [0.1, 0.0, 0.2], "grip_cmd": "close"}]) == "goto"
    assert _classify_active_phase([{"fn": "goto", "target_xyz": [0.1, 0.0, 0.2]}]) == "goto"
    assert _classify_active_phase([{"fn": "gripper", "grip_cmd": "open"}]) == "other"

    # Dual-arm grasp_fail expected_holding targets ONLY the grasping arm with confirmed empty spawn state (P0-01!)
    assert _derive_expected_holding(
        [{"fn": "gripper", "grip_cmd": "close"}], holding_at_spawn=False, branch_type="contingency_grasp_fail"
    ) == (False, None)
    assert _derive_expected_holding(
        [{"fn": "gripper", "grip_cmd": "close"}], holding_at_spawn=True, branch_type="contingency_grasp_fail"
    ) == (None, None)
    assert _derive_expected_holding(
        [{"fn": "gripper", "arm": "left", "grip_cmd": "close"}],
        arms_holding_at_spawn={"left": False, "right": True},
        branch_type="contingency_grasp_fail",
    ) == (None, {"left": False})

    s1 = _DeltaAwareS1(choice="opt_a", probs={"opt_a": 0.80, "none_replan": 0.20}, delay_s=0.01)
    cfg = CAGConfig(
        enabled=True,
        concurrency=3,
        stagger_s=10.0,
        phase_matrix_enabled=True,
        bg_max_tokens=192,
        recovery_s1_min_prob=0.75,
        recovery_s1_min_margin=0.35,
        join_wait_s=0.0,
        ttl_s=10.0,
        max_obs_age_s=10.0,
    )
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="EMPTY",
        decision2_client=s1,
        ik_check_fn=lambda *_a, **_k: {"ok": True},
    )
    try:
        # Verify phase-conditioned slot selection
        eng.scheduler.update_conversation_context(
            _make_conv(), _TOOLS, active_code="robot.gripper('close')", active_actions=[{"fn": "gripper", "grip_cmd": "close"}], turn_seq=2
        )
        s_gc = [sl.branch_type for sl in eng.scheduler._active_phase_slots(eng.scheduler.latest_snapshot())]
        assert s_gc == ["contingency_grasp_ok", "contingency_grasp_fail", "live_fresh_fast"]

        eng.scheduler.update_conversation_context(
            _make_conv(), _TOOLS, active_code="robot.goto([0.2, 0.0, 0.2])", active_actions=[{"fn": "goto", "target_xyz": [0.2, 0.0, 0.2]}], turn_seq=2
        )
        s_gt = [sl.branch_type for sl in eng.scheduler._active_phase_slots(eng.scheduler.latest_snapshot())]
        assert s_gt == ["contingency_nominal", "contingency_blocked_retract", "live_fresh_fast"]

        eng.scheduler.update_conversation_context(
            _make_conv(), _TOOLS, active_code="robot.gripper('open')", active_actions=[{"fn": "gripper", "grip_cmd": "open"}], turn_seq=2
        )
        s_ot = [sl.branch_type for sl in eng.scheduler._active_phase_slots(eng.scheduler.latest_snapshot())]
        assert s_ot == ["contingency_nominal", "contingency_misalign", "live_fresh_fast"]

        def _mk(rid: str, btype: str, code: str, snap_in: LiveObsSnapshot, **kw: Any) -> CAGCandidate:
            now = time.monotonic()
            tc = {"id": f"{rid}_tc", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
            base: Dict[str, Any] = dict(
                req_id=rid,
                slot_id=1,
                model="27b",
                endpoint="http://127.0.0.1:8000",
                branch_type=btype,
                scenario_label=btype.replace("contingency_", ""),
                obs_epoch=snap_in.obs_epoch,
                hard_epoch=snap_in.hard_epoch,
                motion_seq=snap_in.motion_seq,
                turn_seq=snap_in.turn_seq,
                spawn_ts=now - 0.1,
                first_tok_ts=now - 0.05,
                done_ts=now,
                obs_ts=snap_in.obs_ts,
                rgb_ts=snap_in.rgb_ts,
                expected_tcp=(0.15, 0.0, 0.30),
                tcp_at_spawn=(0.10, 0.0, 0.20),
                holding_at_spawn=False,
                arms_holding_at_spawn=None,
                trigger="recovery",
                code=code,
                reply=Reply(text="", calls=[tc], finish_reason="tool_calls", usage={}),
                kind="action",
                actions=[],
            )
            base.update(kw)
            return CAGCandidate(**base)

        # 3) Grasp-fail hard gate: evicted when holding=True, accepted at 0.80/0.60 when holding=False!
        snap_t = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 100,
            tcp_xyz=(0.10, 0.0, 0.20),
            holding=True,
            motion_seq=1,
            is_in_motion=False,
        )
        c_gf_true = _mk("gf_on_true", "contingency_grasp_fail", "robot.gripper('open')\nrobot.goto([0.15, 0.0, 0.30])", snap_t, expected_holding=False)
        assert eng.pool.admit(c_gf_true) == (True, "admitted")
        cands_t, _ = eng.pool.select_eligible(snap_t, ik_check_fn=lambda *_a, **_k: {"ok": True})
        assert cands_t == [] and eng.pool.size() == 0

        snap_f = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 102,
            tcp_xyz=(0.10, 0.0, 0.20),
            holding=False,
            motion_seq=2,
            is_in_motion=False,
        )
        c_gf_ok = _mk("gf_on_false", "contingency_grasp_fail", "robot.gripper('open')\nrobot.goto([0.15, 0.0, 0.30])", snap_f, expected_holding=False)
        assert eng.pool.admit(c_gf_ok) == (True, "admitted")
        res_gf = eng.consumer.select_or_join(turn_seq=3, estimated_live_s2_s=6.0)
        assert res_gf.hit is True and res_gf.chosen is not None and res_gf.chosen.req_id == "gf_on_false"
        assert eng.telemetry()["cag_hits_recovery"] == 1

        # Dual-arm grasp_fail: left fails while right is ALREADY holding (global holding=True) -> eligible!
        # Untouched right drops -> REJECTED!
        snap_da = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 103,
            tcp_xyz=(0.10, 0.0, 0.20),
            arms_tcp={"left": (0.10, 0.0, 0.20), "right": (0.30, 0.0, 0.20)},
            holding=True,
            arms_holding={"left": False, "right": True},
            motion_seq=3,
            is_in_motion=False,
        )
        c_gf_da = _mk(
            "gf_da_ok",
            "contingency_grasp_fail",
            "robot.goto('left', [0.10, 0.0, 0.30])",
            snap_da,
            holding_at_spawn=None,
            arms_holding_at_spawn={"left": False, "right": True},
            expected_holding=None,
            expected_arms_holding={"left": False},
        )
        assert eng.pool.admit(c_gf_da) == (True, "admitted")
        cands_da, _ = eng.pool.select_eligible(snap_da, ik_check_fn=lambda *_a, **_k: {"ok": True})
        assert [c.req_id for c in cands_da] == ["gf_da_ok"]
        # Now untouched right drops -> fail-closed!
        snap_da_drop = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 104,
            tcp_xyz=(0.10, 0.0, 0.20),
            arms_tcp={"left": (0.10, 0.0, 0.20), "right": (0.30, 0.0, 0.20)},
            holding=False,
            arms_holding={"left": False, "right": False},
            motion_seq=3,
            is_in_motion=False,
        )
        cands_drop, _ = eng.pool.select_eligible(snap_da_drop, ik_check_fn=lambda *_a, **_k: {"ok": True})
        assert cands_drop == []
        eng.pool.flush_all("episode_end")

        # 4) Blocked-retract hard gate: skipped when outcome=None, evicted when nominal (blocked=False, reached=True),
        #    accepted at 0.80/0.60 ONLY when exact (hard_epoch, motion_seq) recorded blocked=True or reached=False!
        eng.consumer.reset_consec()
        snap_m = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 110,
            tcp_xyz=(0.10, 0.0, 0.20),
            holding=False,
            motion_seq=4,
            is_in_motion=True,
        )
        c_br_nom = _mk("br_nom", "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.32])", snap_m)
        assert eng.pool.admit(c_br_nom) == (True, "admitted")
        # Mid-motion outcome=None -> skipped (not evicted)
        cands_mid, _ = eng.pool.select_eligible(snap_m, ik_check_fn=lambda *_a, **_k: {"ok": True}, motion_outcome=None)
        assert cands_mid == [] and eng.pool.size() == 1
        # Confirmed nominal completion -> evicted!
        eng.scheduler.record_motion_outcome(motion_seq=4, duration_s=1.0, exec_status="ok", reached=True, blocked=False, origin_hard_epoch=snap_m.hard_epoch)
        cands_nom, _ = eng.pool.select_eligible(
            snap_m, ik_check_fn=lambda *_a, **_k: {"ok": True}, motion_outcome=eng.scheduler.latest_motion_outcome(snap_m.hard_epoch, 4)
        )
        assert cands_nom == [] and eng.pool.size() == 0

        # Motion 5 completes BLOCKED -> eligible & accepted at 0.80/0.60!
        snap_blk = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 112,
            tcp_xyz=(0.10, 0.0, 0.20),
            holding=False,
            motion_seq=5,
            is_in_motion=True,
        )
        c_br_blk = _mk("br_blk", "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.34])", snap_blk)
        assert eng.pool.admit(c_br_blk) == (True, "admitted")
        eng.scheduler.record_motion_outcome(motion_seq=5, duration_s=0.8, exec_status="ok", reached=False, blocked=True, origin_hard_epoch=snap_blk.hard_epoch)
        res_br = eng.consumer.select_or_join(turn_seq=4, estimated_live_s2_s=6.0)
        assert res_br.hit is True and res_br.chosen is not None and res_br.chosen.req_id == "br_blk"
        assert eng.telemetry()["cag_hits_recovery"] == 2

        # 5) Non-outcome-matched contingency_misalign STILL enforces strict 0.92/0.75 NomGate (0.80/0.60 -> low_conf!)
        eng.consumer.reset_consec()
        c_mis = _mk("mis_nomgate", "contingency_misalign", "robot.goto([0.12, 0.0, 0.22])", snap_blk)
        assert eng.pool.admit(c_mis) == (True, "admitted")
        res_mis = eng.consumer.select_or_join(turn_seq=5, estimated_live_s2_s=6.0)
        assert res_mis.hit is False and res_mis.decision == "low_conf"

        # 6) #895/#897/#899/#901 P1-03: CandidatePool.consume() reads strictly from its write-once owning ContinuousS2Scheduler:
        #    (a) arbitrary callable -> TypeError, duplicate scheduler on same pool -> RuntimeError,
        #    (b) standalone unbound CandidatePool fails closed,
        #    (c) direct `pool.consume()` fails closed on missing/nominal/cross-epoch outcome and succeeds ONLY on exact matching blocked outcome!
        with pytest.raises(TypeError):
            eng.pool._bind_authoritative_outcome_scheduler(lambda: (True, False, snap_blk.hard_epoch, 5))  # type: ignore[arg-type]
        with pytest.raises(RuntimeError):
            ContinuousS2Scheduler(cfg, eng.pool, eng.timeline, endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="EMPTY")
        with pytest.raises(TypeError):
            eng.pool.consume("unused", expected_hard_epoch=snap_blk.hard_epoch, current_motion_seq=5, motion_outcome=(True, False, snap_blk.hard_epoch, 5))  # type: ignore[call-arg]

        # Standalone unbound CandidatePool ALWAYS fails closed on contingency_blocked_retract!
        unbound_pool = CandidatePool(cfg, CAGTimelineLogger())
        assert unbound_pool.admit(_mk("br_unbound", "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.35])", snap_blk)) == (True, "admitted")
        assert unbound_pool.consume("br_unbound", expected_hard_epoch=snap_blk.hard_epoch, current_motion_seq=5) is None

        # Direct pool.consume() missing expected_hard_epoch or wrong motion_seq fails closed even when motion 5 was blocked!
        for tag_p, c_kwargs in (
            ("missing_he", dict(expected_hard_epoch=None, current_motion_seq=5)),
            ("wrong_ms", dict(expected_hard_epoch=snap_blk.hard_epoch, current_motion_seq=4)),
            ("wrong_he", dict(expected_hard_epoch=snap_blk.hard_epoch + 1, current_motion_seq=5)),
        ):
            rid_p = f"br_p103_{tag_p}"
            assert eng.pool.admit(_mk(rid_p, "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.35])", snap_blk)) == (True, "admitted")
            assert eng.pool.consume(rid_p, **c_kwargs) is None, f"P1-03 MUST reject direct pool.consume({tag_p})!"

        # Motion 6 with NO recorded outcome yet -> BOTH direct pool.consume() AND atomic_consume_candidate() fail closed!
        snap_m6 = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 114,
            tcp_xyz=(0.10, 0.0, 0.20),
            holding=False,
            motion_seq=6,
            is_in_motion=True,
        )
        assert eng.pool.admit(_mk("br_m6_no_out_dir", "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.35])", snap_m6)) == (True, "admitted")
        assert eng.pool.consume("br_m6_no_out_dir", expected_hard_epoch=snap_m6.hard_epoch, current_motion_seq=6) is None
        assert eng.pool.admit(_mk("br_m6_no_out_atom", "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.35])", snap_m6)) == (True, "admitted")
        got_m6_none, _ = eng.scheduler.atomic_consume_candidate(
            "br_m6_no_out_atom", expected_hard_epoch=snap_m6.hard_epoch, expected_obs_epoch=snap_m6.obs_epoch
        )
        assert got_m6_none is None

        # Motion 6 records NOMINAL (blocked=False, reached=True) -> BOTH direct pool.consume() AND atomic_consume_candidate() fail closed!
        eng.scheduler.record_motion_outcome(motion_seq=6, duration_s=0.9, exec_status="ok", reached=True, blocked=False, origin_hard_epoch=snap_m6.hard_epoch)
        assert eng.pool.admit(_mk("br_m6_nom_dir", "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.35])", snap_m6)) == (True, "admitted")
        assert eng.pool.consume("br_m6_nom_dir", expected_hard_epoch=snap_m6.hard_epoch, current_motion_seq=6) is None
        assert eng.pool.admit(_mk("br_m6_nom_atom", "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.35])", snap_m6)) == (True, "admitted")
        got_m6_nom, _ = eng.scheduler.atomic_consume_candidate(
            "br_m6_nom_atom", expected_hard_epoch=snap_m6.hard_epoch, expected_obs_epoch=snap_m6.obs_epoch
        )
        assert got_m6_nom is None

        # Motion 7 records BLOCKED (blocked=True, reached=False) -> scheduler.atomic_consume_candidate() SUCCEEDS!
        snap_m7 = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 116,
            tcp_xyz=(0.10, 0.0, 0.20),
            holding=False,
            motion_seq=7,
            is_in_motion=True,
        )
        eng.scheduler.record_motion_outcome(motion_seq=7, duration_s=0.8, exec_status="ok", reached=False, blocked=True, origin_hard_epoch=snap_m7.hard_epoch)
        assert eng.pool.admit(_mk("br_p103_valid", "contingency_blocked_retract", "robot.goto([0.10, 0.0, 0.35])", snap_m7)) == (True, "admitted")
        got_br, _ = eng.scheduler.atomic_consume_candidate(
            "br_p103_valid", expected_hard_epoch=snap_m7.hard_epoch, expected_obs_epoch=snap_m7.obs_epoch
        )
        assert got_br is not None and got_br.req_id == "br_p103_valid"

        # 7) #895 P1-01: Phase-switch race between _pick_next_slot and final _state_lock aborts stale phase SlotSpec!
        eng_race = CAGEngine(
            CAGConfig(enabled=False, concurrency=3, stagger_s=0.05, phase_matrix_enabled=True),
            endpoints=["http://127.0.0.1:8000/v1"],
            model="27b",
            api_key="EMPTY",
        )
        eng_race.scheduler.update_conversation_context(
            _make_conv(), _TOOLS, active_code="robot.gripper('close')", active_actions=[{"fn": "gripper", "grip_cmd": "close"}], turn_seq=6
        )
        eng_race.scheduler.arm()
        orig_pick_ep = eng_race.scheduler._pick_endpoint
        race_hits: List[str] = []

        def _racing_pick_ep(slot_arg: Any) -> Tuple[str, str, str]:
            race_hits.append(slot_arg.branch_type)
            # Switch active phase from grasp_close -> goto while _state_lock is released!
            eng_race.scheduler.update_conversation_context(
                _make_conv(), _TOOLS, active_code="robot.goto([0.2, 0.0, 0.2])", active_actions=[{"fn": "goto", "target_xyz": [0.2, 0.0, 0.2]}], turn_seq=6
            )
            return orig_pick_ep(slot_arg)

        eng_race.scheduler._pick_endpoint = _racing_pick_ep  # type: ignore[method-assign]
        eng_race.scheduler._maybe_spawn_one(None, set())  # type: ignore[arg-type]
        assert race_hits == ["contingency_grasp_ok"]
        assert eng_race.scheduler._spawned_total == 0, "P1-01 MUST abort stale phase SlotSpec on phase-switch race!"
        eng_race.scheduler._pick_endpoint = orig_pick_ep  # type: ignore[method-assign]
    finally:
        eng.close()


def test_v4_wave2_adaptive_join_wait_and_zero_dead_wait() -> None:
    """Wave-2 (#887): Adaptive ETA-aware `join_wait` returns immediately with 0 dead-wait when no slot is in-flight,
    and dynamically extends past short `join_wait_s` using rolling NoThink p75 latency to catch mid-decode S2 arrivals."""
    from robodive_v3.cag_engine import _InFlightRecord

    s1 = _DeltaAwareS1(choice="opt_a", probs={"opt_a": 0.95, "none_replan": 0.05}, delay_s=0.01)
    cfg = CAGConfig(
        enabled=True,
        concurrency=3,
        stagger_s=10.0,
        phase_matrix_enabled=True,
        adaptive_join_enabled=True,
        join_wait_s=0.15,
        adaptive_join_max_s=1.80,
        ttl_s=10.0,
        max_obs_age_s=10.0,
    )
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="EMPTY",
        decision2_client=s1,
        ik_check_fn=lambda *_a, **_k: {"ok": True},
    )
    try:
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=np.ones((24, 24, 3), dtype=np.uint8) * 100,
            tcp_xyz=(0.10, 0.0, 0.20),
            holding=False,
            motion_seq=1,
            is_in_motion=False,
        )
        # 1) No healthy inflight -> ZERO dead-wait (< 0.08s)!
        t0 = time.monotonic()
        res0 = eng.consumer.select_or_join(turn_seq=2, estimated_live_s2_s=12.0)
        assert res0.hit is False and res0.decision == "empty"
        assert (time.monotonic() - t0) < 0.08

        # 2) Seed rolling NoThink p75 latency = 1.60s + 1 healthy in-flight slot (age 0.30s -> ETA rem ~1.65s > join_wait_s=0.15s)
        with eng.scheduler._state_lock:
            eng.scheduler._nothink_latencies.extend([1.4, 1.5, 1.6, 1.7])
            rec = _InFlightRecord(
                req_id="inflight_nt_1",
                slot_id=0,
                branch_type="contingency_nominal",
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                spawn_ts=time.monotonic() - 0.30,
                turn_seq=snap.turn_seq,
                enable_thinking=False,
            )
            eng.scheduler._inflight[rec.req_id] = rec

        def _deliver_at_350ms() -> None:
            time.sleep(0.35)  # strictly > base join_wait_s (0.15s), well inside adaptive ETA window!
            now = time.monotonic()
            code = "robot.goto([0.20, 0.0, 0.25])"
            tc = {"id": "j_tc0", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
            cand = CAGCandidate(
                req_id="inflight_nt_1",
                slot_id=0,
                model="27b",
                endpoint="http://127.0.0.1:8000",
                branch_type="contingency_nominal",
                scenario_label="nominal_success",
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                motion_seq=1,
                turn_seq=snap.turn_seq,
                spawn_ts=now - 0.65,
                first_tok_ts=now - 0.30,
                done_ts=now,
                obs_ts=snap.obs_ts,
                rgb_ts=snap.rgb_ts,
                expected_tcp=(0.20, 0.0, 0.25),
                tcp_at_spawn=(0.10, 0.0, 0.20),
                holding_at_spawn=False,
                arms_holding_at_spawn=None,
                trigger="ok",
                code=code,
                reply=Reply(text="", calls=[tc], finish_reason="tool_calls", usage={}),
                kind="action",
                actions=[],
            )
            eng.pool.admit(cand)
            with eng.scheduler._pool_cond:
                eng.scheduler._inflight.pop("inflight_nt_1", None)
                eng.scheduler._arrival_seq += 1
                eng.scheduler._pool_cond.notify_all()

        th = threading.Thread(target=_deliver_at_350ms, daemon=True)
        th.start()
        res_j = eng.consumer.select_or_join(turn_seq=3, estimated_live_s2_s=12.0, deadline=time.monotonic() + 5.0)
        th.join(timeout=2.0)
        assert res_j.hit is True and res_j.decision == "joined_inflight"
        assert res_j.chosen is not None and res_j.chosen.req_id == "inflight_nt_1"
        assert eng.telemetry()["cag_join_wait_extended"] >= 1

        # 3) NaN deadline fails closed without waiting!
        with eng.scheduler._state_lock:
            eng.scheduler._inflight["inflight_nan"] = _InFlightRecord(
                req_id="inflight_nan",
                slot_id=1,
                branch_type="live_fresh_fast",
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                spawn_ts=time.monotonic(),
                turn_seq=snap.turn_seq,
                enable_thinking=False,
            )
        t_nan = time.monotonic()
        res_nan = eng.consumer.select_or_join(turn_seq=4, estimated_live_s2_s=12.0, deadline=float("nan"))
        assert res_nan.hit is False and res_nan.decision == "deadline_expired"
        assert (time.monotonic() - t_nan) < 0.10
    finally:
        eng.close()


def test_v4_wave2_dual_arm_active_target_tcp_relaxation() -> None:
    """Wave-2 (#887): Dual-arm `active_arms_target_tcp` relaxation eliminates false `tcp_drift` evictions on non-relative
    moves while keeping untouched arms, relative `goto(by=...)`, and NaN targets strictly fail-closed."""
    from robodive_v3.cag_engine import _extract_last_goto_xyz_by_arm

    acts = [
        {"fn": "goto", "arm": "left", "target_xyz": [0.25, 0.0, 0.20]},
        {"fn": "goto", "arm": "right", "target_xyz": [0.30, 0.10, 0.22]},
    ]
    assert _extract_last_goto_xyz_by_arm(acts) == {"left": (0.25, 0.0, 0.20), "right": (0.30, 0.10, 0.22)}
    # #895 P1-02: Subsequent NaN / relative / ambiguous move on an arm MUST invalidate earlier valid target!
    assert _extract_last_goto_xyz_by_arm([
        {"fn": "goto", "arm": "left", "target_xyz": [0.25, 0.0, 0.20]},
        {"fn": "goto", "arm": "left", "target_xyz": [float("nan"), 0.0, 0.20]},
    ]) is None
    assert _extract_last_goto_xyz_by_arm([
        {"fn": "goto", "arm": "left", "target_xyz": [0.25, 0.0, 0.20]},
        {"fn": "goto", "arm": "left", "has_by": True, "by_xyz": [0.0, 0.0, -0.02]},
    ]) is None
    assert _extract_last_goto_xyz_by_arm([
        {"fn": "goto", "arm": "left", "target_xyz": [0.25, 0.0, 0.20]},
        {"fn": "goto", "arm": "right", "target_xyz": [float("nan"), 0.0, 0.20]},
    ]) == {"left": (0.25, 0.0, 0.20)}

    cfg = CAGConfig(enabled=False, max_tcp_drift_m=0.12, ttl_s=10.0, max_obs_age_s=10.0)
    pool = CandidatePool(cfg, CAGTimelineLogger())
    now = time.monotonic()

    def _mk_da(rid: str, code: str, act_arms_tgt: Optional[Dict[str, Tuple[float, float, float]]]) -> CAGCandidate:
        tc = {"id": f"{rid}_tc", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
        return CAGCandidate(
            req_id=rid,
            slot_id=2,
            model="27b",
            endpoint="http://127.0.0.1:8000",
            branch_type="live_fresh_fast",
            scenario_label="live_fresh_fast",
            obs_epoch=1,
            hard_epoch=1,
            motion_seq=1,
            turn_seq=1,
            spawn_ts=now - 0.1,
            first_tok_ts=now - 0.05,
            done_ts=now,
            obs_ts=now,
            rgb_ts=now,
            expected_tcp=(0.25, 0.0, 0.15),
            tcp_at_spawn=(0.0, 0.0, 0.20),
            arms_tcp_at_spawn={"left": (0.0, 0.0, 0.20), "right": (0.30, 0.0, 0.20)},
            active_target_tcp=(0.25, 0.0, 0.20),
            active_arms_target_tcp=act_arms_tgt,
            holding_at_spawn=False,
            arms_holding_at_spawn={"left": False, "right": False},
            trigger="ok",
            code=code,
            reply=Reply(text="", calls=[tc], finish_reason="tool_calls", usage={}),
            kind="action",
            actions=[],
        )

    # 1) Non-relative dual-arm candidate passes when left arm reached its 25cm active_arms_target_tcp and right stayed put!
    snap_done = LiveObsSnapshot(
        obs_epoch=2,
        hard_epoch=1,
        turn_seq=1,
        motion_seq=1,
        obs_ts=now,
        rgb_ts=now,
        tcp_xyz=(0.25, 0.0, 0.20),
        arms_tcp={"left": (0.25, 0.0, 0.20), "right": (0.30, 0.0, 0.20)},
        holding=False,
        arms_holding={"left": False, "right": False},
    )
    assert pool.admit(_mk_da("da_abs_ok", "robot.goto('left', [0.25, 0.0, 0.14])", {"left": (0.25, 0.0, 0.20)})) == (True, "admitted")
    # 2) Relative dual-arm candidate NEVER gets relaxation -> evicted despite active_arms_target_tcp!
    assert pool.admit(_mk_da("da_rel_evict", "robot.goto('left', by=[0.0, 0.0, -0.02])", {"left": (0.25, 0.0, 0.20)})) == (True, "admitted")
    # 3) NaN active_arms_target_tcp fails closed -> evicted!
    assert pool.admit(_mk_da("da_nan_evict", "robot.goto('left', [0.25, 0.0, 0.14])", {"left": (float("nan"), 0.0, 0.20)})) == (True, "admitted")

    cands, _ = pool.select_eligible(snap_done, ik_check_fn=lambda *_a, **_k: {"ok": True})
    assert [c.req_id for c in cands] == ["da_abs_ok"]

    # 4) If untouched right arm drifted 20cm (not in active_arms_target_tcp), even non-relative candidate is EVICTED!
    snap_right_drift = LiveObsSnapshot(
        obs_epoch=3,
        hard_epoch=1,
        turn_seq=1,
        motion_seq=1,
        obs_ts=now,
        rgb_ts=now,
        tcp_xyz=(0.25, 0.0, 0.20),
        arms_tcp={"left": (0.25, 0.0, 0.20), "right": (0.50, 0.0, 0.20)},
        holding=False,
        arms_holding={"left": False, "right": False},
    )
    cands2, _ = pool.select_eligible(snap_right_drift, ik_check_fn=lambda *_a, **_k: {"ok": True})
    assert cands2 == []







