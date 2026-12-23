"""Wave-7 Track 7A unit tests: P0-2 Speculative Early Live-S2 Pre-Launch & P0-5 Dedicated Local S1 Fallback Budget."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import httpx
import numpy as np
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.decision2 import SelectionVerdict
from robodive_v3.gateway import AgenticRtcGateway, _ClassifiedReply

_DUMMY_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Execute Python code.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        },
    }
]


def _dummy_overlay(_meta: Any) -> Dict[str, Any]:
    return {"primary": np.zeros((32, 32, 3), dtype=np.uint8)}


def _make_action_cand(code: str, idx: int = 0) -> _ClassifiedReply:
    tc = {"id": f"tc_{idx}", "name": "python", "arguments": {"code": code}}
    rep = Reply(text="", calls=[tc], finish_reason="tool_calls", usage={})
    return _ClassifiedReply(
        racer_idx=idx,
        endpoint_url="http://127.0.0.1:18400/v1/chat/completions",
        reply=rep,
        kind="action",
        code=code,
        targets_xyz=[(0.4 + 0.05 * idx, 0.1, 0.2)],
        arm=None,
        arrived_at=float(idx) * 0.05,
    )


def _make_tool_response_json(code: str, *, reasoning_tokens: int = 80) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-v7",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "plan",
                    "tool_calls": [
                        {
                            "id": "tc_v7",
                            "type": "function",
                            "function": {"name": "python", "arguments": json.dumps({"code": code})},
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": reasoning_tokens + 20,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


def _turn2_messages(*, tool_output: str = "Move: reached target") -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You control a robot arm."},
        {"role": "user", "content": "Complete the manipulation task."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto((0.50, 0.10, 0.20))"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": tool_output},
        {"role": "user", "content": "Fresh post-motion observation attached."},
    ]


class _FakeS1Client:
    def __init__(
        self,
        *,
        verdict: Optional[SelectionVerdict] = None,
        sleep_s: float = 0.0,
        exc: Optional[BaseException] = None,
        on_call: Optional[Callable[[], None]] = None,
    ) -> None:
        self._verdict = verdict
        self._sleep_s = sleep_s
        self._exc = exc
        self._on_call = on_call
        self.calls: List[Dict[str, Any]] = []
        self.close_count = 0

    async def select_best_idle(
        self,
        task_description: str,
        candidates: Sequence[Mapping[str, Any]],
        *,
        overlay_rgb: Any = None,
        timeout_s: Optional[float] = None,
        include_none_replan: bool = True,
        post_state_summary: str = "",
        last_action_summary: str = "",
        state_telemetry: Optional[Mapping[str, Any]] = None,
    ) -> Optional[SelectionVerdict]:
        self.calls.append(
            {
                "task": task_description,
                "candidates": [dict(c) for c in candidates],
                "timeout_s": timeout_s,
                "include_none_replan": include_none_replan,
            }
        )
        if self._on_call is not None:
            self._on_call()
        if self._sleep_s > 0.0:
            await asyncio.sleep(self._sleep_s)
        if self._exc is not None:
            raise self._exc
        return self._verdict

    async def close(self) -> None:
        self.close_count += 1


class _FakeCAGEngine:
    def __init__(
        self,
        *,
        likely_miss: bool = True,
        hit_reply: Optional[Reply] = None,
        hard_epoch: Any = 1,
        snap_blocked: bool = False,
        active_code: str = "robot.goto((0.50, 0.10, 0.20))",
    ) -> None:
        self.enabled = True
        self._likely_miss = likely_miss
        self._hit_reply = hit_reply
        self.predict_calls: List[float] = []
        self._snap_blocked = snap_blocked
        self._snap_none = False
        self._snap_omit_reached = False
        self._snap_blocked_val: Any = None
        self._snap_reached_val: Any = None
        self._active_code = active_code
        self.scheduler = SimpleNamespace(
            hard_epoch=hard_epoch,
            latest_snapshot=self._latest_snapshot,
            invalidate_hard=lambda reason: None,
            invalidate_perception_soft=lambda reason: None,
            pause_for_live_s2=lambda: None,
            resume_after_live_s2=lambda: None,
            update_conversation_context=lambda *a, **kw: None,
            arm=lambda: None,
        )
        self.timeline = SimpleNamespace(ep_t0=time.monotonic(), log_s0=lambda **kw: None)
        self.consumer = SimpleNamespace(
            select_or_join=self._select_or_join,
            reset_consec=lambda: None,
        )

    def _latest_snapshot(self) -> Any:
        if self._snap_none:
            return None
        b_val = self._snap_blocked if self._snap_blocked_val is None else self._snap_blocked_val
        r_val = (not self._snap_blocked) if self._snap_reached_val is None else self._snap_reached_val
        fields: Dict[str, Any] = dict(
            hard_epoch=self.scheduler.hard_epoch,
            active_code=self._active_code,
            active_actions=(),
            motion_seq=1,
            last_motion_outcome_seq=1,
            primary_rgb=np.full((32, 32, 3), 120, dtype=np.uint8),
            wrist_rgb=None,
            left_wrist_rgb=None,
            tcp_xyz=(0.50, 0.10, 0.20),
            arms_tcp={},
            holding=False,
            arms_holding={},
            blocked=b_val,
            is_in_motion=False,
        )
        if not self._snap_omit_reached:
            fields["reached"] = r_val
        return SimpleNamespace(**fields)

    def predict_likely_miss(self, eta_rem_s: float = 0.0) -> bool:
        self.predict_calls.append(eta_rem_s)
        return self._likely_miss

    def consume_mid_preempt_flag(self):
        return False, ""

    def note_cell_committed(self, *, turn_seq: int, source: str) -> int:
        return turn_seq

    def _select_or_join(self, **kwargs: Any) -> Any:
        if self._hit_reply is not None:
            chosen = SimpleNamespace(
                reply=self._hit_reply,
                code="robot.goto((0.60, 0.10, 0.20))",
                kind="action",
                req_id="cag_1",
                branch_type="nominal",
                prompt_tokens=10,
                completion_tokens=10,
            )
            return SimpleNamespace(
                hit=True,
                chosen=chosen,
                decision="opt_0",
                source="cag_ready",
                conf=0.95,
                margin=0.80,
                s1_latency_ms=40.0,
                wait_join_s=0.0,
                wall_saved_s=4.5,
                reusable_candidates=[],
            )
        return SimpleNamespace(
            hit=False,
            chosen=None,
            decision="none_replan",
            source="",
            conf=0.0,
            margin=0.0,
            s1_latency_ms=30.0,
            wait_join_s=0.0,
            wall_saved_s=0.0,
            reusable_candidates=[],
        )

    def telemetry(self) -> Dict[str, Any]:
        return {"cag_enabled": True}

    def close(self) -> None:
        pass


def test_p0_5_default_off_parity_and_dedicated_fallback_budget_rescues_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-5 / P1-01 / P1-02: Default RTC_BOK_FALLBACK_BUDGET_S is 0.0; when opted-in (2.0s), rescues hung primary."""
    monkeypatch.delenv("RTC_BOK_FALLBACK_BUDGET_S", raising=False)
    gw_def = AgenticRtcGateway("http://127.0.0.1:18400/v1", "EMPTY", "SenseNova-RoboRSI-27B", cag_enabled=False)
    try:
        assert gw_def.telemetry()["bok_fallback_budget_s"] == 0.0
    finally:
        gw_def.close()

    # P1-02: Tiny reserve (< 0.55s) MUST NOT trim primary budget!
    p_tiny = _FakeS1Client(sleep_s=0.02, verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.9, "cand_1": 0.1}))
    fb_tiny = _FakeS1Client(verdict=SelectionVerdict(choice="cand_1", probs={"cand_0": 0.1, "cand_1": 0.9}))
    gw_tiny = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        bok_timeout_s=2.0,
        bok_fallback_budget_s=0.3,
        decision2_client=p_tiny,
        bok_fallback_client=fb_tiny,
        render_overlay_fn=_dummy_overlay,
        cag_enabled=False,
    )
    try:
        cands = [_make_action_cand("robot.goto((0.40, 0.10, 0.20))", 0), _make_action_cand("robot.goto((0.55, 0.10, 0.20))", 1)]
        gw_tiny._run_on_persistent_loop(gw_tiny._select_action(_turn2_messages(), cands))
        assert p_tiny.calls[0]["timeout_s"] is not None and p_tiny.calls[0]["timeout_s"] > 1.85
    finally:
        gw_tiny.close()

    hung_primary = _FakeS1Client(sleep_s=5.0, verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.9, "cand_1": 0.1}))
    fast_local_fb = _FakeS1Client(
        sleep_s=0.04,
        verdict=SelectionVerdict(choice="cand_1", probs={"cand_0": 0.10, "cand_1": 0.90}, confidence=0.90),
    )
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        bok_timeout_s=2.6,
        bok_fallback_budget_s=2.0,
        decision2_client=hung_primary,
        bok_fallback_client=fast_local_fb,
        render_overlay_fn=_dummy_overlay,
        cag_enabled=False,
    )
    try:
        cands = [_make_action_cand("robot.goto((0.40, 0.10, 0.20))", 0), _make_action_cand("robot.goto((0.55, 0.10, 0.20))", 1)]
        t0 = time.monotonic()
        chosen = gw._run_on_persistent_loop(gw._select_action(_turn2_messages(), cands))
        elapsed = time.monotonic() - t0
        assert chosen is cands[1]
        assert elapsed < 1.3
        assert len(hung_primary.calls) == 1
        assert hung_primary.calls[0]["timeout_s"] is not None and hung_primary.calls[0]["timeout_s"] <= 0.65
        assert len(fast_local_fb.calls) == 1
        assert fast_local_fb.calls[0]["timeout_s"] is not None and fast_local_fb.calls[0]["timeout_s"] >= 1.5
        tel = gw.telemetry()
        assert tel["bok_fallback_budget_s"] == 2.0
        assert tel["action_bok_calls"] == 1
        assert tel["action_bok_ok"] == 1
        assert tel["action_bok_errors"] == 0
        assert tel["action_bok_primary_failures"] == 1
        assert tel["action_bok_fallback_calls"] == 1
        assert tel["action_bok_fallback_ok"] == 1
        assert tel["action_bok_fallback_reserved_rescues"] == 1
        assert tel["action_bok_last_fallback_reason"] == "TimeoutError"
    finally:
        gw.close()


def test_p0_5_total_wall_never_exceeds_shared_budget_when_both_hang() -> None:
    """P0-5 preserves GW-P1-02: even if BOTH primary and fallback hang, total wall <= bok_timeout_s."""
    hung_p = _FakeS1Client(sleep_s=5.0)
    hung_fb = _FakeS1Client(sleep_s=5.0)
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        bok_timeout_s=1.2,
        bok_fallback_budget_s=0.6,
        decision2_client=hung_p,
        bok_fallback_client=hung_fb,
        render_overlay_fn=_dummy_overlay,
        cag_enabled=False,
    )
    try:
        cands = [_make_action_cand("robot.goto((0.40, 0.10, 0.20))", 0), _make_action_cand("robot.goto((0.55, 0.10, 0.20))", 1)]
        t0 = time.monotonic()
        chosen = gw._run_on_persistent_loop(gw._select_action(_turn2_messages(), cands))
        elapsed = time.monotonic() - t0
        assert elapsed < 1.6
        assert chosen is cands[0]
        tel = gw.telemetry()
        assert tel["action_bok_calls"] == 1
        assert tel["action_bok_ok"] == 0
        assert tel["action_bok_errors"] == 1
        assert tel["action_bok_fallback_calls"] == 1
        assert tel["action_bok_fallback_ok"] == 0
        assert tel["action_bok_fallback_reserved_rescues"] == 0
    finally:
        gw.close()


def test_p0_2_default_off_zero_drift_and_p1_04_external_transport_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """RTC_CAG_EARLY_LIVE_S2 defaults OFF (0 threads); P1-04 refuses prelaunch when external async_transport has no factory."""
    monkeypatch.delenv("RTC_CAG_EARLY_LIVE_S2", raising=False)
    gw_off = AgenticRtcGateway("http://127.0.0.1:18400/v1", "EMPTY", "SenseNova-RoboRSI-27B", k=3, cag_enabled=False)
    gw_off._native_rtc_turns = 1
    gw_off._last_messages = tuple(_turn2_messages())
    gw_off._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert gw_off.maybe_prelaunch_early_live_s2(
            0.4,
            obs_rgb={"primary": np.zeros((32, 32, 3), dtype=np.uint8)},
            obs_state={"tcp_xyz": (0.5, 0.1, 0.2), "holding": False},
        ) is False
        assert gw_off._early_s2_executor is None
        assert gw_off.telemetry()["early_live_s2_enabled"] is False
    finally:
        gw_off.close()

    # P1-04: External async_transport without early_s2_transport_factory MUST NOT launch worker using shared transport!
    async def dummy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.20))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.9, "cand_1": 0.1}))
    gw_ext = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        early_live_s2_enabled=True,
        early_live_s2_max_tcp_drift_m=0.25,  # P0-02: MUST clamp to 0.06m!
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        async_transport=httpx.MockTransport(dummy_handler),
        cag_enabled=False,
    )
    gw_ext._native_rtc_turns = 1
    gw_ext._last_messages = tuple(_turn2_messages())
    gw_ext._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert gw_ext._early_live_s2_max_tcp_drift_m == 0.06
        assert gw_ext.maybe_prelaunch_early_live_s2(
            0.4,
            obs_rgb={"primary": np.zeros((32, 32, 3), dtype=np.uint8)},
            obs_state={"tcp_xyz": (0.5, 0.1, 0.2), "holding": False},
        ) is False
        assert gw_ext._early_s2_executor is None
    finally:
        gw_ext.close()


def test_p0_2_early_live_s2_prelaunch_and_visual_bok_hit_on_cag_miss() -> None:
    """P0-2 happy path: pre-launch -> CAG miss -> strict post-motion state + live RGB S1 BoK accepts -> 0 fresh S2 calls!"""
    seen_requests: List[Dict[str, Any]] = []
    call_idx = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        call_idx["n"] += 1
        code = (
            "robot.goto((0.55, 0.12, 0.22))"
            if (call_idx["n"] % 2 == 1)
            else "robot.goto((0.58, 0.15, 0.24))"
        )
        await asyncio.sleep(0.02)
        return httpx.Response(200, json=_make_tool_response_json(code))

    cag = _FakeCAGEngine(likely_miss=True, hit_reply=None, hard_epoch=3)
    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_1", probs={"cand_0": 0.10, "cand_1": 0.90}, confidence=0.90))
    post_state = {"tcp_xyz": (0.510, 0.105, 0.200), "holding": False, "blocked": False, "reached": True}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_lead_s=0.8,
        early_live_s2_k=2,
        cag_engine=cag,
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    init_msgs = _turn2_messages()
    orig_snap = json.dumps(init_msgs)
    gw._last_messages = tuple(dict(m) for m in init_msgs)
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        rgb = np.full((32, 32, 3), 180, dtype=np.uint8)
        launched = gw.maybe_prelaunch_early_live_s2(
            0.5,
            obs_rgb={"primary": rgb},
            obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
        )
        assert launched is True
        assert cag.predict_calls == [0.5]
        # Second call for exact same (turn_seq, hard_epoch) MUST deduplicate!
        assert gw.maybe_prelaunch_early_live_s2(0.3, obs_rgb={"primary": rgb}, obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False}) is False

        time.sleep(0.12)
        assert len(seen_requests) == 2
        for req in seen_requests:
            roles = [m["role"] for m in req["messages"]]
            assert not any(roles[i] == roles[i + 1] == "user" for i in range(len(roles) - 1))
            assert any(
                isinstance(p, dict) and p.get("type") == "image_url"
                for p in (req["messages"][-1]["content"] if isinstance(req["messages"][-1]["content"], list) else [])
            )
        assert json.dumps([dict(m) for m in gw._last_messages]) == orig_snap

        reply = gw.ask(_turn2_messages(tool_output="Move: reached target"), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert reply is not None and reply.calls
        assert len(seen_requests) == 2
        assert len(s1.calls) == 1
        assert s1.calls[0]["include_none_replan"] is True
        assert len(s1.calls[0]["candidates"]) == 2
        tel = gw.telemetry()
        assert tel["early_live_s2_enabled"] is True
        assert tel["early_live_s2_launches"] == 1
        assert tel["early_live_s2_hits"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
        assert tel["early_live_s2_wall_saved_s"] > 0.0
        # Also verify positive JSON/text completion passes while ALL 6 R4 counterexamples strictly fail!
        assert gw._has_positive_post_motion_tool_completion(_turn2_messages(tool_output='{"reached": true, "blocked": false}')) is True
        assert gw._has_positive_post_motion_tool_completion(_turn2_messages(tool_output='{"reached": true, "blocked": false, "ok": true, "status": "completed"}')) is True
        assert gw._has_positive_post_motion_tool_completion(_turn2_messages(tool_output="Move: at (0.500, 0.100, 0.200) reached=True blocked=False")) is True
        assert gw._has_positive_post_motion_tool_completion(_turn2_messages(tool_output="MoveResult(reached=True, blocked=False, ok=True, holding=False, at=(0.5, 0.1, 0.2), arm='right', steps=12)")) is True
        for bad_out in (
            '{"reached": true, "blocked": true}',
            '{"reached": true, "blocked": false, "status": "cancelled"}',
            '{"reached": true, "blocked": false, "pending": true}',
            '{"reached": true, "blocked": false, "ok": null}',
            '{"reached": true, "blocked": false, "arms": {"left": {"reached": false, "blocked": true}}}',
            '{"reached": true, "blocked": false, "holding": 123, "holding": true}',
            '{"reached": true, "blocked": false, "arms_holding": {"left": false, "LEFT": true}}',
            "MoveResult(reached=True, arms_holding={'left': False, 'left': True})",
            "MoveResult(reached=True, arms_holding={'left': False, 'LEFT': True})",
            "MoveResult(reached=True, arms_holding={[]: True})",
            "Move: at (0,0,0)holding=Trueholding=False",
            "Move: at (0,0,0), holding=True, holding=False",
            "MoveResult(reached=True, blocked=False, ok=0)",
            "MoveResult(reached=True, blocked=False, ok='invalid')",
            "MoveResult(reached=True, blocked=False, holding=123)",
            "Move: reached\nMove: at (",
            "Move: reached? unknown",
            "Move: at (",
            "reached=true, motion still in progress",
            "Move: queued",
            "remove(object)",
            "unreached=true",
        ):
            assert gw._has_positive_post_motion_tool_completion(_turn2_messages(tool_output=bad_out)) is False, f"Must reject: {bad_out}"
    finally:
        gw.close()


def test_p0_2_early_live_s2_cancelled_cleanly_on_cag_hit() -> None:
    """If CAG hits at turn boundary, in-flight Early Live-S2 is cancelled immediately and CAG reply returns in 0ms."""
    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(3.0)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.20))"))

    cag_reply = Reply(
        text="",
        calls=[{"id": "tc_cag", "name": "python", "arguments": {"code": "robot.goto((0.60, 0.10, 0.20))"}}],
        finish_reason="tool_calls",
        usage={},
    )
    cag = _FakeCAGEngine(likely_miss=True, hit_reply=cag_reply, hard_epoch=1)
    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.9, "cand_1": 0.1}))
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=cag,
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        early_s2_transport_factory=lambda: httpx.MockTransport(slow_handler),
        stream=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert gw.maybe_prelaunch_early_live_s2(
            0.4,
            obs_rgb={"primary": np.zeros((32, 32, 3), dtype=np.uint8)},
            obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
        ) is True
        handle = gw._early_live_s2_handle
        assert handle is not None
        t0 = time.monotonic()
        rep = gw.ask(_turn2_messages(), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        elapsed = time.monotonic() - t0
        assert rep is cag_reply
        assert elapsed < 0.40
        assert handle.stop_event.is_set() is True
        tel = gw.telemetry()
        assert tel["early_live_s2_launches"] == 1
        assert tel["early_live_s2_cancelled_cag_hit"] == 1
        assert tel["early_live_s2_hits"] == 0
    finally:
        gw.close()


def test_p0_2_fail_closed_launch_guards_allowlist_blocked_epoch_and_proprio() -> None:
    """P0-02: Rejects unknown RGB keys, scheduler blocked=True, bad hard_epoch, missing proprioception, without poisoning dedup."""
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.20))"))

    cag = _FakeCAGEngine(likely_miss=False, hard_epoch=1)
    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.9, "cand_1": 0.1}))
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        early_live_s2_enabled=True,
        early_live_s2_lead_s=0.8,
        cag_engine=cag,
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        valid_rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
        depth_f32 = np.full((32, 32), 1.5, dtype=np.float32)
        valid_state = {"tcp_xyz": (0.50, 0.10, 0.20), "holding": False, "blocked": False}

        # 1) CAG predicts hit -> False
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary": valid_rgb}, obs_state=valid_state) is False
        cag._likely_miss = True

        # 2) Bad eta -> False
        assert gw.maybe_prelaunch_early_live_s2(1.5, obs_rgb={"primary": valid_rgb}, obs_state=valid_state) is False
        assert gw.maybe_prelaunch_early_live_s2(float("nan"), obs_rgb={"primary": valid_rgb}, obs_state=valid_state) is False
        assert gw.maybe_prelaunch_early_live_s2(True, obs_rgb={"primary": valid_rgb}, obs_state=valid_state) is False  # type: ignore[arg-type]

        # 3) Unknown RGB key or depth array rejected by closed pure-RGB allowlist!
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"unknown_cam": valid_rgb}, obs_state=valid_state) is False
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"depth": depth_f32}, obs_state=valid_state) is False

        # 4) Missing comparable proprioception -> False
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary": valid_rgb}, obs_state={"blocked": False}) is False

        # 5) Scheduler blocked=True -> False even if obs_state says blocked=False!
        cag._snap_blocked = True
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary": valid_rgb}, obs_state=valid_state) is False
        cag._snap_blocked = False

        # 6) Non-int hard_epoch fails closed (never coerces to 0!)
        cag.scheduler.hard_epoch = None
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary": valid_rgb}, obs_state=valid_state) is False
        cag.scheduler.hard_epoch = 1

        # 7) Empty active_code fails closed!
        cag._active_code = ""
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary": valid_rgb}, obs_state=valid_state) is False
        cag._active_code = "robot.goto((0.50, 0.10, 0.20))"

        # 7b) P0-03: Conflicting normalized arm keys in obs_state MUST fail closed EVEN alongside valid single-arm tcp_xyz/holding!
        bad_arm_hold = dict(valid_state, arms_holding={"left": False, "LEFT": True})
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary": valid_rgb}, obs_state=bad_arm_hold) is False
        bad_arm_tcp = dict(valid_state, arms_tcp={"left": (0.5, 0.1, 0.2), "LEFT": (0.6, 0.1, 0.2)})
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary": valid_rgb}, obs_state=bad_arm_tcp) is False

        # 8) Now all valid -> succeeds cleanly (dedup key was never poisoned!)
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary": valid_rgb}, obs_state=valid_state) is True
        assert gw.telemetry()["early_live_s2_launches"] == 1
    finally:
        gw.close()


@pytest.mark.parametrize(
    "stale_reason",
    [
        "hard_epoch",
        "bad_epoch_none",
        "sched_snap_none",
        "sched_snap_missing_reached",
        "sched_blocked_indeterminate",
        "sched_reached_indeterminate",
        "active_code_changed",
        "sched_blocked_post",
        "holding_flip",
        "missing_post_state",
        "tcp_drift",
        "blocked",
        "unreached",
        "tool_error",
        "non_positive_tool_msg",
        "ambiguous_state_tool_msg",
        "reached_false_tool_msg",
        "move_queued_tool_msg",
        "remove_call_tool_msg",
        "unreached_true_tool_msg",
        "json_contradictory_blocked_tool_msg",
        "s1_none_replan",
        "cancel_during_s1",
        "arms_holding_flip_during_s1",
    ],
)
def test_p0_2_rejects_stale_missing_cancelled_or_s1_replan_and_replans_fresh(stale_reason: str) -> None:
    """P0-01/P0-02/P1-03: Fail-closed on every stale/missing/cancelled/S1-reject condition -> fresh Live-S2 replans!"""
    req_count = {"early": 0, "fresh": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        blob = json.dumps(body)
        await asyncio.sleep(0.015)
        if "Motion nearing completion" in blob:
            req_count["early"] += 1
            code = "robot.goto((0.55, 0.10, 0.20))" if req_count["early"] == 1 else "robot.goto((0.58, 0.12, 0.22))"
            return httpx.Response(200, json=_make_tool_response_json(code))
        req_count["fresh"] += 1
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.77, 0.22, 0.33))"))

    cag = _FakeCAGEngine(likely_miss=True, hit_reply=None, hard_epoch=2)
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False, "blocked": False, "reached": True}
    if stale_reason == "arms_holding_flip_during_s1":
        post_state["arms_holding"] = {"left": False, "right": False}
    gw_ref: List[AgenticRtcGateway] = []

    def _on_s1() -> None:
        if stale_reason == "cancel_during_s1" and gw_ref:
            gw_ref[0].cancel_early_live_s2("external_abort")
        elif stale_reason == "arms_holding_flip_during_s1":
            post_state["arms_holding"] = {"left": False, "right": True}

    s1_verdict = (
        SelectionVerdict(choice="none_replan", probs={"cand_0": 0.10, "cand_1": 0.10, "none_replan": 0.80}, confidence=0.80)
        if stale_reason == "s1_none_replan"
        else SelectionVerdict(choice="cand_0", probs={"cand_0": 0.90, "cand_1": 0.10}, confidence=0.90)
    )
    s1 = _FakeS1Client(verdict=s1_verdict, on_call=_on_s1)
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=2,
        action_m=2,
        action_harvest_s=0.10,
        bok_solo_grace_s=0.0,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        early_live_s2_max_tcp_drift_m=0.06,
        cag_engine=cag,
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=(None if stale_reason == "missing_post_state" else (lambda: dict(post_state))),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw_ref.append(gw)
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        rgb = np.full((32, 32, 3), 150, dtype=np.uint8)
        assert gw.maybe_prelaunch_early_live_s2(
            0.5,
            obs_rgb={"primary": rgb},
            obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
        ) is True
        time.sleep(0.10)

        tool_out = "Move: reached target"
        if stale_reason == "hard_epoch":
            cag.scheduler.hard_epoch = 3
        elif stale_reason == "bad_epoch_none":
            cag.scheduler.hard_epoch = None
        elif stale_reason == "sched_snap_none":
            cag._snap_none = True
        elif stale_reason == "sched_snap_missing_reached":
            cag._snap_omit_reached = True
        elif stale_reason == "sched_blocked_indeterminate":
            cag._snap_blocked_val = "unknown"
        elif stale_reason == "sched_reached_indeterminate":
            cag._snap_reached_val = "unknown"
        elif stale_reason == "active_code_changed":
            cag._active_code = "robot.goto((0.99, 0.10, 0.20))"
        elif stale_reason == "sched_blocked_post":
            cag._snap_blocked = True
        elif stale_reason == "holding_flip":
            post_state["holding"] = True
        elif stale_reason == "tcp_drift":
            post_state["tcp_xyz"] = (0.700, 0.100, 0.200)
        elif stale_reason == "blocked":
            post_state["blocked"] = True
        elif stale_reason == "unreached":
            post_state["reached"] = False
        elif stale_reason == "tool_error":
            tool_out = "Traceback (most recent call last):\nRuntimeError: controller fault"
        elif stale_reason == "non_positive_tool_msg":
            tool_out = "ok"
        elif stale_reason == "ambiguous_state_tool_msg":
            tool_out = "state() goto home reached"
        elif stale_reason == "reached_false_tool_msg":
            tool_out = "Move: reached=False"
        elif stale_reason == "move_queued_tool_msg":
            tool_out = "Move: queued"
        elif stale_reason == "remove_call_tool_msg":
            tool_out = "remove(object)"
        elif stale_reason == "unreached_true_tool_msg":
            tool_out = "unreached=true"
        elif stale_reason == "json_contradictory_blocked_tool_msg":
            tool_out = '{"reached": true, "blocked": true}'

        rep = gw.ask(_turn2_messages(tool_output=tool_out), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.77" in json.dumps(rep.calls)
        assert req_count["fresh"] >= 1
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        if stale_reason == "s1_none_replan":
            assert tel["early_live_s2_s1_rejected"] == 1
        else:
            assert tel["early_live_s2_rejected_stale"] == 1
    finally:
        gw.close()


def test_p0_01_single_early_candidate_discarded_never_merged_unverified_and_p1_05_aclose_waits() -> None:
    """P0-01 & P1-05: <2 speculative candidates are NEVER merged unverified into live race; aclose() cleanly joins worker."""
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        await asyncio.sleep(0.015)
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.20))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.62, 0.15, 0.22))"))

    cag = _FakeCAGEngine(likely_miss=True, hit_reply=None, hard_epoch=1)
    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.85, "cand_1": 0.15}, confidence=0.85))
    post_state = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False, "blocked": False, "reached": True}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        action_harvest_s=0.10,
        bok_solo_grace_s=0.0,
        early_live_s2_enabled=True,
        early_live_s2_k=1,  # Only 1 speculative candidate -> P0-01 MUST discard, never merge unverified!
        cag_engine=cag,
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert gw.maybe_prelaunch_early_live_s2(
            0.5,
            obs_rgb={"primary": np.full((32, 32, 3), 120, dtype=np.uint8)},
            obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
        ) is True
        time.sleep(0.08)
        rep = gw.ask(_turn2_messages(tool_output="Move: reached target"), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.62" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_headstart_merges"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["action_bok_ok"] >= 1
    finally:
        asyncio.run(gw.aclose())
        assert gw._early_s2_closed is True
        assert gw._early_s2_executor is None
        assert gw._early_live_s2_consuming is None


# ---------------------------------------------------------------------------
# Wave-7.1 Track 7.1A Tests: BUG-1 (`last_motion_blocked`/`last_motion_reached`),
# BUG-2B (`Optional[bool]` in `arms_holding`), and BUG-4 (Real HexaShell `Move`/`Grip` output)
# ---------------------------------------------------------------------------


def _make_live_obs_snap_like(
    *,
    hard_epoch: int = 1,
    motion_seq: int = 3,
    last_motion_outcome_seq: int = 3,
    active_code: str = "robot.goto((0.50, 0.10, 0.20))",
    tcp_xyz: Optional[tuple[float, float, float]] = (0.50, 0.10, 0.20),
    arms_tcp: Optional[Dict[str, tuple[float, float, float]]] = None,
    holding: Optional[bool] = False,
    arms_holding: Optional[Dict[str, Optional[bool]]] = None,
    is_in_motion: bool = False,
    last_motion_reached: Optional[bool] = True,
    last_motion_blocked: Optional[bool] = False,
    progress_ledger: Optional[Dict[str, Any]] = None,
) -> Any:
    """Build a real `LiveObsSnapshot` if Track 7.1B fields exist, else exact field-parity object (NO legacy .blocked/.reached)."""
    import dataclasses
    from robodive_v3.cag_pool import LiveObsSnapshot

    field_names = {f.name for f in dataclasses.fields(LiveObsSnapshot)}
    if "last_motion_reached" in field_names and "last_motion_blocked" in field_names:
        kwargs: Dict[str, Any] = {
            "obs_epoch": 5,
            "hard_epoch": hard_epoch,
            "turn_seq": 1,
            "motion_seq": motion_seq,
            "tcp_xyz": tcp_xyz,
            "arms_tcp": arms_tcp,
            "holding": holding,
            "arms_holding": arms_holding,
            "active_code": active_code,
            "active_actions": (),
            "is_in_motion": is_in_motion,
            "last_motion_reached": last_motion_reached,
            "last_motion_blocked": last_motion_blocked,
            "progress_ledger": progress_ledger,
        }
        if "last_motion_outcome_seq" in field_names:
            kwargs["last_motion_outcome_seq"] = last_motion_outcome_seq
        return LiveObsSnapshot(**kwargs)
    return SimpleNamespace(
        obs_epoch=5,
        hard_epoch=hard_epoch,
        turn_seq=1,
        motion_seq=motion_seq,
        last_motion_outcome_seq=last_motion_outcome_seq,
        tcp_xyz=tcp_xyz,
        arms_tcp=arms_tcp,
        holding=holding,
        arms_holding=arms_holding,
        active_code=active_code,
        active_actions=(),
        is_in_motion=is_in_motion,
        last_motion_reached=last_motion_reached,
        last_motion_blocked=last_motion_blocked,
        progress_ledger=progress_ledger,
    )


class _SnapBackedCAG(_FakeCAGEngine):
    """Minimal CAG engine test double backed by a live-swappable `LiveObsSnapshot` (miss on CAG select)."""

    def __init__(self, snap_holder: Dict[str, Any]) -> None:
        super().__init__(likely_miss=True, hit_reply=None, hard_epoch=1)
        self._snap_holder = snap_holder

    def _latest_snapshot(self) -> Any:
        return self._snap_holder["snap"]


def test_w71_e2e_single_arm_libero_live_snapshot_and_real_hexashell_output_hits() -> None:
    """Wave-7.1 BUG-1 + BUG-4 E2E: Single-arm LIBERO with real `last_motion_*` snapshot + real HexaShell Move output commits."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            last_motion_outcome_seq=0,
        )
    }

    call_n = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        call_n["n"] += 1
        idx = call_n["n"]
        body = json.loads(request.content.decode("utf-8"))
        assert "Motion nearing completion" in json.dumps(body)
        return httpx.Response(200, json=_make_tool_response_json(f"robot.goto((0.55, 0.{10 + idx}, 0.25))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.91, "cand_1": 0.09}, confidence=0.91))
    post_state = {"tcp_xyz": (0.505, 0.101, 0.201), "holding": False}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        # 1) Pre-launch during motion (before record_motion_outcome -> last_motion_* is None)
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.45,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)

        # 2) Motion completes -> record_motion_outcome populates authoritative last_motion_reached/blocked on LiveObsSnapshot
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.101, 0.201),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=3,
            last_motion_outcome_seq=3,
        )
        real_libero_tool_out = (
            "Move: at (0.505, 0.101, 0.201) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
            "[picture attached: agentview, wrist, side by side]\n"
            "— step 14 of 520 · reply 4 of 40"
        )
        rep = gw.ask(_turn2_messages(tool_output=real_libero_tool_out), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.55" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_launches"] == 1
        assert tel["early_live_s2_hits"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
    finally:
        gw.close()


def test_w71_e2e_dual_arm_robodojo_optional_none_holding_and_real_hexashell_output_hits() -> None:
    """Wave-7.1 BUG-1 + BUG-2B + BUG-4 E2E: Dual-arm RoboDojo with `arms_holding={'left': False, 'right': None}` commits."""
    rd_code = "robot.goto('left', (-0.43, -0.12, 0.95), pitch=60, yaw=0, grip='open')"
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code=rd_code,
            tcp_xyz=(-0.43, -0.12, 0.95),
            arms_tcp={"left": (-0.43, -0.12, 0.95), "right": (0.40, -0.15, 0.95)},
            holding=False,
            arms_holding={"left": False, "right": None},
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=4,
            last_motion_outcome_seq=0,
        )
    }

    call_n = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        call_n["n"] += 1
        idx = call_n["n"]
        return httpx.Response(
            200,
            json=_make_tool_response_json(f"robot.goto('left', (-0.41, -0.{10 + idx}, 0.85), pitch=90, yaw=0)"),
        )

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.92, "cand_1": 0.08}, confidence=0.92))
    # Mirror real `_build_session_state_reader`: omits `right` from `arms_holding` when `right.holding is None`!
    post_state = {
        "tcp_xyz": (-0.431, -0.120, 0.950),
        "holding": False,
        "arms_tcp": {"left": (-0.431, -0.120, 0.950), "right": (0.400, -0.150, 0.950)},
        "arms_holding": {"left": False},
    }
    rd_msgs = [
        {"role": "system", "content": "You control a dual-arm robot."},
        {"role": "user", "content": "Sort objects into baskets."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_rd", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rd_code})}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_rd",
            "content": (
                "Move left: at (-0.431, -0.120, 0.950) pitch 60 yaw 0 roll 0  ±0 mm 0°  17 steps (line)  [1083 steps left]\n"
                "— step 17 of 1100 · reply 4 of 80"
            ),
        },
        {"role": "user", "content": "Fresh RoboDojo frames attached."},
    ]
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(rd_msgs)
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.40,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={
                    "tcp_xyz": (-0.43, -0.12, 0.95),
                    "arms_tcp": {"left": (-0.43, -0.12, 0.95), "right": (0.40, -0.15, 0.95)},
                    "holding": False,
                    "arms_holding": {"left": False, "right": None},
                },
            )
            is True
        )
        time.sleep(0.08)

        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code=rd_code,
            tcp_xyz=(-0.431, -0.120, 0.950),
            arms_tcp={"left": (-0.431, -0.120, 0.950), "right": (0.400, -0.150, 0.950)},
            holding=False,
            arms_holding={"left": False, "right": None},
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=4,
            last_motion_outcome_seq=4,
        )
        rep = gw.ask(rd_msgs, tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "-0.41" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_launches"] == 1
        assert tel["early_live_s2_hits"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
    finally:
        gw.close()


@pytest.mark.parametrize(
    "case_name",
    [
        "last_motion_none",
        "last_motion_blocked_true",
        "last_motion_reached_false",
        "stale_last_motion_seq",
        "none_to_true_grasp_post",
        "none_to_true_grasp_snap",
        "none_to_true_during_s1",
        "measured_arm_flip",
        "hex_dry_run",
        "hex_paren_dry_run",
        "hex_paren_not_executed",
        "hex_paren_not_closed",
        "hex_pic_not_executed",
        "hex_pic_camera_suffix_injection",
        "hex_blocked_move",
        "hex_short_move",
        "hex_not_executed",
        "hex_grip_not_closed",
        "hex_footer_only_without_host_outcome",
        "hex_footer_step_zero",
        "hex_pic_only_no_footer",
        "launch_vs_outcome_motion_seq_mismatch",
        "hex_grid_picture",
        "p0_02_lm_seq_with_m_seq_zero",
        "p0_02_lm_seq_with_m_seq_none",
        "p0_02_lm_seq_with_m_seq_str",
        "p0_02_lm_seq_with_m_seq_missing",
        "p0_02_missing_lm_seq_with_m_seq",
    ],
)
def test_w71_fail_closed_security_cases(case_name: str) -> None:
    """Wave-7.1 BUG-1/BUG-2B/BUG-4 strict fail-closed verification across snapshot, arms_holding, and HexaShell outputs."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            arms_tcp={"left": (0.50, 0.10, 0.20), "right": (0.10, -0.10, 0.20)},
            holding=False,
            arms_holding={"left": False, "right": None},
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            last_motion_outcome_seq=0,
        )
    }

    post_state: Dict[str, Any] = {
        "tcp_xyz": (0.505, 0.100, 0.200),
        "holding": False,
        "arms_tcp": {"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
        "arms_holding": {"left": False, "right": None},
    }

    def _mutate_during_s1() -> None:
        if case_name == "none_to_true_during_s1":
            post_state["arms_holding"] = {"left": False, "right": True}
            post_state["holding"] = True

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.88, 0.20, 0.30))"))

    s1 = _FakeS1Client(
        verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.90, "cand_1": 0.10}, confidence=0.90),
        on_call=_mutate_during_s1,
    )
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={
                    "tcp_xyz": (0.50, 0.10, 0.20),
                    "holding": False,
                    "arms_tcp": {"left": (0.50, 0.10, 0.20), "right": (0.10, -0.10, 0.20)},
                    "arms_holding": {"left": False, "right": None},
                },
            )
            is True
        )
        time.sleep(0.08)

        lm_r: Optional[bool] = True
        lm_b: Optional[bool] = False
        m_seq = 3
        lm_seq = 3
        snap_ah: Dict[str, Optional[bool]] = {"left": False, "right": None}
        tool_out = (
            "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
            "— step 14 of 520 · reply 4 of 40"
        )
        if case_name == "last_motion_none":
            lm_r, lm_b = None, None
        elif case_name == "last_motion_blocked_true":
            lm_r, lm_b = True, True
        elif case_name == "last_motion_reached_false":
            lm_r, lm_b = False, False
        elif case_name == "stale_last_motion_seq":
            m_seq, lm_seq = 5, 4
        elif case_name == "none_to_true_grasp_post":
            post_state["arms_holding"] = {"left": False, "right": True}
        elif case_name == "none_to_true_grasp_snap":
            snap_ah = {"left": False, "right": True}
        elif case_name == "measured_arm_flip":
            post_state["arms_holding"] = {"left": None, "right": None}
        elif case_name == "hex_dry_run":
            tool_out = "Move (dry run): reachable  target (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0"
        elif case_name == "hex_paren_dry_run":
            tool_out = "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  5 steps (dry-run)"
        elif case_name == "hex_paren_not_executed":
            tool_out = "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  5 steps (NOT executed)"
        elif case_name == "hex_paren_not_closed":
            tool_out = "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  5 steps (NOT closed)"
        elif case_name == "hex_pic_not_executed":
            tool_out = (
                "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
                "[picture attached: NOT executed]\n"
                "— step 14 of 520 · reply 4 of 40"
            )
        elif case_name == "hex_pic_camera_suffix_injection":
            tool_out = (
                "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
                "[picture attached: camera_not_executed]\n"
                "— step 14 of 520 · reply 4 of 40"
            )
        elif case_name == "hex_blocked_move":
            tool_out = "Move: BLOCKED - at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0, 12 mm / 1° from (0.520, 0.100, 0.200) pitch 90 yaw 0 roll 0  14 steps"
        elif case_name == "hex_short_move":
            tool_out = "Move left: short of target — at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0, 15 mm / 2° from (0.520, 0.100, 0.200) pitch 90 yaw 0 roll 0  14 steps"
        elif case_name == "hex_not_executed":
            tool_out = "NotExecuted: Move left: NOT executed — target (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0"
        elif case_name == "hex_grip_not_closed":
            tool_out = "Grip left: NOT closed (still open 0.99)  4 steps  [1000 steps left]"
        elif case_name == "hex_footer_only_without_host_outcome":
            tool_out = "[picture attached: agentview, wrist, side by side]\n— step 14 of 520 · reply 4 of 40"
        elif case_name == "hex_footer_step_zero":
            tool_out = "[picture attached: agentview, wrist, side by side]\n— step 0 of 520 · reply 4 of 40"
        elif case_name == "hex_pic_only_no_footer":
            tool_out = "[picture attached: right_wrist]"
        elif case_name == "launch_vs_outcome_motion_seq_mismatch":
            # Launched on motion_seq=3, but motion_seq=4 completed instead -> causal mismatch MUST fail closed!
            m_seq, lm_seq = 4, 4
        elif case_name == "hex_grid_picture":
            tool_out = (
                "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
                "[picture attached: wrist (grid)]\n"
                "— step 14 of 520 · reply 4 of 40"
            )

        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            arms_tcp={"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
            holding=False,
            arms_holding=snap_ah,
            is_in_motion=False,
            last_motion_reached=lm_r,
            last_motion_blocked=lm_b,
            motion_seq=m_seq,
            last_motion_outcome_seq=lm_seq,
        )
        if case_name == "hex_footer_only_without_host_outcome":
            # Legacy blocked/reached snapshot WITHOUT authoritative last_motion_* fields -> footer-only MUST fail closed!
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, hard_epoch=1, turn_seq=1, motion_seq=3, last_motion_outcome_seq=3,
                tcp_xyz=(0.505, 0.100, 0.200), arms_tcp={"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
                holding=False, arms_holding=snap_ah, active_code="robot.goto((0.50, 0.10, 0.20))", active_actions=(),
                is_in_motion=False, blocked=False, reached=True, progress_ledger=None,
            )
        elif case_name == "p0_02_lm_seq_with_m_seq_zero":
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, hard_epoch=1, turn_seq=1, motion_seq=0, last_motion_outcome_seq=41,
                tcp_xyz=(0.505, 0.100, 0.200), arms_tcp={"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
                holding=False, arms_holding=snap_ah, active_code="robot.goto((0.50, 0.10, 0.20))", active_actions=(),
                is_in_motion=False, last_motion_reached=True, last_motion_blocked=False, progress_ledger=None,
            )
        elif case_name == "p0_02_lm_seq_with_m_seq_none":
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, hard_epoch=1, turn_seq=1, motion_seq=None, last_motion_outcome_seq=41,
                tcp_xyz=(0.505, 0.100, 0.200), arms_tcp={"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
                holding=False, arms_holding=snap_ah, active_code="robot.goto((0.50, 0.10, 0.20))", active_actions=(),
                is_in_motion=False, last_motion_reached=True, last_motion_blocked=False, progress_ledger=None,
            )
        elif case_name == "p0_02_lm_seq_with_m_seq_str":
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, hard_epoch=1, turn_seq=1, motion_seq="41", last_motion_outcome_seq=41,
                tcp_xyz=(0.505, 0.100, 0.200), arms_tcp={"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
                holding=False, arms_holding=snap_ah, active_code="robot.goto((0.50, 0.10, 0.20))", active_actions=(),
                is_in_motion=False, last_motion_reached=True, last_motion_blocked=False, progress_ledger=None,
            )
        elif case_name == "p0_02_lm_seq_with_m_seq_missing":
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, hard_epoch=1, turn_seq=1, last_motion_outcome_seq=41,
                tcp_xyz=(0.505, 0.100, 0.200), arms_tcp={"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
                holding=False, arms_holding=snap_ah, active_code="robot.goto((0.50, 0.10, 0.20))", active_actions=(),
                is_in_motion=False, last_motion_reached=True, last_motion_blocked=False, progress_ledger=None,
            )
        elif case_name == "p0_02_missing_lm_seq_with_m_seq":
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, hard_epoch=1, turn_seq=1, motion_seq=42,
                tcp_xyz=(0.505, 0.100, 0.200), arms_tcp={"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
                holding=False, arms_holding=snap_ah, active_code="robot.goto((0.50, 0.10, 0.20))", active_actions=(),
                is_in_motion=False, last_motion_reached=True, last_motion_blocked=False, progress_ledger=None,
            )
        rep = gw.ask(_turn2_messages(tool_output=tool_out), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.88" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
    finally:
        gw.close()


@pytest.mark.parametrize(
    "bad_arms_holding",
    [
        {"left": None, "right": None},  # all None + scalar holding None -> fail closed!
        {"left": False},  # P1-01: proper subset of arms_tcp keys -> fail closed!
        {"left": False, "right": 0},  # non-bool int
        {"left": False, "right": "false"},  # non-bool str
        {"Left": False, "left": None},  # duplicate normalized key
        {"center": None, "left": False},  # unknown arm key
    ],
)
def test_w71_launch_rejects_invalid_or_all_none_arms_holding(bad_arms_holding: Dict[str, Any]) -> None:
    """Wave-7.1 BUG-2B / P1-01: Launch MUST reject invalid types, dup/unknown keys, proper-subset keys, or all-None arms_holding."""
    cag = _FakeCAGEngine(likely_miss=True, hit_reply=None, hard_epoch=1)
    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.9}, confidence=0.9))
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        early_live_s2_enabled=True,
        cag_engine=cag,
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        stream=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        ok = gw.maybe_prelaunch_early_live_s2(
            0.4,
            obs_rgb={"primary": np.full((32, 32, 3), 120, dtype=np.uint8)},
            obs_state={
                "arms_tcp": {"left": (0.50, 0.10, 0.20), "right": (0.10, -0.10, 0.20)},
                "arms_holding": bad_arms_holding,
                "holding": None,
            },
        )
        assert ok is False
        assert gw.telemetry()["early_live_s2_launches"] == 0
    finally:
        gw.close()


def test_w71_p0_03_scalar_holding_none_to_true_rejected_even_when_tcp_xyz_set() -> None:
    """Wave-7.1 P0-03: Scalar `holding=None -> post_holding=True` MUST fail closed even when `handle.tcp_xyz is not None`."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            arms_tcp={"left": (0.50, 0.10, 0.20), "right": (0.10, -0.10, 0.20)},
            holding=None,
            arms_holding={"left": False, "right": None},
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            last_motion_outcome_seq=0,
        )
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.91, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.90, "cand_1": 0.10}, confidence=0.90))
    post_state: Dict[str, Any] = {
        "tcp_xyz": (0.505, 0.100, 0.200),
        "holding": True,  # Unexpected scalar holding=True while launch had holding=None and tcp_xyz != None!
        "arms_tcp": {"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
        "arms_holding": {"left": False, "right": None},
    }
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={
                    "tcp_xyz": (0.50, 0.10, 0.20),
                    "holding": None,
                    "arms_tcp": {"left": (0.50, 0.10, 0.20), "right": (0.10, -0.10, 0.20)},
                    "arms_holding": {"left": False, "right": None},
                },
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            arms_tcp={"left": (0.505, 0.100, 0.200), "right": (0.100, -0.100, 0.200)},
            holding=None,
            arms_holding={"left": False, "right": None},
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=3,
            last_motion_outcome_seq=3,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
                    "— step 14 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.91" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
    finally:
        gw.close()


def test_w71_r2_p1_arms_holding_nonempty_with_empty_post_at_rejected() -> None:
    """Wave-7.1 R2 P1: When `handle.arms_holding` is non-empty (even with `arms_tcp={}`), empty `post_at` MUST fail closed."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            arms_tcp={},
            holding=True,
            arms_holding={"left": True},
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            last_motion_outcome_seq=0,
        )
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.92, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.90, "cand_1": 0.10}, confidence=0.90))
    post_state: Dict[str, Any] = {
        "tcp_xyz": (0.505, 0.100, 0.200),
        "holding": True,
        "arms_holding": {"left": True},
        "arms_tcp": {},  # Empty post_at while launch had non-empty arms_holding -> MUST fail closed!
    }
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={
                    "tcp_xyz": (0.50, 0.10, 0.20),
                    "holding": True,
                    "arms_holding": {"left": True},
                    "arms_tcp": {},
                },
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            arms_tcp={},
            holding=True,
            arms_holding={"left": True},
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=3,
            last_motion_outcome_seq=3,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
                    "— step 14 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.92" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["early_live_s2_reject_hist"].get("consume_holding", 0) == 1
    finally:
        gw.close()


# ---------------------------------------------------------------------------
# Wave-7.2 Track 7.2A Tests: Read-Only Bounded-Key `early_live_s2_reject_hist`
# ---------------------------------------------------------------------------


def test_w72_early_live_s2_reject_hist_launch_reasons_and_isolation() -> None:
    """Wave-7.2 Track 7.2A: Verify launch-side rejection reasons, bounded allowlist, and snapshot copy isolation."""
    from robodive_v3.gateway import _EARLY_S2_REJECT_REASONS

    # 1) Disabled gateway -> launch_disabled
    gw_off = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        early_live_s2_enabled=False,
        stream=False,
    )
    try:
        assert gw_off.telemetry()["early_live_s2_reject_hist"] == {}
        assert gw_off.maybe_prelaunch_early_live_s2(0.4) is False
        hist_off = gw_off.telemetry()["early_live_s2_reject_hist"]
        assert hist_off == {"launch_disabled": 1}
        # Mutating returned snapshot copy MUST NOT corrupt internal histogram!
        hist_off["launch_disabled"] = 999
        hist_off["injected_unbounded_key"] = 1
        assert gw_off.telemetry()["early_live_s2_reject_hist"] == {"launch_disabled": 1}
        # Unknown key rejected by bounded allowlist
        gw_off._record_early_s2_reject("arbitrary_unbounded_user_string")
        assert set(gw_off.telemetry()["early_live_s2_reject_hist"].keys()).issubset(_EARLY_S2_REJECT_REASONS)
    finally:
        gw_off.close()

    # 2) Enabled gateway -> eta_too_large, predict_no_miss, dedup_or_epoch, obs_invalid
    cag = _FakeCAGEngine(likely_miss=False, hit_reply=None, hard_epoch=2)
    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.9}, confidence=0.9))
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        early_live_s2_enabled=True,
        early_live_s2_lead_s=0.8,
        cag_engine=cag,
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        stream=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    try:
        assert gw.maybe_prelaunch_early_live_s2(1.5) is False  # launch_eta_too_large
        assert gw.maybe_prelaunch_early_live_s2(0.4) is False  # launch_predict_no_miss
        cag._likely_miss = True
        assert gw.maybe_prelaunch_early_live_s2(0.4) is False  # launch_dedup_or_epoch (empty _last_messages)
        gw._last_messages = tuple(_turn2_messages())
        gw._last_tools = tuple(_DUMMY_TOOLS)
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={}, obs_state={"tcp_xyz": (0.5, 0.1, 0.2), "holding": None}) is False  # launch_obs_invalid
        hist = gw.telemetry()["early_live_s2_reject_hist"]
        assert hist["launch_eta_too_large"] == 1
        assert hist["launch_predict_no_miss"] == 1
        assert hist["launch_dedup_or_epoch"] == 1
        assert hist["launch_obs_invalid"] == 1
        assert set(hist.keys()).issubset(_EARLY_S2_REJECT_REASONS)
    finally:
        gw.close()


@pytest.mark.parametrize(
    ("trigger", "expected_key"),
    [
        ("tool_completion", "consume_tool_completion"),
        ("outcome_seq", "consume_outcome_seq"),
        ("drift", "consume_drift"),
        ("holding", "consume_holding"),
        ("s1_replan", "consume_s1_replan"),
        ("precommit_drift", "consume_precommit_drift"),
    ],
)
def test_w72_early_live_s2_reject_hist_consume_reasons(trigger: str, expected_key: str) -> None:
    """Wave-7.2 Track 7.2A: Verify exact consume-side rejection reason classification in `early_live_s2_reject_hist`."""
    from robodive_v3.gateway import _EARLY_S2_REJECT_REASONS

    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            last_motion_outcome_seq=0,
        )
    }
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}

    def _on_s1() -> None:
        if trigger == "precommit_drift":
            # Drift beyond max_drift during S1 while still within launch max_drift? Use 0.08m shift from post_tcp (0.505 -> 0.545 vs launch 0.50 -> 0.045 <= 0.06? No, 0.505->0.445 is 0.06m, use 0.455->0.555 -> 0.10m from post_tcp)
            post_state["tcp_xyz"] = (0.540, 0.100, 0.200)  # +0.035m from 0.505 -> wait: test >0.06m shift via post_tcp=(0.45,..) and final=(0.52,..)

    if trigger == "precommit_drift":
        post_state["tcp_xyz"] = (0.455, 0.100, 0.200)  # 0.045m from launch (0.50) -> passes post-drain!

        def _on_s1_drift() -> None:
            post_state["tcp_xyz"] = (0.545, 0.100, 0.200)  # 0.045m from launch (0.50) so _validate_fresh_now passes, BUT 0.090m from post_tcp (0.455) -> triggers consume_precommit_drift!

        _on_s1 = _on_s1_drift

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.89, 0.20, 0.30))"))

    verdict = (
        SelectionVerdict(choice="NONE_REPLAN", probs={"NONE_REPLAN": 0.95}, confidence=0.95)
        if trigger == "s1_replan"
        else SelectionVerdict(choice="cand_0", probs={"cand_0": 0.90, "cand_1": 0.10}, confidence=0.90)
    )
    s1 = _FakeS1Client(verdict=verdict, on_call=_on_s1)
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)

        tool_out = (
            "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
            "— step 14 of 520 · reply 4 of 40"
        )
        m_seq, lm_seq = 3, 3
        if trigger == "tool_completion":
            tool_out = "Move: queued"
        elif trigger == "outcome_seq":
            m_seq, lm_seq = 4, 3
        elif trigger == "drift":
            post_state["tcp_xyz"] = (0.70, 0.10, 0.20)
        elif trigger == "holding":
            post_state["holding"] = True

        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=post_state["tcp_xyz"],
            holding=post_state["holding"],
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=m_seq,
            last_motion_outcome_seq=lm_seq,
        )
        rep = gw.ask(_turn2_messages(tool_output=tool_out), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.89" in json.dumps(rep.calls)
        hist = gw.telemetry()["early_live_s2_reject_hist"]
        assert hist.get(expected_key, 0) == 1
        assert set(hist.keys()).issubset(_EARLY_S2_REJECT_REASONS)
    finally:
        gw.close()


# ---------------------------------------------------------------------------
# Wave-7.2.1 Tests: Real `ContinuousS2Scheduler` (`_read_cag_hard_epoch` fix)
# ---------------------------------------------------------------------------


def test_w721_real_continuous_s2_scheduler_e2e_launch_and_commit_hit() -> None:
    """Wave-7.2.1: Real `ContinuousS2Scheduler` (no direct `.hard_epoch` attr!) MUST launch AND commit `early_live_s2_hits == 1`."""
    from robodive_v3.cag_engine import CAGConfig, ContinuousS2Scheduler
    from robodive_v3.cag_pool import CAGTimelineLogger, CandidatePool

    cfg = CAGConfig(enabled=True)
    tl = CAGTimelineLogger(ep_t0=time.monotonic())
    pool = CandidatePool(cfg, timeline=tl)
    sched = ContinuousS2Scheduler(
        cfg,
        pool,
        tl,
        endpoints=("http://127.0.0.1:18400/v1/chat/completions",),
        model="SenseNova-RoboRSI-27B",
        api_key="EMPTY",
    )
    # Critical regression assertion: real ContinuousS2Scheduler has NO direct `.hard_epoch` attribute!
    assert not hasattr(sched, "hard_epoch")

    class _RealSchedCAGEngine:
        enabled = True

        def __init__(self) -> None:
            self.scheduler = sched
            self.timeline = tl
            self.consumer = SimpleNamespace(
                select_or_join=lambda **kw: SimpleNamespace(
                    hit=False, chosen=None, source="", decision="empty", head_start=[], reusable_candidates=[]
                ),
                reset_consec=lambda: None,
            )

        def predict_likely_miss(self, eta_rem_s: float = 0.0) -> bool:
            return True

        def consume_mid_preempt_flag(self):
            return False, ""

        def note_cell_committed(self, *, turn_seq: int, source: str) -> int:
            return turn_seq

        def telemetry(self) -> Dict[str, Any]:
            return {}

    call_n = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        call_n["n"] += 1
        idx = call_n["n"]
        body = json.loads(request.content.decode("utf-8"))
        assert "Motion nearing completion" in json.dumps(body)
        return httpx.Response(200, json=_make_tool_response_json(f"robot.goto((0.55, 0.{10 + idx}, 0.25))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.93, "cand_1": 0.07}, confidence=0.93))
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    rgb = np.full((32, 32, 3), 140, dtype=np.uint8)
    active_code = "robot.goto((0.50, 0.10, 0.20))"

    sched.update_conversation_context(
        _turn2_messages(),
        _DUMMY_TOOLS,
        task_description="Complete the manipulation task.",
        turn_seq=1,
        active_code=active_code,
        committed=True,
    )
    sched.publish_live_obs(
        primary_rgb=rgb,
        tcp_xyz=(0.50, 0.10, 0.20),
        holding=False,
        motion_seq=1,
        is_in_motion=True,
    )
    cur_he = sched.latest_snapshot().hard_epoch
    assert type(cur_he) is int and cur_he >= 0

    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_RealSchedCAGEngine(),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        # 1) Pre-launch against REAL ContinuousS2Scheduler MUST succeed (zero launch_dedup_or_epoch!)
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.40,
                obs_rgb={"primary_rgb": rgb},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)

        # 2) Motion completes on REAL ContinuousS2Scheduler via record_motion_outcome + publish_live_obs(is_in_motion=False)
        sched.publish_live_obs(
            primary_rgb=rgb,
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            motion_seq=1,
            is_in_motion=False,
        )
        sched.record_motion_outcome(
            motion_seq=1,
            duration_s=0.85,
            exec_status="ok",
            reached=True,
            blocked=False,
            origin_hard_epoch=cur_he,
        )
        real_tool_out = (
            "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
            "[picture attached: agentview, wrist, side by side]\n"
            "— step 14 of 520 · reply 4 of 40"
        )
        rep = gw.ask(_turn2_messages(tool_output=real_tool_out), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.55" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_launches"] == 1
        assert tel["early_live_s2_hits"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
        assert tel["early_live_s2_reject_hist"] == {}
    finally:
        gw.close()


@pytest.mark.parametrize("bad_snap_ep", [None, "1", True, -1])
def test_w721_read_cag_hard_epoch_fail_closed_on_invalid_snapshot_epoch(bad_snap_ep: Any) -> None:
    """Wave-7.2.1: `_read_cag_hard_epoch()` MUST fail closed (`None`) on invalid/non-int/negative snapshot `hard_epoch`."""
    bad_cag = SimpleNamespace(
        enabled=True,
        scheduler=SimpleNamespace(
            latest_snapshot=lambda: SimpleNamespace(hard_epoch=bad_snap_ep),
            hard_epoch=99,  # Must NOT fall back to legacy attr when snapshot explicitly exposes invalid hard_epoch!
        ),
    )
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        early_live_s2_enabled=True,
        cag_engine=bad_cag,
        stream=False,
    )
    try:
        assert gw._read_cag_hard_epoch() is None
    finally:
        gw.close()


def test_w721_read_cag_hard_epoch_fail_closed_on_missing_attr_and_raising_properties() -> None:
    """Wave-7.2.1 R1 P0-01/P1-01: Missing `snap.hard_epoch` MUST NOT fall through to `sched.hard_epoch`; raising attrs fail closed."""

    class _RaisingSnap:
        @property
        def hard_epoch(self) -> int:
            raise RuntimeError("boom_snap_prop")

    class _RaisingSched:
        @property
        def latest_snapshot(self) -> Any:
            raise RuntimeError("boom_sched_prop")

    cases = [
        # Missing hard_epoch on snapshot MUST NOT fall through to stale sched.hard_epoch=99!
        SimpleNamespace(enabled=True, scheduler=SimpleNamespace(latest_snapshot=lambda: SimpleNamespace(), hard_epoch=99)),
        # Raising property on snap.hard_epoch
        SimpleNamespace(enabled=True, scheduler=SimpleNamespace(latest_snapshot=lambda: _RaisingSnap(), hard_epoch=99)),
        # Raising property on sched.latest_snapshot
        SimpleNamespace(enabled=True, scheduler=_RaisingSched()),
    ]
    for bad_cag in cases:
        gw = AgenticRtcGateway(
            "http://127.0.0.1:18400/v1",
            "EMPTY",
            "SenseNova-RoboRSI-27B",
            k=3,
            early_live_s2_enabled=True,
            cag_engine=bad_cag,
            stream=False,
        )
        try:
            assert gw._read_cag_hard_epoch() is None
        finally:
            gw.close()


# ---------------------------------------------------------------------------
# Wave-7.3 Track 7.3A Tests: Consume-Entry Pinned `max_age_s` (6.0s default),
# Split `consume_max_age`/`consume_epoch_or_turn_mismatch`, `motion_seq` Dedup,
# and Host-Verified Silent `goto(); look()` Completion
# ---------------------------------------------------------------------------


def test_w73_consume_entry_pinned_max_age_allows_stationary_s1_and_rejects_stale_entry() -> None:
    """Wave-7.3: Default `max_age_s=6.0`, pinned to consume-entry so S1 latency never expires fresh handles, while stale entry logs `consume_max_age`."""
    from robodive_v3.gateway import _EARLY_S2_REJECT_REASONS

    gw_def = AgenticRtcGateway("http://127.0.0.1:18400/v1", "EMPTY", "SenseNova-RoboRSI-27B", k=3, stream=False)
    try:
        assert gw_def._early_live_s2_max_age_s == 6.0
    finally:
        gw_def.close()

    # Case 1: Entry fresh (0.12s <= 0.50s), S1 sleeps 0.55s (total 0.67s > 0.50s) -> MUST COMMIT!
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=3,
            last_motion_outcome_seq=0,
        )
    }
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    call_n = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        call_n["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json(f"robot.goto((0.55, 0.{10 + call_n['n']}, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.88, 0.20, 0.30))"))

    s1_slow = _FakeS1Client(
        verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.92, "cand_1": 0.08}, confidence=0.92),
        sleep_s=0.55,
    )
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_max_age_s=0.5,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1_slow,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=3,
            last_motion_outcome_seq=3,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
                    "— step 14 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.55" in json.dumps(rep.calls)
        assert gw.telemetry()["early_live_s2_hits"] == 1
        assert gw.telemetry()["early_live_s2_reject_hist"] == {}

        # Case 2: Entry already stale (sleep 0.6s > 0.5s BEFORE ask()) -> MUST fail closed with `consume_max_age`!
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=4,
            last_motion_outcome_seq=0,
        )
        gw._turn_seq = 2
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.58)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=4,
            last_motion_outcome_seq=4,
        )
        rep2 = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n"
                    "— step 14 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.88" in json.dumps(rep2.calls)
        hist = gw.telemetry()["early_live_s2_reject_hist"]
        assert hist.get("consume_max_age", 0) == 1
        assert set(hist.keys()).issubset(_EARLY_S2_REJECT_REASONS)
    finally:
        gw.close()


def test_w73_motion_seq_dedup_supersede_and_epoch_mismatch_hist() -> None:
    """Wave-7.3: `dedup_key=(turn_seq, hard_epoch, motion_seq)` allows final motion to supersede earlier in-cell motion; epoch drift logs `consume_epoch_or_turn_mismatch`."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=0,  # Invalid motion_seq=0 at launch -> MUST fail closed!
            last_motion_outcome_seq=0,
        )
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.87, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.90, "cand_1": 0.10}, confidence=0.90))
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        # 1) motion_seq=0 rejected fail-closed
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary_rgb": rgb}, obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False}) is False
        assert gw.telemetry()["early_live_s2_reject_hist"].get("launch_dedup_or_epoch", 0) == 1

        # 2) motion_seq=3 launches and dedups on same motion_seq=3
        snap_holder["snap"] = _make_live_obs_snap_like(motion_seq=3, is_in_motion=True, last_motion_reached=None, last_motion_blocked=None, last_motion_outcome_seq=0)
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary_rgb": rgb}, obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False}) is True
        assert gw.maybe_prelaunch_early_live_s2(0.3, obs_rgb={"primary_rgb": rgb}, obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False}) is False

        # 3) Next motion primitive in SAME turn/hard_epoch (motion_seq=4) supersedes motion_seq=3 cleanly!
        snap_holder["snap"] = _make_live_obs_snap_like(motion_seq=4, is_in_motion=True, last_motion_reached=None, last_motion_blocked=None, last_motion_outcome_seq=0)
        assert gw.maybe_prelaunch_early_live_s2(0.4, obs_rgb={"primary_rgb": rgb}, obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False}) is True
        assert gw.telemetry()["early_live_s2_launches"] == 2
        time.sleep(0.08)

        # 4) Hard epoch bump before ask() MUST fail closed with `consume_epoch_or_turn_mismatch`!
        snap_holder["snap"] = _make_live_obs_snap_like(
            hard_epoch=2,
            motion_seq=4,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            last_motion_outcome_seq=4,
        )
        rep = gw.ask(
            _turn2_messages(tool_output="Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n— step 14 of 520 · reply 4 of 40"),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.87" in json.dumps(rep.calls)
        assert gw.telemetry()["early_live_s2_hits"] == 0
        assert gw.telemetry()["early_live_s2_reject_hist"].get("consume_epoch_or_turn_mismatch", 0) == 1
    finally:
        gw.close()


def test_w73_host_verified_silent_goto_look_commits() -> None:
    """Wave-7.3: Silent `robot.goto(...); robot.look('right_wrist')` (`[picture attached: right_wrist]\\n— step 466...`) commits ONLY when host LiveObsSnapshot proves `last_motion_reached=True, last_motion_blocked=False, last_motion_outcome_seq==handle.motion_seq`."""
    rd_code = "robot.goto('right',(0.076,-0.130,0.96),pitch=90,yaw=-48,grip='close')\nrobot.look('right_wrist')"
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code=rd_code,
            tcp_xyz=(0.076, -0.130, 0.960),
            arms_tcp={"left": (-0.30, -0.20, 0.95), "right": (0.076, -0.130, 0.960)},
            holding=True,
            arms_holding={"left": False, "right": True},
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=7,
            last_motion_outcome_seq=0,
        )
    }
    call_n = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        call_n["n"] += 1
        return httpx.Response(
            200,
            json=_make_tool_response_json(f"robot.goto('right', (0.12, -0.{10 + call_n['n']}, 0.90), pitch=90, yaw=-48)"),
        )

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.93, "cand_1": 0.07}, confidence=0.93))
    post_state: Dict[str, Any] = {
        "tcp_xyz": (0.076, -0.130, 0.960),
        "holding": True,
        "arms_tcp": {"left": (-0.30, -0.20, 0.95), "right": (0.076, -0.130, 0.960)},
        "arms_holding": {"left": False, "right": True},
    }
    silent_msgs = [
        {"role": "system", "content": "You control a dual-arm robot."},
        {"role": "user", "content": "Sort objects into baskets."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_s", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": rd_code})}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_s",
            "content": "[picture attached: right_wrist]\n— step 466 of 1100 · reply 26 of 80",
        },
        {"role": "user", "content": "Fresh RoboDojo frames attached."},
    ]
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(silent_msgs)
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.40,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={
                    "tcp_xyz": (0.076, -0.130, 0.960),
                    "holding": True,
                    "arms_tcp": {"left": (-0.30, -0.20, 0.95), "right": (0.076, -0.130, 0.960)},
                    "arms_holding": {"left": False, "right": True},
                },
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code=rd_code,
            tcp_xyz=(0.076, -0.130, 0.960),
            arms_tcp={"left": (-0.30, -0.20, 0.95), "right": (0.076, -0.130, 0.960)},
            holding=True,
            arms_holding={"left": False, "right": True},
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=7,
            last_motion_outcome_seq=7,
        )
        rep = gw.ask(silent_msgs, tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.12" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_launches"] == 1
        assert tel["early_live_s2_hits"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
        assert tel["early_live_s2_reject_hist"] == {}
    finally:
        gw.close()


@pytest.mark.parametrize(
    "r1_case",
    [
        "p0_01_footer_only_no_pic",
        "p0_01_both_plus_pic_and_footer",
        "p0_01_cross_message_pic_footer_split",
        "p0_02_legacy_last_motion_seq_neutral_reject",
        "p1_01_dropped_consume_seq_fields",
        "p1_02_missing_snap_hard_epoch",
    ],
)
def test_w73_r1_astra_security_closures(r1_case: str) -> None:
    """Wave-7.3 R1 P0-01/P0-02/P1-01/P1-02: Strict fail-closed regression coverage for all 4 Astra R1 findings."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=5,
            last_motion_outcome_seq=0,
        )
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.86, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.91, "cand_1": 0.09}, confidence=0.91))
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)

        # Default valid host-verified snapshot
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=5,
            last_motion_outcome_seq=5,
        )
        msgs = _turn2_messages(tool_output="[picture attached: right_wrist]\n— step 14 of 520 · reply 4 of 40")

        if r1_case == "p0_01_footer_only_no_pic":
            msgs = _turn2_messages(tool_output="— step 14 of 520 · reply 4 of 40")
        elif r1_case == "p0_01_both_plus_pic_and_footer":
            msgs = _turn2_messages(
                tool_output="Both: 14 steps together\n[picture attached: right_wrist]\n— step 14 of 520 · reply 4 of 40"
            )
        elif r1_case == "p0_01_cross_message_pic_footer_split":
            msgs = [
                {"role": "system", "content": "You control a robot arm."},
                {"role": "user", "content": "Complete the manipulation task."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto((0.50, 0.10, 0.20))"})},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "[picture attached: right_wrist]"},
                {"role": "tool", "tool_call_id": "call_2", "content": "— step 14 of 520 · reply 4 of 40"},
                {"role": "user", "content": "Fresh post-motion observation attached."},
            ]
        elif r1_case == "p0_02_legacy_last_motion_seq_neutral_reject":
            # Uses legacy `last_motion_seq` alias WITHOUT exact `last_motion_outcome_seq` -> MUST NOT authorize neutral-only!
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, hard_epoch=1, turn_seq=1, motion_seq=5, last_motion_seq=5,
                tcp_xyz=(0.505, 0.100, 0.200), holding=False, active_code="robot.goto((0.50, 0.10, 0.20))",
                active_actions=(), is_in_motion=False, last_motion_reached=True, last_motion_blocked=False,
                progress_ledger=None,
            )
        elif r1_case == "p1_01_dropped_consume_seq_fields":
            # Drops all 4 sequence/outcome attrs on consume while handle.motion_seq==5 -> MUST fail closed!
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, hard_epoch=1, turn_seq=1,
                tcp_xyz=(0.505, 0.100, 0.200), holding=False, active_code="robot.goto((0.50, 0.10, 0.20))",
                active_actions=(), is_in_motion=False, blocked=False, reached=True, progress_ledger=None,
            )
            msgs = _turn2_messages(
                tool_output="Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n— step 14 of 520 · reply 4 of 40"
            )
        elif r1_case == "p1_02_missing_snap_hard_epoch":
            # Consume snapshot omits `hard_epoch` -> MUST fail closed with `consume_epoch_or_turn_mismatch`!
            snap_holder["snap"] = SimpleNamespace(
                obs_epoch=5, turn_seq=1, motion_seq=5, last_motion_outcome_seq=5,
                tcp_xyz=(0.505, 0.100, 0.200), holding=False, active_code="robot.goto((0.50, 0.10, 0.20))",
                active_actions=(), is_in_motion=False, last_motion_reached=True, last_motion_blocked=False,
                progress_ledger=None,
            )
            msgs = _turn2_messages(
                tool_output="Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n— step 14 of 520 · reply 4 of 40"
            )

        rep = gw.ask(msgs, tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.86" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
    finally:
        gw.close()


def test_w73_r1_p1_02_non_callable_latest_snapshot_fails_closed() -> None:
    """Wave-7.3 R1 P1-02: `_read_cag_epoch_and_motion_seq()` MUST fail closed if `sched.latest_snapshot` is not callable."""
    bad_cag = SimpleNamespace(
        enabled=True,
        scheduler=SimpleNamespace(hard_epoch=1, motion_seq=3),  # No latest_snapshot() -> MUST return None!
    )
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        early_live_s2_enabled=True,
        cag_engine=bad_cag,
        stream=False,
    )
    try:
        assert gw._read_cag_epoch_and_motion_seq() is None
    finally:
        gw.close()


def test_w73_r2_p1_01_cag_disabled_mid_flight_rejects_motion_seq_handle() -> None:
    """Wave-7.3 R2 P1-01: Launch with `hard_epoch=0, motion_seq=7`, disable CAG before consume -> MUST fail closed with `consume_outcome_seq`."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            hard_epoch=0,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=7,
            last_motion_outcome_seq=0,
        )
    }
    cag = _SnapBackedCAG(snap_holder)

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.85, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.92, "cand_1": 0.08}, confidence=0.92))
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False, "blocked": False, "reached": True}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=cag,
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)

        # Disable CAG mid-flight while hard_epoch=0 matches non-CAG fallback 0!
        cag.enabled = False
        rep = gw.ask(
            _turn2_messages(
                tool_output="Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±2 mm 0°  14 steps  [506 steps left]\n— step 14 of 520 · reply 4 of 40"
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.85" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["early_live_s2_reject_hist"].get("consume_outcome_seq", 0) == 1
    finally:
        gw.close()


def test_w732_dual_arm_left_launch_commits_when_post_tcp_aliases_right() -> None:
    """Wave-7.3.2: Dual-arm left-arm launch (`tcp_xyz=left_pos`, `arms_tcp={left, right}` 45cm apart)
    with consume `post_tcp=right_pos` and `left` within +3cm MUST commit `early_live_s2_hits == 1`."""
    left_launch = (-0.225, -0.100, 0.950)
    right_launch = (0.225, -0.100, 0.950)  # 45cm from left_launch
    left_post = (-0.225, -0.070, 0.950)  # +3cm (< 6cm)
    right_post = (0.225, -0.100, 0.950)

    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=left_launch,
            arms_tcp={"left": left_launch, "right": right_launch},
            holding=False,
            arms_holding={"left": False, "right": False},
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=5,
            last_motion_outcome_seq=0,
        )
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((-0.225, -0.070, 0.860), arm='left')"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.300, -0.200, 0.950), arm='right')"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.93, "cand_1": 0.07}, confidence=0.93))

    def _state_reader() -> Dict[str, Any]:
        # Mirror `_build_session_state_reader`: scalar `tcp_xyz` consistently aliases `right` arm on dual-arm
        return {
            "tcp_xyz": right_post,
            "arms_tcp": {"left": left_post, "right": right_post},
            "holding": False,
            "arms_holding": {"left": False, "right": False},
        }

    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=_state_reader,
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={
                    "tcp_xyz": left_launch,
                    "arms_tcp": {"left": left_launch, "right": right_launch},
                    "holding": False,
                    "arms_holding": {"left": False, "right": False},
                },
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=left_post,
            arms_tcp={"left": left_post, "right": right_post},
            holding=False,
            arms_holding={"left": False, "right": False},
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=5,
            last_motion_outcome_seq=5,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move left: at (-0.225, -0.070, 0.950) pitch 60 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                ),
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.86" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
        assert tel["early_live_s2_reject_hist"] == {}
    finally:
        gw.close()


@pytest.mark.parametrize(
    "case_name,expected_key",
    [
        ("left_drifts_gt_6cm", "consume_drift"),
        ("right_drifts_gt_6cm", "consume_drift"),
        ("post_omits_left_arm", "consume_drift"),
        ("post_omits_all_arms", "consume_drift"),
        ("scalar_tcp_uncovered_drifts", "consume_drift"),
        ("precommit_left_arm_drifts", "consume_precommit_drift"),
        ("precommit_cross_arm_scalar_flip", "consume_precommit_drift"),
    ],
)
def test_w732_dual_arm_drift_and_missing_arm_fail_closed(case_name: str, expected_key: str) -> None:
    """Wave-7.3.2: Dual-arm drift >6cm on either arm, missing arm in post_arms_tcp, uncovered scalar tcp_xyz,
    pre-commit per-arm drift, or pre-commit cross-arm scalar flip MUST fail closed."""
    left_launch = (-0.225, -0.100, 0.950)
    right_launch = (0.225, -0.100, 0.950)
    launch_scalar = (0.000, -0.100, 0.950) if case_name == "scalar_tcp_uncovered_drifts" else left_launch

    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=launch_scalar,
            arms_tcp={"left": left_launch, "right": right_launch},
            holding=False,
            arms_holding={"left": False, "right": False},
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=6,
            last_motion_outcome_seq=0,
        )
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((-0.225, -0.070, 0.860), arm='left')"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.300, -0.200, 0.950), arm='right')"))

    s1_shifted = [False]

    def _on_s1_call() -> None:
        if case_name in ("precommit_left_arm_drifts", "precommit_cross_arm_scalar_flip"):
            s1_shifted[0] = True

    s1 = _FakeS1Client(
        verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.92, "cand_1": 0.08}, confidence=0.92),
        on_call=_on_s1_call,
    )

    def _state_reader() -> Dict[str, Any]:
        scalar_out = right_launch
        if case_name == "left_drifts_gt_6cm":
            at = {"left": (-0.225, -0.025, 0.950), "right": right_launch}  # +7.5cm on left
        elif case_name == "right_drifts_gt_6cm":
            at = {"left": left_launch, "right": (0.225, -0.025, 0.950)}  # +7.5cm on right
        elif case_name == "post_omits_left_arm":
            at = {"right": right_launch}
        elif case_name == "post_omits_all_arms":
            at = {}
        elif case_name == "precommit_left_arm_drifts":
            # Post-drain: left is -0.145 (-4.5cm from launch); during S1 -> pre-commit: +4.5cm from launch -> 9cm from post_at!
            left_now = (-0.225, -0.055, 0.950) if s1_shifted[0] else (-0.225, -0.145, 0.950)
            at = {"left": left_now, "right": right_launch}
        elif case_name == "precommit_cross_arm_scalar_flip":
            # Stationary arms, but scalar `post_tcp` (right) flips to `final_tcp` (left) 45cm away -> MUST reject!
            at = {"left": left_launch, "right": right_launch}
            scalar_out = left_launch if s1_shifted[0] else right_launch
        else:
            # scalar_tcp_uncovered_drifts: arms stayed static, but uncovered launch_scalar (0.0) vs post_tcp (right=0.225) is 22.5cm!
            at = {"left": left_launch, "right": right_launch}
        return {
            "tcp_xyz": scalar_out,
            "arms_tcp": at,
            "holding": False,
            "arms_holding": {"left": False, "right": False},
        }

    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=_state_reader,
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={
                    "tcp_xyz": launch_scalar,
                    "arms_tcp": {"left": left_launch, "right": right_launch},
                    "holding": False,
                    "arms_holding": {"left": False, "right": False},
                },
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=right_launch,
            arms_tcp={"left": left_launch, "right": right_launch},
            holding=False,
            arms_holding={"left": False, "right": False},
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=6,
            last_motion_outcome_seq=6,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move left: at (-0.225, -0.070, 0.950) pitch 60 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                ),
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.3" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["early_live_s2_reject_hist"].get(expected_key, 0) == 1
    finally:
        gw.close()


@pytest.mark.parametrize(
    "case_mode",
    ["no_launch_arms", "far_launch_arm", "same_origin_arm_within_6cm"],
)
def test_w732_r2_p1_01_precommit_uncovered_scalar_drift_fails_closed(case_mode: str) -> None:
    """Wave-7.3.2 R2/R3 P1-01: Astra counterexamples — even when `post_at == final_at` is non-empty
    (including the R2 exact-origin case where all 3 arm maps equal `launch_tcp = (0,0,0)` so both
    `post_tcp=(+0.05,0,0)` and `final_tcp=(-0.05,0,0)` are within 6cm of the arm!), a 10cm scalar drift
    that is NOT an exact arm-copy alias (`<= 1e-4m`) MUST fail closed with `consume_precommit_drift`."""
    launch_tcp = (0.00, 0.00, 0.20)
    arm_pt = launch_tcp if case_mode == "same_origin_arm_within_6cm" else (1.00, 0.00, 0.20)
    launch_at = {} if case_mode == "no_launch_arms" else {"right": arm_pt}
    launch_ah = {} if case_mode == "no_launch_arms" else {"right": False}

    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=launch_tcp,
            arms_tcp=launch_at,
            holding=False,
            arms_holding=launch_ah,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=9,
            last_motion_outcome_seq=0,
        )
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.10, 0.25))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.88, 0.20, 0.30))"))

    s1_called = [False]
    s1 = _FakeS1Client(
        verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.92, "cand_1": 0.08}, confidence=0.92),
        on_call=lambda: s1_called.__setitem__(0, True),
    )

    def _state_reader() -> Dict[str, Any]:
        # Both +0.05 and -0.05 are within 0.06m of launch_tcp (0.00), so `_validate_fresh_now()` passes,
        # while `post_at == final_at == {'right': arm_pt}` stays stationary — yet scalar drifted 0.10m!
        cur_scalar = (-0.05, 0.00, 0.20) if s1_called[0] else (0.05, 0.00, 0.20)
        return {
            "tcp_xyz": cur_scalar,
            "arms_tcp": {"right": arm_pt},
            "holding": False,
            "arms_holding": {"right": False},
        }

    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=_state_reader,
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={
                    "tcp_xyz": launch_tcp,
                    "arms_tcp": launch_at,
                    "holding": False,
                    "arms_holding": launch_ah,
                },
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=launch_tcp,
            arms_tcp={"right": arm_pt},
            holding=False,
            arms_holding={"right": False},
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=9,
            last_motion_outcome_seq=9,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.050, 0.000, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.88" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["early_live_s2_reject_hist"].get("consume_precommit_drift", 0) == 1
    finally:
        gw.close()


def test_w74_drain_default_and_slow_2racer_thinking_commits() -> None:
    """Wave-7.4: Default `early_live_s2_drain_s=10.0` (clamped `[0.0, 15.0]`) allows slow 2.2s Thinking racers
    (> old 1.2s drain) to commit `early_live_s2_hits == 1` with honest pre-consume overlap `wall_saved_s`."""
    gw_def = AgenticRtcGateway("http://127.0.0.1:18400/v1", "EMPTY", "SenseNova-RoboRSI-27B", stream=False)
    gw_hi = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1", "EMPTY", "SenseNova-RoboRSI-27B", early_live_s2_drain_s=25.0, stream=False
    )
    gw_lo = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1", "EMPTY", "SenseNova-RoboRSI-27B", early_live_s2_drain_s=-3.0, stream=False
    )
    try:
        assert gw_def._early_live_s2_drain_s == 10.0
        assert gw_hi._early_live_s2_drain_s == 20.0
        assert gw_lo._early_live_s2_drain_s == 0.0
    finally:
        gw_def.close()
        gw_hi.close()
        gw_lo.close()

    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=11,
            last_motion_outcome_seq=0,
        )
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            await asyncio.sleep(2.2)  # > old 1.2s drain, well within new 10.0s default drain!
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.56, 0.12, 0.24))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.91, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.94, "cand_1": 0.06}, confidence=0.94))
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.15)  # Honest pre-consume headstart ~0.15s
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=11,
            last_motion_outcome_seq=11,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 20.0,
        )
        assert "0.56" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
        assert tel["early_live_s2_reject_hist"] == {}
        # Honest overlap: ~0.15s headstart saved, NOT inflated by the 2.0s+ serial drain!
        assert 0.05 <= tel["early_live_s2_wall_saved_s"] < 1.0
    finally:
        gw.close()


def test_w74_k3_two_of_three_action_early_return_cancels_straggler() -> None:
    """Wave-7.4: With `early_live_s2_k=3`, 2 fast action racers + 1 slow 10s straggler MUST return immediately
    upon the 2nd action candidate (< 1.5s), cancel the straggler cleanly, and commit `early_live_s2_hits == 1`."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=12,
            last_motion_outcome_seq=0,
        )
    }
    req_counter = [0]
    straggler_cancelled = [False]

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            idx = req_counter[0]
            req_counter[0] += 1
            if idx == 2:
                try:
                    await asyncio.sleep(10.0)
                except asyncio.CancelledError:
                    straggler_cancelled[0] = True
                    raise
                return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.77, 0.12, 0.24))"))
            await asyncio.sleep(0.05)
            return httpx.Response(200, json=_make_tool_response_json(f"robot.goto((0.5{idx + 6}, 0.12, 0.24))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.91, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.92, "cand_1": 0.08}, confidence=0.92))
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=3,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        t0 = time.monotonic()
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.05)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=12,
            last_motion_outcome_seq=12,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 20.0,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5, f"Expected immediate 2-of-3 early return without waiting 10s straggler, got {elapsed:.2f}s"
        assert straggler_cancelled[0] is True
        assert "0.56" in json.dumps(rep.calls) or "0.57" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
    finally:
        gw.close()


def test_w74_drain_expiry_with_lt2_actions_fails_closed() -> None:
    """Wave-7.4: If `drain_s` expires with < 2 finished action candidates, MUST fail closed with `consume_insufficient_cands`."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=13,
            last_motion_outcome_seq=0,
        )
    }
    req_counter = [0]

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            await asyncio.sleep(5.0)  # Exceeds 0.35s drain -> 0 cands ready!
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.57, 0.12, 0.24))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.91, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.92, "cand_1": 0.08}, confidence=0.92))
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        early_live_s2_drain_s=0.35,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        t0 = time.monotonic()
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.05)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=13,
            last_motion_outcome_seq=13,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert (time.monotonic() - t0) < 2.0
        assert "0.91" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["early_live_s2_reject_hist"].get("consume_insufficient_cands", 0) == 1
    finally:
        gw.close()


@pytest.mark.parametrize(
    "mutation,expected_key",
    [
        ("tcp_drift", "consume_drift"),
        ("holding_flip", "consume_holding"),
        ("hard_epoch_bump", "consume_epoch_or_turn_mismatch"),
    ],
)
def test_w74_state_mutation_during_drain_fails_closed(mutation: str, expected_key: str) -> None:
    """Wave-7.4: Any post-drain TCP drift (>6cm), holding flip, or hard_epoch bump occurring during drain
    MUST still fail closed on post-drain revalidation with the exact reject reason."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            hard_epoch=0,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=14,
            last_motion_outcome_seq=0,
        )
    }
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    mutated = [False]

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            await asyncio.sleep(0.25)
            if not mutated[0]:
                mutated[0] = True
                if mutation == "tcp_drift":
                    post_state["tcp_xyz"] = (0.59, 0.10, 0.20)  # +9cm drift during drain!
                elif mutation == "holding_flip":
                    post_state["holding"] = True
                elif mutation == "hard_epoch_bump":
                    snap_holder["snap"] = _make_live_obs_snap_like(
                        hard_epoch=1,
                        active_code="robot.goto((0.50, 0.10, 0.20))",
                        tcp_xyz=(0.505, 0.100, 0.200),
                        holding=False,
                        is_in_motion=False,
                        last_motion_reached=True,
                        last_motion_blocked=False,
                        motion_seq=14,
                        last_motion_outcome_seq=14,
                    )
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.56, 0.12, 0.24))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.91, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.92, "cand_1": 0.08}, confidence=0.92))
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.05)
        snap_holder["snap"] = _make_live_obs_snap_like(
            hard_epoch=0,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=14,
            last_motion_outcome_seq=14,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 15.0,
        )
        assert "0.91" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["early_live_s2_reject_hist"].get(expected_key, 0) == 1
    finally:
        gw.close()


@pytest.mark.parametrize(
    "case_name,tool_out,allow_neutral,expected",
    [
        # Positive benign kinematic note cases on reached `Move: at (...)`
        (
            "closest_reachable_pose_with_tilt",
            "Move left: at (-0.279, 0.037, 0.873) pitch 86 yaw 43 roll 0  ±4 mm 4°  16 steps (line)  [1022 steps left]\n"
            "  note: exact pose out of reach; going to the closest reachable pose (4 mm, 4° off); it tilts what it holds by 4°\n"
            "— step 178 of 1200 · reply 12 of 80",
            False,
            True,
        ),
        (
            "closest_reachable_pose_no_tilt",
            "Move left: at (-0.538, -0.101, 1.146) pitch 41 yaw 3 roll 2  ±5 mm 4°  11 steps (line)  [567 steps left]\n"
            "  note: exact pose out of reach; going to the closest reachable pose (5 mm, 4° off)\n"
            "— step 633 of 1200 · reply 22 of 80",
            False,
            True,
        ),
        (
            "kept_fingers_heading",
            "Move left: at (-0.094, -0.240, 0.788) pitch 90 yaw 157 roll 0  ±1 mm 0°  4 steps (line)  [831 steps left]\n"
            "  note: kept the fingers' heading, yaw 157: yaw -23 names the same grasp half a turn round, and turning there would take what it holds half a turn round (with roll=0 too, it turns)\n"
            "— step 369 of 1200 · reply 19 of 80",
            False,
            True,
        ),
        (
            "fingers_turned_half_turn_plus_pic",
            "Move right: at (0.247, -0.132, 0.940) pitch 90 yaw 180 roll 0  ±0 mm 0°  12 steps (line)  [168 steps left]\n"
            "  note: fingers turned half a turn (the same grasp for an empty gripper), so the wrist camera sees upside down: pass yaw=180 from now on - once the gripper closes, yaw=0 is taken as yaw=180 (with roll=0 too, it turns the wrist half a turn)\n"
            "[picture attached: right_wrist]\n"
            "— step 532 of 700 · reply 30 of 80",
            False,
            True,
        ),
        # Positive read-only `robot.state()` + plain pic + `, side by side`
        (
            "move_plus_robot_state_plus_tile_pic",
            "Move: at (0.503, 0.346, 0.232) pitch 89 yaw 39 roll 0  ±3 mm 1°  40 steps  [480 steps left]\n"
            "step 40 of 520 (480 left)\n"
            "arm: grasp point (0.503, 0.346, 0.232) pitch 89 yaw 39 roll 0  gripper open 1.00  (34 cm / 39° from home)\n"
            "[picture attached: agentview, wrist, side by side]\n"
            "— step 40 of 520 · reply 2 of 40",
            False,
            True,
        ),
        (
            "host_verified_state_plus_plain_pic",
            "left: grasp point (-0.075, -0.221, 0.939) pitch 90 yaw 133 roll 0  gripper closed, holding  (23 cm / 147° from home)\n"
            "[picture attached: left_wrist]\n"
            "— step 239 of 1200 · reply 26 of 80",
            True,
            True,
        ),
        (
            "host_verified_side_by_side_plain",
            "[picture attached: head, left_wrist, right_wrist, side by side]\n"
            "— step 88 of 1200 · reply 9 of 80",
            True,
            True,
        ),
        (
            "host_verified_state_only_with_pos_footer",
            "step 40 of 520 (480 left)\n"
            "left: grasp point (-0.075, -0.221, 0.939) pitch 90 yaw 133 roll 0  gripper closed, holding  (23 cm / 147° from home)\n"
            "— step 40 of 520 · reply 4 of 40",
            True,
            True,
        ),
        # Strict NEGATIVE fail-closed cases!
        (
            "grid_pic_stays_strictly_rejected",
            "left: grasp point (-0.075, -0.221, 0.939) pitch 90 yaw 133 roll 0  gripper closed, holding  (23 cm / 147° from home)\n"
            "[picture attached: left_wrist (grid)]\n"
            "— step 239 of 1200 · reply 26 of 80",
            True,
            False,
        ),
        (
            "state_plus_plain_pic_without_host_verification_rejected",
            "left: grasp point (-0.075, -0.221, 0.939) pitch 90 yaw 133 roll 0  gripper closed, holding  (23 cm / 147° from home)\n"
            "[picture attached: left_wrist]\n"
            "— step 239 of 1200 · reply 26 of 80",
            False,
            False,
        ),
        (
            "arbitrary_print_string_rejected_even_host_verified",
            "left cleared\n"
            "— step 573 of 1200 · reply 48 of 80",
            True,
            False,
        ),
        (
            "shifted_in_fingers_note_rejected",
            "Move left: at (-0.094, -0.240, 0.788) pitch 90 yaw 157 roll 0  ±1 mm 0°  4 steps (line)  [831 steps left]\n"
            "  note: kept the fingers' heading, yaw 157: yaw -23 names the same grasp half a turn round, and turning there would take what it holds half a turn round (with roll=0 too, it turns)\n"
            "  note: what it holds has shifted in the fingers (grip 5.3 cm wide)\n"
            "— step 369 of 1200 · reply 19 of 80",
            True,
            False,
        ),
        (
            "short_of_target_with_closest_pose_note_rejected",
            "Move right: short of target — at (0.255, -0.158, 1.014) pitch 83 yaw 0 roll 0, 6 mm / 7° from (0.255, -0.158, 1.020) pitch 90 yaw 0 roll 0  15 steps  [650 steps left]\n"
            "  note: exact pose out of reach; going to the closest reachable pose (6 mm, 7° off)\n"
            "[picture attached: head, left_wrist, right_wrist, side by side]\n"
            "— step 50 of 700 · reply 8 of 80",
            True,
            False,
        ),
        (
            "blocked_move_rejected",
            "Move: BLOCKED - at (0.383, -0.107, 0.238) pitch 90 yaw 0 roll 0, 47 mm / 0° from (0.370, -0.095, 0.195) pitch 90 yaw 0 roll 0  22 steps  [284 steps left]\n"
            "  note: the hand stopped behind its plan: it is pressing on something - look before going on\n"
            "[picture attached: agentview, wrist, side by side]",
            True,
            False,
        ),
        (
            "dropped_and_slipped_rejected",
            "Traceback (cell lines):\n"
            "  line 1: robot.goto('right',(0.0,-0.24,1.04),pitch=60,yaw=0,grip='open')\n"
            "Dropped: Move right: BLOCKED — at (0.009, -0.262, 0.959) pitch 61 yaw 2 roll -11\n"
            "  note: stopped after 25 of 28 actions: what the left arm held slipped out",
            True,
            False,
        ),
        (
            "slipped_pitch_warning_note_rejected",
            "Move left: at (-0.094, -0.240, 0.788) pitch 20 yaw 0 roll 0  ±1 mm 0°  4 steps (line)  [831 steps left]\n"
            "  note: holding at pitch 20: held things slipped 1 time in 3 at pitch 15-30 - tilt this low only right over the target",
            True,
            False,
        ),
        (
            "kinematic_note_without_preceding_move_rejected",
            "Grip left: open 1.00 (gap ~8.9 cm)  5 steps  [864 steps left]\n"
            "  note: exact pose out of reach; going to the closest reachable pose (4 mm, 4° off)",
            True,
            False,
        ),
        (
            "state_blocked_gripper_rejected",
            "left: grasp point (-0.075, -0.221, 0.939) pitch 90 yaw 133 roll 0  gripper closed, but the fingers stayed about fully open (blocked?)  (23 cm / 147° from home)\n"
            "[picture attached: left_wrist (grid)]\n"
            "— step 239 of 1200 · reply 26 of 80",
            True,
            False,
        ),
        (
            "pic_with_marks_overlay_rejected",
            "[picture attached: left_wrist (grid, marks)]\n"
            "— step 239 of 1200 · reply 26 of 80",
            True,
            False,
        ),
        (
            "pic_bare_side_by_side_without_cam_rejected",
            "[picture attached: side by side]\n"
            "— step 239 of 1200 · reply 26 of 80",
            True,
            False,
        ),
        # Wave-7.5A R2 P1-1: Unbounded IK deviation in closest-reachable-pose note MUST fail closed!
        (
            "closest_pose_excessive_mm_500_rejected",
            "Move left: at (-0.279, 0.037, 0.873) pitch 86 yaw 43 roll 0  ±4 mm 4°  16 steps (line)  [1022 steps left]\n"
            "  note: exact pose out of reach; going to the closest reachable pose (500 mm, 4° off)\n"
            "— step 178 of 1200 · reply 12 of 80",
            True,
            False,
        ),
        (
            "closest_pose_excessive_deg_45_rejected",
            "Move left: at (-0.279, 0.037, 0.873) pitch 86 yaw 43 roll 0  ±4 mm 4°  16 steps (line)  [1022 steps left]\n"
            "  note: exact pose out of reach; going to the closest reachable pose (5 mm, 45° off)\n"
            "— step 178 of 1200 · reply 12 of 80",
            True,
            False,
        ),
        # Wave-7.5A R2 P1-2: Contradictory holding between Move and robot.state() MUST fail closed!
        (
            "contradictory_move_holding_true_vs_state_open_rejected",
            "Move left: at (0,0,0) reached=True blocked=False holding=True\n"
            "left: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)",
            True,
            False,
        ),
        (
            "contradictory_state_holding_vs_move_open_rejected",
            "left: grasp point (0,0,0) pitch 0 yaw 0 roll 0  gripper closed, holding  (home)\n"
            "Move left: at (0,0,0) reached=True blocked=False holding=False",
            True,
            False,
        ),
        (
            "contradictory_moveresult_holding_true_vs_state_open_rejected",
            "MoveResult(reached=True, blocked=False, arm='left', holding=True)\n"
            "left: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)",
            True,
            False,
        ),
        (
            "legitimate_grip_open_transition_then_state_open_allowed",
            "Move left: at (0,0,0) reached=True blocked=False holding=True\n"
            "Grip left: open 1.00 (gap ~8.9 cm)  5 steps  [864 steps left]\n"
            "left: grasp point (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1.00  (home)",
            False,
            True,
        ),
        # Wave-7.5A R3 P1-2: Unnamed Move holding=True contradicted by named arms all open -> MUST fail closed!
        (
            "unnamed_move_holding_true_vs_named_arms_both_open_rejected",
            "Move: at (0,0,0) reached=True blocked=False holding=True\n"
            "left: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)\n"
            "right: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)",
            True,
            False,
        ),
        # Wave-7.5A R4 P1-2: Trailing Grip MUST NOT erase prior pre-grip unnamed-vs-named contradiction!
        (
            "pre_grip_unnamed_vs_named_contradiction_not_erased_by_grip_rejected",
            "Move: at (0,0,0) reached=True blocked=False holding=True\n"
            "left: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)\n"
            "right: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)\n"
            "Grip left: opened",
            True,
            False,
        ),
        (
            "unnamed_move_holding_true_with_one_named_arm_holding_allowed",
            "Move: at (0,0,0) reached=True blocked=False holding=True\n"
            "left: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)\n"
            "right: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper closed, holding  (home)",
            False,
            True,
        ),
    ],
)
def test_w75a_tool_completion_allowlist_and_fail_closed(
    case_name: str, tool_out: str, allow_neutral: bool, expected: bool
) -> None:
    """Wave-7.5A: Benign anchored kinematic notes, plain/side-by-side pics, and read-only `robot.state()` pass cleanly,
    while `(grid)`, BLOCKED/short/Dropped/slipped/shifted/Traceback/arbitrary print/out-of-order notes ALWAYS fail closed."""
    gw = AgenticRtcGateway("http://127.0.0.1:18400/v1", "EMPTY", "SenseNova-RoboRSI-27B", stream=False)
    try:
        msgs = _turn2_messages(tool_output=tool_out)
        assert (
            gw._has_positive_post_motion_tool_completion(msgs, allow_host_verified_neutral_only=allow_neutral)
            is expected
        ), f"case {case_name} mismatch"
    finally:
        gw.close()


def test_w75a_r3_p1_2_cross_message_holding_contradiction_rejected() -> None:
    """Wave-7.5A R3 P1-2: Holding contradiction split across two trailing tool messages in the same turn MUST fail closed,
    while a chronological Grip transition across messages passes cleanly."""
    gw = AgenticRtcGateway("http://127.0.0.1:18400/v1", "EMPTY", "SenseNova-RoboRSI-27B", stream=False)
    try:
        base = _turn2_messages()[:-2]  # up through assistant tool_call
        # Contradiction across msg #1 -> msg #2 -> MUST reject!
        msgs_bad = base + [
            {"role": "tool", "tool_call_id": "call_1", "content": "Move left: at (0,0,0) reached=True blocked=False holding=True"},
            {"role": "tool", "tool_call_id": "call_2", "content": "left: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)"},
        ]
        assert gw._has_positive_post_motion_tool_completion(msgs_bad, allow_host_verified_neutral_only=True) is False

        # Contradiction across full-JSON msg #1 -> state msg #2 -> MUST reject!
        msgs_bad_json = base + [
            {"role": "tool", "tool_call_id": "call_1", "content": '{"reached": true, "blocked": false, "arm": "left", "holding": true}'},
            {"role": "tool", "tool_call_id": "call_2", "content": "left: TCP (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1  (home)"},
        ]
        assert gw._has_positive_post_motion_tool_completion(msgs_bad_json, allow_host_verified_neutral_only=True) is False

        # Legitimate chronological transition across msg #1 (Move + Grip open) -> msg #2 (state open) -> MUST pass!
        msgs_ok = base + [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": (
                    "Move left: at (0,0,0) reached=True blocked=False holding=True\n"
                    "Grip left: open 1.00 (gap ~8.9 cm)  5 steps  [864 steps left]"
                ),
            },
            {"role": "tool", "tool_call_id": "call_2", "content": "left: grasp point (0,0,0) pitch 0 yaw 0 roll 0  gripper open 1.00  (home)"},
        ]
        assert gw._has_positive_post_motion_tool_completion(msgs_ok, allow_host_verified_neutral_only=False) is True
    finally:
        gw.close()


def test_w76_fast_low_default_off_vs_opt_in_and_drain_20s_clamp() -> None:
    """Wave-7.6: `early_live_s2_fast_low` defaults False (0 drift), opt-in True disables thinking on slot 0 (`low`) ONLY,
    and `early_live_s2_drain_s` clamps strictly to `[0.0, 20.0]` with `10.0` default."""
    gw_def = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        multi_effort_enabled=True,
        bok_low_enable_thinking=True,
        stream=False,
    )
    gw_fast = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        multi_effort_enabled=True,
        bok_low_enable_thinking=True,
        early_live_s2_fast_low=True,
        early_live_s2_drain_s=30.0,
        stream=False,
    )
    try:
        assert gw_def._early_live_s2_fast_low is False
        assert gw_def.telemetry()["early_live_s2_fast_low"] is False
        assert gw_def._early_live_s2_drain_s == 10.0
        assert gw_fast._early_live_s2_fast_low is True
        assert gw_fast.telemetry()["early_live_s2_fast_low"] is True
        assert gw_fast._early_live_s2_drain_s == 20.0

        base_body = {"model": "SenseNova-RoboRSI-27B", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8192}
        # Default FAST_LOW=0: slot 0 stays Thinking
        pl0_def, eff0_def, tier0_def, _ = gw_def._build_racer_payload_with_meta(base_body, 0, 3)
        b0_def = json.loads(pl0_def.decode("utf-8"))
        assert tier0_def == "low" and eff0_def == "low"
        assert b0_def["chat_template_kwargs"]["enable_thinking"] is True

        # Opt-in FAST_LOW=1: slot 0 (`low`) disables thinking; slots 1 (`medium`) & 2 (`high`) stay full Thinking!
        pl0_f, eff0_f, tier0_f, _ = gw_fast._build_racer_payload_with_meta(
            base_body, 0, 3, low_enable_thinking_override=False
        )
        pl1_f, eff1_f, tier1_f, _ = gw_fast._build_racer_payload_with_meta(
            base_body, 1, 3, low_enable_thinking_override=False
        )
        pl2_f, eff2_f, tier2_f, _ = gw_fast._build_racer_payload_with_meta(
            base_body, 2, 3, low_enable_thinking_override=False
        )
        b0_f, b1_f, b2_f = (json.loads(p.decode("utf-8")) for p in (pl0_f, pl1_f, pl2_f))
        assert tier0_f == "low" and b0_f["chat_template_kwargs"]["enable_thinking"] is False
        assert "reasoning_effort" not in b0_f
        assert tier1_f == "medium" and eff1_f == "medium" and b1_f["chat_template_kwargs"]["enable_thinking"] is True
        assert tier2_f == "high" and eff2_f == "xhigh" and b2_f["chat_template_kwargs"]["enable_thinking"] is True
    finally:
        gw_def.close()
        gw_fast.close()


@pytest.mark.parametrize(
    "fast_tier,expected_live_tiers",
    [
        ("low", {"medium", "high"}),
        ("medium", {"low", "high"}),
    ],
)
def test_w76_partial_1cand_headstart_merge_preserves_tier_diversity_and_cancels_stragglers(
    fast_tier: str, expected_live_tiers: set[str]
) -> None:
    """Wave-7.6: When drain expires with 1 verified safe action cand in `handle.ready_cands`,
    MUST harvest it (NEVER discard, NEVER commit raw), cancel remaining slow Early-S2 stragglers cleanly,
    launch ONLY the `K-1` missing live BoK tiers, and pass the merged pool to live Visual S1!"""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=21,
            last_motion_outcome_seq=0,
        )
    }
    early_payloads: List[Dict[str, Any]] = []
    live_payloads: List[Dict[str, Any]] = []
    stragglers_cancelled = [0]

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            early_payloads.append(body)
            ctk = body.get("chat_template_kwargs") or {}
            eff = body.get("reasoning_effort")
            is_low = ctk.get("enable_thinking") is False or eff == "low"
            is_med = eff == "medium"
            if (fast_tier == "low" and is_low) or (fast_tier == "medium" and is_med):
                await asyncio.sleep(0.03)
                return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.58, 0.14, 0.26))"))
            try:
                await asyncio.sleep(10.0)  # Exceeds 0.35s drain -> must be cancelled cleanly!
            except asyncio.CancelledError:
                stragglers_cancelled[0] += 1
                raise
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.77, 0.14, 0.26))"))
        live_payloads.append(body)
        await asyncio.sleep(0.02)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.92, 0.20, 0.30))"))

    class _PickHeadStartS1(_FakeS1Client):
        async def select_best_idle(self, task_desc, candidates, **kwargs):
            self.calls.append({"task": task_desc, "candidates": list(candidates), **kwargs})
            hs_id = next((c["candidate_id"] for c in candidates if "0.58" in str(c.get("code", ""))), "cand_0")
            probs = {c["candidate_id"]: (0.91 if c["candidate_id"] == hs_id else 0.04) for c in candidates}
            return SelectionVerdict(choice=hs_id, probs=probs, confidence=0.91)

    s1 = _PickHeadStartS1()
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        multi_effort_enabled=True,
        bok_low_enable_thinking=True,
        early_live_s2_enabled=True,
        early_live_s2_k=3,
        early_live_s2_drain_s=0.35,
        early_live_s2_fast_low=True,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        t0 = time.monotonic()
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=21,
            last_motion_outcome_seq=21,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 15.0,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 2.5, f"Expected prompt head-start merge without waiting 10s stragglers, got {elapsed:.2f}s"
        # Wait briefly for background worker cancellation to settle
        time.sleep(0.10)
        assert stragglers_cancelled[0] == 2, f"Expected both slow stragglers cancelled, got {stragglers_cancelled[0]}"

        # Verify FAST_LOW=1 shaped Early-S2 slot 0 cleanly (enable_thinking=False)
        assert len(early_payloads) == 3
        assert any(
            (p.get("chat_template_kwargs") or {}).get("enable_thinking") is False and "reasoning_effort" not in p
            for p in early_payloads
        )

        # Verify live BoK launched ONLY K-1=2 fresh racers covering the exact missing tiers!
        assert len(live_payloads) == 2
        got_live_tiers = {
            ("high" if p.get("reasoning_effort") == "xhigh" else str(p.get("reasoning_effort") or "low"))
            for p in live_payloads
        }
        assert got_live_tiers == expected_live_tiers

        # Verify Visual S1 judged the merged pool (>= 2 candidates incl. the head-start cand!)
        assert len(s1.calls) == 1
        s1_codes = [c.get("code", "") for c in s1.calls[0]["candidates"]]
        assert len(s1_codes) >= 2
        assert any("0.58" in cd for cd in s1_codes)
        assert "0.58" in json.dumps(rep.calls)

        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_headstart_merges"] == 1
        assert tel["early_live_s2_rejected_stale"] == 0
        assert tel["early_live_s2_reject_hist"] == {}
        assert 0.04 <= tel["early_live_s2_wall_saved_s"] < 0.30
    finally:
        gw.close()


@pytest.mark.parametrize(
    "fail_case,expected_key",
    [
        ("tcp_drift", "consume_drift"),
        ("holding_flip", "consume_holding"),
        ("hard_epoch_bump", "consume_epoch_or_turn_mismatch"),
        ("stale_replay_cand", "consume_insufficient_cands"),
        ("ik_invalid_cand", "consume_insufficient_cands"),
        ("k_eq_2_no_headstart_slot", "consume_insufficient_cands"),
    ],
)
def test_w76_headstart_safety_gate_failures_reject_fail_closed(fail_case: str, expected_key: str) -> None:
    """Wave-7.6: Even when 1 Early-S2 candidate finished before drain expiry, ANY state/epoch/replay/IK failure
    or insufficient K (k==2) MUST fail closed with `early_live_s2_headstart_merges == 0`."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            hard_epoch=0,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=22,
            last_motion_outcome_seq=0,
        )
    }
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    req_idx = [0]
    cand_code = "robot.goto((0.50, 0.10, 0.20))" if fail_case == "stale_replay_cand" else "robot.goto((0.58, 0.14, 0.26))"

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            idx = req_idx[0]
            req_idx[0] += 1
            if idx == 0:
                await asyncio.sleep(0.03)
                return httpx.Response(200, json=_make_tool_response_json(cand_code))
            await asyncio.sleep(5.0)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.77, 0.14, 0.26))"))
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.93, 0.20, 0.30))"))

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.91, "cand_1": 0.09}, confidence=0.91))
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=(2 if fail_case == "k_eq_2_no_headstart_slot" else 3),
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=2,
        early_live_s2_drain_s=0.30,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        ik_check_fn=(
            (lambda *_a, **_kw: {"ok": False, "reason": "unreachable"})
            if fail_case == "ik_invalid_cand"
            else None
        ),
        ik_prescreen_enabled=(fail_case == "ik_invalid_cand"),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)
        if fail_case == "tcp_drift":
            post_state["tcp_xyz"] = (0.59, 0.10, 0.20)
        elif fail_case == "holding_flip":
            post_state["holding"] = True
        snap_holder["snap"] = _make_live_obs_snap_like(
            hard_epoch=(1 if fail_case == "hard_epoch_bump" else 0),
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=post_state["tcp_xyz"],
            holding=post_state["holding"],
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=22,
            last_motion_outcome_seq=22,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        assert "0.93" in json.dumps(rep.calls)
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_headstart_merges"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["early_live_s2_reject_hist"].get(expected_key, 0) == 1
    finally:
        gw.close()


@pytest.mark.parametrize(
    "trigger_case,expected_key",
    [
        ("hard_epoch_mid_bok", "consume_epoch_or_turn_mismatch"),
        ("cancel_mid_bok", "consume_closed_or_stopped"),
        ("tcp_drift_mid_bok", "consume_drift"),
        ("tcp_drift_during_s1_precommit", "consume_drift"),
    ],
)
def test_w76_p0_01_headstart_invalidated_during_live_bok_falls_back_to_fresh_only(
    trigger_case: str, expected_key: str
) -> None:
    """Wave-7.6 P0-01: Head-start candidate keeps `_early_live_s2_consuming` ownership and revalidates BOTH
    pre-merge AND atomically pre-commit; ANY mid-BoK/mid-S1 epoch bump, external cancel, or TCP drift MUST
    discard `hs_cand` and fall back cleanly to fresh-only live candidates."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            hard_epoch=0,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=31,
            last_motion_outcome_seq=0,
        )
    }
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    early_idx = [0]
    live_idx = [0]
    gw_ref: List[AgenticRtcGateway] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            idx = early_idx[0]
            early_idx[0] += 1
            if idx == 0:
                await asyncio.sleep(0.03)
                return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.58, 0.14, 0.26))"))
            await asyncio.sleep(5.0)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.77, 0.14, 0.26))"))
        lidx = live_idx[0]
        live_idx[0] += 1
        if lidx == 0:
            if trigger_case == "hard_epoch_mid_bok":
                snap_holder["snap"] = _make_live_obs_snap_like(
                    hard_epoch=1,
                    active_code="robot.goto((0.50, 0.10, 0.20))",
                    tcp_xyz=(0.505, 0.100, 0.200),
                    holding=False,
                    is_in_motion=False,
                    last_motion_reached=True,
                    last_motion_blocked=False,
                    motion_seq=31,
                    last_motion_outcome_seq=31,
                )
            elif trigger_case == "cancel_mid_bok":
                assert gw_ref[0].cancel_early_live_s2("external_preempt") is True
            elif trigger_case == "tcp_drift_mid_bok":
                post_state["tcp_xyz"] = (0.61, 0.10, 0.20)
                snap_holder["snap"] = _make_live_obs_snap_like(
                    hard_epoch=0,
                    active_code="robot.goto((0.50, 0.10, 0.20))",
                    tcp_xyz=(0.61, 0.10, 0.20),
                    holding=False,
                    is_in_motion=False,
                    last_motion_reached=True,
                    last_motion_blocked=False,
                    motion_seq=31,
                    last_motion_outcome_seq=31,
                )
            await asyncio.sleep(0.04)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.94, 0.20, 0.30))"))
        await asyncio.sleep(0.08)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.95, 0.20, 0.30))"))

    class _DriftDuringS1(_FakeS1Client):
        async def select_best_idle(self, task_desc, candidates, **kwargs):
            self.calls.append({"task": task_desc, "candidates": list(candidates), **kwargs})
            hs_id = next((c["candidate_id"] for c in candidates if "0.58" in str(c.get("code", ""))), None)
            if trigger_case == "tcp_drift_during_s1_precommit" and hs_id is not None:
                post_state["tcp_xyz"] = (0.62, 0.10, 0.20)
                snap_holder["snap"] = _make_live_obs_snap_like(
                    hard_epoch=0,
                    active_code="robot.goto((0.50, 0.10, 0.20))",
                    tcp_xyz=(0.62, 0.10, 0.20),
                    holding=False,
                    is_in_motion=False,
                    last_motion_reached=True,
                    last_motion_blocked=False,
                    motion_seq=31,
                    last_motion_outcome_seq=31,
                )
                probs = {c["candidate_id"]: (0.91 if c["candidate_id"] == hs_id else 0.04) for c in candidates}
                return SelectionVerdict(choice=hs_id, probs=probs, confidence=0.91)
            choice_id = candidates[0]["candidate_id"]
            probs = {c["candidate_id"]: (0.91 if c["candidate_id"] == choice_id else 0.04) for c in candidates}
            return SelectionVerdict(choice=choice_id, probs=probs, confidence=0.91)

    s1 = _DriftDuringS1()
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=3,
        early_live_s2_drain_s=0.30,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw_ref.append(gw)
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            hard_epoch=0,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=31,
            last_motion_outcome_seq=31,
        )
        rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        out_s = json.dumps(rep.calls)
        assert "0.58" not in out_s, f"Stale head-start cand leaked into commit: {out_s}"
        assert ("0.94" in out_s) or ("0.95" in out_s)
        assert gw._early_live_s2_consuming is None
        tel = gw.telemetry()
        assert tel["early_live_s2_hits"] == 0
        assert tel["early_live_s2_headstart_merges"] == 0
        assert tel["early_live_s2_rejected_stale"] == 1
        assert tel["early_live_s2_wall_saved_s"] == 0.0
        assert tel["early_live_s2_reject_hist"].get(expected_key, 0) == 1
        if trigger_case != "tcp_drift_during_s1_precommit":
            assert len(s1.calls) == 1
            s1_codes = [c.get("code", "") for c in s1.calls[0]["candidates"]]
            assert all("0.58" not in cd for cd in s1_codes)
            assert len(s1_codes) == 2
        else:
            assert len(s1.calls) >= 1
    finally:
        gw.close()


@pytest.mark.parametrize(
    "ik_mode,expect_merge",
    [
        ("returns_none", False),
        ("returns_empty_dict", False),
        ("raises_exc", False),
        ("returns_ok_true", True),
    ],
)
def test_w76_p1_01_headstart_requires_affirmative_ik_ok_when_ik_active(
    ik_mode: str, expect_merge: bool
) -> None:
    """Wave-7.6 P1-01: When IK prescreen is active (`ik_check_fn is not None`), head-start merge MUST require
    affirmative `ik_result['ok'] is True` and reject `None` / `{}` / exceptions fail-closed."""
    snap_holder: Dict[str, Any] = {
        "snap": _make_live_obs_snap_like(
            hard_epoch=0,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.50, 0.10, 0.20),
            holding=False,
            is_in_motion=True,
            last_motion_reached=None,
            last_motion_blocked=None,
            motion_seq=33,
            last_motion_outcome_seq=0,
        )
    }
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    early_idx = [0]

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Motion nearing completion" in json.dumps(body):
            idx = early_idx[0]
            early_idx[0] += 1
            if idx == 0:
                await asyncio.sleep(0.03)
                return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.58, 0.14, 0.26))"))
            await asyncio.sleep(5.0)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.77, 0.14, 0.26))"))
        await asyncio.sleep(0.02)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.96, 0.20, 0.30))"))

    def _ik_fn(target_xyz, angles_deg=None, arm=None):
        if abs(float(target_xyz[0]) - 0.58) < 0.02:
            if ik_mode == "returns_none":
                return None
            if ik_mode == "returns_empty_dict":
                return {}
            if ik_mode == "raises_exc":
                raise RuntimeError("ik_solver_unavailable")
            return {"ok": True}
        return {"ok": True}

    s1 = _FakeS1Client(verdict=SelectionVerdict(choice="cand_0", probs={"cand_0": 0.91, "cand_1": 0.09}, confidence=0.91))
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        early_live_s2_enabled=True,
        early_live_s2_k=3,
        early_live_s2_drain_s=0.30,
        cag_engine=_SnapBackedCAG(snap_holder),
        decision2_client=s1,
        render_overlay_fn=_dummy_overlay,
        ik_check_fn=_ik_fn,
        ik_prescreen_enabled=True,
        state_reader_fn=lambda: dict(post_state),
        async_transport=httpx.MockTransport(handler),
        early_s2_transport_factory=lambda: httpx.MockTransport(handler),
        stream=False,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    gw._last_messages = tuple(_turn2_messages())
    gw._last_tools = tuple(_DUMMY_TOOLS)
    try:
        assert (
            gw.maybe_prelaunch_early_live_s2(
                0.4,
                obs_rgb={"primary_rgb": np.full((32, 32, 3), 120, dtype=np.uint8)},
                obs_state={"tcp_xyz": (0.50, 0.10, 0.20), "holding": False},
            )
            is True
        )
        time.sleep(0.08)
        snap_holder["snap"] = _make_live_obs_snap_like(
            hard_epoch=0,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            last_motion_reached=True,
            last_motion_blocked=False,
            motion_seq=33,
            last_motion_outcome_seq=33,
        )
        _rep = gw.ask(
            _turn2_messages(
                tool_output=(
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 4 of 40"
                )
            ),
            tools=_DUMMY_TOOLS,
            deadline=time.monotonic() + 10.0,
        )
        tel = gw.telemetry()
        if expect_merge:
            assert tel["early_live_s2_headstart_merges"] == 1
            assert tel["early_live_s2_rejected_stale"] == 0
        else:
            assert tel["early_live_s2_headstart_merges"] == 0
            assert tel["early_live_s2_rejected_stale"] == 1
            assert tel["early_live_s2_reject_hist"].get("consume_insufficient_cands", 0) == 1
    finally:
        gw.close()
