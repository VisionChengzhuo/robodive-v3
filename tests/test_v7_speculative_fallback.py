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
