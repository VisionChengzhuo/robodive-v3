"""Wave-6 Track A: Multi-Effort + Diverse-Strategy Parallel BoK (`RTC_BOK_MULTI_EFFORT`) unit tests."""
from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx
import numpy as np
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.decision2 import SelectionVerdict, build_selection_payload
from robodive_v3.gateway import (
    AgenticRtcGateway,
    _ClassifiedReply,
    _STRATEGY_HINT_CLEARANCE,
    _STRATEGY_HINT_DEEP_ALT,
    _STRATEGY_HINT_DEEP_GEOM,
    _append_trailing_strategy_hint,
    _candidate_has_contact_transition,
    _extract_candidate_consensus_sig,
    _has_tight_spatial_consensus,
    _resolve_multi_effort_slot,
)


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


def _dummy_messages(turn2: bool = True) -> List[Dict[str, Any]]:
    if not turn2:
        return [
            {"role": "system", "content": "You control a robot arm."},
            {"role": "user", "content": "Execute the manipulation objective."},
        ]
    return [
        {"role": "system", "content": "You control a robot arm."},
        {"role": "user", "content": "Execute the manipulation objective."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "python", "arguments": json.dumps({"code": "robot.look()"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "Observed scene."},
        {"role": "user", "content": "Fresh observation attached."},
    ]


def _make_tool_response_json(code: str, *, reasoning_tokens: int = 100, reasoning_text: str = "plan") -> Dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": reasoning_text,
                    "tool_calls": [
                        {
                            "id": "tc_1",
                            "type": "function",
                            "function": {"name": "python", "arguments": json.dumps({"code": code})},
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": reasoning_tokens + 24,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


def _make_classified(
    code: str,
    targets_xyz: Sequence[Tuple[float, float, float]],
    *,
    angles_deg: Optional[Tuple[float, float, float]] = None,
    arm: Optional[str] = None,
    idx: int = 0,
) -> _ClassifiedReply:
    tc = {"id": f"tc_{idx}", "name": "python", "arguments": {"code": code}}
    rep = Reply(text="", calls=[tc], finish_reason="tool_calls", usage={})
    return _ClassifiedReply(
        racer_idx=idx,
        endpoint_url="http://127.0.0.1:18400/v1/chat/completions",
        reply=rep,
        kind="action",
        code=code,
        targets_xyz=list(targets_xyz),
        angles_deg=angles_deg,
        arm=arm,
        arrived_at=float(idx) * 0.05,
    )


class _RecordingS1Client:
    def __init__(self, *, pick_high_if_present: bool = False, fixed_choice: str = "cand_0") -> None:
        self._pick_high_if_present = pick_high_if_present
        self._fixed_choice = fixed_choice
        self.calls: List[Dict[str, Any]] = []
        self.closed = False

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
    ) -> SelectionVerdict:
        cands_copy = [dict(c) for c in candidates]
        self.calls.append(
            {
                "task": task_description,
                "candidates": cands_copy,
                "overlay_rgb": overlay_rgb,
                "timeout_s": timeout_s,
                "post_state_summary": post_state_summary,
                "last_action_summary": last_action_summary,
                "state_telemetry": state_telemetry,
            }
        )
        n = len(cands_copy)
        chosen = self._fixed_choice
        if self._pick_high_if_present:
            # Find candidate with target z==0.22 (our high-tier geometry candidate in test)
            for idx, c in enumerate(cands_copy):
                if "0.22" in str(c.get("code") or ""):
                    chosen = f"cand_{idx}"
                    break
        probs = {f"cand_{i}": (0.90 if f"cand_{i}" == chosen else round(0.10 / max(1, n - 1), 4)) for i in range(n)}
        return SelectionVerdict(choice=chosen, probs=probs, confidence=0.90)

    async def close(self) -> None:
        self.closed = True


def _make_gateway(
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    s1_client: Optional[Any] = None,
    k: int = 3,
    action_m: int = 2,
    action_harvest_s: float = 0.08,
    bok_solo_grace_s: float = 0.0,
    multi_effort_enabled: Optional[bool] = True,
    bok_low_enable_thinking: Optional[bool] = False,
    bok_deep_grace_s: Optional[float] = 0.8,
    bok_consensus_m: Optional[float] = 0.025,
    bok_strategy_diversity: Optional[bool] = True,
    turn1_deep_anchor: bool = False,
    smart_k1_enabled: bool = False,
    stream: bool = False,
    **extra: Any,
) -> AgenticRtcGateway:
    return AgenticRtcGateway(
        base_url="http://127.0.0.1:18400/v1",
        model="SenseNova-RoboRSI-27B",
        api_key="test-key",
        k=k,
        action_m=action_m,
        action_harvest_s=action_harvest_s,
        bok_solo_grace_s=bok_solo_grace_s,
        multi_effort_enabled=multi_effort_enabled,
        bok_low_enable_thinking=bok_low_enable_thinking,
        bok_deep_grace_s=bok_deep_grace_s,
        bok_consensus_m=bok_consensus_m,
        bok_strategy_diversity=bok_strategy_diversity,
        turn1_deep_anchor=turn1_deep_anchor,
        smart_k1_enabled=smart_k1_enabled,
        decision2_client=s1_client,
        render_overlay_fn=_dummy_overlay,
        async_transport=transport,
        stream=stream,
        cag_enabled=False,
        async_rtc_enabled=False,
        **extra,
    )


def test_multi_effort_payload_stratification_jinja_compliance() -> None:
    """Verify 27B chat_template.jinja compliance: NEVER emits invalid 'high', honors NoThink & max_tokens cap, copy-on-write hints."""
    allowed_wire = {"none", "low", "medium", "xhigh"}

    for low_think in (False, True):
        gw = _make_gateway(
            multi_effort_enabled=True,
            bok_low_enable_thinking=low_think,
            bok_low_max_tokens=384,
            bok_med_max_tokens=1024,
            bok_high_max_tokens=2560,
        )
        orig_msgs = _dummy_messages(turn2=True)
        orig_snapshot = json.dumps(orig_msgs)
        base_body = {
            "model": "SenseNova-RoboRSI-27B",
            "messages": orig_msgs,
            "max_tokens": 2048,
            "temperature": 0.5,
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        }
        try:
            for live_k in (2, 3, 4, 5):
                tiers: List[str] = []
                wires: List[str] = []
                temps: List[float] = []
                for idx in range(live_k):
                    raw_bytes, wire, tier, strat = gw._build_racer_payload_with_meta(base_body, idx, live_k)
                    b2, w2 = gw._build_racer_payload(base_body, idx, live_k)
                    assert b2 == raw_bytes and w2 == wire
                    assert wire in allowed_wire
                    assert wire != "high"  # 27B chat_template.jinja raises HTTP 400 on 'high'!
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    ctk = parsed.get("chat_template_kwargs") or {}
                    assert parsed["max_tokens"] <= 2048  # Never inflates above base_body['max_tokens']!
                    if tier == "low" and not low_think:
                        assert ctk.get("enable_thinking") is False
                        assert "reasoning_effort" not in parsed
                        assert "reasoning_effort" not in ctk
                        assert wire == "none"
                        assert parsed["max_tokens"] == 384
                    elif tier == "high":
                        assert ctk.get("enable_thinking") is True
                        assert parsed.get("reasoning_effort") == "xhigh"
                        assert ctk.get("reasoning_effort") == "xhigh"
                        assert wire == "xhigh"
                        assert parsed["max_tokens"] == 2048  # min(base=2048, high=2560)
                    else:
                        assert ctk.get("enable_thinking") is True
                        assert parsed.get("reasoning_effort") == wire
                        assert ctk.get("reasoning_effort") == wire
                    assert strat != ""
                    tiers.append(tier)
                    wires.append(wire)
                    temps.append(float(parsed["temperature"]))

                if live_k == 2:
                    assert tiers == ["medium", "high"]
                elif live_k == 3:
                    assert tiers == ["low", "medium", "high"]
                elif live_k == 4:
                    assert tiers == ["low", "medium", "medium", "high"]
                elif live_k == 5:
                    assert tiers == ["low", "medium", "medium", "high", "high"]
                    assert len(set(temps)) == 5

            # Original messages & base_body must be strictly untouched (copy-on-write!)
            assert json.dumps(orig_msgs) == orig_snapshot
        finally:
            gw.close()

    # Copy-on-write hint works for user-str, user-multipart, and tool trailing roles, and leaves assistant untouched
    m_list = [{"role": "user", "content": [{"type": "text", "text": "obs"}]}]
    m_list_out = _append_trailing_strategy_hint(m_list, _STRATEGY_HINT_CLEARANCE)
    assert len(m_list[0]["content"]) == 1
    assert len(m_list_out[0]["content"]) == 2
    assert m_list_out[0]["content"][-1]["text"] == _STRATEGY_HINT_CLEARANCE

    m_tool = [{"role": "tool", "tool_call_id": "t1", "content": "ok"}]
    m_tool_out = _append_trailing_strategy_hint(m_tool, _STRATEGY_HINT_DEEP_GEOM)
    assert len(m_tool) == 1
    assert len(m_tool_out) == 2 and m_tool_out[-1] == {"role": "user", "content": _STRATEGY_HINT_DEEP_GEOM}

    m_asst = [{"role": "assistant", "content": "partial"}]
    assert _append_trailing_strategy_hint(m_asst, _STRATEGY_HINT_DEEP_ALT) is m_asst


def test_default_off_zero_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """RTC_BOK_MULTI_EFFORT defaults to OFF (0): homogeneous legacy payloads & zero multi-effort counters."""
    monkeypatch.delenv("RTC_BOK_MULTI_EFFORT", raising=False)
    gw = _make_gateway(multi_effort_enabled=None)
    try:
        tel = gw.telemetry()
        assert tel["bok_multi_effort_enabled"] is False
        assert tel["bok_deep_grace_waits"] == 0
        assert tel["bok_consensus_early_exit"] == 0
        base_body = {
            "model": "SenseNova-RoboRSI-27B",
            "messages": _dummy_messages(turn2=True),
            "max_tokens": 1024,
            "temperature": 0.6,
            "reasoning_effort": "medium",
        }
        p0, e0, t0, s0 = gw._build_racer_payload_with_meta(base_body, 0, 5)
        p4, e4, t4, s4 = gw._build_racer_payload_with_meta(base_body, 4, 5)
        assert p0 == p4
        assert e0 == e4 == "medium"
        assert t0 == t4 == "medium"
        assert s0 == s4 == ""
    finally:
        gw.close()


def test_disagreement_invokes_deep_grace_and_high_overrules_low() -> None:
    """When low and medium spatially disagree (>2.5cm), deep_grace waits for xhigh, rescues it into S1 ballot, and records telemetry."""
    seen_payloads: List[Dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        ctk = body.get("chat_template_kwargs") or {}
        if ctk.get("enable_thinking") is False:
            await asyncio.sleep(0.02)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.40, 0.00, 0.20))", reasoning_tokens=0, reasoning_text=""))
        if body.get("reasoning_effort") == "medium":
            await asyncio.sleep(0.04)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.60, 0.00, 0.20))", reasoning_tokens=80, reasoning_text="med"))
        # high -> wire_effort == "xhigh" arrives after action_harvest_s (0.08s) but within bok_deep_grace_s (0.8s)
        assert body.get("reasoning_effort") == "xhigh"
        await asyncio.sleep(0.20)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.52, 0.05, 0.22))", reasoning_tokens=320, reasoning_text="deep geometry"))

    s1 = _RecordingS1Client(pick_high_if_present=True)
    gw = _make_gateway(
        transport=httpx.MockTransport(handler),
        s1_client=s1,
        k=3,
        action_m=2,
        action_harvest_s=0.08,
        bok_deep_grace_s=0.80,
        bok_consensus_m=0.025,
    )
    gw._native_rtc_turns = 1
    try:
        reply = gw.ask(_dummy_messages(turn2=True), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.22" in json.dumps(reply.calls)
        tel = gw.telemetry()
        assert tel["bok_multi_effort_enabled"] is True
        assert tel["bok_deep_grace_waits"] == 1
        assert tel["bok_deep_grace_rescued"] == 1
        assert tel["bok_consensus_early_exit"] == 0
        assert tel["bok_effort_tier_arrived"] == {"low": 1, "medium": 1, "high": 1}
        assert tel["bok_effort_tier_selected"]["high"] == 1
        assert tel["bok_high_overruled_low"] == 1
        assert tel["bok_effort_tier_latencies"]["high"]["count"] == 1
        assert tel["action_bok_samples"][-1]["chosen_effort_tier"] == "high"
        # All 3 candidates (low, medium, high) reached S1
        assert len(s1.calls) == 1
        assert len(s1.calls[0]["candidates"]) == 3
    finally:
        gw.close()


def test_routine_spatial_consensus_early_exits_skipping_slow_high() -> None:
    """When low and medium agree tightly (<=2.5cm) on a routine non-contact turn, skip deep_grace and cancel slow xhigh."""
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ctk = body.get("chat_template_kwargs") or {}
        if ctk.get("enable_thinking") is False:
            await asyncio.sleep(0.015)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.500, 0.100, 0.200))", reasoning_tokens=0, reasoning_text=""))
        if body.get("reasoning_effort") == "medium":
            await asyncio.sleep(0.03)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.505, 0.102, 0.201))", reasoning_tokens=90, reasoning_text="med"))
        await asyncio.sleep(2.5)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.500, 0.100, 0.220))", reasoning_tokens=400, reasoning_text="slow high"))

    s1 = _RecordingS1Client(fixed_choice="cand_0")
    gw = _make_gateway(
        transport=httpx.MockTransport(handler),
        s1_client=s1,
        k=3,
        action_m=2,
        action_harvest_s=0.06,
        bok_deep_grace_s=1.20,
        bok_consensus_m=0.025,
    )
    gw._native_rtc_turns = 1
    try:
        t0 = time.monotonic()
        gw.ask(_dummy_messages(turn2=True), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.60, f"Consensus early-exit took too long ({elapsed:.3f}s)"
        tel = gw.telemetry()
        assert tel["bok_consensus_early_exit"] == 1
        assert tel["bok_deep_grace_waits"] == 0
        assert tel["bok_deep_grace_rescued"] == 0
        assert tel["bok_effort_tier_arrived"]["high"] == 0
        assert tel["bok_effort_tier_arrived"]["low"] == 1
        assert tel["bok_effort_tier_arrived"]["medium"] == 1
    finally:
        gw.close()


@pytest.mark.parametrize("critical_case", ["contact_grip", "post_failure", "turn1_anchor"])
def test_critical_turns_override_tight_consensus_and_wait_for_high(critical_case: str) -> None:
    """Contact transitions, post-failure turns, and Turn-1 MUST NOT early-exit even under tight spatial consensus."""
    code_fast = (
        "robot.goto((0.500, 0.100, 0.200), grip='close')"
        if critical_case == "contact_grip"
        else "robot.goto((0.500, 0.100, 0.200))"
    )
    code_high = "robot.goto((0.505, 0.100, 0.220), grip='close')" if critical_case == "contact_grip" else "robot.goto((0.505, 0.100, 0.220))"

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ctk = body.get("chat_template_kwargs") or {}
        if ctk.get("enable_thinking") is False:
            await asyncio.sleep(0.015)
            return httpx.Response(200, json=_make_tool_response_json(code_fast, reasoning_tokens=0, reasoning_text=""))
        if body.get("reasoning_effort") == "medium":
            await asyncio.sleep(0.03)
            return httpx.Response(200, json=_make_tool_response_json(code_fast, reasoning_tokens=90, reasoning_text="med"))
        await asyncio.sleep(0.18)
        return httpx.Response(200, json=_make_tool_response_json(code_high, reasoning_tokens=300, reasoning_text="deep"))

    s1 = _RecordingS1Client(pick_high_if_present=True)
    gw = _make_gateway(
        transport=httpx.MockTransport(handler),
        s1_client=s1,
        k=3,
        action_m=2,
        action_harvest_s=0.06,
        bok_deep_grace_s=0.80,
        bok_consensus_m=0.025,
        turn1_deep_anchor=(critical_case == "turn1_anchor"),
    )
    if critical_case != "turn1_anchor":
        gw._native_rtc_turns = 2
    if critical_case == "post_failure":
        gw.set_progress_ledger({"turn": 2, "last_outcome": "grasp_missed", "holding": False})
    try:
        msgs = _dummy_messages(turn2=(critical_case != "turn1_anchor"))
        reply = gw.ask(msgs, tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.22" in json.dumps(reply.calls)
        tel = gw.telemetry()
        assert tel["bok_consensus_early_exit"] == 0
        assert tel["bok_deep_grace_waits"] == 1
        assert tel["bok_deep_grace_rescued"] == 1
        assert tel["bok_effort_tier_arrived"]["high"] == 1
    finally:
        gw.close()


def test_deep_grace_bounded_expiry_does_not_hang() -> None:
    """When xhigh exceeds bok_deep_grace_s, deep_grace exits cleanly at bound without hanging."""
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ctk = body.get("chat_template_kwargs") or {}
        if ctk.get("enable_thinking") is False:
            await asyncio.sleep(0.015)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.35, 0.00, 0.20))", reasoning_tokens=0, reasoning_text=""))
        if body.get("reasoning_effort") == "medium":
            await asyncio.sleep(0.03)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.65, 0.00, 0.20))", reasoning_tokens=85, reasoning_text="med"))
        await asyncio.sleep(3.0)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.50, 0.00, 0.22))", reasoning_tokens=300, reasoning_text="too slow"))

    s1 = _RecordingS1Client(fixed_choice="cand_0")
    gw = _make_gateway(
        transport=httpx.MockTransport(handler),
        s1_client=s1,
        k=3,
        action_m=2,
        action_harvest_s=0.06,
        bok_deep_grace_s=0.18,
        bok_consensus_m=0.025,
    )
    gw._native_rtc_turns = 1
    try:
        t0 = time.monotonic()
        gw.ask(_dummy_messages(turn2=True), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.70, f"Bounded deep_grace hung ({elapsed:.3f}s)"
        tel = gw.telemetry()
        assert tel["bok_deep_grace_waits"] == 1
        assert tel["bok_deep_grace_rescued"] == 0
        assert tel["bok_effort_tier_arrived"]["high"] == 0
        assert len(s1.calls) == 1
        assert len(s1.calls[0]["candidates"]) == 2
    finally:
        gw.close()


def test_unbiased_s1_prompt_hides_effort_tier_and_strategy_label() -> None:
    """S1 MUST NOT receive effort_tier, wire_effort, or strategy_label in d2_cands or rendered prompt text."""
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ctk = body.get("chat_template_kwargs") or {}
        if ctk.get("enable_thinking") is False:
            await asyncio.sleep(0.01)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.40, 0.00, 0.20))", reasoning_tokens=0))
        if body.get("reasoning_effort") == "medium":
            await asyncio.sleep(0.02)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.55, 0.00, 0.20))", reasoning_tokens=90))
        await asyncio.sleep(0.04)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.50, 0.05, 0.22))", reasoning_tokens=280))

    s1 = _RecordingS1Client(pick_high_if_present=True)
    gw = _make_gateway(
        transport=httpx.MockTransport(handler),
        s1_client=s1,
        k=3,
        action_m=3,
        action_harvest_s=0.30,
        bok_deep_grace_s=0.50,
    )
    gw._native_rtc_turns = 1
    try:
        gw.ask(_dummy_messages(turn2=True), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        assert len(s1.calls) == 1
        cands = s1.calls[0]["candidates"]
        assert len(cands) == 3
        forbidden_tokens = (
            "effort_tier",
            "strategy_label",
            "xhigh",
            "fast_reflex",
            "direct_nominal",
            "clearance_align",
            "deep_geometry",
            "deep_alternative",
        )
        raw_cands_json = json.dumps(cands).lower()
        for tok in forbidden_tokens:
            assert tok not in raw_cands_json

        # Even if extra tier keys were ever injected, decision2.build_selection_payload() ignores them completely
        poisoned = [dict(c, effort_tier="high", strategy_label="deep_geometry", reasoning_effort="xhigh") for c in cands]
        payload = build_selection_payload(
            task_description="Move arm to target.",
            candidates=poisoned,
            overlay_rgb={"primary": np.zeros((32, 32, 3), dtype=np.uint8)},
        )
        prompt_blob = json.dumps(payload).lower()
        for tok in forbidden_tokens:
            assert tok not in prompt_blob
    finally:
        gw.close()


def test_fail_closed_helpers_knob_validation_and_zero_task_hacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fail-closed contact/consensus AST guards, safe clamping of invalid/bool/NaN knobs, and zero task-name hacks."""
    # Fail-closed contact transition checks
    assert _candidate_has_contact_transition(_make_classified("robot.goto((0.5, 0.1, 0.2))", [(0.5, 0.1, 0.2)])) is False
    assert _candidate_has_contact_transition(_make_classified("robot.goto((0.5, 0.1, 0.2), grip=None)", [(0.5, 0.1, 0.2)])) is False
    assert _candidate_has_contact_transition(_make_classified("robot.goto((0.5, 0.1, 0.2), grip='close')", [(0.5, 0.1, 0.2)])) is True
    assert _candidate_has_contact_transition(_make_classified("robot.goto((0.5, 0.1, 0.2), grip=mode)", [(0.5, 0.1, 0.2)])) is True
    assert _candidate_has_contact_transition(_make_classified("robot.goto((0.5, 0.1, 0.2), **kw)", [(0.5, 0.1, 0.2)])) is True
    assert _candidate_has_contact_transition(_make_classified("robot.gripper('open')", [(0.5, 0.1, 0.2)])) is True
    assert _candidate_has_contact_transition(_make_classified("if True:\n    robot.goto((0.5, 0.1, 0.2))", [(0.5, 0.1, 0.2)])) is True
    assert _candidate_has_contact_transition(_make_classified("def f(): pass", [(0.5, 0.1, 0.2)])) is True
    assert _candidate_has_contact_transition(_make_classified("robot.goto((", [(0.5, 0.1, 0.2)])) is True

    # Spatial consensus guards (tight ok, multi-waypoint rejected, arm mismatch rejected, angle mismatch rejected)
    c_a = _make_classified(
        "robot.goto((0.500, 0.100, 0.200), (0.0, 90.0, 0.0), arm='right')",
        [(0.500, 0.100, 0.200)],
        angles_deg=(0.0, 90.0, 0.0),
        arm="right",
        idx=0,
    )
    c_b = _make_classified(
        "robot.right.goto((0.508, 0.104, 0.202), (5.0, 88.0, 355.0))",
        [(0.508, 0.104, 0.202)],
        angles_deg=(5.0, 88.0, 355.0),
        arm="right",
        idx=1,
    )
    assert _has_tight_spatial_consensus([c_a, c_b], 0.025) is True

    c_rot = _make_classified(
        "robot.goto((0.500, 0.100, 0.200), (0.0, 45.0, 0.0), arm='right')",
        [(0.500, 0.100, 0.200)],
        angles_deg=(0.0, 45.0, 0.0),
        arm="right",
        idx=2,
    )
    assert _has_tight_spatial_consensus([c_a, c_rot], 0.025) is False

    c_arm = _make_classified(
        "robot.goto((0.500, 0.100, 0.200), (0.0, 90.0, 0.0), arm='left')",
        [(0.500, 0.100, 0.200)],
        angles_deg=(0.0, 90.0, 0.0),
        arm="left",
        idx=3,
    )
    assert _has_tight_spatial_consensus([c_a, c_arm], 0.025) is False

    c_multi = _make_classified(
        "robot.goto((0.5, 0.1, 0.2))\nrobot.goto((0.6, 0.2, 0.3))",
        [(0.5, 0.1, 0.2), (0.6, 0.2, 0.3)],
        arm=None,
        idx=4,
    )
    assert _has_tight_spatial_consensus([c_a, c_multi], 0.025) is False

    # Invalid / bool / NaN / Inf knob guards
    monkeypatch.setenv("RTC_BOK_DEEP_GRACE_S", "not_a_float")
    monkeypatch.setenv("RTC_BOK_CONSENSUS_M", "nan")
    gw_bad = _make_gateway(
        bok_low_max_tokens=True,  # type: ignore[arg-type]
        bok_med_max_tokens=999999,
        bok_high_max_tokens=50,
        bok_deep_grace_s=float("nan"),
        bok_consensus_m=float("inf"),
    )
    try:
        assert gw_bad._bok_low_max_tokens == 384
        assert gw_bad._bok_med_max_tokens == 8192
        assert gw_bad._bok_high_max_tokens == 512
        assert math.isfinite(gw_bad._bok_deep_grace_s) and gw_bad._bok_deep_grace_s == 3.0
        assert math.isfinite(gw_bad._bok_consensus_m) and gw_bad._bok_consensus_m == 0.025
    finally:
        gw_bad.close()

    # Zero task/object-name hardcoding in strategy hints
    hints_blob = " ".join((_STRATEGY_HINT_CLEARANCE, _STRATEGY_HINT_DEEP_GEOM, _STRATEGY_HINT_DEEP_ALT)).lower()
    for banned in ("mug", "cup", "bowl", "plate", "drawer", "microwave", "stove", "butter", "cream", "cheese", "libero", "robodojo"):
        assert banned not in hints_blob
    # Slot resolver never emits 'high'
    for k in range(1, 7):
        for i in range(k):
            spec = _resolve_multi_effort_slot(
                i, k, low_enable_thinking=False, low_max_tokens=384, med_max_tokens=1024, high_max_tokens=2560, strategy_diversity=True
            )
            assert spec.wire_effort in ("none", "low", "medium", "xhigh")


def test_p1_01_armed_deep_grace_takes_precedence_over_long_action_harvest() -> None:
    """P1-01: When total_actions >= action_m arms deep_grace early, exit at bok_deep_grace_s — NEVER stretch to action_harvest_s!"""
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ctk = body.get("chat_template_kwargs") or {}
        if ctk.get("enable_thinking") is False:
            await asyncio.sleep(0.015)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.35, 0.00, 0.20))", reasoning_tokens=0))
        if body.get("reasoning_effort") == "medium":
            await asyncio.sleep(0.03)
            return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.65, 0.00, 0.20))", reasoning_tokens=80))
        await asyncio.sleep(4.0)
        return httpx.Response(200, json=_make_tool_response_json("robot.goto((0.50, 0.00, 0.22))", reasoning_tokens=300))

    s1 = _RecordingS1Client(fixed_choice="cand_0")
    gw = _make_gateway(
        transport=httpx.MockTransport(handler),
        s1_client=s1,
        k=3,
        action_m=2,
        action_harvest_s=6.0,  # Much longer than deep_grace!
        bok_deep_grace_s=0.16,
        bok_consensus_m=0.025,
    )
    gw._native_rtc_turns = 1
    try:
        t0 = time.monotonic()
        gw.ask(_dummy_messages(turn2=True), tools=_DUMMY_TOOLS, deadline=time.monotonic() + 10.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.65, f"Armed deep_grace stretched into action_harvest_s ({elapsed:.3f}s)"
        tel = gw.telemetry()
        assert tel["bok_deep_grace_waits"] == 1
        assert tel["bok_deep_grace_rescued"] == 0
    finally:
        gw.close()


def test_p1_02_strict_positive_allowlist_and_p1_03_single_goto_unambiguous_arm() -> None:
    """P1-02 & P1-03: Positive allowlist rejects push_arc/arc/both/home/getattr/aliases/starred, and enforces single-goto canonical arm."""
    # Allowed provably simple single-arm non-contact goto forms
    for code, xyz, arm, expected_arm in (
        ("robot.goto((0.5, 0.1, 0.2))", (0.5, 0.1, 0.2), None, "default"),
        ("p = (0.5, 0.1, 0.2)\nrobot.goto(p)", (0.5, 0.1, 0.2), None, "default"),
        ("robot.state()\nprint(robot.right.goto((0.5, 0.1, 0.2)))", (0.5, 0.1, 0.2), "right", "right"),
        ("robot.goto((0.5, 0.1, 0.2), arm='left', grip=None)", (0.5, 0.1, 0.2), "left", "left"),
    ):
        cand = _make_classified(code, [xyz], arm=arm)
        assert _candidate_has_contact_transition(cand) is False, f"Should allow simple non-contact goto: {code}"
        sig = _extract_candidate_consensus_sig(cand)
        assert sig is not None and sig[0] == "goto" and sig[1] == expected_arm

    # Rejected fail-closed forms (push_arc, arc, both, home, getattr, aliases, starred, compound, state-derived var)
    for bad_code in (
        "robot.push_arc((0.5, 0.1, 0.2), (0.6, 0.1, 0.2))",
        "robot.arc((0.5, 0.1, 0.2))",
        "robot.both((0.5, 0.1, 0.2), (0.5, -0.1, 0.2))",
        "robot.home()",
        "getattr(robot, 'goto')((0.5, 0.1, 0.2))",
        "fn = robot.goto\nfn((0.5, 0.1, 0.2))",
        "r = robot\nr.goto((0.5, 0.1, 0.2))",
        "robot.goto(*args)",
        "robot.goto((0.5, 0.1, 0.2), **kw)",
        "p = robot.state()\nrobot.goto(p)",
        "robot.goto((0.5, 0.1, 0.2))\nrobot.goto((0.5, 0.1, 0.2))",
        "robot.goto((0.5, 0.1, 0.2), unknown_kw=1)",
        "x: robot.gripper('close') = 1\nrobot.goto((0.5, 0.1, 0.2))",
        "goto = 0\ngoto((0.5, 0.1, 0.2))",
        "robot = 0\nrobot.goto((0.5, 0.1, 0.2))",
        "robot.goto(p)",
        "robot.goto((0.5, 0.1, 0.2), angles=p)",
        "robot.goto((0.3, 0.2, 0.1), None, 'close')",
        "x = " + "[" * 16 + "0.5" + "]" * 16 + "\nrobot.goto((0.5, 0.1, 0.2))",
    ):
        cand = _make_classified(bad_code, [(0.5, 0.1, 0.2)], arm=None)
        assert _candidate_has_contact_transition(cand) is True, f"Must reject fail-closed: {bad_code}"
        assert _extract_candidate_consensus_sig(cand) is None, f"Must reject consensus sig: {bad_code}"

    # Unqualified 'default' arm MUST NOT match qualified 'right' arm, and mismatched cand.arm/xyz rejected
    c_def = _make_classified("robot.goto((0.500, 0.100, 0.200))", [(0.500, 0.100, 0.200)], arm=None)
    c_right = _make_classified("robot.right.goto((0.500, 0.100, 0.200))", [(0.500, 0.100, 0.200)], arm="right")
    assert _has_tight_spatial_consensus([c_def, c_right], 0.025) is False
    assert _extract_candidate_consensus_sig(_make_classified("robot.goto((0.5, 0.1, 0.2))", [(0.5, 0.1, 0.2)], arm="right")) is None
    assert _extract_candidate_consensus_sig(_make_classified("robot.goto((0.5, 0.1, 0.2))", [(0.9, 0.1, 0.2)], arm=None)) is None
    assert _extract_candidate_consensus_sig(_make_classified("robot.goto((0.5, 0.1, 0.2), (0.0, 90.0, 0.0))", [(0.5, 0.1, 0.2)], angles_deg=None, arm=None)) is None


def test_p1_04_concurrent_telemetry_read_during_tier_deque_mutation() -> None:
    """P1-04: Concurrent appends to tier latency deques and telemetry() snapshots never raise RuntimeError."""
    import threading

    gw = _make_gateway(multi_effort_enabled=True)
    errors: List[BaseException] = []
    stop_evt = threading.Event()

    def _writer() -> None:
        try:
            for i in range(400):
                with gw._tier_stats_lock:
                    gw._bok_effort_tier_arrived["high"] += 1
                    gw._bok_effort_tier_lat_samples["high"].append(0.1 * (i % 10))
                    gw._bok_effort_tier_lat_samples["low"].append(0.02 * (i % 5))
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop_evt.set()

    def _reader() -> None:
        try:
            while not stop_evt.is_set():
                tel = gw.telemetry()
                assert "bok_effort_tier_latencies" in tel
        except BaseException as exc:
            errors.append(exc)

    try:
        tw = threading.Thread(target=_writer)
        tr = threading.Thread(target=_reader)
        tw.start()
        tr.start()
        tw.join(timeout=5.0)
        tr.join(timeout=5.0)
        assert not errors, f"Concurrent telemetry read failed: {errors}"
        final_tel = gw.telemetry()
        assert final_tel["bok_effort_tier_arrived"]["high"] == 400
        assert final_tel["bok_effort_tier_latencies"]["high"]["count"] == 256  # bounded maxlen=256
    finally:
        gw.close()
