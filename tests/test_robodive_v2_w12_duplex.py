"""RoboDive v2 Wave-12 System-2 Full-Duplex L0 Unit & Replay Tests (0 API Tokens).

Covers all Wave-12 System-2 deliverables:
1. BRACE 4-hazard bounded exponential recovery (`2 -> 4 -> LOCKED_BASE`, 2-clean-turn decay,
   fixed Tier-H effort with zero effort ping-pong, `ef2e2cb` regex/mild-short compatibility).
2. Strict downward-only model ceiling guard (`claude-haiku-5-5`, `qwen3.8-omni-flash`,
   `gpt-6.1-terra` accepted; stronger models & `#14/#15/#20` disqualified models rejected).
3. Two-tier `CascadingStreamingGateway`: message sanitization (`_responses_output`/`_blocks`),
   `prompt_cache_key=True` default, and zero-loss fallback to Tier-H Astra `xhigh` on timeout,
   empty code, AST syntax error, or gateway error before any motion runs.
4. KV-cache-safe `HysteresisVisionWindow`: Turn-0 immutable anchor, 100% within-epoch prefix
   hash stability, epoch-boundary compaction with symmetric `images_max`/`images_low`, and
   fail-closed ban on in-place `detail` mutations (`#9 §3` / `#14`).
5. Inkling-style `AsyncBackgroundCompactor`: triggers at 70% during motion, catches up over
   in-flight delta turns, swaps with `0 ms` foreground pause, and fails closed on error.
6. StreamRUA fast `httpx` cancellation: stalled stream aborts in `<50 ms` with zero fallback.
7. Late-bound symbolic `K=2`: gated to `est_remaining_s >= 4.0s` + fast companion + zero tail
   wait, `<30 ms` `_live_thing`/`_live_fk` binding at 70% tail, silent drift rebind, and
   fail-closed commit-time guards blocking irreversible release on uncertainty.
8. Full `#6 D4` telemetry + exact wall-clock conservation + `deploy_robodive_v2.yml` `max_turns=50`.
9. `diag_breakdown.py`: McNemar + bootstrap 95% CI, 4-dim + tight-contact breakdown, Common-Success
   Mean/P50/P90 + All-Success + All-Valid speedups, 15-ep futility stop, and `#15/#20` fail-closed
   parity assertions (`gpu_sku`, `max_turns==50`, `skills==False`, `use_depth==False`).
10. Zero upstream diff (`hexashell/`, `xpolicylab/`) & static compliance scan.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import pytest

from robodive_v2.duplex.async_compaction import AsyncBackgroundCompactor, SUMMARY_PREFIX
from robodive_v2.duplex.contracts import (
    ComplianceError,
    DEFAULT_CASCADE_FAST_MODEL,
    DuplexConfig,
    validate_downward_cascade_model,
)
from robodive_v2.duplex.double_buffer import (
    DoubleBufferCoordinator,
    LateBoundContext,
    LateBoundThing,
)
from robodive_v2.duplex.effort_router import (
    AdaptiveEffortRouter,
    EffortRoutingContext,
    RouterPhase,
)
from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
from robodive_v2.duplex.streaming_gateway import (
    CascadingStreamingGateway,
    StreamingGatewayAdapter,
    StreamingReply,
    _read_usage,
    inject_anthropic_cache_control,
    is_anthropic_claude_model,
    sanitize_messages_for_model_switch,
)
from robodive_v2.duplex.vision_window import (
    HysteresisVisionWindow,
    compute_prefix_hash,
    detect_inplace_detail_mutation,
)
from robodive_v2.eval.diag_breakdown import (
    ParityViolationError,
    evaluate_paired_runs,
    load_taxonomy,
    main as diag_main,
    mcnemar_exact_test,
    parse_episode_result,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. BRACE 4-Hazard Bounded Exponential Recovery (2 -> 4 -> LOCKED_BASE)
# ---------------------------------------------------------------------------
def test_brace_4_hazard_bounded_recovery_and_decay() -> None:
    router = AdaptiveEffortRouter(
        mode="adaptive_v3_cascade",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        cascade_fast_model="claude-haiku-5-5",
    )

    # Turn 0 -> Tier-H fixed xhigh
    d0 = router.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=0))
    assert d0.tier == "tier_h" and d0.effort == "xhigh" and d0.target_model == "gpt-6.2-astra"

    # Turn 1 clean localized (including benign ef2e2cb text "through ... 100 mm above table") -> Tier-F!
    d1 = router.select_effort(
        EffortRoutingContext(
            turn_index=1,
            measured_thing_count=3,
            prev_stdout="Thing#1 (2 views): center=(0.4, 0.1, 0.05)\nmoving through waypoint 100 mm above table",
            is_bimanual=True,
        )
    )
    assert d1.tier == "tier_f" and d1.target_model == "claude-haiku-5-5"

    # Verify ZERO periodic effort ping-pong across 12 consecutive clean Tier-F turns!
    for t in range(2, 14):
        dt = router.select_effort(
            EffortRoutingContext(turn_index=t, measured_thing_count=3, is_bimanual=True, holding_now=True)
        )
        assert dt.tier == "tier_f" and dt.target_model == "claude-haiku-5-5"

    # Single mild short-of-target -> 1-turn Tier-H check without burning strike; clean returns to Tier-F
    dm = router.select_effort(
        EffortRoutingContext(turn_index=14, measured_thing_count=3, prev_motion_not_clean=True, is_bimanual=True)
    )
    assert dm.tier == "tier_h" and dm.effort == "xhigh" and "mild_short" in dm.reason
    dm_next = router.select_effort(
        EffortRoutingContext(turn_index=15, measured_thing_count=3, is_bimanual=True)
    )
    assert dm_next.tier == "tier_f"

    # Anomaly #1 -> EXACTLY 2 base xhigh turns, then back to Tier-F
    a1_t1 = router.select_effort(
        EffortRoutingContext(turn_index=16, measured_thing_count=3, prev_had_error=True, is_bimanual=True)
    )
    a1_t2 = router.select_effort(
        EffortRoutingContext(turn_index=17, measured_thing_count=3, is_bimanual=True)
    )
    a1_t3 = router.select_effort(
        EffortRoutingContext(turn_index=18, measured_thing_count=3, is_bimanual=True)
    )
    assert a1_t1.tier == "tier_h" and a1_t1.effort == "xhigh"
    assert a1_t2.tier == "tier_h" and a1_t2.effort == "xhigh"
    assert a1_t3.tier == "tier_f"  # 1st clean localized turn after recovery

    # 2nd consecutive clean localized turn decays strike 1 -> 0!
    a1_t4 = router.select_effort(
        EffortRoutingContext(turn_index=19, measured_thing_count=3, is_bimanual=True)
    )
    assert a1_t4.tier == "tier_f" and "decayed" in a1_t4.reason
    assert router.telemetry_dict()["brace_strike"] == 0

    # Now test full 2 -> 4 -> LOCKED_BASE escalation without 2-turn decay in between
    # Strike 1: 2 Tier-H turns
    assert router.select_effort(EffortRoutingContext(turn_index=20, measured_thing_count=3, prev_grasp_empty=True, is_bimanual=True)).tier == "tier_h"
    assert router.select_effort(EffortRoutingContext(turn_index=21, measured_thing_count=3, is_bimanual=True)).tier == "tier_h"
    assert router.select_effort(EffortRoutingContext(turn_index=22, measured_thing_count=3, is_bimanual=True)).tier == "tier_f"
    # Strike 2 (before 2nd clean turn decays strike 1): 4 Tier-H turns!
    s2_tiers = [
        router.select_effort(EffortRoutingContext(turn_index=23, measured_thing_count=3, prev_hard_anomaly=True, is_bimanual=True)).tier,
        router.select_effort(EffortRoutingContext(turn_index=24, measured_thing_count=3, is_bimanual=True)).tier,
        router.select_effort(EffortRoutingContext(turn_index=25, measured_thing_count=3, is_bimanual=True)).tier,
        router.select_effort(EffortRoutingContext(turn_index=26, measured_thing_count=3, is_bimanual=True)).tier,
    ]
    assert s2_tiers == ["tier_h", "tier_h", "tier_h", "tier_h"]
    assert router.select_effort(EffortRoutingContext(turn_index=27, measured_thing_count=3, is_bimanual=True)).tier == "tier_f"

    # Strike 3 -> LOCKED_BASE permanently!
    s3 = router.select_effort(EffortRoutingContext(turn_index=28, measured_thing_count=3, prev_disturbance=True, is_bimanual=True))
    assert s3.tier == "tier_h" and router.telemetry_dict()["final_phase"] == RouterPhase.LOCKED_BASE.value
    for t in range(29, 34):
        d_lock = router.select_effort(EffortRoutingContext(turn_index=t, measured_thing_count=3, is_bimanual=True))
        assert d_lock.tier == "tier_h" and d_lock.effort == "xhigh"

    # Stuck immediately locks LOCKED_BASE even from strike 0
    router2 = AdaptiveEffortRouter(
        mode="adaptive_v3_cascade",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        cascade_fast_model="qwen3.8-omni-flash",
    )
    ds = router2.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=3, prev_stuck=True, is_bimanual=True))
    assert ds.tier == "tier_h" and router2.telemetry_dict()["final_phase"] == RouterPhase.LOCKED_BASE.value


# ---------------------------------------------------------------------------
# 2. Downward-Only Model Ceiling Guard
# ---------------------------------------------------------------------------
def test_downward_only_ceiling_guard_and_disqualified_models() -> None:
    # Approved fast models pass under Astra ceilings
    for fast_m in ("claude-haiku-5-5", "qwen3.8-omni-flash", "gpt-6.1-terra"):
        assert validate_downward_cascade_model(ceiling_model="gpt-6.2-astra", fast_model=fast_m) == fast_m
        assert validate_downward_cascade_model(ceiling_model="gpt-6-astra-tag", fast_model=fast_m) == fast_m

    # Stronger or equal models are strictly rejected with ComplianceError
    for bad_up in ("gpt-6.3-astra", "gpt-6.3-astra-tag", "gpt-6.2-astra", "claude-opus-5", "gpt-6.5-astra"):
        with pytest.raises(ComplianceError):
            validate_downward_cascade_model(ceiling_model="gpt-6.2-astra", fast_model=bad_up)

    # Disqualified Phase-0 models (#14/#15/#20) are strictly rejected
    for disq in ("gpt-6-luna", "gpt-6.2-sol", "deepseek-v4-flash", "gemini-3.8-flash"):
        with pytest.raises(ComplianceError):
            validate_downward_cascade_model(ceiling_model="gpt-6.2-astra", fast_model=disq)

    # Unknown model fails closed
    with pytest.raises(ComplianceError):
        validate_downward_cascade_model(ceiling_model="gpt-6.2-astra", fast_model="mystery-vlm-ultra")

    # Default cascade model is claude-haiku-5-5 (not disqualified luna)
    assert DEFAULT_CASCADE_FAST_MODEL == "claude-haiku-5-5"


# ---------------------------------------------------------------------------
# 3. Cascade Gateway: Sanitization + Prompt Cache Key + Zero-Loss Fallback
# ---------------------------------------------------------------------------
def _make_tool_sse(code_str: str, *, call_id: str = "call_1", tool_name: str = "python") -> List[str]:
    args_json = json.dumps({"code": code_str})
    c1 = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "id": call_id, "type": "function", "function": {"name": tool_name, "arguments": args_json}}
                    ]
                },
                "finish_reason": None,
            }
        ]
    }
    c2 = {
        "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 850}},
    }
    return [json.dumps(c1), json.dumps(c2), "[DONE]"]


def test_cascade_gateway_sanitization_and_zero_loss_fallback() -> None:
    # Default DuplexConfig enables prompt_cache_key=True
    assert DuplexConfig().enable_prompt_cache_key is True

    # Message sanitization strips provider-specific fields without mutating original
    orig_msgs = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "obs"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "_picture": 1},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "secret"}, {"type": "text", "text": "ok"}],
            "_responses_output": [{"type": "reasoning", "encrypted_content": "ENC"}],
            "_blocks": [{"type": "thinking", "signature": "sig"}],
            "reasoning_content": "raw",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": "{\"code\":\"x=1\"}"}}],
        },
    ]
    sanitized = sanitize_messages_for_model_switch(orig_msgs)
    # Original untouched!
    assert "_responses_output" in orig_msgs[2]
    assert "_picture" in orig_msgs[1]["content"][1]
    # Sanitized copy clean!
    assert "_responses_output" not in sanitized[2]
    assert "_blocks" not in sanitized[2]
    assert "reasoning_content" not in sanitized[2]
    assert all(p.get("type") != "thinking" for p in sanitized[2]["content"])
    assert "_picture" not in sanitized[1]["content"][1]

    # Zero-loss fallback matrix: (1) valid fast -> tier_f, (2) timeout -> tier_h, (3) empty code -> tier_h, (4) syntax error -> tier_h
    now_box = [100.0]

    def fake_clock() -> float:
        return now_box[0]

    primary_calls: List[Dict[str, Any]] = []
    fast_mode = ["ok"]

    def primary_factory(body: Dict[str, Any]) -> List[str]:
        primary_calls.append(body)
        return _make_tool_sse("robot.goto('left', (0.3, 0.1, 0.2))", call_id="call_astra")

    def fast_factory(body: Dict[str, Any]) -> List[str]:
        m = fast_mode[0]
        if m == "ok":
            return _make_tool_sse("robot.goto('left', (0.25, 0.1, 0.2))", call_id="call_fast")
        if m == "timeout":
            now_box[0] += 12.0  # exceeds fast_timeout_s=10.0
            return _make_tool_sse("robot.goto('left', (0.25, 0.1, 0.2))", call_id="call_late")
        if m == "empty":
            return _make_tool_sse("   ", call_id="call_empty")
        if m == "syntax":
            return _make_tool_sse("def broken(:", call_id="call_bad_ast")
        raise RuntimeError("502 bad gateway")

    primary_adapter = StreamingGatewayAdapter(stream_factory=primary_factory, clock=fake_clock)
    fast_adapter = StreamingGatewayAdapter(stream_factory=fast_factory, clock=fake_clock, bypass_ceiling_pin=True)
    cascade = CascadingStreamingGateway(
        primary=primary_adapter,
        fast=fast_adapter,
        ceiling_model="gpt-6.2-astra",
        fast_model="claude-haiku-5-5",
        base_effort="xhigh",
        fast_effort="low",
        fast_timeout_s=10.0,
        clock=fake_clock,
    )

    # Case 1: clean Tier-F hit (zero Astra call!)
    deltas: List[str] = []
    rep_ok = cascade.ask_streaming(
        orig_msgs,
        [],
        deadline=200.0,
        tier="tier_f",
        on_tool_arg_delta=lambda _i, _n, d, _t: deltas.append(d),
    )
    assert rep_ok.tier == "tier_f" and rep_ok.model == "claude-haiku-5-5" and not rep_ok.fallback_triggered
    assert len(primary_calls) == 0 and len(deltas) == 1

    # Cases 2-5: timeout, empty code, syntax error, gateway exception -> ZERO Tier-F deltas leaked, automatic Astra xhigh fallback!
    for mode_name in ("timeout", "empty", "syntax", "error"):
        fast_mode[0] = mode_name
        deltas_fb: List[str] = []
        before_p = len(primary_calls)
        rep_fb = cascade.ask_streaming(
            orig_msgs,
            [],
            deadline=now_box[0] + 60.0,
            tier="tier_f",
            on_tool_arg_delta=lambda _i, _n, d, _t: deltas_fb.append(d),
        )
        assert rep_fb.tier == "tier_h" and rep_fb.model == "gpt-6.2-astra" and rep_fb.fallback_triggered
        assert rep_fb.reasoning_effort == "xhigh"
        assert len(primary_calls) == before_p + 1
        # Only the validated Astra code was emitted to on_tool_arg_delta (zero broken fast-model motion!)
        assert len(deltas_fb) == 1 and "0.3, 0.1, 0.2" in deltas_fb[0]

    tel = cascade.fallback_telemetry()
    assert sum(tel["fallback_counts"].values()) == 4


# ---------------------------------------------------------------------------
# 4. KV-Cache-Safe HysteresisVisionWindow
# ---------------------------------------------------------------------------
def _make_img_msg(img_id: int, *, detail: Optional[str] = "auto", pinned: bool = False) -> Dict[str, Any]:
    iu: Dict[str, Any] = {"url": f"data:image/jpeg;base64,IMG_{img_id:04d}_" + ("A" * 64)}
    if detail is not None:
        iu["detail"] = detail
    part: Dict[str, Any] = {"type": "image_url", "image_url": iu, "_picture": img_id}
    if pinned:
        part["_pinned"] = True
    return {"role": "user", "content": [{"type": "text", "text": f"turn {img_id}"}, part]}


def test_hysteresis_vision_window_prefix_hash_stability_and_mutation_ban() -> None:
    # Parity check blocks asymmetric window when symmetric_parity=True
    with pytest.raises(ComplianceError):
        HysteresisVisionWindow(images_max=36, images_low=16, symmetric_parity=True)

    # Valid symmetric window (small test baseline 6/3 for fast epoch test)
    win = HysteresisVisionWindow(
        images_max=6,
        images_low=3,
        head_messages=2,
        symmetric_parity=True,
        baseline_images_max=6,
        baseline_images_low=3,
    )
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "system prompt"},
        _make_img_msg(0, detail="auto", pinned=True),  # Turn-0 immutable anchor!
    ]
    res0 = win.apply_to_messages(msgs)
    assert not res0.trimmed and res0.epoch_id == 0
    h0 = compute_prefix_hash(msgs)

    # Append 5 more images (total 6 <= images_max=6): 100% append-only prefix stability!
    for i in range(1, 6):
        prev_len = len(msgs)
        prev_hash = compute_prefix_hash(msgs)
        msgs.append({"role": "assistant", "content": f"step {i}"})
        msgs.append(_make_img_msg(i, detail="auto"))
        res_i = win.apply_to_messages(msgs)
        assert not res_i.trimmed and res_i.prefix_preserved and res_i.epoch_id == 0
        assert compute_prefix_hash(msgs, upto_len=prev_len) == prev_hash
    assert compute_prefix_hash(msgs, upto_len=2) == h0
    assert win.prefix_stable_turns == 5

    # In-place detail mutation ("auto" -> "low") on already-sent image is STRICTLY BLOCKED!
    mutated = json.loads(json.dumps(msgs))
    mutated[3]["content"][1]["image_url"]["detail"] = "low"
    assert detect_inplace_detail_mutation(msgs, mutated) is not None
    with pytest.raises(ComplianceError):
        win.apply_to_messages(mutated)

    # Crossing high-water mark (7 > 6) triggers single epoch-boundary compaction down to images_low=3!
    msgs.append({"role": "assistant", "content": "step 6"})
    msgs.append(_make_img_msg(6, detail="auto"))
    res_trim = win.apply_to_messages(msgs)
    assert res_trim.trimmed and res_trim.dropped_count == 4 and res_trim.epoch_id == 1
    assert res_trim.live_images == 3
    # Turn-0 immutable anchor STILL intact verbatim!
    assert compute_prefix_hash(msgs, upto_len=2) == h0
    # Assistant code messages 100% preserved!
    assert sum(1 for m in msgs if m["role"] == "assistant") == 6


# ---------------------------------------------------------------------------
# 5. AsyncBackgroundCompactor (70% Trigger + Delta Catch-Up + 0ms Swap)
# ---------------------------------------------------------------------------
def test_async_background_compactor_trigger_delta_catchup_and_0ms_swap() -> None:
    started_ev = threading.Event()
    release_ev = threading.Event()

    def slow_summarizer(snap_msgs: List[Dict[str, Any]], cancel_ev: threading.Event):
        started_ev.set()
        release_ev.wait(timeout=2.0)
        if cancel_ev.is_set():
            return "", {}
        return f"Compacted {len(snap_msgs)} messages cleanly.", {"prompt": 500, "completion": 80}

    comp = AsyncBackgroundCompactor(trigger_frac=0.70, summarize_fn=slow_summarizer)
    try:
        msgs: List[Dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task card"},
            {"role": "assistant", "content": "turn 1"},
            {"role": "user", "content": "obs 1"},
            {"role": "assistant", "content": "turn 2"},
            {"role": "user", "content": "obs 2"},
        ]

        # Below 70% threshold -> does not trigger
        ok_lo, _ = comp.maybe_trigger_during_motion(
            messages=msgs, head_len=2, estimated_tokens=6900, compact_limit=10000, current_turn=2
        )
        assert not ok_lo

        # At 70% threshold -> triggers asynchronously during physical motion!
        ok_hi, _ = comp.maybe_trigger_during_motion(
            messages=msgs, head_len=2, estimated_tokens=7000, compact_limit=10000, current_turn=2
        )
        assert ok_hi
        assert started_ev.wait(timeout=1.0)

        # Non-blocking swap check while still in-flight -> 0ms return (swapped=False)!
        new_none, res_wait = comp.try_swap_into_messages(msgs, current_turn=2)
        assert new_none is None and not res_wait.swapped and res_wait.reason == "inflight_not_ready"

        # Append in-flight delta turn WHILE background compaction is running!
        msgs.append({"role": "assistant", "content": "in-flight delta turn 3"})
        msgs.append({"role": "user", "content": "in-flight delta obs 3"})

        # Let background summary finish
        release_ev.set()
        for _ in range(50):
            if comp.has_ready_draft:
                break
            time.sleep(0.005)
        assert comp.has_ready_draft

        # Swap at next turn boundary -> < 10ms (0ms cloud pause) + preserves Turn-0 head + summary + 2 delta msgs!
        t0 = time.monotonic()
        swapped_msgs, swap_res = comp.try_swap_into_messages(msgs, current_turn=3)
        swap_ms = (time.monotonic() - t0) * 1000.0
        assert swap_res.swapped and swapped_msgs is not None
        assert swap_ms < 20.0 and swap_res.foreground_pause_s < 0.02
        assert swap_res.delta_messages_preserved == 2
        # Head (2) + Summary (1) + Delta (2) = 5 messages
        assert len(swapped_msgs) == 5
        assert swapped_msgs[0]["content"] == "sys"
        assert swapped_msgs[1]["content"] == "task card"
        assert swapped_msgs[2]["content"].startswith(SUMMARY_PREFIX)
        assert "Compacted 6 messages cleanly." in swapped_msgs[2]["content"]
        assert swapped_msgs[3]["content"] == "in-flight delta turn 3"
        assert swapped_msgs[4]["content"] == "in-flight delta obs 3"
    finally:
        comp.close()


# ---------------------------------------------------------------------------
# 6. StreamRUA Fast httpx Cancellation (< 50 ms abort)
# ---------------------------------------------------------------------------
def test_streamrua_fast_httpx_cancellation_under_50ms() -> None:
    closed_ev = threading.Event()
    entered_iter_ev = threading.Event()
    fallback_called = [False]

    class _StalledResponse:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        def iter_bytes(self):
            entered_iter_ev.set()
            # Deliberately stall waiting on network until close() wakes us!
            closed_ev.wait(timeout=5.0)
            raise RuntimeError("stream socket closed")

        def close(self) -> None:
            closed_ev.set()

    class _StreamCtx:
        def __init__(self) -> None:
            self.resp = _StalledResponse()

        def __enter__(self):
            return self.resp

        def __exit__(self, *_a):
            self.resp.close()
            return False

    class _MockHttp:
        def stream(self, *_a, **_kw):
            return _StreamCtx()

    class _MockGateway:
        model = "gpt-6.2-astra"
        reasoning_effort = "xhigh"
        stream = True
        url = "https://mock.invalid/v1/chat/completions"
        request_timeout_s = 30.0
        _http = _MockHttp()

        def body(self, messages, tools, tool_choice="auto"):
            return {"model": self.model, "messages": messages, "tools": tools}

        def ask(self, *_a, **_kw):
            fallback_called[0] = True
            raise AssertionError("Cancelled stream must NEVER fall back to Gateway.ask!")

    cfg = DuplexConfig(
        mode="robodive_v2",
        stream_fast_cancel_httpx=True,
        pinned_model="gpt-6.2-astra",
        pinned_reasoning_effort="xhigh",
    )
    adapter = StreamingGatewayAdapter(_MockGateway(), config=cfg)
    cancel_ev = threading.Event()
    t_cancel_box = [0.0]

    def _trigger_cancel() -> None:
        assert entered_iter_ev.wait(timeout=1.0)
        time.sleep(0.01)
        t_cancel_box[0] = time.monotonic()
        cancel_ev.set()

    th = threading.Thread(target=_trigger_cancel, daemon=True)
    th.start()
    rep = adapter.ask_streaming(
        [{"role": "user", "content": "hi"}],
        [],
        deadline=time.monotonic() + 10.0,
        cancel_event=cancel_ev,
    )
    abort_ms = (time.monotonic() - t_cancel_box[0]) * 1000.0
    th.join(timeout=1.0)

    assert rep.cancelled is True
    assert not fallback_called[0]
    assert abort_ms < 50.0, f"Expected <50ms abort, got {abort_ms:.2f}ms"
    assert rep.cancel_latency_ms < 50.0


# ---------------------------------------------------------------------------
# 7. Late-Bound Symbolic K=2 (`_live_thing`, `_live_fk`, 0ms tail wait, guards)
# ---------------------------------------------------------------------------
def test_late_bound_symbolic_k2_binding_zero_tail_wait_and_commit_guards() -> None:
    cfg = DuplexConfig(
        mode="robodive_v2",
        enable_k2_double_buffer=True,
        enable_late_bound_k2=True,
        late_bound_k2_min_remaining_s=4.0,
        late_bound_k2_bind_progress_frac=0.70,
    )
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()
    db = DoubleBufferCoordinator(cfg, safety, tracker)
    try:
        t_init = LateBoundThing(label="target_a", center=(0.40, 0.10, 0.05), frame_id=10)
        fk_init = {"tcp_xyz": [0.30, 0.0, 0.20], "holding": False}
        lb_ctx = LateBoundContext(
            initial_things={"target_a": t_init},
            initial_fk=fk_init,
            frame_id=10,
            generation=safety.generation,
        )

        # Read-only helpers work cleanly
        ns = lb_ctx.namespace()
        assert ns["_live_thing"]("target_a").center == (0.40, 0.10, 0.05)
        assert ns["_live_fk"]()["tcp_xyz"] == [0.30, 0.0, 0.20]

        def quick_planner(msgs, fk, fb, cancel_ev):
            code = "t = _live_thing('target_a')\nrobot.goto('left', t.center)"
            rep = StreamingReply(
                text="",
                calls=[{"id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}],
                finish_reason="tool_calls",
                usage={"prompt": 100, "completion": 20},
                model="claude-haiku-5-5",
                tier="tier_f",
            )
            return code, rep, [{"op": "goto", "arm": "left"}]

        # Gate 1: rejects non-fast companion model
        ok_nf, why_nf = db.spawn_late_bound_standby(
            planner_fn=quick_planner,
            messages_snapshot=[{"role": "user", "content": "go"}],
            predicted_start_fk=fk_init,
            late_bound_ctx=lb_ctx,
            remaining_est_s=6.0,
            progress_frac=0.20,
            is_fast_companion=False,
        )
        assert not ok_nf and "fast_companion" in why_nf

        # Gate 2: rejects short motion (< 4.0s)
        ok_sh, why_sh = db.spawn_late_bound_standby(
            planner_fn=quick_planner,
            messages_snapshot=[{"role": "user", "content": "go"}],
            predicted_start_fk=fk_init,
            late_bound_ctx=lb_ctx,
            remaining_est_s=2.5,
            progress_frac=0.20,
            is_fast_companion=True,
            fast_model_name="claude-haiku-5-5",
        )
        assert not ok_sh and "too_short" in why_sh

        # Gate 3: launches cleanly on >= 4.0s motion + fast companion, binds at 70% tail in <30ms with silent 2cm rebind!
        ok_go, _ = db.spawn_late_bound_standby(
            planner_fn=quick_planner,
            messages_snapshot=[{"role": "user", "content": "go"}],
            predicted_start_fk=fk_init,
            late_bound_ctx=lb_ctx,
            remaining_est_s=6.0,
            progress_frac=0.20,
            is_fast_companion=True,
            fast_model_name="claude-haiku-5-5",
        )
        assert ok_go
        # Wait for fast planner to finish
        for _ in range(50):
            if db._standby is not None:
                break
            time.sleep(0.005)
        assert db._standby is not None

        # Before 70% tail -> does not bind yet
        assert db.bind_late_bound_at_tail(progress_frac=0.50, fresh_things={}, fresh_fk=fk_init, frame_id=12) is None

        # At 70% tail -> binds fresh coordinates with 2cm silent drift in <30ms!
        t_fresh = LateBoundThing(label="target_a", center=(0.42, 0.10, 0.05), frame_id=15)
        verdict = db.bind_late_bound_at_tail(
            progress_frac=0.72,
            fresh_things={"target_a": t_fresh},
            fresh_fk=fk_init,
            frame_id=15,
            min_frame_id=12,
        )
        assert verdict is not None and verdict.ok and verdict.bind_latency_ms < 30.0
        assert verdict.reason == "silent_rebound"
        assert lb_ctx._live_thing("target_a").center == (0.42, 0.10, 0.05)

        swap_ok = db.await_and_validate_swap(fk_init, cell_ok=True, min_frame_id=12)
        assert swap_ok.accepted and swap_ok.tail_wait_s == 0.0

        # Gate 4: Zero tail wait — if fast draft isn't finished when motion ends, discard in 0ms!
        block_ev = threading.Event()

        def slow_planner(msgs, fk, fb, cancel_ev):
            block_ev.wait(timeout=2.0)
            return quick_planner(msgs, fk, fb, cancel_ev)

        ok_z, _ = db.spawn_late_bound_standby(
            planner_fn=slow_planner,
            messages_snapshot=[{"role": "user", "content": "go"}],
            predicted_start_fk=fk_init,
            late_bound_ctx=lb_ctx,
            remaining_est_s=5.0,
            progress_frac=0.20,
            is_fast_companion=True,
            fast_model_name="claude-haiku-5-5",
        )
        assert ok_z
        t_z0 = time.monotonic()
        swap_z = db.await_and_validate_swap(fk_init, cell_ok=True)
        z_ms = (time.monotonic() - t_z0) * 1000.0
        block_ev.set()
        assert not swap_z.accepted and swap_z.reason == "k2_zero_tail_wait_not_ready"
        assert swap_z.tail_wait_s == 0.0 and z_ms < 30.0

        # Gate 5: Fail-closed commit guard blocks irreversible release on uncertainty / large drift (>5cm)
        lb_bad = LateBoundContext(
            initial_things={"target_a": t_init},
            initial_fk=fk_init,
            frame_id=10,
            generation=safety.generation,
        )
        v_drift = lb_bad.bind_fresh_coordinates(
            fresh_things={"target_a": LateBoundThing(label="target_a", center=(0.55, 0.10, 0.05), frame_id=16)},
            fresh_fk=fk_init,
            frame_id=16,
            generation=safety.generation,
            expected_generation=safety.generation,
        )
        assert not v_drift.ok and v_drift.uncertain
        v_rel = lb_bad.validate_commit(
            code="robot.gripper('left', 'open')",
            min_frame_id=10,
            expected_generation=safety.generation,
        )
        assert not v_rel.ok and "irreversible_release_blocked" in v_rel.reason
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 8. Full #6 D4 Telemetry, Conservation & deploy_robodive_v2.yml max_turns=50
# ---------------------------------------------------------------------------
def test_d4_telemetry_tracker_conservation_and_deploy_max_turns_50(monkeypatch: pytest.MonkeyPatch) -> None:
    t_box = [0.0]

    def clk() -> float:
        return t_box[0]

    tr = LatencyBreakdownTracker(mode="robodive_v2", clock=clk)
    tr.start_episode()
    with tr.span("cloud_wait"):
        t_box[0] += 3.5
    tr.record_cloud_turn_timing(ttft_s=2.0, total_s=3.5)
    tr.record_model_turn(
        "gpt-6.2-astra",
        effort="xhigh",
        usage={"prompt": 4000, "completion": 120, "cached": 3400, "reasoning": 40},
    )
    with tr.span("perception_wait"):
        t_box[0] += 0.8
    with tr.span("sim_motion"):
        t_box[0] += 4.2
    tr.record_ipc_poll(0.35)
    tr.record_compaction(0.0, is_async_bg=False)
    tr.record_compaction(1.4, is_async_bg=True)
    tr.record_action_chunk_stats(chunk_k_mean=3.2, get_obs_calls=45, take_action_calls=144)
    tr.record_model_turn(
        "claude-haiku-5-5",
        effort="low",
        usage={"prompt": 2000, "completion": 90, "cached": 1600, "reasoning": 0},
    )
    tr.record_turn(2)
    b = tr.finalize()

    # Conservation law preserved to 1e-6!
    primary_sum = b.sim_motion_s + b.cloud_wait_s + b.render_s + b.perception_wait_s + b.sys0_plan_s + b.overhead_s
    assert abs(primary_sum - b.completion_time_s) < 1e-5
    # All #6 D4 fields populated accurately
    assert b.cloud_ttft_s == pytest.approx(2.0)
    assert b.cloud_decode_s == pytest.approx(1.5)
    assert b.perception_s == pytest.approx(0.8)
    assert b.ipc_poll_s == pytest.approx(0.35)
    assert b.compaction_s == pytest.approx(0.0)
    assert b.async_compaction_bg_s == pytest.approx(1.4)
    assert b.chunk_k_mean == pytest.approx(3.2)
    assert b.get_obs_calls == 45 and b.take_action_calls == 144
    assert b.model_call_counts == {"gpt-6.2-astra": 1, "claude-haiku-5-5": 1}
    assert b.model_ratios == {"gpt-6.2-astra": 0.5, "claude-haiku-5-5": 0.5}
    assert b.prompt_tokens == 6000 and b.cached_tokens == 5000
    assert b.prompt_cache_hit_ratio == pytest.approx(5000 / 6000, abs=1e-3)

    # deploy_robodive_v2.yml locked to max_turns: 50 and skills: false
    yml_txt = (REPO_ROOT / "robodive_v2/eval/deploy_robodive_v2.yml").read_text(encoding="utf-8")
    assert re.search(r"^max_turns:\s*50\b", yml_txt, re.M) is not None
    assert re.search(r"^skills:\s*false\b", yml_txt, re.M) is not None

    # with_w12_env_overrides respects env vars in robodive_v2 and ignores them in sync_baseline
    monkeypatch.setenv("ROBODIVE_EFFORT_ROUTING_MODE", "adaptive_v3_cascade")
    monkeypatch.setenv("ROBODIVE_CASCADE_FAST_MODEL", "qwen3.8-omni-flash")
    monkeypatch.setenv("ROBODIVE_ENABLE_LATE_BOUND_K2", "1")
    v2_cfg = DuplexConfig(mode="robodive_v2").with_w12_env_overrides()
    sb_cfg = DuplexConfig(mode="sync_baseline").with_w12_env_overrides()
    assert v2_cfg.effort_routing_mode == "adaptive_v3_cascade"
    assert v2_cfg.cascade_fast_model == "qwen3.8-omni-flash"
    assert v2_cfg.enable_late_bound_k2 is True
    assert sb_cfg.effort_routing_mode == "fixed" and sb_cfg.cascade_fast_model is None


# ---------------------------------------------------------------------------
# 9. diag_breakdown.py Math, 4-Dim + Tight-Contact, Futility & Fail-Closed Parity
# ---------------------------------------------------------------------------
def _mk_ep(
    task: str,
    ep_id: str,
    *,
    success: bool,
    wall_s: float,
    turns: int = 12,
    gpu_sku: str = "NVIDIA GeForce RTX 4090",
    max_turns: int = 50,
    skills: bool = False,
    use_depth: bool = False,
    model: str = "gpt-6.2-astra",
) -> Dict[str, Any]:
    return {
        "task": task,
        "episode_id": ep_id,
        "success": success,
        "completion_time_s": wall_s,
        "turns": turns,
        "gpu_sku": gpu_sku,
        "max_turns": max_turns,
        "skills": skills,
        "use_depth": use_depth,
        "model": model,
        "cloud_ttft_s": wall_s * 0.4,
        "cloud_decode_s": wall_s * 0.1,
        "perception_s": wall_s * 0.1,
        "ipc_poll_s": wall_s * 0.05,
        "sim_motion_s": wall_s * 0.25,
        "render_s": wall_s * 0.08,
        "compaction_s": 0.0,
        "idle_wait_ratio": 0.5,
        "chunk_k_mean": 3.0 if wall_s < 200 else 1.0,
        "get_obs_calls": 60 if wall_s < 200 else 200,
        "take_action_calls": 180,
        "cached_tokens": 8000,
        "prompt_tokens": 10000,
        "model_call_counts": {model: turns},
    }


def test_diag_breakdown_stats_dimensions_futility_and_fail_closed_parity(tmp_path: Path) -> None:
    # Exact McNemar verification: b=6, c=0 -> 2 * (0.5**6) = 0.03125
    mc = mcnemar_exact_test(6, 0)
    assert mc["p_value_exact"] == pytest.approx(0.03125, abs=1e-6)

    tax = load_taxonomy()
    assert sum(len(v) for v in tax["dimensions"].values()) == 34

    # Build paired 8-episode dataset spanning all 4 dimensions + tight-contact subset
    specs = [
        ("stack_blocks", "l10", True, 300.0, True, 130.0),      # Generalization
        ("hang_mugs", "l10", False, 320.0, True, 150.0),        # Generalization (v2 win)
        ("insert_tubes", "l10", False, 310.0, True, 145.0),     # Precision + Tight-Contact (v2 win)
        ("plug_in_charger", "l10", True, 290.0, True, 140.0),   # Precision + Tight-Contact
        ("organize_table", "l10", True, 340.0, True, 160.0),    # Long-Horizon
        ("fill_egg_holder", "l10", True, 280.0, True, 135.0),   # Long-Horizon
        ("swap_blocks", "l10", True, 260.0, True, 125.0),       # Memory
        ("press_by_number", "l10", False, 250.0, False, 120.0), # Memory
    ]
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    base_recs = {}
    cand_recs = {}
    for task, ep_id, b_ok, b_t, c_ok, c_t in specs:
        bd = _mk_ep(task, ep_id, success=b_ok, wall_s=b_t, turns=16)
        cd = _mk_ep(task, ep_id, success=c_ok, wall_s=c_t, turns=10)
        (base_dir / task / ep_id).mkdir(parents=True, exist_ok=True)
        (cand_dir / task / ep_id).mkdir(parents=True, exist_ok=True)
        (base_dir / task / ep_id / "result.json").write_text(json.dumps(bd), encoding="utf-8")
        (cand_dir / task / ep_id / "result.json").write_text(json.dumps(cd), encoding="utf-8")
        br = parse_episode_result(bd)
        cr = parse_episode_result(cd)
        base_recs[br.key] = br
        cand_recs[cr.key] = cr

    rep = evaluate_paired_runs(base_recs, cand_recs, official_denom=8, n_boot=2000, bootstrap_seed=7)
    assert rep["sr"]["v2_wins"] == 2 and rep["sr"]["base_wins"] == 0 and rep["sr"]["net_wins"] == 2
    assert rep["sr"]["delta_sr_pp"] == pytest.approx(25.0)
    assert rep["speed"]["common_success"]["mean_speedup"] > 2.0
    assert rep["speed"]["common_success"]["p50_speedup"] > 2.0
    assert rep["speed"]["common_success"]["p90_speedup"] > 2.0
    assert rep["dimensions"]["Generalization"]["n"] == 2
    assert rep["dimensions"]["Precision"]["n"] == 2
    assert rep["dimensions"]["Long-Horizon"]["n"] == 2
    assert rep["dimensions"]["Memory"]["n"] == 2
    assert rep["tight_contact"]["n"] == 2 and rep["tight_contact"]["v2_wins"] == 1
    assert not rep["futility_gate"]["triggered"]
    assert rep["rev503_acceptance"]["core_pass"] and rep["rev503_acceptance"]["stretch_pass"]

    # CLI execution succeeds with rc=0 and writes JSON output
    json_out = tmp_path / "diag.json"
    rc = diag_main(["--baseline", str(base_dir), "--candidate", str(cand_dir), "--official-denom", "8", "--json-out", str(json_out)])
    assert rc == 0 and json_out.is_file()

    # Futility check 1: net_wins <= -4 triggers futility stop
    fut_base = {f"t{i}::l0": parse_episode_result(_mk_ep("stack_blocks", f"l{i}", success=True, wall_s=300.0)) for i in range(6)}
    fut_cand = {
        f"t{i}::l0": parse_episode_result(_mk_ep("stack_blocks", f"l{i}", success=(i >= 4), wall_s=140.0))
        for i in range(6)
    }
    rep_fut_sr = evaluate_paired_runs(fut_base, fut_cand, n_boot=500)
    assert rep_fut_sr["futility_gate"]["triggered"] and any("net_wins=-4" in r for r in rep_fut_sr["futility_gate"]["reasons"])

    # Futility check 2: speedup < 1.15x triggers futility stop
    slow_cand = {f"t{i}::l0": parse_episode_result(_mk_ep("stack_blocks", f"l{i}", success=True, wall_s=280.0)) for i in range(6)}
    rep_fut_sp = evaluate_paired_runs(fut_base, slow_cand, n_boot=500)
    assert rep_fut_sp["futility_gate"]["triggered"] and any("speedup" in r for r in rep_fut_sp["futility_gate"]["reasons"])

    # Fail-closed #15/#20 parity assertions: gpu_sku mismatch, max_turns != 50, skills=True, use_depth=True
    b1 = parse_episode_result(_mk_ep("stack_blocks", "l0", success=True, wall_s=200.0, gpu_sku="RTX 4090"))
    c_sku = parse_episode_result(_mk_ep("stack_blocks", "l0", success=True, wall_s=100.0, gpu_sku="RTX 5090"))
    with pytest.raises(ParityViolationError, match="gpu_sku mismatch"):
        evaluate_paired_runs({b1.key: b1}, {c_sku.key: c_sku})

    c_mt = parse_episode_result(_mk_ep("stack_blocks", "l0", success=True, wall_s=100.0, gpu_sku="RTX 4090", max_turns=100))
    with pytest.raises(ParityViolationError, match="max_turns"):
        evaluate_paired_runs({b1.key: b1}, {c_mt.key: c_mt})

    c_sk = parse_episode_result(_mk_ep("stack_blocks", "l0", success=True, wall_s=100.0, gpu_sku="RTX 4090", skills=True))
    with pytest.raises(ParityViolationError, match="skills"):
        evaluate_paired_runs({b1.key: b1}, {c_sk.key: c_sk})

    c_dp = parse_episode_result(_mk_ep("stack_blocks", "l0", success=True, wall_s=100.0, gpu_sku="RTX 4090", use_depth=True))
    with pytest.raises(ParityViolationError, match="use_depth"):
        evaluate_paired_runs({b1.key: b1}, {c_dp.key: c_dp})

    # CLI exits rc=2 on parity mismatch
    bad_cand_dir = tmp_path / "bad_cand"
    (bad_cand_dir / "stack_blocks" / "l10").mkdir(parents=True, exist_ok=True)
    (bad_cand_dir / "stack_blocks" / "l10" / "result.json").write_text(
        json.dumps(_mk_ep("stack_blocks", "l10", success=True, wall_s=130.0, gpu_sku="NVIDIA GeForce RTX 5090")),
        encoding="utf-8",
    )
    assert diag_main(["--baseline", str(base_dir), "--candidate", str(bad_cand_dir)]) == 2


# ---------------------------------------------------------------------------
# 10. Zero Upstream Diff & Static Compliance Scan
# ---------------------------------------------------------------------------
def test_w12_duplex_zero_upstream_diff_and_compliance_scan() -> None:
    out = subprocess.check_output(
        ["git", "diff", "--name-only", "hexashell/", "xpolicylab/"],
        cwd=str(REPO_ROOT),
    ).decode("utf-8").strip()
    assert out == "", f"Upstream files modified: {out}"

    bad_tasks = re.compile(
        r"\b(insert_tubes|insert_key|plug_in_charger|fasten_screws|press_by_number|"
        r"stack_blocks|organize_table|arrange_largest|fill_egg_holder|open_drawer|"
        r"close_drawer|sort_blocks|fold_cloth|screwdriver|charger|egg_holder)\b",
        re.I,
    )
    bad_persist = re.compile(r"\b(pickle|sqlite3|shelve|memory_bank|skill_bank)\b|skills\s*=\s*True")
    bad_oracle = re.compile(r"\b(get_contact_forces|get_world_pose|check_success|is_success|use_depth\s*=\s*True)\b")
    for p in sorted((REPO_ROOT / "robodive_v2").rglob("*.py")):
        if "/tests/" in str(p) or p.name.startswith("test_"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        assert not bad_tasks.search(text), f"Task hardcode in {p}"
        assert not bad_persist.search(text), f"Persistence/skills in {p}"
        assert not bad_oracle.search(text), f"Oracle/depth in {p}"



# ---------------------------------------------------------------------------
# 11. Anthropic cache_control Breakpoints & Cache Read/Creation Telemetry (#61/#62/#63)
# ---------------------------------------------------------------------------
def test_anthropic_cache_control_breakpoints_and_usage_telemetry() -> None:
    assert is_anthropic_claude_model("claude-haiku-5-5") is True
    assert is_anthropic_claude_model("anthropic/claude-haiku-5-5") is True
    assert is_anthropic_claude_model("gpt-6.2-astra") is False
    assert is_anthropic_claude_model("qwen3.8-omni-flash") is False

    orig_msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "RoboDojo system prompt (8.5k tokens)"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Turn 0 initial scene"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
            ],
        },
        {"role": "assistant", "content": "move 1"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Turn 1 obs"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBB"}},
            ],
        },
        {"role": "assistant", "content": "move 2"},
        {"role": "user", "content": "Turn 2 latest obs"},
    ]

    # Non-Claude models remain untouched (no Anthropic cache_control injected)
    for non_claude in ("gpt-6.2-astra", "qwen3.8-omni-flash"):
        untouched = inject_anthropic_cache_control(orig_msgs, model_name=non_claude)
        assert isinstance(untouched[0]["content"], str)
        assert "cache_control" not in json.dumps(untouched)

    # Claude model gets exactly 2 ephemeral breakpoints: system prompt + last stable prior user msg (index 3)
    cc_msgs = inject_anthropic_cache_control(orig_msgs, model_name="claude-haiku-5-5")
    # Original list strictly untouched!
    assert isinstance(orig_msgs[0]["content"], str)
    assert "cache_control" not in json.dumps(orig_msgs)
    # Breakpoint #1: system prompt converted to text block with ephemeral cache_control
    assert isinstance(cc_msgs[0]["content"], list)
    assert cc_msgs[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # Breakpoint #2: penultimate stable user message (Turn 1 obs, idx 3) last content block tagged
    assert cc_msgs[3]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    # Newest message (idx 5) is NOT tagged; Turn 0 (idx 1) has no stale duplicate tag
    assert "cache_control" not in json.dumps(cc_msgs[1])
    assert "cache_control" not in json.dumps(cc_msgs[5])
    # Re-injecting on already-tagged messages strips stale breakpoints so count stays <= 2
    cc_msgs2 = inject_anthropic_cache_control(cc_msgs + [{"role": "assistant", "content": "m3"}, {"role": "user", "content": "Turn 3"}], model_name="claude-haiku-5-5")
    assert json.dumps(cc_msgs2).count("ephemeral") == 2

    # CascadingStreamingGateway injects cache_control on Tier-F claude-haiku-5-5 and NOT on Tier-H Astra fallback!
    captured_fast_bodies: List[Dict[str, Any]] = []
    captured_primary_bodies: List[Dict[str, Any]] = []

    def fast_factory(body: Dict[str, Any]) -> List[str]:
        captured_fast_bodies.append(body)
        c1 = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_h1",
                                "type": "function",
                                "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto('left', (0.3, 0.0, 0.2))"})},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        # Anthropic-style usage payload with cache_read_input_tokens & cache_creation_input_tokens
        c2 = {
            "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
            "usage": {
                "prompt_tokens": 8561,
                "completion_tokens": 45,
                "cache_read_input_tokens": 8543,
                "cache_creation_input_tokens": 18,
            },
        }
        return [json.dumps(c1), json.dumps(c2), "[DONE]"]

    def primary_factory(body: Dict[str, Any]) -> List[str]:
        captured_primary_bodies.append(body)
        return _make_tool_sse("robot.goto('left', (0.3, 0.0, 0.2))", call_id="call_a1")

    cascade = CascadingStreamingGateway(
        primary=StreamingGatewayAdapter(stream_factory=primary_factory),
        fast=StreamingGatewayAdapter(stream_factory=fast_factory, bypass_ceiling_pin=True),
        ceiling_model="gpt-6.2-astra",
        fast_model="claude-haiku-5-5",
        base_effort="xhigh",
    )
    rep_f = cascade.ask_streaming(orig_msgs, [], deadline=time.monotonic() + 30.0, tier="tier_f")
    assert rep_f.tier == "tier_f"
    assert len(captured_fast_bodies) == 1
    assert json.dumps(captured_fast_bodies[0]["messages"]).count("ephemeral") == 2
    # Anthropic cache_read_input_tokens & cache_creation_input_tokens parsed cleanly!
    assert rep_f.usage["cached"] == 8543
    assert rep_f.usage["cache_creation"] == 18
    assert rep_f.usage["prompt"] == 8561

    # Also verify pure Anthropic usage (input_tokens = non-cached remainder only) normalizes total prompt cleanly
    u_anth = _read_usage({"input_tokens": 18, "output_tokens": 40, "cache_read_input_tokens": 8543, "cache_creation_input_tokens": 0})
    assert u_anth["cached"] == 8543 and u_anth["prompt"] == 8561 and u_anth["cache_creation"] == 0

    # Tracker records cached_tokens, cache_creation_tokens, and 99.8% prompt_cache_hit_ratio!
    tr = LatencyBreakdownTracker(mode="robodive_v2")
    tr.start_episode()
    tr.record_model_turn("claude-haiku-5-5", effort="low", usage=rep_f.usage)
    bd = tr.finalize()
    assert bd.cached_tokens == 8543
    assert bd.cache_creation_tokens == 18
    assert bd.prompt_tokens == 8561
    assert bd.prompt_cache_hit_ratio == pytest.approx(8543 / 8561, abs=1e-3)
    assert bd.token_usage_by_model["claude-haiku-5-5"]["cache_creation"] == 18



# ---------------------------------------------------------------------------
# 12. Live-Smoke Regression (#66/#67): Real HexaGateway Cascade Build, Vision Parity, K=2 Fast Gate
# ---------------------------------------------------------------------------
def test_w12_live_smoke_regressions_cascade_build_vision_parity_and_k2_fast_gate() -> None:
    from hexashell.runtime.llm import Gateway as HexaGateway
    from robodive_v2.duplex.engine import DuplexEpisodeRunner

    # 1) _build_cascade_gateway MUST instantiate real HexaGateway(base_url=...) with zero TypeError!
    primary_gw = HexaGateway(
        base_url="https://llm-gateway.example/v1",
        api_key="test-key-123",
        model="gpt-6.2-astra",
        reasoning_effort="xhigh",
        stream=True,
    )
    events: List[Dict[str, Any]] = []
    class _FakeSettings:
        api_base = "https://llm-gateway.example/v1"
        api_key_file = ""
        model = "gpt-6.2-astra"
        max_tokens = 32000
        ca_file = ""

        def api_key(self) -> str:
            return "sk-bound-method-key"

    fake_ep = type(
        "Ep",
        (),
        {
            "s": _FakeSettings(),
            "gateway": primary_gw,
            "rec": type("Rec", (), {"event": lambda self, ev: events.append(ev)})(),
        },
    )()
    cfg = DuplexConfig(
        mode="robodive_v2",
        effort_routing_mode="adaptive_v3_cascade",
        cascade_fast_model="qwen3.8-omni-flash",
        enable_prompt_cache_key=True,
        vision_window_symmetric_parity=True,
    )
    runner = DuplexEpisodeRunner(cfg)
    runner._active_model_name = "gpt-6.2-astra"
    primary_adapter = StreamingGatewayAdapter(primary_gw, config=cfg)
    cgw = runner._build_cascade_gateway(
        fake_ep,
        primary_adapter=primary_adapter,
        fast_model="qwen3.8-omni-flash",
        base_effort="xhigh",
        fast_effort="low",
        ep_cache_id="ep1234",
    )
    try:
        assert cgw is not None, f"Cascade gateway init failed: {events}"
        assert cgw.fast_model == "qwen3.8-omni-flash"
        assert cgw.fast.gateway.model == "qwen3.8-omni-flash"
        assert cgw.fast.gateway.url == "https://llm-gateway.example/v1/chat/completions"
        auth_val = str(cgw.fast.gateway._http.headers.get("authorization") or "")
        assert auth_val == "Bearer test-key-123" and "<bound method" not in auth_val
        assert any(e.get("kind") == "cascade_gateway_ready" for e in events)
        assert not any(e.get("kind") == "cascade_gateway_init_error" for e in events)
        # Also test bound-method Settings.api_key() fallback when gateway has no Authorization header
        primary_gw_no_auth = HexaGateway(
            base_url="https://llm-gateway.example/v1",
            api_key="",
            model="gpt-6.2-astra",
            reasoning_effort="xhigh",
            stream=True,
        )
        try:
            fake_ep.gateway = primary_gw_no_auth
            cgw2 = runner._build_cascade_gateway(
                fake_ep,
                primary_adapter=StreamingGatewayAdapter(primary_gw_no_auth, config=cfg),
                fast_model="qwen3.8-omni-flash",
                base_effort="xhigh",
                fast_effort="low",
                ep_cache_id="ep5678",
            )
            assert cgw2 is not None
            try:
                assert cgw2.fast.gateway._http.headers.get("authorization") == "Bearer sk-bound-method-key"
            finally:
                cgw2.fast.gateway.close()
        finally:
            primary_gw_no_auth.close()
    finally:
        primary_gw.close()
        if cgw is not None:
            cgw.fast.gateway.close()

    # 2) should_spawn_k2 under adaptive_v3_cascade uses fast-companion P50 (~1.8s), NOT slow 7.0s!
    router = AdaptiveEffortRouter(
        mode="adaptive_v3_cascade",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        cascade_fast_model="qwen3.8-omni-flash",
    )
    ok_45, eff_45, why_45 = router.should_spawn_k2(4.5, holding_now=False, stream_done=True, is_bimanual=True)
    assert ok_45 is True and eff_45 == "none"
    ok_15, _, why_15 = router.should_spawn_k2(1.5, holding_now=False, stream_done=True, is_bimanual=True)
    assert ok_15 is False and "no_overlap" in why_15

    # Once LOCKED_BASE, K=2 is cleanly skipped (never pay slow xhigh speculative tail!)
    router.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=3, prev_stuck=True, is_bimanual=True))
    ok_lb, _, why_lb = router.should_spawn_k2(8.0, holding_now=False, stream_done=True, is_bimanual=True)
    assert ok_lb is False and why_lb == "k2_skip_locked_base"

    # 3) HysteresisVisionWindow symmetric_parity=True tracks prefix_stable_turns on 90/60 window
    win = HysteresisVisionWindow(
        images_max=90,
        images_low=60,
        bytes_max=10_000_000,
        head_messages=2,
        symmetric_parity=True,
        baseline_images_max=90,
        baseline_images_low=60,
    )
    conv_stub = type(
        "Conv",
        (),
        {
            "head": 2,
            "images_max": 90,
            "images_low": 60,
            "bytes_max": 10_000_000,
            "messages": [{"role": "system", "content": "sys"}, _make_img_msg(0, pinned=True)],
            "trim": lambda self: [],
            "live_counts": lambda self: (1, 1000),
        },
    )()
    win.apply_to_conversation(conv_stub)
    conv_stub.messages.append({"role": "assistant", "content": "ok"})
    conv_stub.messages.append(_make_img_msg(1))
    win.apply_to_conversation(conv_stub)
    tel = win.telemetry_dict()
    assert tel["symmetric_parity"] is True and tel["prefix_stable_turns"] == 1



# ---------------------------------------------------------------------------
# 13. #94 Live Probe Fix: qwen*-flash Cascade Sends reasoning_effort="none"
# ---------------------------------------------------------------------------
def test_qwen_flash_cascade_uses_reasoning_effort_none_on_wire() -> None:
    from robodive_v2.duplex.effort_router import clamp_effort_downward, is_qwen_flash_model

    assert is_qwen_flash_model("qwen3.8-omni-flash") is True
    assert is_qwen_flash_model("claude-haiku-5-5") is False
    assert clamp_effort_downward("none", ceiling="xhigh") == "none"
    assert clamp_effort_downward("none", ceiling="low") == "none"

    # AdaptiveEffortRouter defaults fast_effort="none" for qwen3.8-omni-flash and "low" for claude-haiku-5-5
    r_qwen = AdaptiveEffortRouter(
        mode="adaptive_v3_cascade",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        cascade_fast_model="qwen3.8-omni-flash",
    )
    d_q = r_qwen.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=3, is_bimanual=True))
    assert d_q.tier == "tier_f" and d_q.target_model == "qwen3.8-omni-flash" and d_q.effort == "none"

    r_haiku = AdaptiveEffortRouter(
        mode="adaptive_v3_cascade",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        cascade_fast_model="claude-haiku-5-5",
    )
    d_h = r_haiku.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=3, is_bimanual=True))
    assert d_h.tier == "tier_f" and d_h.target_model == "claude-haiku-5-5" and d_h.effort == "low"

    # Wire body sent by CascadingStreamingGateway carries reasoning_effort="none" for qwen3.8-omni-flash!
    captured_fast: List[Dict[str, Any]] = []
    captured_primary: List[Dict[str, Any]] = []
    cascade = CascadingStreamingGateway(
        primary=StreamingGatewayAdapter(stream_factory=lambda b: (captured_primary.append(b) or _make_tool_sse("x=1"))),
        fast=StreamingGatewayAdapter(stream_factory=lambda b: (captured_fast.append(b) or _make_tool_sse("x=2")), bypass_ceiling_pin=True),
        ceiling_model="gpt-6.2-astra",
        fast_model="qwen3.8-omni-flash",
        base_effort="xhigh",
        fast_effort="low",  # auto-coerced to "none" for qwen*-flash!
    )
    rep_f = cascade.ask_streaming([{"role": "user", "content": "move"}], [], deadline=time.monotonic() + 30.0, tier="tier_f")
    assert rep_f.tier == "tier_f" and rep_f.reasoning_effort == "none"
    assert captured_fast[0]["reasoning_effort"] == "none"

    rep_h = cascade.ask_streaming([{"role": "user", "content": "move"}], [], deadline=time.monotonic() + 30.0, tier="tier_h")
    assert rep_h.tier == "tier_h" and rep_h.reasoning_effort == "xhigh"
    assert captured_primary[0]["reasoning_effort"] == "xhigh"



# ---------------------------------------------------------------------------
# 14. KML Cascade Allowlist (#104/#105/#106): gpt-5.6-luna/5.4-nano/5.6-sol-fast/qwen3.8-27b + ResponsesApiGateway
# ---------------------------------------------------------------------------
def test_kml_cascade_allowlist_zero_thinking_and_responses_gateway_selection() -> None:
    from robodive_v2.duplex.engine import DuplexEpisodeRunner
    from robodive_v2.duplex.responses_gateway import ResponsesApiGateway

    # All 4 KML verified models pass downward-only guard under gpt-6.2-astra
    for m in ("gpt-5.6-luna", "gpt-5.4-nano", "gpt-5.6-sol-fast", "qwen3.8-27b"):
        assert validate_downward_cascade_model(ceiling_model="gpt-6.2-astra", fast_model=m) == m

    # gpt-6-luna remains permanently disqualified (#14/#104/#105)
    with pytest.raises(ComplianceError):
        validate_downward_cascade_model(ceiling_model="gpt-6.2-astra", fast_model="gpt-6-luna")

    # gpt-5.6-luna & gpt-5.4-nano auto-select effort="none"; gpt-5.6-sol-fast & qwen3.8-27b keep "low"
    for m_none in ("gpt-5.6-luna", "gpt-5.4-nano"):
        r = AdaptiveEffortRouter(
            mode="adaptive_v3_cascade",
            base_effort="xhigh",
            ceiling_model="gpt-6.2-astra",
            cascade_fast_model=m_none,
        )
        d = r.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=3, is_bimanual=True))
        assert d.tier == "tier_f" and d.target_model == m_none and d.effort == "none"

    for m_low in ("gpt-5.6-sol-fast", "qwen3.8-27b"):
        r = AdaptiveEffortRouter(
            mode="adaptive_v3_cascade",
            base_effort="xhigh",
            ceiling_model="gpt-6.2-astra",
            cascade_fast_model=m_low,
        )
        d = r.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=3, is_bimanual=True))
        assert d.tier == "tier_f" and d.target_model == m_low and d.effort == "low"

    # When primary runs on /v1/responses (KML Copilot :4141), gpt-5.6-luna builds ResponsesApiGateway + prompt_cache_key + effort="none"!
    primary_resp = ResponsesApiGateway(
        "http://127.0.0.1:4141/v1",
        "kml-test-key",
        "gpt-6.2-astra",
        reasoning_effort="xhigh",
        stream=True,
        prompt_cache_key="ep:tierH",
    )
    events: List[Dict[str, Any]] = []
    fake_ep = type(
        "Ep",
        (),
        {
            "s": type(
                "S",
                (),
                {
                    "api_base": "http://127.0.0.1:4141/v1",
                    "api_key": lambda self: "kml-test-key",
                    "api_key_file": "",
                    "model": "gpt-6.2-astra",
                    "max_tokens": 32000,
                    "ca_file": "",
                },
            )(),
            "gateway": primary_resp,
            "rec": type("Rec", (), {"event": lambda self, ev: events.append(ev)})(),
        },
    )()
    cfg_kml = DuplexConfig(
        mode="robodive_v2",
        api_protocol="responses",
        effort_routing_mode="adaptive_v3_cascade",
        cascade_fast_model="gpt-5.6-luna",
        enable_prompt_cache_key=True,
    )
    runner = DuplexEpisodeRunner(cfg_kml)
    runner._active_model_name = "gpt-6.2-astra"
    cgw = runner._build_cascade_gateway(
        fake_ep,
        primary_adapter=StreamingGatewayAdapter(primary_resp, config=cfg_kml),
        fast_model="gpt-5.6-luna",
        base_effort="xhigh",
        fast_effort="low",
        ep_cache_id="kml99",
    )
    try:
        assert cgw is not None
        assert isinstance(cgw.fast.gateway, ResponsesApiGateway)
        assert cgw.fast.gateway.model == "gpt-5.6-luna"
        assert cgw.fast.gateway.reasoning_effort == "none"
        assert cgw.fast.gateway.prompt_cache_key == "robodive-kml99:tierF"
        assert any(e.get("kind") == "cascade_gateway_ready" and e.get("fast_protocol") == "responses" for e in events)
    finally:
        primary_resp.close()
        if cgw is not None:
            cgw.fast.gateway.close()


# ---------------------------------------------------------------------------
# 11. Wave-12 KV-Cache `input[0] role="developer"` & BRACE Non-Strike Precision
# ---------------------------------------------------------------------------
def test_responses_gateway_system_as_developer_input_for_kv_cache() -> None:
    from robodive_v2.duplex.responses_gateway import (
        ResponsesApiGateway,
        chat_messages_to_responses_input,
    )

    msgs = [
        {"role": "system", "content": "You control a two-arm robot."},
        {"role": "user", "content": [{"type": "text", "text": "Move carefully."}]},
    ]
    # Default preserves top-level instructions (100% sync_baseline parity)
    instr_def, items_def = chat_messages_to_responses_input(msgs)
    assert instr_def == "You control a two-arm robot."
    assert len(items_def) == 1 and items_def[0]["role"] == "user"

    # Developer input[0] omits top-level instructions so Responses backends cache system prompt
    instr_dev, items_dev = chat_messages_to_responses_input(msgs, system_as_input_role="developer")
    assert instr_dev is None
    assert len(items_dev) == 2
    assert items_dev[0] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "You control a two-arm robot."}],
    }
    assert items_dev[1]["role"] == "user"

    gw_dev = ResponsesApiGateway(
        base_url="http://127.0.0.1:4141/v1",
        api_key="dummy",
        model="gpt-6.2-astra",
        reasoning_effort="xhigh",
        prompt_cache_key="rd-cache-dev",
        system_as_input_role="developer",
    )
    try:
        body = gw_dev.body(msgs, tools=[])
        assert "instructions" not in body
        assert body["input"][0]["role"] == "developer"
        assert body["prompt_cache_key"] == "rd-cache-dev"
        assert gw_dev.settings().get("system_as_input_role") == "developer"
    finally:
        gw_dev.close()


def test_brace_voluntary_zoom_and_localized_partly_hidden_do_not_burn_strikes() -> None:
    router = AdaptiveEffortRouter(
        mode="adaptive_v3_cascade",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        cascade_fast_model="gpt-5.6-sol-fast",
        cascade_fast_effort="low",
    )
    # Turn 0 -> Tier-H
    d0 = router.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=0))
    assert d0.tier == "tier_h"

    # Turn 1: localized Thing with benign "partly hidden" -> 1-turn Tier-H check, 0 strikes!
    d1 = router.select_effort(
        EffortRoutingContext(
            turn_index=1,
            measured_thing_count=3,
            prev_stdout=(
                "Thing#1 'at (131, 261)'  center (-0.392, -0.150, 0.771)  2 views ±2mm "
                "⚠ partly hidden: may reach up to 60 mm further"
            ),
            is_bimanual=True,
        )
    )
    assert d1.tier == "tier_h" and d1.reason == "brace_partly_hidden_1turn"
    assert router.telemetry_dict()["brace_strike"] == 0

    # Turn 2: clean -> immediately enters Tier-F cruise!
    d2 = router.select_effort(
        EffortRoutingContext(turn_index=2, measured_thing_count=3, prev_stdout="Both: 15 steps", is_bimanual=True)
    )
    assert d2.tier == "tier_f" and d2.target_model == "gpt-5.6-sol-fast"

    # Turns 3..6: 4 repeated voluntary crop/zoom turns -> NEVER lock episode or burn strikes!
    for idx in range(3, 7):
        dz = router.select_effort(
            EffortRoutingContext(
                turn_index=idx,
                measured_thing_count=3,
                prev_had_contact_zoom=True,
                prev_stdout="Camera left_wrist: 640x480",
                is_bimanual=True,
            )
        )
        assert dz.tier == "tier_h" and dz.reason == "brace_precision_zoom_1turn"
    assert router.telemetry_dict()["brace_strike"] == 0
    assert router.telemetry_dict()["final_phase"] != "locked_base"

    # Turn 7: next clean turn immediately resumes Tier-F!
    d7 = router.select_effort(
        EffortRoutingContext(turn_index=7, measured_thing_count=3, prev_stdout="Move left: 8 steps", is_bimanual=True)
    )
    assert d7.tier == "tier_f" and d7.target_model == "gpt-5.6-sol-fast"

    # Genuine unlocalized failure (NOT FOUND without center) STILL burns BRACE strike #1!
    d8 = router.select_effort(
        EffortRoutingContext(
            turn_index=8,
            measured_thing_count=3,
            prev_stdout="Thing#1 NOT FOUND",
            is_bimanual=True,
        )
    )
    assert d8.tier == "tier_h" and d8.reason == "brace_anomaly_1_recovery_2turns"
    assert router.telemetry_dict()["brace_strike"] == 1


def test_brace_non_sticky_long_horizon_recovery_and_stuck_only_lock() -> None:
    router = AdaptiveEffortRouter(
        mode="adaptive_v3_cascade",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        cascade_fast_model="gpt-5.6-luna",
        cascade_fast_effort="none",
        brace_lock_on_strike3=False,
        brace_anomaly1_turns=1,
        brace_anomaly2_turns=2,
        brace_decay_clean_turns=1,
    )
    # Replay long 20-turn episode with sporadic bumps on T1, T2, T6 (like PreGate organize_table)
    tier_f_turns = 0
    for t in range(20):
        prev_out = "Both: 12 steps"
        prev_err = False
        if t == 1:
            prev_out = "Thing#8 ⚠ the cameras agree only roughly (58%)"
        elif t == 2:
            prev_out = "Spot ⚠ 1 view"
        elif t == 6:
            prev_err = True
            prev_out = "NotExecuted: NOT reachable"
        d = router.select_effort(
            EffortRoutingContext(
                turn_index=t,
                measured_thing_count=3 if t > 0 else 0,
                prev_had_error=prev_err,
                prev_stdout=prev_out,
                is_bimanual=True,
            )
        )
        if d.tier == "tier_f":
            assert d.target_model == "gpt-5.6-luna" and d.effort == "none"
            tier_f_turns += 1
    assert router.telemetry_dict()["final_phase"] != "locked_base"
    # Instead of 0/20 locked_base, >=14/20 (70%+) cleanly cruise on Tier-F!
    assert tier_f_turns >= 14

    # Genuine stuck_detector deadlock STILL locks LOCKED_BASE immediately
    d_stuck = router.select_effort(
        EffortRoutingContext(
            turn_index=20,
            measured_thing_count=3,
            prev_stuck=True,
            is_bimanual=True,
        )
    )
    assert d_stuck.tier == "tier_h" and d_stuck.reason == "brace_stuck_locked_base"
    assert router.telemetry_dict()["final_phase"] == "locked_base"


def test_zero_motion_perception_nudge_does_not_lock_brace_base() -> None:
    from robodive_v2.duplex.stuck_detector import EmbodiedStuckDetector

    sd = EmbodiedStuckDetector()
    # Turn 1..3 pure perception/geometry turns emit mild `zero_motion_stagnation` nudge
    for t in (1, 2, 3):
        v = sd.observe(
            turn_idx=t,
            call_names=("measure", "to_world"),
            fk_after={"at": (0.1, 0.2, 0.9), "holding": False},
            had_motion=False,
            had_error=False,
            hard_anomaly=False,
            grasp_empty=False,
            no_effect=False,
            not_executed=False,
        )
    assert sd.nudges_emitted == 1
    assert v.pattern == "zero_motion_stagnation"
    # MUST NOT trigger hard_stuck_triggered / LOCKED_BASE!
    assert sd.hard_stuck_triggered is False

    # 3 consecutive repeated BLOCKED at same pose (`repeat_abort`) DOES trigger hard_stuck_triggered!
    for t in (4, 5, 6):
        v2 = sd.observe(
            turn_idx=t,
            call_names=("goto",),
            fk_after={"at": (0.1, 0.2, 0.9), "holding": False},
            had_motion=True,
            had_error=False,
            hard_anomaly=True,
            grasp_empty=False,
            no_effect=False,
            not_executed=False,
        )
    assert v2.stage == "repeat_abort"
    assert sd.hard_stuck_triggered is True
