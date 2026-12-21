"""Comprehensive offline unit tests for `robodive_v3.contingency` (S2 Serves S1)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List

import httpx
import numpy as np

from hexashell.runtime.episode import TOOLS as NATIVE_TOOLS
from hexashell.runtime.llm import Gateway
from robodive_v3.async_rtc import LatestObsSlot
from robodive_v3.contingency import (
    CONTINGENCY_SCENARIOS,
    ComplexityContext,
    ContingencyPreparer,
    ReadOnlyReplSnapshot,
    compute_rgb_change_score,
    compute_rgb_complexity_score,
    estimate_branch_budget,
)
from robodive_v3.decision2 import Decision2Client, Decision2Config, build_contingency_payload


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


def _sse_code(code: str, *, comp_tok: int = 36) -> List[str]:
    args = json.dumps({"code": code})
    return [
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'call_0', 'type': 'function', 'function': {'name': 'python', 'arguments': args}}]}}]})}\n\n",
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 120, 'completion_tokens': comp_tok}})}\n\n",
        "data: [DONE]\n\n",
    ]


def _sse_finish() -> List[str]:
    args = json.dumps({"summary": "done"})
    return [
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'call_fin', 'type': 'function', 'function': {'name': 'finish', 'arguments': args}}]}}]})}\n\n",
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 120, 'completion_tokens': 10}})}\n\n",
        "data: [DONE]\n\n",
    ]


def _base_msgs() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a general robotic manipulation controller."},
        {"role": "user", "content": "Manipulate the target workpiece cleanly."},
        {
            "role": "tool",
            "tool_call_id": "t0",
            "content": "target_pos = [0.40, 0.05, 0.18]",
        },
    ]


def test_estimate_branch_budget_adaptive_and_ablation_modes() -> None:
    """Dynamic complexity estimator scales B across phases, instability, pure-RGB signals, and ablation modes."""
    # Off mode
    b_off, meta_off = estimate_branch_budget(ComplexityContext(op_name="gripper"), mode="off")
    assert b_off == 0 and meta_off["mode"] == "off"

    # Fixed modes (2 / 4 / 6 / 8)
    for fb in (2, 4, 6, 8):
        b_fix, meta_fix = estimate_branch_budget(ComplexityContext(op_name="goto", move_dist_m=0.40), mode="fixed", fixed_b=fb)
        assert b_fix == fb and meta_fix["mode"] == "fixed"

    # Adaptive: clean long free-space transit -> low B = 2
    b_free, meta_free = estimate_branch_budget(
        ComplexityContext(op_name="goto", move_dist_m=0.35, delta_z_m=0.05),
        mode="adaptive",
        min_b=2,
        max_b=6,
    )
    assert b_free == 2 and meta_free["score"] == 0

    # Adaptive: precision approach / descent -> medium B = 3..4
    b_app, _ = estimate_branch_budget(
        ComplexityContext(op_name="goto", move_dist_m=0.08, delta_z_m=-0.05, cell_motion_count=2),
        mode="adaptive",
        min_b=2,
        max_b=6,
    )
    assert b_app == 4

    # Adaptive: gripper contact + recent instability + visual change + dual-arm -> hits max_b (6 or 8)
    high_ctx = ComplexityContext(
        op_name="gripper",
        has_grip_arg=True,
        cell_motion_count=2,
        is_dual_arm=True,
        recent_retries=1,
        recent_early_stops=1,
        visual_change_score=0.15,
        visual_complexity_score=0.30,
    )
    b_hi6, _ = estimate_branch_budget(high_ctx, mode="adaptive", min_b=2, max_b=6)
    b_hi8, _ = estimate_branch_budget(high_ctx, mode="adaptive", min_b=2, max_b=8)
    assert b_hi6 == 6
    assert b_hi8 == 8

    # Respects admission_cap gracefully
    b_capped, _ = estimate_branch_budget(high_ctx, mode="adaptive", min_b=2, max_b=6, admission_cap=3)
    assert b_capped == 3


def test_pure_rgb_visual_change_and_complexity() -> None:
    flat_a = np.zeros((64, 64, 3), dtype=np.uint8)
    flat_b = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert compute_rgb_change_score(flat_a, flat_a) == 0.0
    assert compute_rgb_change_score(flat_a, flat_b) > 0.99
    assert compute_rgb_complexity_score(flat_a) == 0.0

    # High-contrast alternating checkerboard -> high gradient complexity
    yy, xx = np.indices((64, 64))
    checker = (((xx // 4 + yy // 4) % 2) * 255).astype(np.uint8)
    rgb_checker = np.stack([checker, checker, checker], axis=-1)
    assert compute_rgb_complexity_score(rgb_checker) > 0.25


def test_readonly_repl_snapshot_isolation_and_delta() -> None:
    snap = ReadOnlyReplSnapshot.from_messages(_base_msgs(), turn_seq=2, obs_ts=12.5)
    assert snap.bindings["target_pos"] == (0.40, 0.05, 0.18)
    before = dict(snap.bindings)

    delta = snap.compute_delta(
        "lift_z = target_pos[2] + 0.12\n"
        "next_pt = [target_pos[0], target_pos[1], lift_z]\n"
        "robot.goto(next_pt)\n"
    )
    assert abs(delta["lift_z"] - 0.30) < 1e-6
    assert abs(delta["next_pt"][2] - 0.30) < 1e-6
    # Snapshot itself is strictly untouched (zero live REPL mutation!)
    assert dict(snap.bindings) == before
    assert snap.compute_delta("def broken(:") == {}


def test_parallel_wave_kv_prefix_sharing_and_finish_rejection() -> None:
    """B concurrent branches share exact `conv_wire` KV prefix, differ only in final contingency message,
    and reject irreversible `finish()` / syntax errors."""
    seen_payloads: List[Dict[str, Any]] = []

    def s2_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        last_txt = body["messages"][-1]["content"][0]["text"]
        if "Option A" in last_txt:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FastSSE(_sse_code("next_pt = [0.40, 0.05, 0.32]\nrobot.goto(next_pt)"), delay_s=0.01),
            )
        if "Option B" in last_txt:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FastSSE(_sse_code("robot.goto([0.41, 0.04, 0.18])"), delay_s=0.02),
            )
        if "Option C" in last_txt:
            # Must be rejected — irreversible finish() is never allowed in speculative bank!
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FastSSE(_sse_finish(), delay_s=0.01),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FastSSE(_sse_code("robot.goto([0.35, 0.05, 0.30])"), delay_s=0.02),
        )

    base_gw = Gateway("http://ep0:18400/v1", "dummy", "sensenova-roborosi-27b")
    loop = asyncio.new_event_loop()
    prep = ContingencyPreparer(
        endpoints=["http://ep0:18400/v1/chat/completions", "http://ep1:18400/v1/chat/completions"],
        api_key="dummy",
        body_builder=base_gw.body,
        pieces_factory=base_gw.pieces,
        run_coro_fn=loop.run_until_complete,
        mc_mode="fixed",
        fixed_b=4,
        drain_s=2.0,
        grace_s=0.5,
        async_transport=httpx.MockTransport(s2_handler),
    )
    try:
        msgs = _base_msgs()
        prep.update_context(msgs, NATIVE_TOOLS, task_description="place workpiece", turn_seq=1, active_reply_code="robot.goto([0.40, 0.05, 0.18])")
        slot = LatestObsSlot(
            obs_ts=time.monotonic(),
            primary_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
            wrist_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
            tcp_xyz=(0.35, 0.05, 0.25),
            task_description="place workpiece",
            conv_wire=tuple(msgs),
            tools=tuple(NATIVE_TOOLS),
        )
        b = prep.start_wave(slot, ComplexityContext(op_name="goto", move_dist_m=0.08), action_summary="goto([0.40, 0.05, 0.18])")
        assert b == 4
        # Wait briefly for all 4 concurrent branches to land
        wave, opts, _w = prep._collect_ready_options(required_turn_seq=1, deadline=time.monotonic() + 5.0, stop=lambda: False)
        assert wave is not None
        assert len(seen_payloads) == 4
        # Verify exact KV prefix sharing across all 4 concurrent S2 requests (conv_wire + synthetic assistant Turn t-1)!
        prefix0 = seen_payloads[0]["messages"][:-2]
        assert seen_payloads[0]["messages"][-3]["role"] == "assistant"
        assert "0.40" in seen_payloads[0]["messages"][-3]["tool_calls"][0]["function"]["arguments"]
        for p in seen_payloads:
            assert p["messages"][:-2] == prefix0, "All B branches must share identical conv_wire + synthetic assistant KV prefix!"
            assert p["messages"][-2]["role"] == "tool" and p["messages"][-2]["tool_call_id"] == "mc_active"
            assert "CURRENTLY EXECUTING ACTION:" in p["messages"][-1]["content"][0]["text"]
        # Option C (finish) must be excluded; Options A, B, D must survive!
        ids = [o.option_id for o in opts]
        assert ids == ["A", "B", "D"], f"Expected ['A', 'B', 'D'], got {ids}"
        opt_a = opts[0]
        assert opt_a.scenario_label == "nominal_success"
        assert opt_a.extracted_actions and opt_a.extracted_actions[0]["fn"] == "goto"
        assert "next_pt" in opt_a.repl_snapshot_delta
        assert opt_a.gen_latency_s >= 0.0
    finally:
        prep.close()
        loop.close()
        base_gw.close()


def test_s1_selection_ik_filter_dedup_hit_and_escape_hatches() -> None:
    """Verify IK pre-screen filtering, duplicate code dedup, confident S1 hit, and safe replan fallbacks."""
    mode_box = {"resp": "hit_b"}

    def s2_handler(req: httpx.Request) -> httpx.Response:
        last_txt = json.loads(req.content.decode("utf-8"))["messages"][-1]["content"][0]["text"]
        if "Option A" in last_txt:
            # Unreachable IK target -> should be filtered out before S1!
            code = "robot.goto([9.99, 9.99, 9.99])"
        elif "Option B" in last_txt:
            code = "robot.goto([0.42, 0.05, 0.22])"
        elif "Option C" in last_txt:
            # Duplicate of Option B -> should be deduplicated before S1!
            code = "robot.goto([0.42, 0.05, 0.22])"
        else:
            code = "robot.goto([0.35, 0.05, 0.30])"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code(code), delay_s=0.01))

    d2_seen_payloads: List[Dict[str, Any]] = []

    def d2_handler(req: httpx.Request) -> httpx.Response:
        d2_seen_payloads.append(json.loads(req.content.decode("utf-8")))
        m = mode_box["resp"]
        if m == "hit_b":
            return httpx.Response(200, json={"answers": {"select_contingency": {"probabilities": {"opt_b": 0.78, "opt_d": 0.14, "none_replan": 0.08}}}})
        if m == "replan":
            return httpx.Response(200, json={"answers": {"select_contingency": {"probabilities": {"opt_b": 0.20, "opt_d": 0.15, "none_replan": 0.65}}}})
        if m == "low_conf":
            return httpx.Response(200, json={"answers": {"select_contingency": {"probabilities": {"opt_b": 0.39, "opt_d": 0.35, "none_replan": 0.26}}}})
        if m == "replan_veto":
            return httpx.Response(200, json={"answers": {"select_contingency": {"probabilities": {"opt_b": 0.52, "opt_d": 0.08, "none_replan": 0.40}}}})
        return httpx.Response(500, json={"error": "server_err"})

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1beta/decisions", backend="decision2", timeout_s=3.0),
        transport=httpx.MockTransport(d2_handler),
    )
    base_gw = Gateway("http://ep0:18400/v1", "dummy", "sensenova-roborosi-27b")
    loop = asyncio.new_event_loop()
    prep = ContingencyPreparer(
        endpoints=["http://ep0:18400/v1/chat/completions"],
        api_key="dummy",
        body_builder=base_gw.body,
        pieces_factory=base_gw.pieces,
        run_coro_fn=loop.run_until_complete,
        decision2_client=d2,
        mc_mode="fixed",
        fixed_b=4,
        drain_s=2.0,
        grace_s=0.3,
        min_prob=0.45,
        min_margin=0.10,
        replan_veto_prob=0.35,
        max_consec_hits=0,
        async_transport=httpx.MockTransport(s2_handler),
    )

    def _ik_check(xyz: Any, _ang: Any = None, arm: Any = None) -> Dict[str, Any]:
        return {"ok": (abs(float(xyz[0])) < 2.0), "err_mm": 0.5, "reason": "ok" if abs(float(xyz[0])) < 2.0 else "oob"}

    def _overlay(opts: Any) -> Dict[str, Any]:
        return {"primary": np.zeros((24, 24, 3), dtype=np.uint8), "wrist": np.zeros((24, 24, 3), dtype=np.uint8)}

    try:
        msgs = _base_msgs()
        slot = LatestObsSlot(
            obs_ts=time.monotonic(),
            primary_rgb=np.zeros((24, 24, 3), dtype=np.uint8),
            tcp_xyz=(0.35, 0.05, 0.25),
            task_description="align workpiece",
            conv_wire=tuple(msgs),
            tools=tuple(NATIVE_TOOLS),
        )

        # 1. Confident hit on Option B (Option A IK-rejected, Option C deduplicated!)
        prep.update_context(msgs, NATIVE_TOOLS, task_description="align workpiece", turn_seq=1, s2_latency_s=6.0)
        prep.start_wave(slot, ComplexityContext(op_name="goto", move_dist_m=0.05), action_summary="goto([0.40, 0.05, 0.18])")
        res1 = prep.select_or_fallback(
            required_turn_seq=1,
            task_description="align workpiece",
            ik_check_fn=_ik_check,
            overlay_fn=_overlay,
            deadline=time.monotonic() + 10.0,
        )
        assert res1 is not None and res1.hit is True
        assert res1.chosen_option is not None and res1.chosen_option.option_id == "B"
        assert res1.chosen_option.ik_valid is True
        assert res1.wall_saved_s > 0.0
        # Verify Decision2 criteria included opt_b, opt_d, and none_replan (NOT opt_a or duplicate opt_c!)
        q_crit = d2_seen_payloads[-1]["questions"]["select_contingency"]["criteria"]
        assert set(q_crit.keys()) == {"opt_b", "opt_d", "none_replan"}

        # 2. Explicit `none_replan`
        mode_box["resp"] = "replan"
        prep.update_context(msgs, NATIVE_TOOLS, turn_seq=2)
        prep.start_wave(slot, ComplexityContext(op_name="goto", move_dist_m=0.05))
        res2 = prep.select_or_fallback(required_turn_seq=2, task_description="align", ik_check_fn=_ik_check, overlay_fn=_overlay, deadline=time.monotonic() + 10.0)
        assert res2 is not None and res2.hit is False and res2.reason == "s1_replan"

        # 3. Low confidence fallback
        mode_box["resp"] = "low_conf"
        prep.update_context(msgs, NATIVE_TOOLS, turn_seq=3)
        prep.start_wave(slot, ComplexityContext(op_name="goto", move_dist_m=0.05))
        res3 = prep.select_or_fallback(required_turn_seq=3, task_description="align", ik_check_fn=_ik_check, overlay_fn=_overlay, deadline=time.monotonic() + 10.0)
        assert res3 is not None and res3.hit is False and res3.reason == "s1_below_threshold"

        # 4. Replan veto fallback (p_none >= 0.35 even when opt_b is 0.52)
        mode_box["resp"] = "replan_veto"
        prep.update_context(msgs, NATIVE_TOOLS, turn_seq=4)
        prep.start_wave(slot, ComplexityContext(op_name="goto", move_dist_m=0.05))
        res4 = prep.select_or_fallback(required_turn_seq=4, task_description="align", ik_check_fn=_ik_check, overlay_fn=_overlay, deadline=time.monotonic() + 10.0)
        assert res4 is not None and res4.hit is False and res4.reason == "s1_replan_veto"

        # 5. Decision2 HTTP error -> safe fallback, NEVER blind execute!
        mode_box["resp"] = "err"
        prep.update_context(msgs, NATIVE_TOOLS, turn_seq=5)
        prep.start_wave(slot, ComplexityContext(op_name="goto", move_dist_m=0.05))
        res5 = prep.select_or_fallback(required_turn_seq=5, task_description="align", ik_check_fn=_ik_check, overlay_fn=_overlay, deadline=time.monotonic() + 10.0)
        assert res5 is not None and res5.hit is False and res5.reason.startswith("s1_timeout:")

        tel = prep.telemetry()
        assert tel["mc_rounds"] == 5
        assert tel["mc_hits"] == 1
        assert tel["mc_replans"] == 4
        assert tel["mc_explicit_replans"] == 1
        assert tel["mc_low_conf_fallbacks"] == 2
        assert tel["mc_ik_rejected"] >= 5
        assert tel["mc_dedup_dropped"] >= 5
        assert tel["mc_avg_branches"] == 4.0
        assert tel["mc_branch_hist"]["minor_misalignment"] == 1
        assert tel["mc_wall_saved_s"] > 0.0
    finally:
        loop.run_until_complete(d2.close())
        prep.close()
        loop.close()
        base_gw.close()


def test_zero_task_or_object_name_hacks_and_clean_payload() -> None:
    """Anti-hack invariant: zero object/task-specific rules and zero `robodive_v2` imports in contingency.py."""
    src = Path(__file__).resolve().parents[1] / "robodive_v3" / "contingency.py"
    txt = src.read_text(encoding="utf-8").lower()
    assert "robodive_v2" not in txt
    for forbidden in ("cup", "mug", "bowl", "drawer", "stove", "basket", "plate", "microwave", "kettle"):
        assert not re.search(rf"\b{forbidden}\b", txt), f"Forbidden task/object word {forbidden!r} found in contingency.py!"
    assert len(CONTINGENCY_SCENARIOS) == 8

    payload = build_contingency_payload(
        "complete manipulation",
        "goto([0.4, 0.0, 0.2])",
        [{"option_id": "A", "option_key": "opt_a", "scenario_title": "Nominal", "code": "robot.goto([0.4, 0.0, 0.3])"}],
        overlay_rgb={"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
    )
    assert "select_contingency" in payload["questions"]
    assert "none_replan" in payload["questions"]["select_contingency"]["criteria"]
