"""CAG offline unit tests:
Track A:
  1. Dedicated Turn-1 Deep-CoT Anchor (`RTC_TURN1_WAIT_S` + `RTC_TURN1_REQUIRE_HIGH`)
  2. Fix `gateway.py` `PERC_ORDER=1` escalation inversion (`use_fast_perc=False` never waits < `use_fast_perc=True`)
  3. Asymmetric `wait_for_1_high` (`RTC_BOK_FAST_IF_HIGH_S`)
  4. Single-arm LIBERO `CAG_ALLOW_PLANNED_RELEASE_HANDOFF=1` (strictly fail-closed on dual-arm!)
Track B:
  5. Depth-2 `planned_end` speculative queue chaining (`CAG_DEPTH2_CHAIN=1`, quarantine isolation,
     clean promotion, `replace_from` drops on divergence, bounded concurrency, and telemetry).
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_engine import CAGEngine
from robodive_v3.cag_pool import (
    CAGConfig,
    CAGCandidate,
    CAGTimelineLogger,
    CandidatePool,
    LiveObsSnapshot,
    _SINGLE_ARM_RELEASE_TOKEN,
    _derive_expected_holding,
    _extract_planned_release_arms_from_ast,
)
from robodive_v3.contingency import extract_structured_actions
from robodive_v3.gateway import AgenticRtcGateway, _ClassifiedReply, classify_reply


def _make_python_reply(code: str, *, reasoning: str = "", req_id: str = "c0", seconds: float = 0.05) -> Reply:
    reas_tok = max(1, len(reasoning) // 4) if reasoning else 0
    return Reply(
        text="",
        calls=[
            {
                "id": f"call_{req_id}",
                "type": "function",
                "function": {"name": "python", "arguments": json.dumps({"code": code})},
            }
        ],
        finish_reason="tool_calls",
        usage={"prompt": 100, "completion": 30 + reas_tok, "reasoning": reas_tok},
        reasoning=(reasoning or None),
        seconds=seconds,
    )


def _make_mock_sse_transport(code_to_emit: str, *, delay_s: float = 0.01) -> httpx.MockTransport:
    args_json = json.dumps({"code": code_to_emit})
    chunk1 = {
        "id": "chatcmpl-d2",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_d2_0",
                            "type": "function",
                            "function": {"name": "python", "arguments": args_json},
                        }
                    ],
                },
                "finish_reason": None,
            }
        ],
    }
    chunk2 = {
        "id": "chatcmpl-d2",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 25},
    }
    body = f"data: {json.dumps(chunk1)}\n\ndata: {json.dumps(chunk2)}\n\ndata: [DONE]\n\n".encode("utf-8")

    async def _handler(request: httpx.Request) -> httpx.Response:
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return httpx.MockTransport(_handler)


def _make_cand(
    req_id: str,
    code: str,
    *,
    branch_type: str = "live_fresh_fast",
    turn_seq: int = 2,
    hard_epoch: int = 1,
    holding_at_spawn: Optional[bool] = True,
    arms_holding_at_spawn: Optional[Dict[str, Optional[bool]]] = None,
    expected_holding: Optional[bool] = None,
    expected_arms_holding: Optional[Dict[str, bool]] = None,
) -> CAGCandidate:
    now = time.monotonic()
    rep = _make_python_reply(code, req_id=req_id)
    return CAGCandidate(
        req_id=req_id,
        slot_id=0,
        model="dummy",
        endpoint="http://127.0.0.1:18700",
        branch_type=branch_type,
        scenario_label="nominal_success",
        obs_epoch=5,
        hard_epoch=hard_epoch,
        motion_seq=2,
        turn_seq=turn_seq,
        spawn_ts=now - 0.5,
        first_tok_ts=now - 0.3,
        done_ts=now - 0.1,
        obs_ts=now - 0.2,
        rgb_ts=now - 0.2,
        expected_tcp=(0.30, 0.10, 0.85),
        tcp_at_spawn=(0.20, 0.10, 0.85),
        arms_tcp_at_spawn=None,
        holding_at_spawn=holding_at_spawn,
        arms_holding_at_spawn=arms_holding_at_spawn,
        expected_holding=expected_holding,
        expected_arms_holding=expected_arms_holding,
        trigger="next motion",
        code=code,
        reply=rep,
        kind="action",
        actions=list(extract_structured_actions(code)),
        ik_verified=True,
        effort_tier="nothink",
    )


def test_w86_turn1_wait_and_require_high(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track A #1: `RTC_TURN1_WAIT_S` + `RTC_TURN1_REQUIRE_HIGH` decouples Turn-1 Deep-CoT from fast `PERC_WAIT_S`."""
    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        perception_order=2,
        perception_wait_s=0.03,
        fast_perc_enabled=True,
        turn1_deep_anchor=True,
        turn1_wait_s=0.35,
        turn1_require_high=True,
    )
    assert gw.telemetry()["turn1_wait_s"] == 0.35
    assert gw.telemetry()["turn1_require_high"] is True

    async def _fake_stream_one(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        if tier == "high":
            await asyncio.sleep(0.14)
            rep = _make_python_reply("robot.look('head')", reasoning="deep plan " * 40, req_id=f"h_{idx}", seconds=0.14)
        else:
            await asyncio.sleep(0.01)
            rep = _make_python_reply("robot.look('head')", reasoning="short", req_id=f"l_{idx}", seconds=0.01)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx,
                endpoint_url=ep,
                reply=rep,
                kind=cls_r.kind,
                code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz),
                angles_deg=cls_r.angles_deg,
                arm=cls_r.arm,
                arrived_at=time.monotonic(),
                event={"seconds": rep.seconds, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _fake_stream_one)
    msgs = [{"role": "user", "content": "start task"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    # Turn 1 (`_native_rtc_turns == 0`): waits beyond PERC_WAIT_S=0.03s up to turn1_wait_s=0.35s for high tier!
    t0 = time.monotonic()
    rep1 = gw._run_on_persistent_loop(
        gw._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt1 = time.monotonic() - t0
    assert dt1 >= 0.12, f"Turn 1 should wait for high tier (0.14s), got {dt1:.3f}s"
    assert (rep1.usage or {}).get("reasoning", 0) >= 80, "Turn 1 should select deep high-tier anchor"
    gw.close()


def test_w86_perc_order1_escalation_trap_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track A #2: With `PERC_ORDER=1`, escalated `use_fast_perc=False` (`consec_perc >= 2`) MUST honor `PERC_WAIT_S`
    instead of exiting at 0.0s on the 1st shallow candidate."""
    monkeypatch.setenv("RTC_V38_FAST_PERC_WAIT_S", "0.02")
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=2,
        action_m=2,
        perception_order=1,
        perception_wait_s=0.22,
        fast_perc_enabled=True,
        fast_perc_allow_deep_streak=False,
        fast_perc_escalate_wait=True,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 4
    gw._consec_perception_turns = 3  # triggers escalated `use_fast_perc=False`!

    async def _fake_stream_one(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        if idx == 0:
            await asyncio.sleep(0.01)
            rep = _make_python_reply("robot.look('head')", reasoning="shallow", req_id="p0", seconds=0.01)
        else:
            await asyncio.sleep(0.10)
            rep = _make_python_reply("robot.look('head')", reasoning="deep escalated reasoning " * 25, req_id="p1", seconds=0.10)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx,
                endpoint_url=ep,
                reply=rep,
                kind=cls_r.kind,
                code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz),
                angles_deg=cls_r.angles_deg,
                arm=cls_r.arm,
                arrived_at=time.monotonic(),
                event={"seconds": rep.seconds, "effort_tier": "medium"},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _fake_stream_one)
    msgs = [{"role": "user", "content": "find target"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    t0 = time.monotonic()
    rep = gw._run_on_persistent_loop(
        gw._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt = time.monotonic() - t0
    assert dt >= 0.09, f"Escalated PERC_ORDER=1 should wait for 2nd deeper racer (0.10s), got {dt:.3f}s"
    assert (rep.usage or {}).get("reasoning", 0) >= 80
    gw.close()


def test_w86_asymmetric_wait_for_1_high(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track A #3: `RTC_BOK_FAST_IF_HIGH_S` exits early ONLY when >=1 `high` action arrived, and waits full
    `HARVEST_S` when 0 `high` arrived."""
    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    msgs = [{"role": "user", "content": "move arm"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    # Case A: high arrives early (0.02s) alongside low (0.01s), while slow medium takes 0.45s -> exits at ~0.08s!
    gw_fast = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.50,
        bok_deep_grace_s=0.25,
        bok_fast_if_high_s=0.07,
        turn1_deep_anchor=False,
    )
    gw_fast._native_rtc_turns = 2

    async def _stream_early_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        delay = 0.01 if tier == "low" else (0.02 if tier == "high" else 0.45)
        await asyncio.sleep(delay)
        rep = _make_python_reply(f"robot.goto('left', (0.2, 0.1, 0.{80 + idx}))", reasoning="r " * 20, req_id=f"a{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx,
                endpoint_url=ep,
                reply=rep,
                kind=cls_r.kind,
                code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz),
                angles_deg=cls_r.angles_deg,
                arm=cls_r.arm,
                arrived_at=time.monotonic(),
                event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_early_high)
    t0 = time.monotonic()
    gw_fast._run_on_persistent_loop(
        gw_fast._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt_fast = time.monotonic() - t0
    assert dt_fast < 0.25, f"Expected fast-if-high early exit (<0.25s), got {dt_fast:.3f}s"
    assert gw_fast.telemetry()["bok_fast_if_high_exits"] == 1
    gw_fast.close()

    # Case B: NO high arrives early (high takes 0.25s, low=0.01s, med=0.02s) -> must NOT exit at 0.07s!
    gw_wait = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.40,
        bok_deep_grace_s=0.25,
        bok_fast_if_high_s=0.07,
        turn1_deep_anchor=False,
    )
    gw_wait._native_rtc_turns = 2

    async def _stream_late_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        delay = 0.24 if tier == "high" else (0.01 if tier == "low" else 0.02)
        await asyncio.sleep(delay)
        rep = _make_python_reply(f"robot.goto('left', (0.2, 0.1, 0.{80 + idx}))", reasoning="r " * 20, req_id=f"b{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx,
                endpoint_url=ep,
                reply=rep,
                kind=cls_r.kind,
                code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz),
                angles_deg=cls_r.angles_deg,
                arm=cls_r.arm,
                arrived_at=time.monotonic(),
                event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_late_high)
    t1 = time.monotonic()
    gw_wait._run_on_persistent_loop(
        gw_wait._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt_wait = time.monotonic() - t1
    assert dt_wait >= 0.22, f"Without high cand, must wait for late high (0.24s), got {dt_wait:.3f}s"
    assert gw_wait.telemetry()["bok_effort_tier_arrived"]["high"] == 1
    gw_wait.close()


def test_w86_single_arm_libero_planned_release_and_dual_arm_strictness() -> None:
    """Track A #4: Single-arm LIBERO `gripper('open')` + `print(robot.gripper('open'))` authorized ONLY on
    single-arm telemetry, while dual-arm `{'left','right'}` stays 100% strict fail-closed."""
    libero_rel_code = (
        "print(robot.gripper('open'))\n"
        "print(robot.goto((0.371, -0.263, 0.25), pitch=90, yaw=-40, grip='open'))\n"
        "print(robot.state())\n"
        "robot.look('all', tile=True)\n"
    )
    # Default allow_single_arm=False preserves CAG backward compatibility
    assert _extract_planned_release_arms_from_ast(libero_rel_code) is None
    assert _extract_planned_release_arms_from_ast(libero_rel_code, allow_single_arm=True) == frozenset({_SINGLE_ARM_RELEASE_TOKEN})

    # Hazards that MUST fail closed even with allow_single_arm=True:
    for bad in (
        "robot.gripper('open')\nrobot.gripper('close')",
        "robot.gripper('close')\nrobot.gripper('open')",
        "robot.gripper('open')\nrobot.goto((0.3, 0.1, 0.2), grip='close')",
        "robot.goto((0.3, 0.1, 0.2), grip='open')",
        "robot.gripper('open')\nrobot.goto('left', (0.3, 0.1, 0.2))",  # mixed single + dual arm!
        "print(robot.gripper('open'), end=1)",
        "print(print(robot.gripper('open')))",
        "print(robot.state('extra'))",
        "print(robot.gripper('open'), " + ("9" * 40) + ")",  # guard huge int
        "robot.sleep('bad')\nrobot.gripper('open')",  # guard unvalidated sleep
        "robot.home('middle')\nrobot.gripper('open')",  # guard unvalidated home
        "robot.goto('bad_xyz')\nrobot.gripper('open')",  # guard invalid xyz
        "robot.goto((0.1, 0.2, 0.3), speed='fast')\nrobot.gripper('open')",  # guard invalid kwarg type
        "a = ['x']\n" + ("a = [a, a]\n" * 14) + "print(a)\nrobot.gripper('open')",  # safety guard exponential print
        "print('\\ud800')\nrobot.gripper('open')",  # safety guard surrogate string
    ):
        assert _extract_planned_release_arms_from_ast(bad, allow_single_arm=True) is None, f"Should reject: {bad!r}"

    # safety guard: Strict bool enforcement on allow_single_arm
    assert _extract_planned_release_arms_from_ast(libero_rel_code, allow_single_arm="0") is None  # type: ignore[arg-type]
    assert _extract_planned_release_arms_from_ast(libero_rel_code, allow_single_arm=1) is None  # type: ignore[arg-type]

    rel_acts = extract_structured_actions(libero_rel_code)
    # 0) Strict bool check & single_arm_topology default-OFF gate (guard, guard, guard, safety guard)
    assert _derive_expected_holding(
        rel_acts, None, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=libero_rel_code,
        allow_planned_release="false", single_arm_topology=True,  # type: ignore[arg-type]
    ) == (None, None)
    assert _derive_expected_holding(
        rel_acts, None, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=libero_rel_code,
        allow_planned_release=True, single_arm_topology=False,
    ) == (None, None)
    assert _derive_expected_holding(
        rel_acts, {"right": True}, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=libero_rel_code,
        allow_planned_release=True, single_arm_topology=False,
    ) == (None, None)
    # Huge int config value must fail-closed (disables depth2_chain_enabled without OverflowError!)
    cfg_huge = CAGConfig(depth2_chain_enabled=True, depth2_max_ttl_s=10**1000)  # type: ignore[arg-type]
    assert cfg_huge.depth2_max_ttl_s == 15.0
    assert cfg_huge.depth2_chain_enabled is False

    # 1) CAG safety guard: Single-arm planned release MUST fail closed on missing/empty `arms_holding=None`
    # (NEVER authorize release with zero verified arm keys!), and succeed ONLY with verified canonical arm key!
    assert _derive_expected_holding(
        rel_acts, None, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=libero_rel_code,
        allow_planned_release=False, single_arm_topology=True,
    ) == (None, None)
    assert _derive_expected_holding(
        rel_acts, None, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=libero_rel_code,
        allow_planned_release=True, single_arm_topology=True,
    ) == (None, None)

    ik_ok = lambda target_xyz, angles_deg=None, arm=None: {"ok": True}
    cfg_on = CAGConfig(enabled=True, allow_planned_release_handoff=True, single_arm_topology=True)
    pool = CandidatePool(cfg_on, CAGTimelineLogger())
    cand_no_arms = _make_cand(
        "sa_no_arms",
        "robot.goto((0.35, -0.10, 0.30), pitch=90, yaw=0, grip='open')",
        holding_at_spawn=True,
        arms_holding_at_spawn=None,
        expected_holding=False,
        expected_arms_holding=None,
    )
    assert pool.admit(cand_no_arms)[0] is True
    now = time.monotonic()
    snap_no_arms = LiveObsSnapshot(
        obs_epoch=8,
        hard_epoch=1,
        motion_seq=2,
        turn_seq=2,
        is_in_motion=False,
        obs_ts=now,
        rgb_ts=now,
        tcp_xyz=(0.20, 0.10, 0.85),
        holding=False,
        arms_holding=None,
        active_code=libero_rel_code,
        active_actions=tuple(rel_acts),
    )
    surv_na, _ = pool.select_eligible(snap_no_arms, ik_check_fn=ik_ok, active_code=libero_rel_code, active_actions=rel_acts)
    assert surv_na == [], "Missing arms_holding MUST fail closed on single-arm planned release!"

    # 2) Single-arm with verified canonical single-arm key `arms_holding={"right": True}` + single_arm_topology=True: AUTHORIZED
    exp_h2, exp_arms2 = _derive_expected_holding(
        rel_acts, {"right": True}, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=libero_rel_code,
        allow_planned_release=True, single_arm_topology=True,
    )
    assert exp_h2 is False and exp_arms2 == {"right": False}
    cand = _make_cand(
        "sa_1",
        "robot.goto((0.35, -0.10, 0.30), pitch=90, yaw=0, grip='open')",
        holding_at_spawn=True,
        arms_holding_at_spawn={"right": True},
        expected_holding=False,
        expected_arms_holding={"right": False},
    )
    assert pool.admit(cand)[0] is True
    snap_after = LiveObsSnapshot(
        obs_epoch=8,
        hard_epoch=1,
        motion_seq=2,
        turn_seq=2,
        is_in_motion=False,
        obs_ts=now,
        rgb_ts=now,
        tcp_xyz=(0.20, 0.10, 0.85),
        holding=False,
        arms_holding={"right": False},
        active_code=libero_rel_code,
        active_actions=tuple(rel_acts),
    )
    surv, _ = pool.select_eligible(snap_after, ik_check_fn=ik_ok, active_code=libero_rel_code, active_actions=rel_acts)
    assert len(surv) == 1 and surv[0].req_id == "sa_1"
    popped = pool.consume(
        "sa_1",
        expected_hard_epoch=1,
        expected_obs_epoch=8,
        current_turn_seq=2,
        current_motion_seq=2,
        check_holding=True,
        live_holding=False,
        live_arms_holding={"right": False},
        live_tcp=(0.20, 0.10, 0.85),
        live_in_motion=False,
        active_code=libero_rel_code,
    )
    assert popped is not None

    # 3) Dual-arm robot `arms_holding={"left": True, "right": False}` with unqualified `robot.gripper('open')`: MUST FAIL CLOSED!
    assert _derive_expected_holding(
        rel_acts, {"left": True, "right": False}, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=libero_rel_code,
        allow_planned_release=True, single_arm_topology=True,
    ) == (None, None)

    # 4) depth2_chained candidate MUST be rejected fail-closed when depth2_chain_enabled=False (guard)
    pool_no_d2 = CandidatePool(CAGConfig(enabled=True, depth2_chain_enabled=False), CAGTimelineLogger())
    d2_cand = _make_cand("d2_off", "robot.goto((0.35, -0.10, 0.30))", branch_type="depth2_chained", holding_at_spawn=False)
    assert pool_no_d2.admit(d2_cand) == (False, "depth2_disabled")

    # 5) safety guard: Ordinary `admit` MUST reject Depth-2 (quarantine-only promotion!), dual-arm Depth-2
    # rejects scalar-only holding, and promoted Depth-2 `consume` enforces TCP/holding/epoch/turn unconditionally!
    pool_d2_on = CandidatePool(CAGConfig(enabled=True, depth2_chain_enabled=True), CAGTimelineLogger())
    d2_c2_scalar = _make_cand("d2_scalar_bad", "robot.goto((0.35, -0.10, 0.30))", branch_type="depth2_chained", holding_at_spawn=False)
    assert pool_d2_on.admit(d2_c2_scalar) == (False, "depth2_quarantine_required")
    assert pool_d2_on._prepare_admit_entry(d2_c2_scalar, allow_depth2_promotion=True)[0] is None
    d2_c2 = _make_cand(
        "d2_strict_1",
        "robot.goto((0.35, -0.10, 0.30))",
        branch_type="depth2_chained",
        holding_at_spawn=False,
        arms_holding_at_spawn={"left": False, "right": False},
    )
    d2_c2.parent_req_id = "c1_parent"
    assert pool_d2_on.admit(d2_c2) == (False, "depth2_quarantine_required")
    prep_d2, prep_r = pool_d2_on._prepare_admit_entry(d2_c2, allow_depth2_promotion=True)
    assert prep_d2 is not None and prep_r == "ok"
    with pool_d2_on._lock:
        ins_d2, rej_d2, _ev_d2 = pool_d2_on._commit_prepared_entries_locked((prep_d2,))
    assert ins_d2 == 1 and rej_d2 == 0
    # Missing TCP/holding/epoch/turn with check_tcp=False, check_holding=False MUST fail closed!
    assert pool_d2_on.consume("d2_strict_1", check_tcp=False, check_holding=False) is None
    # Planned-release candidate with check_holding=False and omitted holding MUST fail closed!
    cand_pr_bypass = _make_cand(
        "sa_bypass",
        "robot.goto((0.35, -0.10, 0.30), pitch=90, yaw=0, grip='open')",
        holding_at_spawn=True,
        arms_holding_at_spawn=None,
        expected_holding=False,
        expected_arms_holding=None,
    )
    assert pool.admit(cand_pr_bypass)[0] is True
    assert pool.consume("sa_bypass", expected_hard_epoch=1, current_turn_seq=2, check_holding=False) is None


def test_w86_depth2_quarantine_promotion_replace_from_and_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track B #5: Depth-2 `planned_end` chaining quarantine isolation, clean promotion, `replace_from` drops,
    bounded concurrency, and exact telemetry."""
    # Config bounds & default-OFF
    monkeypatch.delenv("CAG_DEPTH2_CHAIN", raising=False)
    assert CAGConfig.from_env().depth2_chain_enabled is False
    assert CAGConfig(depth2_slots=99).depth2_slots == 2
    assert CAGConfig(depth2_slots=-5).depth2_slots == 1

    c1_code = "robot.goto('left', (0.30, 0.10, 0.85), pitch=90, yaw=0, grip='close')"
    c2_code = "robot.goto('left', (0.45, 0.20, 0.92), pitch=90, yaw=0, grip='close')"
    transport = _make_mock_sse_transport(c2_code, delay_s=0.01)

    cfg = CAGConfig(
        enabled=True,
        concurrency=1,
        depth2_chain_enabled=True,
        depth2_slots=1,
        depth2_max_drift_m=0.08,
        depth2_max_ttl_s=15.0,
    )
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18700/v1"],
        model="dummy-model",
        api_key="EMPTY",
        async_transport=transport,
    )
    try:
        # Wait briefly for scheduler background loop & AsyncClient to finish initializing, then pause Depth-1 spawns
        t_init = time.monotonic() + 2.0
        while (
            getattr(eng.scheduler, "_loop", None) is None
            or getattr(eng.scheduler, "_async_client", None) is None
        ) and time.monotonic() < t_init:
            time.sleep(0.01)
        eng.scheduler.pause()
        rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
        conv = [
            {"role": "user", "content": "stack block"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto('left', (0.20, 0.10, 0.85))"})}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "Move left: at (0.20, 0.10, 0.85)"},
        ]
        tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb,
            tcp_xyz=(0.20, 0.10, 0.85),
            arms_tcp={"left": (0.20, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True,
            arms_holding={"left": True, "right": False},
            motion_seq=1,
            is_in_motion=True,
        )
        snap1 = eng.scheduler.update_conversation_context(
            conv,
            tools,
            task_description="stack block",
            turn_seq=1,
            active_code="robot.goto('left', (0.20, 0.10, 0.85))",
            active_actions=extract_structured_actions("robot.goto('left', (0.20, 0.10, 0.85))"),
            committed=True,
        )

        # 1) Relative `goto(by=...)` parent MUST be rejected fail-closed!
        rel_parent = _make_cand("rel_p", "robot.goto('left', by=(0.0, 0.0, 0.1))", turn_seq=1, hard_epoch=snap1.hard_epoch)
        assert eng.trigger_depth2_for_parent(rel_parent, parent_committed=False, expected_hard_epoch=snap1.hard_epoch, expected_turn_seq=2) == 0

        # 2) Trigger Depth-2 at Pre-S1 lock (`parent_committed=False`) -> wait for mock completion
        c1_cand = _make_cand(
            "c1_req",
            c1_code,
            turn_seq=1,
            hard_epoch=snap1.hard_epoch,
            holding_at_spawn=True,
            arms_holding_at_spawn={"left": True, "right": False},
        )
        assert eng.trigger_depth2_for_parent(
            c1_cand,
            parent_committed=False,
            expected_hard_epoch=snap1.hard_epoch,
            expected_turn_seq=2,
        ) == 1
        t_wait = time.monotonic() + 3.0
        while eng.depth2_quarantine_size("c1_req") < 1 and time.monotonic() < t_wait:
            time.sleep(0.02)
        assert eng.depth2_quarantine_size("c1_req") == 1
        # QUARANTINE ISOLATION: pool MUST remain completely empty while quarantined!
        assert eng.pool.size() == 0

        # 3) Commit C1 -> reuses existing Depth-2 wave (no duplicate spawn!)
        snap2 = eng.scheduler.update_conversation_context(
            conv,
            tools,
            task_description="stack block",
            turn_seq=2,
            active_code=c1_code,
            active_actions=extract_structured_actions(c1_code),
            committed=True,
        )
        assert eng.on_cag_turn_committed(c1_cand, turn_seq=2, expected_committed_seq=eng.scheduler.latest_snapshot().committed_seq) == 0
        assert eng.telemetry()["d2_spawned"] == 1
        assert eng.pool.size() == 0  # STILL quarantined until C1 finishes cleanly!

        # 4) C1 starts & finishes cleanly -> promote Depth-2 into live pool for t+2 Visual S1!
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb,
            tcp_xyz=(0.25, 0.10, 0.85),
            arms_tcp={"left": (0.25, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True,
            arms_holding={"left": True, "right": False},
            motion_seq=2,
            is_in_motion=True,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb,
            tcp_xyz=(0.30, 0.10, 0.85),
            arms_tcp={"left": (0.30, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True,
            arms_holding={"left": True, "right": False},
            motion_seq=2,
            is_in_motion=False,
        )
        eng.scheduler.note_active_motion_seq(2)
        eng.scheduler.record_motion_outcome(
            origin_hard_epoch=snap2.hard_epoch,
            motion_seq=2,
            duration_s=1.0,
            reached=True,
            blocked=False,
        )
        live_after_c1 = eng.scheduler.latest_snapshot()
        promoted = eng.promote_depth2_if_clean(
            live_snap=live_after_c1,
            active_code=c1_code,
            active_actions=extract_structured_actions(c1_code),
            tool_completion_ok=True,
            prefer_recovery=False,
            executed_parent_req_id="c1_req",
        )
        assert promoted == 1
        assert eng.depth2_quarantine_size() == 0
        assert eng.pool.size() == 1
        ik_ok = lambda target_xyz, angles_deg=None, arm=None: {"ok": True}
        surv, _ = eng.pool.select_eligible(live_after_c1, ik_check_fn=ik_ok, active_code=c1_code)
        assert len(surv) == 1 and surv[0].branch_type == "depth2_chained" and surv[0].code == c2_code

        # Record Depth-2 hit telemetry on authoritative turn-3 commit (plus verify duplicate call does NOT double-count!)
        eng.scheduler.update_conversation_context(
            conv,
            tools,
            task_description="stack block",
            turn_seq=3,
            active_code=c2_code,
            active_actions=extract_structured_actions(c2_code),
            committed=True,
        )
        eng.on_cag_turn_committed(surv[0], turn_seq=3, wall_saved_s=2.45, expected_committed_seq=eng.scheduler.latest_snapshot().committed_seq)
        eng.on_cag_turn_committed(surv[0], turn_seq=3, wall_saved_s=2.45, expected_committed_seq=eng.scheduler.latest_snapshot().committed_seq)
        tel = eng.telemetry()
        assert tel["d2_promoted"] == 1
        assert tel["d2_hits"] == 1
        assert tel["d2_wall_saved_s"] == pytest.approx(2.45, abs=1e-3)

        # 5) Test `replace_from` drops on divergence (TCP drift, unexpected holding drop, blocked outcome, incomplete tool)
        # Drop any newly spawned wave first
        eng.drop_depth2("parent_not_committed")

        def _stage_and_wait(req_name: str, turn_i: int) -> tuple[LiveObsSnapshot, int]:
            pre_mseq = turn_i * 10
            exec_mseq = pre_mseq + 1
            eng.scheduler.publish_live_obs(
                primary_rgb=rgb,
                tcp_xyz=(0.20, 0.10, 0.85),
                arms_tcp={"left": (0.20, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
                holding=True,
                arms_holding={"left": True, "right": False},
                motion_seq=pre_mseq,
                is_in_motion=False,
            )
            sn = eng.scheduler.update_conversation_context(
                conv, tools, task_description="stack", turn_seq=turn_i, active_code=c1_code, active_actions=extract_structured_actions(c1_code), committed=True
            )
            p_cand = _make_cand(req_name, c1_code, turn_seq=turn_i - 1, hard_epoch=sn.hard_epoch, holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": False})
            assert eng.on_cag_turn_committed(p_cand, turn_seq=turn_i, expected_committed_seq=eng.scheduler.latest_snapshot().committed_seq) == 1
            dl = time.monotonic() + 3.0
            while eng.depth2_quarantine_size(req_name) < 1 and time.monotonic() < dl:
                time.sleep(0.02)
            assert eng.depth2_quarantine_size(req_name) == 1
            eng.scheduler.publish_live_obs(
                primary_rgb=rgb,
                tcp_xyz=(0.25, 0.10, 0.85),
                arms_tcp={"left": (0.25, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
                holding=True,
                arms_holding={"left": True, "right": False},
                motion_seq=exec_mseq,
                is_in_motion=True,
            )
            return sn, exec_mseq

        # 5a) TCP drift > 0.08m -> parent_tcp_drift
        sn_d, ms_d = _stage_and_wait("p_drift", 4)
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.60, 0.10, 0.85), arms_tcp={"left": (0.60, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=ms_d, is_in_motion=False,
        )
        eng.scheduler.note_active_motion_seq(ms_d)
        eng.scheduler.record_motion_outcome(origin_hard_epoch=sn_d.hard_epoch, motion_seq=ms_d, duration_s=1.0, reached=True, blocked=False)
        assert eng.promote_depth2_if_clean(live_snap=eng.scheduler.latest_snapshot(), active_code=c1_code, tool_completion_ok=True, executed_parent_req_id="p_drift") == 0
        assert eng.depth2_quarantine_size() == 0

        # 5b) Unexpected holding drop -> parent_holding_mismatch
        sn_h, ms_h = _stage_and_wait("p_hold", 5)
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.30, 0.10, 0.85), arms_tcp={"left": (0.30, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=False, arms_holding={"left": False, "right": False}, motion_seq=ms_h, is_in_motion=False,
        )
        eng.scheduler.note_active_motion_seq(ms_h)
        eng.scheduler.record_motion_outcome(origin_hard_epoch=sn_h.hard_epoch, motion_seq=ms_h, duration_s=1.0, reached=True, blocked=False)
        assert eng.promote_depth2_if_clean(live_snap=eng.scheduler.latest_snapshot(), active_code=c1_code, tool_completion_ok=True, executed_parent_req_id="p_hold") == 0

        # 5c) Blocked motion -> parent_motion_outcome
        sn_b, ms_b = _stage_and_wait("p_blk", 6)
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.30, 0.10, 0.85), arms_tcp={"left": (0.30, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=ms_b, is_in_motion=False,
        )
        eng.scheduler.note_active_motion_seq(ms_b)
        eng.scheduler.record_motion_outcome(origin_hard_epoch=sn_b.hard_epoch, motion_seq=ms_b, duration_s=1.0, reached=False, blocked=True)
        assert eng.promote_depth2_if_clean(live_snap=eng.scheduler.latest_snapshot(), active_code=c1_code, tool_completion_ok=True, executed_parent_req_id="p_blk") == 0

        # 5d) Incomplete tool -> parent_tool_incomplete
        sn_t, ms_t = _stage_and_wait("p_tool", 7)
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.30, 0.10, 0.85), arms_tcp={"left": (0.30, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=ms_t, is_in_motion=False,
        )
        eng.scheduler.note_active_motion_seq(ms_t)
        eng.scheduler.record_motion_outcome(origin_hard_epoch=sn_t.hard_epoch, motion_seq=ms_t, duration_s=1.0, reached=True, blocked=False)
        assert eng.promote_depth2_if_clean(live_snap=eng.scheduler.latest_snapshot(), active_code=c1_code, tool_completion_ok=False, executed_parent_req_id="p_tool") == 0

        # 5e) Motion exception -> parent_exception + expected_gen & require_uncommitted scoping (guard & safety guard)
        _stage_and_wait("p_exc", 8)
        assert eng.drop_depth2("parent_not_committed", expected_gen=-999) == 0
        assert eng.drop_depth2("parent_not_committed", require_uncommitted=True) == 0
        assert eng.depth2_quarantine_size("p_exc") == 1
        eng.on_motion_exception("runtime_err")
        assert eng.depth2_quarantine_size() == 0

        drops = eng.telemetry()["d2_dropped_reasons"]
        for expected_reason in (
            "parent_tcp_drift",
            "parent_holding_mismatch",
            "parent_motion_outcome",
            "parent_tool_incomplete",
            "parent_exception",
        ):
            assert drops.get(expected_reason, 0) >= 1, f"Missing drop reason {expected_reason} in {drops}"
    finally:
        eng.close()


def test_w86_r2_fast_high_skips_unreachable_ik_and_turn1_require_high_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """safety regressions: (1) IK-unreachable `high` action does NOT trigger fast-high early exit;
    (2) `RTC_TURN1_REQUIRE_HIGH=1` extends Turn-1 perc wait by `bok_deep_grace_s` to rescue late `high`."""
    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    msgs = [{"role": "user", "content": "move arm"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    # (1) High arrives at 0.02s with unreachable z=0.99; medium arrives at 0.22s with reachable z=0.81 -> must NOT exit at 0.06s!
    def _ik_fn(xyz, angles=None, arm=None):
        return {"ok": False, "err_mm": 99.0} if xyz[2] > 0.95 else {"ok": True, "err_mm": 0.5}

    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.35,
        bok_deep_grace_s=0.10,
        bok_fast_if_high_s=0.06,
        turn1_deep_anchor=False,
        ik_check_fn=_ik_fn,
        ik_prescreen_enabled=True,
    )
    gw._native_rtc_turns = 2

    async def _stream_unreach_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        if tier == "high":
            delay, z = 0.02, 0.99
        elif tier == "low":
            delay, z = 0.01, 0.80
        else:
            delay, z = 0.22, 0.81
        await asyncio.sleep(delay)
        rep = _make_python_reply(f"robot.goto('left', (0.2, 0.1, {z}))", reasoning="r " * 20, req_id=f"u{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx,
                endpoint_url=ep,
                reply=rep,
                kind=cls_r.kind,
                code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz),
                angles_deg=cls_r.angles_deg,
                arm=cls_r.arm,
                arrived_at=time.monotonic(),
                event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_unreach_high)
    t0 = time.monotonic()
    gw._run_on_persistent_loop(
        gw._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt = time.monotonic() - t0
    assert dt >= 0.20, f"Unreachable IK high must NOT trigger fast-high exit at 0.06s, got {dt:.3f}s"
    assert gw.telemetry()["bok_fast_if_high_exits"] == 0
    gw.close()

    # (2) Turn-1 `turn1_require_high=True` rescues a `high` perc candidate arriving after `turn1_wait_s` during `bok_deep_grace_s`!
    gw_t1 = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        perception_order=2,
        perception_wait_s=0.03,
        turn1_deep_anchor=True,
        turn1_wait_s=0.06,
        bok_deep_grace_s=0.25,
        turn1_require_high=True,
    )

    async def _stream_t1_late_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        if tier == "high":
            await asyncio.sleep(0.14)
            rep = _make_python_reply("robot.look('head')", reasoning="deep rescued anchor " * 40, req_id=f"th_{idx}", seconds=0.14)
        else:
            await asyncio.sleep(0.01)
            rep = _make_python_reply("robot.look('head')", reasoning="short", req_id=f"tl_{idx}", seconds=0.01)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx,
                endpoint_url=ep,
                reply=rep,
                kind=cls_r.kind,
                code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz),
                angles_deg=cls_r.angles_deg,
                arm=cls_r.arm,
                arrived_at=time.monotonic(),
                event={"seconds": rep.seconds, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_t1_late_high)
    t1 = time.monotonic()
    rep_t1 = gw_t1._run_on_persistent_loop(
        gw_t1._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt_t1 = time.monotonic() - t1
    assert dt_t1 >= 0.12, f"Turn-1 require_high should extend past turn1_wait_s=0.06s to rescue high (0.14s), got {dt_t1:.3f}s"
    assert (rep_t1.usage or {}).get("reasoning", 0) >= 80
    gw_t1.close()


def test_w86_r31_pool_owner_holding_and_default_off_deadline_parity() -> None:
    """CAG safety: cag_pool.py guard (stale caller telemetry cannot bypass authoritative owner drop) and
    guard (default-OFF explicit `now` deadline parity)."""
    now = time.monotonic()

    # (1) guard: Authoritative owner records unexpected drop on right arm while caller passes stale `right=True` -> EVICTED!
    class _FakeOwner:
        def __init__(self, snap: LiveObsSnapshot) -> None:
            self._live_snap = snap
            self._context_invalidated = False
            self._closed = False

        def latest_snapshot(self) -> LiveObsSnapshot:
            return self._live_snap

    rel_code = "robot.gripper('left', 'open')\nrobot.goto('left', (0.3, 0.1, 0.85))"
    owner_snap_dropped = LiveObsSnapshot(
        obs_epoch=10,
        hard_epoch=1,
        motion_seq=2,
        turn_seq=2,
        is_in_motion=False,
        obs_ts=now,
        rgb_ts=now,
        tcp_xyz=(0.2, 0.1, 0.85),
        holding=False,
        arms_holding={"left": False, "right": False},  # right arm DROPPED unexpectedly!
        active_code=rel_code,
    )
    cfg_rel = CAGConfig(enabled=True, allow_planned_release_handoff=True, single_arm_topology=False)
    pool_rel = CandidatePool(cfg_rel, CAGTimelineLogger())
    pool_rel._authoritative_outcome_owner = _FakeOwner(owner_snap_dropped)
    cand_rel = _make_cand(
        "rel_stale_caller",
        "robot.goto('left', (0.35, 0.1, 0.85))",
        holding_at_spawn=True,
        arms_holding_at_spawn={"left": True, "right": True},
        expected_holding=True,
        expected_arms_holding={"left": False, "right": True},
    )
    assert pool_rel.admit(cand_rel)[0] is True
    # Caller supplies STALE `right=True`, but owner already saw `right=False` -> MUST fail closed!
    popped_stale = pool_rel.consume(
        "rel_stale_caller",
        expected_hard_epoch=1,
        current_turn_seq=2,
        check_holding=True,
        live_holding=True,
        live_arms_holding={"left": False, "right": True},
        active_code=rel_code,
    )
    assert popped_stale is None, "Stale caller holding map MUST NOT bypass authoritative owner drop!"

    # (2) guard: Default-OFF explicit `now` deadline parity (past explicit `now` vs `deadline` honors explicit `now`)!
    pool_off = CandidatePool(CAGConfig(enabled=True), CAGTimelineLogger())
    base_ts = now - 10.0
    cand_off = CAGCandidate(
        req_id="off_clock",
        slot_id=0,
        model="dummy",
        endpoint="http://127.0.0.1:18700/v1/chat/completions",
        branch_type="live_fresh_fast",
        scenario_label="nominal_success",
        obs_epoch=1,
        hard_epoch=1,
        motion_seq=1,
        turn_seq=1,
        spawn_ts=base_ts - 0.5,
        first_tok_ts=base_ts - 0.2,
        done_ts=base_ts - 0.1,
        obs_ts=base_ts - 0.1,
        rgb_ts=base_ts - 0.1,
        expected_tcp=(0.3, 0.1, 0.85),
        tcp_at_spawn=(0.2, 0.1, 0.85),
        holding_at_spawn=False,
        arms_holding_at_spawn=None,
        trigger="",
        code="robot.goto('left', (0.3, 0.1, 0.85))",
        reply=_make_python_reply("robot.goto('left', (0.3, 0.1, 0.85))", req_id="off_clock"),
        kind="action",
        actions=list(extract_structured_actions("robot.goto('left', (0.3, 0.1, 0.85))")),
    )
    assert pool_off.admit(cand_off)[0] is True
    # Explicit `now = base_ts` is well before `deadline = base_ts + 5.0` (even though real `time.monotonic > deadline`)!
    popped_off = pool_off.consume(
        "off_clock",
        now=base_ts,
        deadline=base_ts + 5.0,
        expected_hard_epoch=1,
        current_turn_seq=1,
    )
    assert popped_off is not None, "Default-OFF consume() MUST preserve explicit-clock `now` deadline parity!"


def test_w86_r31_engine_parent_auth_turn_provenance_target_turn_and_task_cancel() -> None:
    """CAG safety: cag_engine.py guard (replacement B with identical code cannot promote A), guard (stale earlier-turn
    candidate rejected), guard (in-flight asyncio task cancelled via `_d2_inflight_tasks`), guard (target turn hit key)."""
    c1_code = "robot.goto('left', (0.30, 0.10, 0.85), pitch=90, yaw=0, grip='close')"
    c2_code = "robot.goto('left', (0.45, 0.20, 0.92), pitch=90, yaw=0, grip='close')"
    transport = _make_mock_sse_transport(c2_code, delay_s=0.01)
    cfg = CAGConfig(enabled=True, concurrency=1, depth2_chain_enabled=True, depth2_slots=1, depth2_max_drift_m=0.08)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18700/v1"],
        model="dummy-model",
        api_key="EMPTY",
        async_transport=transport,
    )
    try:
        t_init = time.monotonic() + 2.0
        while (getattr(eng.scheduler, "_loop", None) is None or getattr(eng.scheduler, "_async_client", None) is None) and time.monotonic() < t_init:
            time.sleep(0.01)
        eng.scheduler.pause()
        rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
        conv = [{"role": "user", "content": "stack"}]
        tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.20, 0.10, 0.85),
            arms_tcp={"left": (0.20, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=1, is_in_motion=False,
        )
        sn2 = eng.scheduler.update_conversation_context(
            conv, tools, task_description="stack", turn_seq=2, active_code=c1_code,
            active_actions=extract_structured_actions(c1_code), committed=True,
        )

        # (1) guard: Stale earlier-turn candidate (`turn_seq=1` on turn `5`) MUST be rejected with ZERO mutation!
        sn5 = eng.scheduler.update_conversation_context(
            conv, tools, task_description="stack", turn_seq=5, active_code=c1_code,
            active_actions=extract_structured_actions(c1_code), committed=True,
        )
        stale_cand = _make_cand(
            "stale_t1", c1_code, turn_seq=1, hard_epoch=sn5.hard_epoch,
            holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": False},
        )
        assert eng.on_cag_turn_committed(stale_cand, turn_seq=5, expected_committed_seq=eng.scheduler.latest_snapshot().committed_seq) == 0
        assert eng.telemetry()["d2_spawned"] == 0

        # (2) guard: Commit A on turn 5, then replacement B with IDENTICAL code cannot promote A!
        cand_a = _make_cand(
            "parent_A", c1_code, turn_seq=4, hard_epoch=sn5.hard_epoch,
            holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": False},
        )
        assert eng.on_cag_turn_committed(cand_a, turn_seq=5, expected_committed_seq=eng.scheduler.latest_snapshot().committed_seq) == 1
        dl = time.monotonic() + 3.0
        while eng.depth2_quarantine_size("parent_A") < 1 and time.monotonic() < dl:
            time.sleep(0.02)
        assert eng.depth2_quarantine_size("parent_A") == 1
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.25, 0.10, 0.85),
            arms_tcp={"left": (0.25, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=2, is_in_motion=True,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.30, 0.10, 0.85),
            arms_tcp={"left": (0.30, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=2, is_in_motion=False,
        )
        eng.scheduler.note_active_motion_seq(2)
        eng.scheduler.record_motion_outcome(origin_hard_epoch=sn5.hard_epoch, motion_seq=2, duration_s=1.0, reached=True, blocked=False)
        # Replacement B (`executed_parent_req_id="parent_B"`) with identical code MUST drop A and return 0!
        assert eng.promote_depth2_if_clean(
            live_snap=eng.scheduler.latest_snapshot(),
            active_code=c1_code,
            tool_completion_ok=True,
            executed_parent_req_id="parent_B",
        ) == 0
        assert eng.pool.size() == 0
        assert eng.depth2_quarantine_size() == 0

        # (3) guard: Promoted Depth-2 on turn 6 targets turn 7 ONLY — committing at turn 8 must NOT increment `d2_hits`!
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.20, 0.10, 0.85),
            arms_tcp={"left": (0.20, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=3, is_in_motion=False,
        )
        sn6 = eng.scheduler.update_conversation_context(
            conv, tools, task_description="stack", turn_seq=6, active_code=c1_code,
            active_actions=extract_structured_actions(c1_code), committed=True,
        )
        cand_t6 = _make_cand(
            "parent_t6", c1_code, turn_seq=5, hard_epoch=sn6.hard_epoch,
            holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": False},
        )
        assert eng.on_cag_turn_committed(cand_t6, turn_seq=6, expected_committed_seq=eng.scheduler.latest_snapshot().committed_seq) == 1
        dl = time.monotonic() + 3.0
        while eng.depth2_quarantine_size("parent_t6") < 1 and time.monotonic() < dl:
            time.sleep(0.02)
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.25, 0.10, 0.85),
            arms_tcp={"left": (0.25, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=4, is_in_motion=True,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.30, 0.10, 0.85),
            arms_tcp={"left": (0.30, 0.10, 0.85), "right": (-0.20, 0.10, 0.85)},
            holding=True, arms_holding={"left": True, "right": False}, motion_seq=4, is_in_motion=False,
        )
        eng.scheduler.note_active_motion_seq(4)
        eng.scheduler.record_motion_outcome(origin_hard_epoch=sn6.hard_epoch, motion_seq=4, duration_s=1.0, reached=True, blocked=False)
        assert eng.promote_depth2_if_clean(
            live_snap=eng.scheduler.latest_snapshot(), active_code=c1_code, tool_completion_ok=True, executed_parent_req_id="parent_t6"
        ) == 1
        d2_surv, _ = eng.pool.select_eligible(eng.scheduler.latest_snapshot(), ik_check_fn=lambda *a, **k: {"ok": True})
        assert len(d2_surv) == 1
        # Advance to turn 8 (skipping target turn 7) with a forged cand claiming turn_seq=7 -> MUST NOT count `d2_hits`!
        eng.scheduler.update_conversation_context(
            conv, tools, task_description="stack", turn_seq=8, active_code=c2_code,
            active_actions=extract_structured_actions(c2_code), committed=True,
        )
        forged_late = _make_cand(
            d2_surv[0].req_id, c2_code, branch_type="depth2_chained", turn_seq=7, hard_epoch=sn6.hard_epoch,
            holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": False},
        )
        eng.on_cag_turn_committed(forged_late, turn_seq=8, wall_saved_s=5.0, expected_committed_seq=eng.scheduler.latest_snapshot().committed_seq)
        assert eng.telemetry()["d2_hits"] == 0, "Wrong-turn Depth-2 commit MUST NOT count as `d2_hits`!"

        # (4) guard: `drop_depth2` immediately cancels active in-flight asyncio task tracked in `_d2_inflight_tasks`!
        cancelled_ev = threading.Event()
        entered_ev = threading.Event()
        sched_loop = eng.scheduler._loop
        assert sched_loop is not None

        async def _slow_task() -> None:
            entered_ev.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled_ev.set()
                raise

        fut_bg = asyncio.run_coroutine_threadsafe(_slow_task(), sched_loop)
        assert entered_ev.wait(timeout=1.0)
        # Inject task directly into `_d2_inflight_tasks` WITHOUT `_d2_inflight_futures` (simulating pre-registration race!)
        async def _grab_and_register() -> None:
            for t in asyncio.all_tasks(sched_loop):
                if t.get_coro().__qualname__.endswith("_slow_task"):
                    with eng._d2_lock:
                        eng._d2_inflight_stops["race_slot"] = threading.Event()
                        eng._d2_inflight_tasks["race_slot"] = (sched_loop, t)
                    break

        asyncio.run_coroutine_threadsafe(_grab_and_register(), sched_loop).result(timeout=1.0)
        assert eng.drop_depth2("parent_exception") >= 1
        assert cancelled_ev.wait(timeout=1.0), "drop_depth2 MUST cancel active task even before future registration!"
        fut_bg.cancel()
    finally:
        eng.close()


def test_w86_r31_gateway_parity_solo_high_shallow_cancel_and_cancelled_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """CAG safety: gateway.py guard (default-OFF PERC_ORDER=1 parity), guard (default-OFF IK fallback),
    guard (solo IK-reachable high triggers fast-if-high), guard (2s shallow-cancel suppressed while waiting for high),
    guard (`concurrent.futures.CancelledError` propagates out of `on_cag_turn_committed`)."""
    msgs = [{"role": "user", "content": "act"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    # (1) guard: Default-OFF `fast_perc_enabled=False, PERC_ORDER=1` exits IMMEDIATELY on 1st perc (bf007c3 parity!)
    gw_p1 = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1", "EMPTY", "dummy-model",
        k=2, action_m=2, perception_order=1, perception_wait_s=0.35, fast_perc_enabled=False, turn1_deep_anchor=False,
    )
    gw_p1._native_rtc_turns = 3

    async def _stream_p1(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        delay = 0.01 if idx == 0 else 0.30
        await asyncio.sleep(delay)
        rep = _make_python_reply("robot.look('head')", reasoning="r", req_id=f"dp{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": delay, "effort_tier": "medium"},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_p1)
    t0 = time.monotonic()
    gw_p1._run_on_persistent_loop(gw_p1._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto"))
    assert (time.monotonic() - t0) < 0.15, "Default-OFF fast_perc_enabled=False + PERC_ORDER=1 MUST exit on 1st perc!"
    gw_p1.close()

    # (2) guard: Default-OFF `_run_ik_prescreen` preserves `bf007c3` 2-arg fallback on internal `TypeError`
    calls_ik: List[int] = []

    def _ik_arm_raises_typeerror(xyz, ang, arm=None):
        calls_ik.append(1 if arm is not None else 2)
        if arm is not None:
            raise TypeError("internal arm check error")
        return {"ok": True}

    gw_ik = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1", "EMPTY", "dummy-model",
        ik_check_fn=_ik_arm_raises_typeerror, ik_prescreen_enabled=True, bok_fast_if_high_s=0.0,
    )
    rep_ik = _make_python_reply("robot.goto('left', (0.2, 0.1, 0.85))", req_id="ik1")
    cls_ik = classify_reply(rep_ik)
    cr_ik = _ClassifiedReply(
        racer_idx=0, endpoint_url="http://127.0.0.1:18700/v1", reply=rep_ik, kind=cls_ik.kind, code=cls_ik.code,
        targets_xyz=list(cls_ik.targets_xyz), angles_deg=cls_ik.angles_deg, arm=cls_ik.arm,
        arrived_at=time.monotonic(), event={},
    )
    gw_ik._run_ik_prescreen([cr_ik])
    assert cr_ik.ik_result == {"ok": True} and calls_ik == [1, 2]
    gw_ik.close()

    # (3) guard: Solo IK-reachable `high` action triggers `RTC_BOK_FAST_IF_HIGH_S` even when `action_m=3`!
    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    gw_solo = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1", "EMPTY", "dummy-model",
        k=3, action_m=3, action_harvest_s=0.50, bok_deep_grace_s=0.20, bok_fast_if_high_s=0.06,
        turn1_deep_anchor=False, ik_check_fn=lambda xyz, ang, arm=None: {"ok": True}, ik_prescreen_enabled=True,
    )
    gw_solo._native_rtc_turns = 2

    async def _stream_solo_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        delay = 0.01 if tier == "high" else 0.45
        await asyncio.sleep(delay)
        rep = _make_python_reply("robot.goto('left', (0.25, 0.10, 0.85))", reasoning="deep " * 20, req_id=f"sh{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_solo_high)
    t_sh = time.monotonic()
    gw_solo._run_on_persistent_loop(gw_solo._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto"))
    assert (time.monotonic() - t_sh) < 0.22, "Solo IK-reachable high MUST trigger fast-if-high early exit!"
    assert gw_solo.telemetry()["bok_fast_if_high_exits"] == 1
    gw_solo.close()

    # (4) guard: With `action_m=4, K=4`, 3 non-high actions arriving early must NOT trigger 2s shallow-cancel while `high` is pending!
    gw_sc = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1", "EMPTY", "dummy-model",
        k=4, action_m=4, action_harvest_s=2.45, bok_deep_grace_s=0.25, bok_fast_if_high_s=0.08,
        turn1_deep_anchor=False,
    )
    gw_sc._no_shallow_cancel = False
    gw_sc._native_rtc_turns = 2

    async def _stream_sc(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        delay = 2.25 if tier == "high" else 0.02
        await asyncio.sleep(delay)
        rep = _make_python_reply(f"robot.goto('left', (0.2{idx}, 0.10, 0.85))", reasoning="r " * 20, req_id=f"sc{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_sc)
    t_sc = time.monotonic()
    gw_sc._run_on_persistent_loop(gw_sc._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 6.0, lambda: False, "auto"))
    dt_sc = time.monotonic() - t_sc
    assert dt_sc >= 2.20, f"2s shallow-cancel MUST be suppressed while high is pending (2.25s), got {dt_sc:.3f}s"
    assert gw_sc.telemetry()["bok_effort_tier_arrived"]["high"] == 1
    gw_sc.close()

    # (5) guard: `concurrent.futures.CancelledError` from `on_cag_turn_committed` MUST propagate (never swallowed)!
    import concurrent.futures as _cf

    class _FakeCancelEngine:
        enabled = True
        dropped: List[str] = []

        class _Sched:
            def __init__(self) -> None:
                import threading as _thr
                self._state_lock = _thr.Lock()
                self._closed = False
                self._context_invalidated = False
                self._live_snap = LiveObsSnapshot(obs_epoch=1, hard_epoch=1, motion_seq=1, turn_seq=1, committed_seq=1, is_in_motion=False, obs_ts=time.monotonic(), rgb_ts=time.monotonic())

            def update_conversation_context(self, *a, expected_hard_epoch=None, expected_turn_seq=None, expected_committed_seq=None, turn_seq=2, **kw):
                self._live_snap = LiveObsSnapshot(obs_epoch=2, hard_epoch=1, motion_seq=1, turn_seq=int(turn_seq), committed_seq=2, is_in_motion=False, obs_ts=time.monotonic(), rgb_ts=time.monotonic())
                return self._live_snap

            def latest_snapshot(self):
                return self._live_snap

        def __init__(self) -> None:
            self.scheduler = self._Sched()
            self.dropped = []

        class timeline:
            @staticmethod
            def log_s0(**kw):
                pass

        @staticmethod
        def note_cell_committed(**kw):
            return 1

        @staticmethod
        def on_cag_turn_committed(*a, **kw):
            raise _cf.CancelledError("cancelled")

        def drop_depth2(self, reason="parent_exception"):
            self.dropped.append(reason)
            return 1

    fake_eng = _FakeCancelEngine()
    gw_ce = AgenticRtcGateway("http://127.0.0.1:18700/v1", "EMPTY", "dummy-model", cag_engine=fake_eng)
    gw_ce._turn_seq = 1
    cag_rep = _make_python_reply("robot.goto('left', (0.3, 0.1, 0.85))", req_id="ce1")
    cag_cand = _make_cand("ce1", "robot.goto('left', (0.3, 0.1, 0.85))")

    def _fake_consume_ce(*a, _sel_committed_seq_out=None, _sel_hard_epoch_out=None, _sel_turn_seq_out=None, **kw):
        if _sel_committed_seq_out is not None:
            _sel_committed_seq_out.append(1)
        if _sel_hard_epoch_out is not None:
            _sel_hard_epoch_out.append(1)
        if _sel_turn_seq_out is not None:
            _sel_turn_seq_out.append(2)
        return (cag_rep, "robot.goto('left', (0.3, 0.1, 0.85))", "cag_fast", [], cag_cand, 1.0)

    monkeypatch.setattr(gw_ce, "_try_consume_cag_with_meta", _fake_consume_ce)
    with pytest.raises(_cf.CancelledError):
        gw_ce.ask(msgs, tools, deadline=time.monotonic() + 5.0)
    assert "parent_exception" in fake_eng.dropped
    gw_ce.close()
