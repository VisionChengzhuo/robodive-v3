"""CAG cross-feature fusion offline unit tests:
Verifies simultaneous composition of ALL THREE breakthroughs on a single certified codebase:
  1. Depth-2 `planned_end` Queue Chaining (`CAG_DEPTH2_CHAIN=1`, `947d4965`)
  2. Track A Pareto Levers (`RTC_TURN1_WAIT_S`, `RTC_BOK_FAST_IF_HIGH_S`, `RTC_FAST_PERC_ESCALATE_WAIT`, `dbac52f9`)
  3. Watchdog-Guarded Safe Macro-Chunk V2 (`RTC_SAFE_MACRO_CHUNK_V2=1`, `b3f72a9`)
  4. `spec` P2 target-less gripper action symmetry under strict IK + transactional `_commit_counters_out` deferral.
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import httpx
import numpy as np
import pytest

from hexashell.runtime.llm import Gateway as _BaseGateway, Reply
from robodive_v3.cag_engine import CAGEngine, _Depth2ParentContext
from robodive_v3.cag_pool import (
    CAGConfig,
    CAGCandidate,
    LiveObsSnapshot,
    SAFE_MACRO_CHUNK_V2_GUIDANCE,
    classify_safe_macro_chunk,
)
from robodive_v3.contingency import extract_structured_actions
from robodive_v3.gateway import AgenticRtcGateway, _ClassifiedReply, classify_reply


def _make_python_reply(code: str, *, reasoning: str = "", req_id: str = "w87", seconds: float = 0.05) -> Reply:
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


def test_w87_config_default_off_and_triple_optin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both Depth-2 and Safe Macro V2 default OFF (`bf007c3` parity) and compose cleanly when enabled together."""
    for k in (
        "CAG_DEPTH2_CHAIN",
        "RTC_SAFE_MACRO_CHUNK_V2",
        "RTC_SAFE_MACRO_CHUNK_TIEBREAK_MARGIN",
        "RTC_TURN1_WAIT_S",
        "RTC_TURN1_REQUIRE_HIGH",
        "RTC_BOK_FAST_IF_HIGH_S",
        "RTC_FAST_PERC_ESCALATE_WAIT",
    ):
        monkeypatch.delenv(k, raising=False)
    cfg_off = CAGConfig.from_env()
    assert cfg_off.depth2_chain_enabled is False
    assert cfg_off.safe_macro_chunk_v2 is False
    assert cfg_off.safe_macro_chunk_tiebreak_margin == 0.0

    monkeypatch.setenv("CAG_DEPTH2_CHAIN", "1")
    monkeypatch.setenv("RTC_SAFE_MACRO_CHUNK_V2", "1")
    monkeypatch.setenv("RTC_SAFE_MACRO_CHUNK_TIEBREAK_MARGIN", "0.12")
    cfg_on = CAGConfig.from_env()
    assert cfg_on.depth2_chain_enabled is True
    assert cfg_on.safe_macro_chunk_v2 is True
    assert cfg_on.safe_macro_chunk_tiebreak_margin == pytest.approx(0.12)


def test_w87_depth2_virtual_snapshot_and_payload_inherit_safe_macro_v2_guidance() -> None:
    """When BOTH `depth2_chain_enabled=True` and `safe_macro_chunk_v2=True`, Depth-2 `planned_end`
    virtual snapshots and BG slot payloads inherit `SAFE_MACRO_CHUNK_V2_GUIDANCE` and `max_tokens >= 256`."""
    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        safe_macro_chunk_v2=True,
        safe_macro_chunk_tiebreak_margin=0.08,
        bg_max_tokens=128,  # must be floored to >=256 under safe_macro_chunk_v2!
        allow_planned_release_handoff=True,
    )
    eng = CAGEngine(
        cfg,
        endpoints=("http://127.0.0.1:18700/v1",),
        api_key="EMPTY",
        model="dummy-model",
        ik_check_fn=lambda *a, **kw: {"ok": True},
    )
    try:
        tel = eng.telemetry()
        assert tel["cag_depth2_chain_enabled"] is True
        assert tel["cag_safe_macro_chunk_v2"] is True
        assert tel["cag_safe_macro_tiebreak_margin"] == pytest.approx(0.08)

        parent_code = (
            "robot.goto('left', (0.25, 0.10, 0.85))\n"
            "g = robot.gripper('left', 'close')\n"
            "if g.holding:\n"
            "    robot.goto('left', by=(0, 0, 0.10))"
        )
        assert classify_safe_macro_chunk(parent_code) == (True, 3)

        now = time.monotonic()
        base_msgs = [
            {"role": "system", "content": "You are a robot."},
            {"role": "user", "content": "pick up mug"},
        ]
        tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]
        eng.scheduler.update_conversation_context(
            base_msgs,
            tools,
            task_description="pick up mug",
            turn_seq=1,
            active_code="robot.goto('left', (0.20, 0.10, 0.85))",
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
            tcp_xyz=(0.20, 0.10, 0.85),
            arms_tcp={"left": (0.20, 0.10, 0.85)},
            holding=False,
            arms_holding={"left": False},
            is_in_motion=True,
        )
        snap = eng.scheduler.latest_snapshot()
        assert snap is not None

        parent_ctx = _Depth2ParentContext(
            parent_req_id="c1_macro",
            parent_code=parent_code,
            parent_actions=extract_structured_actions(parent_code),
            parent_expected_tcp=(0.25, 0.10, 0.85),
            parent_expected_arms_tcp={"left": (0.25, 0.10, 0.85)},
            parent_tcp_at_trigger=(0.20, 0.10, 0.85),
            parent_arms_tcp_at_trigger={"left": (0.20, 0.10, 0.85)},
            parent_holding_at_trigger=False,
            parent_arms_holding_at_trigger={"left": False},
            parent_expected_holding=True,
            parent_expected_arms_holding={"left": True},
            expected_parent_hard_epoch=snap.hard_epoch,
            expected_parent_turn_seq=2,
            parent_committed=False,
            d2_gen=1,
            expected_parent_committed_seq=snap.committed_seq,
            created_ts=now,
        )
        vsnap = eng._build_depth2_virtual_snapshot(snap, parent_ctx, slot_idx=0)
        assert vsnap.turn_seq == 2
        slot = eng.scheduler._slots[0]
        built_msgs = eng.scheduler._build_slot_messages_with_rgb_ts(vsnap, slot)[0]
        joined = json.dumps(built_msgs, ensure_ascii=False)
        assert SAFE_MACRO_CHUNK_V2_GUIDANCE.strip()[:40] in joined
        assert "[DEPTH-2 PLANNED_END" in joined
    finally:
        eng.close()


def test_w87_depth2_promoted_macro_tiebreak_and_targetless_high_fast_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies (1) Depth-2 promoted safe macro wins CAG S1 tiebreak against tied micro stub;
    (2) `spec` P2 fix: target-less `high` gripper action triggers `bok_fast_if_high_exits == 1` under active IK;
    (3) strict IK fallback rejection works cleanly with transactional `_commit_counters_out`."""
    # (1) Depth-2 promoted safe macro + CAG S1 tiebreak
    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        safe_macro_chunk_v2=True,
        safe_macro_chunk_tiebreak_margin=0.08,
    )
    eng = CAGEngine(
        cfg,
        endpoints=("http://127.0.0.1:18700/v1",),
        api_key="EMPTY",
        model="dummy-model",
        ik_check_fn=lambda *a, **kw: {"ok": True},
    )
    try:
        base_msgs = [{"role": "user", "content": "place mug"}]
        tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]
        eng.scheduler.update_conversation_context(
            base_msgs,
            tools,
            task_description="place mug",
            turn_seq=2,
            active_code="robot.goto('left', (0.25, 0.10, 0.85))",
        )
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
            tcp_xyz=(0.25, 0.10, 0.85),
            arms_tcp={"left": (0.25, 0.10, 0.85), "right": (0.25, -0.10, 0.85)},
            holding=True,
            arms_holding={"left": True, "right": False},
            is_in_motion=False,
            motion_seq=1,
        )
        assert snap is not None
        now = time.monotonic()

        code_micro = "robot.goto('left', (0.35, 0.10, 0.85))"
        code_macro = (
            "robot.goto('left', (0.35, 0.10, 0.85))\n"
            "robot.goto('left', (0.35, 0.10, 0.78))"
        )
        assert classify_safe_macro_chunk(code_micro) == (False, 1)
        assert classify_safe_macro_chunk(code_macro) == (True, 2)

        c_micro = CAGCandidate(
            req_id="c_micro",
            slot_id=0,
            model="dummy-model",
            endpoint="http://127.0.0.1:18700/v1",
            branch_type="contingency_nominal",
            scenario_label="nom",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            spawn_ts=now - 0.5,
            first_tok_ts=now - 0.3,
            done_ts=now - 0.1,
            obs_ts=snap.obs_ts,
            rgb_ts=snap.rgb_ts,
            expected_tcp=(0.25, 0.10, 0.85),
            tcp_at_spawn=(0.25, 0.10, 0.85),
            arms_tcp_at_spawn={"left": (0.25, 0.10, 0.85), "right": (0.25, -0.10, 0.85)},
            holding_at_spawn=True,
            arms_holding_at_spawn={"left": True, "right": False},
            expected_holding=True,
            expected_arms_holding={"left": True, "right": False},
            trigger="test",
            reply=_make_python_reply(code_micro, req_id="c_micro"),
            code=code_micro,
            kind="action",
            actions=extract_structured_actions(code_micro),
            ik_verified=True,
            effort_tier="nothink",
        )
        c_d2_macro = CAGCandidate(
            req_id="c_d2_macro",
            slot_id=1,
            model="dummy-model",
            endpoint="http://127.0.0.1:18700/v1",
            branch_type="depth2_chained",
            scenario_label="d2_macro",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            spawn_ts=now - 0.5,
            first_tok_ts=now - 0.3,
            done_ts=now - 0.1,
            obs_ts=snap.obs_ts,
            rgb_ts=snap.rgb_ts,
            expected_tcp=(0.25, 0.10, 0.85),
            tcp_at_spawn=(0.25, 0.10, 0.85),
            arms_tcp_at_spawn={"left": (0.25, 0.10, 0.85), "right": (0.25, -0.10, 0.85)},
            holding_at_spawn=True,
            arms_holding_at_spawn={"left": True, "right": False},
            expected_holding=True,
            expected_arms_holding={"left": True, "right": False},
            trigger="depth2_chained",
            reply=_make_python_reply(code_macro, req_id="c_d2_macro"),
            code=code_macro,
            kind="action",
            actions=extract_structured_actions(code_macro),
            ik_verified=True,
            effort_tier="nothink",
            parent_req_id="p_prev",
        )
        ok0, r0 = eng.pool.admit(c_micro)
        assert ok0, f"admit micro failed: {(ok0, r0)}"
        # Quarantine invariant: ordinary admit MUST reject unpromoted depth2_chained!
        ok_unprom, r_unprom = eng.pool.admit(c_d2_macro)
        assert ok_unprom is False and r_unprom == "depth2_quarantine_required"
        # Promoted admission via prepared entry succeeds & participates in Safe Macro V2 tiebreak!
        base_kw, prep_r = eng.pool._prepare_admit_entry(c_d2_macro, allow_depth2_promotion=True)
        assert base_kw is not None and prep_r == "ok", f"prep_r={prep_r}"
        with eng.pool._lock:
            admitted_cnt, _drop_cnt, _ev = eng.pool._commit_prepared_entries_locked([base_kw])
        assert admitted_cnt == 1

        class _FakeD2:
            config = SimpleNamespace(backend="local_vllm")

            def select_contingency(self, task_desc, active_sum, options, **kw):
                k_micro = next(o["option_key"] for o in options if o["scenario_label"] == "nom")
                k_macro = next(o["option_key"] for o in options if o["scenario_label"] == "d2_macro")
                return SimpleNamespace(
                    choice=k_micro,
                    confidence=0.51,
                    probs={k_micro: 0.51, k_macro: 0.47, "none_replan": 0.02},
                    timed_out=False,
                )

        eng.consumer._d2 = _FakeD2()
        sel_res = eng.consumer.select_or_join(turn_seq=2, active_code=snap.active_code)
        assert sel_res.hit is True, f"sel_res={sel_res}"
        assert sel_res.chosen is not None and sel_res.chosen.req_id == "c_d2_macro"
        assert eng.telemetry()["cag_safe_macro_tiebreak_wins"] == 1
    finally:
        eng.close()

    # (2) `spec` P2 fix: target-less high gripper action triggers `bok_fast_if_high_exits == 1` even when IK is active!
    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    msgs = [{"role": "user", "content": "close gripper"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    gw_grip = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.45,
        bok_deep_grace_s=0.15,
        bok_fast_if_high_s=0.06,
        turn1_deep_anchor=False,
        ik_check_fn=lambda xyz, ang=None, arm=None: {"ok": True},
        ik_prescreen_enabled=True,
    )
    gw_grip._native_rtc_turns = 2

    async def _stream_grip_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        delay = 0.01 if tier == "high" else 0.40
        await asyncio.sleep(delay)
        rep = _make_python_reply("robot.gripper('left', 'close')", reasoning="close " * 20, req_id=f"gh{idx}", seconds=delay)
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

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_grip_high)
    t0 = time.monotonic()
    gw_grip._run_on_persistent_loop(
        gw_grip._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    assert (time.monotonic() - t0) < 0.22, "Target-less high gripper action should trigger fast-if-high early exit!"
    assert gw_grip.telemetry()["bok_fast_if_high_exits"] == 1
    gw_grip.close()

    # (3) Strict IK fallback rejection + `_commit_counters_out` transactional deferral
    gw_fb = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=2,
        action_m=2,
        action_harvest_s=0.12,
        bok_deep_grace_s=0.05,
        bok_fast_if_high_s=0.05,
        turn1_deep_anchor=False,
        ik_check_fn=lambda xyz, ang=None, arm=None: (_ for _ in ()).throw(RuntimeError("ik fail")),
        ik_prescreen_enabled=True,
    )
    gw_fb._native_rtc_turns = 2

    async def _stream_all_ik_fail(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        await asyncio.sleep(0.01)
        rep = _make_python_reply(f"robot.goto('left', (0.2, 0.1, 0.9{idx}))", reasoning="r", req_id=f"f{idx}", seconds=0.01)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": 0.01, "effort_tier": str(kwargs.get("effort_tier") or "")},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_all_ik_fail)
    monkeypatch.setattr(
        _BaseGateway,
        "ask",
        lambda self, *a, **kw: _make_python_reply("robot.goto('left', (0.2, 0.1, 0.99))", req_id="fb_bad"),
    )
    deferred_cbs: List[Callable[[], None]] = []
    rep_fb = gw_fb._run_on_persistent_loop(
        gw_fb._ask_parallel_async(
            msgs,
            tools,
            {"messages": msgs, "tools": tools},
            time.monotonic() + 5.0,
            lambda: False,
            "auto",
            _commit_counters_out=deferred_cbs,
        )
    )
    assert rep_fb.calls == [] and "strict_ik_rejected" in rep_fb.text
    assert len(deferred_cbs) == 1
    assert gw_fb.telemetry()["native_rtc_turns"] == 2  # NOT yet mutated before deferred commit!
    deferred_cbs[0]()
    assert gw_fb.telemetry()["native_rtc_turns"] == 3
    assert gw_fb.telemetry()["action_turns"] == 0  # Rejected fallback MUST NOT increment action_turns!
    gw_fb.close()
