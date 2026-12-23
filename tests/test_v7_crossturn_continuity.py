"""Wave-7 Track 7B unit & integration tests (#1185):
- P0-1: Honest cross-turn vs intra-turn fluidity, CAG handoff rate, candidate_ready_rate, multi_candidate_rate, in_motion_switch_count
- P0-3: Unified CAG Pool -> In-Motion Monitor Bridge (`CAG_UNIFIED_INMOTION_BRIDGE=1`) + `predict_likely_miss(eta_rem_s)` & Track 7A early-S2 hook
- P0-4: Phase-Diverse Multi-Stage Candidates (`CAG_PHASE_DIVERSE_SLOTS=1`, zero redundant live_fresh_fast clones)."""
from __future__ import annotations

import json
import time
import types
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_engine import (
    CAGEngine,
    ContinuousS2Scheduler,
    _InFlightRecord,
    _build_phase_diverse_slots,
)
from robodive_v3.cag_pool import (
    CAGConfig,
    CAGCandidate,
    CAGTimelineLogger,
    CandidatePool,
)
from robodive_v3.decision2 import SelectionVerdict
from robodive_v3.runner import PreemptibleSessionProxy


def _wait_loop_ready(eng: CAGEngine, timeout_s: float = 1.0) -> None:
    dl = time.monotonic() + timeout_s
    while time.monotonic() < dl:
        lp = getattr(eng.scheduler, "_loop", None)
        if lp is not None and lp.is_running():
            return
        time.sleep(0.005)


def _make_tools() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "python",
                "description": "Execute python cell",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            },
        }
    ]


def _make_conv() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a robot controller."},
        {"role": "user", "content": "Complete the manipulation goal."},
    ]


def _make_cand(
    req_id: str,
    code: str,
    *,
    hard_epoch: int = 0,
    obs_epoch: int = 1,
    motion_seq: int = 1,
    turn_seq: int = 1,
    branch_type: str = "live_fresh_fast",
    holding_at_spawn: Optional[bool] = False,
    tcp_at_spawn: Optional[tuple] = (0.1, 0.2, 0.3),
    now: Optional[float] = None,
) -> CAGCandidate:
    t = float(now if now is not None else time.monotonic())
    tc = {"id": f"tc_{req_id}", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
    rep = Reply(text="", calls=[tc], finish_reason="tool_calls", usage={})
    return CAGCandidate(
        req_id=req_id,
        slot_id=1,
        model="sensenova-roborosi-27b",
        endpoint="http://127.0.0.1:18400/v1",
        branch_type=branch_type,
        scenario_label=branch_type,
        obs_epoch=obs_epoch,
        hard_epoch=hard_epoch,
        motion_seq=motion_seq,
        turn_seq=turn_seq,
        spawn_ts=t - 0.4,
        first_tok_ts=t - 0.2,
        done_ts=t,
        obs_ts=t - 0.1,
        expected_tcp=tcp_at_spawn,
        tcp_at_spawn=tcp_at_spawn,
        holding_at_spawn=holding_at_spawn,
        arms_holding_at_spawn=None,
        trigger="aligned on live rgb",
        code=code,
        reply=rep,
        kind="action",
        rgb_ts=t - 0.1,
    )


def test_w7b_config_defaults_off_and_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("CAG_UNIFIED_INMOTION_BRIDGE", "CAG_PHASE_DIVERSE_SLOTS"):
        monkeypatch.delenv(k, raising=False)
    cfg_def = CAGConfig.from_env()
    assert cfg_def.unified_inmotion_bridge is False
    assert cfg_def.phase_diverse_slots is False

    monkeypatch.setenv("CAG_UNIFIED_INMOTION_BRIDGE", "1")
    monkeypatch.setenv("CAG_PHASE_DIVERSE_SLOTS", "1")
    cfg_on = CAGConfig.from_env()
    assert cfg_on.unified_inmotion_bridge is True
    assert cfg_on.phase_diverse_slots is True


def test_w7b_p01_honest_crossturn_vs_intraturn_fluidity_and_handoff_telemetry() -> None:
    t0 = 100.0
    tl = CAGTimelineLogger(ep_t0=t0)
    # Turn 1: two motions (intra-turn gap = 0.005s)
    tl.log_s0(event="motion", cell_idx=1, turn_seq=1, motion_seq=1, op="goto", t_start=t0 + 0.0, t_end=t0 + 1.0, steps=10, source="live_s2_bok")
    tl.log_s0(event="motion", cell_idx=1, turn_seq=1, motion_seq=2, op="gripper", t_start=t0 + 1.005, t_end=t0 + 1.5, steps=5, source="live_s2_bok")
    # Turn 2: CAG handoff (cross-turn gap = 0.6s < 2.0s) + intra-turn motion (gap = 0.01s)
    tl.log_s0(event="motion", cell_idx=2, turn_seq=2, motion_seq=3, op="goto", t_start=t0 + 2.1, t_end=t0 + 3.0, steps=10, source="cag_fresh")
    tl.log_s0(event="motion", cell_idx=2, turn_seq=2, motion_seq=4, op="goto", t_start=t0 + 3.01, t_end=t0 + 3.8, steps=8, source="cag_fresh")
    # Turn 3: live S2 stall (cross-turn gap = 9.0s >= 2.0s)
    tl.log_s0(event="motion", cell_idx=3, turn_seq=3, motion_seq=5, op="goto", t_start=t0 + 12.8, t_end=t0 + 13.5, steps=10, source="live_s2_bok")
    # Turn 4: CAG contingency handoff (cross-turn gap = 0.5s < 2.0s)
    tl.log_s0(event="motion", cell_idx=4, turn_seq=4, motion_seq=6, op="goto", t_start=t0 + 14.0, t_end=t0 + 15.0, steps=10, source="cag_contingency")
    # One in-motion switch event
    tl.log_s0(event="in_motion_switch", cell_idx=4, turn_seq=4, motion_seq=6, op="in_motion_switch", t_start=t0 + 14.2, t_end=t0 + 14.2, steps=0, source="cag_in_motion_switch")

    m = tl.continuity_metrics()
    assert m["cross_turn_gap_count"] == 3
    assert m["intra_turn_gap_count"] == 2
    assert abs(m["cross_turn_gap_p50"] - 0.6) < 1e-4
    assert abs(m["cross_turn_gap_p95"] - 9.0) < 1e-4
    assert abs(m["cross_turn_gap_lt_2s"] - round(2 / 3, 4)) < 1e-4
    assert abs(m["intra_turn_gap_p50"] - 0.01) < 1e-4
    assert m["cross_turn_transition_count"] == 3
    assert m["cag_handoff_count"] == 2
    assert abs(m["cag_handoff_rate"] - round(2 / 3, 4)) < 1e-4
    assert m["in_motion_switch_count"] == 1

    motion_recs = [r for r in tl.records() if r.get("event") == "motion"]
    assert [r["is_cross_turn"] for r in motion_recs] == [None, False, True, False, True, True]


def test_w7b_p01_candidate_ready_rate_and_multi_candidate_rate_telemetry() -> None:
    cfg = CAGConfig(enabled=False, join_wait_s=0.0, live_fresh_min_prob=0.70, live_fresh_min_margin=0.20)

    class _MockS1:
        config = SimpleNamespace(backend="local_vllm")

        async def select_contingency(self, task: str, active: str, options: Any, **kwargs: Any) -> SelectionVerdict:
            opt_id = f"opt_{str(options[0]['option_id']).strip().lower()}"
            return SelectionVerdict(choice=opt_id, probs={opt_id: 0.92, "none_replan": 0.08}, confidence=0.92, latency_ms=50.0)

    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
        decision2_client=_MockS1(),
        ik_check_fn=lambda *a, **k: {"ok": True},
    )
    try:
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), task_description="Multi-cand test", turn_seq=1, active_code="robot.goto((0.1, 0.2, 0.3))", committed=True
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        snap = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=False)
        # Round 1: 2 spatially distinct candidates already ready in pool -> ready=1, multi=1
        c1 = _make_cand("cag-1", "# TRIGGER: a\nrobot.goto((0.20, 0.25, 0.35))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch, branch_type="contingency_nominal")
        c2 = _make_cand("cag-2", "# TRIGGER: b\nrobot.goto((0.35, 0.15, 0.45))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch, branch_type="live_fresh_fast")
        assert eng.pool.admit(c1, allowed_tool_names={"python"})[0]
        assert eng.pool.admit(c2, allowed_tool_names={"python"})[0]
        r1 = eng.consumer.select_or_join(turn_seq=2, active_code="robot.goto((0.1, 0.2, 0.3))")
        assert r1.hit is True

        # Round 2: 1 remaining candidate ready in pool -> ready=2, multi=1
        r2 = eng.consumer.select_or_join(turn_seq=3, active_code="robot.goto((0.35, 0.15, 0.45))")
        assert r2.hit is True

        # Round 3: empty pool -> ready=2, multi=1
        r3 = eng.consumer.select_or_join(turn_seq=4, active_code="robot.goto((0.35, 0.15, 0.45))")
        assert r3.hit is False

        tel = eng.telemetry()
        assert tel["cag_rounds"] == 3
        assert tel["cag_candidate_ready_rounds"] == 2
        assert abs(tel["candidate_ready_rate"] - round(2 / 3, 4)) < 1e-4
        assert tel["cag_multi_candidate_rounds"] == 1
        assert abs(tel["multi_candidate_rate"] - round(1 / 3, 4)) < 1e-4
    finally:
        eng.close()


def test_w7b_p04_phase_diverse_slots_zero_clones_and_valid_effort_tiers() -> None:
    cfg = CAGConfig(enabled=False, concurrency=5, phase_diverse_slots=True, bg_max_tokens=256, deep_max_tokens=640)
    for phase, expected_recovery_branch in (
        ("grasp_close", "contingency_grasp_fail"),
        ("goto", "contingency_blocked_retract"),
        ("other", "contingency_recovery"),
    ):
        slots = _build_phase_diverse_slots(phase, cfg)
        assert len(slots) == 5
        branches = [s.branch_type for s in slots]
        labels = [s.scenario_label for s in slots]
        # Wave-7.1 BUG-3: 4 fast NoThink (<=224 tok) 100%-eligible semantically-diverse action slots + s4 phase recovery!
        assert len(set(labels)) == 5, f"Duplicate labels in {phase}: {labels}"
        assert branches[0] == "contingency_nominal" and labels[0] == "nominal_continuation"
        assert branches[1] == "live_fresh_fast" and labels[1] == "fine_local_adjust"
        assert branches[2] == "live_fresh_fast" and labels[2] == "next_subgoal_fast"
        assert branches[3] == "contingency_nominal" and labels[3] == "approach_clearance"
        assert branches[4] == expected_recovery_branch
        for s in slots:
            assert s.enable_thinking is False
            assert s.reasoning_effort is None
            assert s.max_tokens <= 224
            # Zero "Inspect ..." perception-triggering phrasing!
            assert "inspect " not in s.scenario_prompt.lower()

    # Verify ContinuousS2Scheduler dynamically selects phase-diverse matrix when enabled!
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(cfg, pool, tl, endpoints=["http://127.0.0.1:18400/v1"], model="sensenova-roborosi-27b", api_key="EMPTY")
    try:
        snap_grasp = sched.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=1, active_code="robot.gripper('close')", committed=True
        )
        grasp_branches = [s.branch_type for s in sched._active_phase_slots(snap_grasp)]
        assert "contingency_grasp_fail" in grasp_branches

        snap_goto = sched.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=2, active_code="robot.goto((0.2, 0.2, 0.3))", committed=True
        )
        goto_branches = [s.branch_type for s in sched._active_phase_slots(snap_goto)]
        assert "contingency_blocked_retract" in goto_branches
    finally:
        sched.close()


def test_w7b_p03_predict_likely_miss_and_eta_estimation() -> None:
    cfg = CAGConfig(enabled=True, concurrency=4)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="sensenova-roborosi-27b", api_key="EMPTY")
    try:
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), task_description="Miss pred", turn_seq=1, active_code="robot.goto((0.1, 0.2, 0.3))", committed=True
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        snap = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)

        # Unarmed -> likely miss = True
        assert eng.predict_likely_miss(eta_rem_s=0.6) is True

        # Mark armed without spawning network calls
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True
        # Armed, empty pool, no inflight -> likely miss = True
        assert eng.predict_likely_miss(eta_rem_s=0.6) is True

        # Add slow thinking inflight (est_rem ~ 2.5s > 0.6 + 0.15) -> STILL likely miss = True!
        now = time.monotonic()
        with eng.scheduler._state_lock:
            eng.scheduler._inflight["slow-1"] = _InFlightRecord(
                req_id="slow-1", slot_id=3, branch_type="live_fresh_deep", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=now, turn_seq=snap.turn_seq, enable_thinking=True,
            )
        assert eng.predict_likely_miss(eta_rem_s=0.6) is True

        # Add imminent NoThink inflight (spawned 1.0s ago, est_dur=1.2s -> est_rem=0.2s <= 0.6 + 0.15) -> False!
        with eng.scheduler._state_lock:
            eng.scheduler._inflight["fast-1"] = _InFlightRecord(
                req_id="fast-1", slot_id=0, branch_type="contingency_nominal", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 1.0, turn_seq=snap.turn_seq, enable_thinking=False,
            )
        assert eng.predict_likely_miss(eta_rem_s=0.6) is False
        with eng.scheduler._state_lock:
            eng.scheduler._inflight.clear()

        # Admit a healthy candidate -> likely miss = False!
        c_ok = _make_cand(
            "cag-ready-1", "# TRIGGER: ready\nrobot.goto((0.2, 0.25, 0.35))",
            hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch, turn_seq=snap.turn_seq, holding_at_spawn=False,
        )
        assert eng.pool.admit(c_ok, allowed_tool_names={"python"})[0]
        assert eng.predict_likely_miss(eta_rem_s=0.4) is False

        # Consec-cap exhaustion forces likely_miss=True even with candidate in pool!
        with eng.consumer._lock:
            eng.consumer._fresh_consec = eng.config.max_fresh_consec
            eng.consumer._stale_consec = eng.config.max_stale_consec
        assert eng.predict_likely_miss(eta_rem_s=0.4) is True
        eng.consumer.reset_consec()
        assert eng.predict_likely_miss(eta_rem_s=0.4) is False

        # Flip live holding -> read-only predictor sees holding_flipped & returns True WITHOUT mutating pool!
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=True, motion_seq=1, is_in_motion=True)
        assert eng.predict_likely_miss(eta_rem_s=0.4) is True
        assert eng.pool.size() == 1  # Strictly non-destructive!

        # ETA estimation bounds
        assert eng.estimate_motion_eta_rem_s(0.002, 0.5, 0.1) == 0.0
        eta_half = eng.estimate_motion_eta_rem_s(0.10, 0.5, 0.10)  # speed = 0.20 m/s -> eta = 0.50s
        assert abs(eta_half - 0.5) < 1e-3
    finally:
        eng.close()


def test_w7b_p03_unified_inmotion_bridge_switch_arm_parity_ik_and_atomic_consume() -> None:
    verdict_holder: Dict[str, Any] = {"conf": 0.93}

    class _MockS1:
        config = SimpleNamespace(backend="local_vllm")

        async def select_contingency(self, task: str, active: str, options: Any, **kwargs: Any) -> SelectionVerdict:
            opt_id = f"opt_{str(options[0]['option_id']).strip().lower()}"
            c = float(verdict_holder["conf"])
            return SelectionVerdict(choice=opt_id, probs={opt_id: c, "none_replan": max(0.0, 1.0 - c)}, confidence=c, latency_ms=40.0)

    # 1) Default OFF: unified_inmotion_bridge=False MUST return None!
    cfg_off = CAGConfig(enabled=True, unified_inmotion_bridge=False)
    eng_off = CAGEngine(cfg_off, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", decision2_client=_MockS1(), ik_check_fn=lambda *a, **k: {"ok": True})
    try:
        assert eng_off.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3)) is None
    finally:
        eng_off.close()

    # 2) Enabled: enforces arm parity, shift bounds, fail-closed IK, confidence gate, & atomic consumption!
    ik_ok_flag = {"ok": True}
    cfg_on = CAGConfig(enabled=True, unified_inmotion_bridge=True, live_fresh_min_prob=0.80, live_fresh_min_margin=0.30)
    eng = CAGEngine(
        cfg_on,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
        decision2_client=_MockS1(),
        ik_check_fn=lambda *a, **k: {"ok": ik_ok_flag["ok"]},
    )
    try:
        _wait_loop_ready(eng)
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), task_description="Switch test", turn_seq=1, active_code="robot.goto('right', (0.1, 0.2, 0.3))", committed=True
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        snap = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)

        # Cross-arm candidate ('left' when active arm is 'right') -> rejected!
        c_wrong_arm = _make_cand("sw-wrong-arm", "# TRIGGER: l\nrobot.goto('left', (0.15, 0.25, 0.30))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch)
        # Tiny jitter candidate (< 1.5cm) -> rejected!
        c_tiny = _make_cand("sw-tiny", "# TRIGGER: t\nrobot.goto('right', (0.105, 0.20, 0.30))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch)
        assert eng.pool.admit(c_wrong_arm, allowed_tool_names={"python"})[0]
        assert eng.pool.admit(c_tiny, allowed_tool_names={"python"})[0]
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right") is None

        # Valid fresh switch candidate for 'right' arm (5cm shift)
        c_good = _make_cand("sw-good", "# TRIGGER: adjusted\nrobot.goto('right', (0.15, 0.24, 0.30))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch)
        assert eng.pool.admit(c_good, allowed_tool_names={"python"})[0]

        # Fail-closed IK check rejects switch BEFORE consuming candidate!
        ik_ok_flag["ok"] = False
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right") is None
        assert eng.telemetry()["in_motion_switch_count"] == 0
        ik_ok_flag["ok"] = True

        # Re-admit since select_eligible evicted unreachable cand, then test low-confidence rejection
        c_good2 = _make_cand("sw-good-2", "# TRIGGER: adjusted\nrobot.goto('right', (0.15, 0.24, 0.30))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch)
        assert eng.pool.admit(c_good2, allowed_tool_names={"python"})[0]
        verdict_holder["conf"] = 0.55
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right") is None
        assert eng.telemetry()["in_motion_switch_count"] == 0

        # High confidence -> switches, atomically consumes candidate, increments switch counter!
        verdict_holder["conf"] = 0.93
        sw = eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right")
        assert sw is not None
        assert sw["action"] == "switch"
        assert sw["target_xyz"] == (0.15, 0.24, 0.30)
        assert sw["req_id"] == "sw-good-2"
        assert eng.telemetry()["in_motion_switch_count"] == 1
        # Candidate was atomically consumed -> second call cannot double-consume!
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right") is None
    finally:
        eng.close()


def test_w7b_p03_runner_proxy_unified_between_call_switch_and_early_s2_prelaunch() -> None:
    dispatched_gotos: List[Any] = []
    gw_events: Dict[str, Any] = {"prelaunches": [], "cancels": []}

    class _FakeSession:
        def __init__(self) -> None:
            self._tcp = (0.1, 0.2, 0.3)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=self._tcp, holding=False)
            if name == "image":
                return np.zeros((32, 32, 3), dtype=np.uint8)
            if name == "goto":
                dispatched_gotos.append((args, dict(kwargs)))
                tgt = args[0] if args else kwargs.get("xyz")
                self._tcp = (float(tgt[0]), float(tgt[1]), float(tgt[2]))
                return SimpleNamespace(reached=True, blocked=False, dropped=False, at=self._tcp, steps=10)
            return None

    class _FakeGateway:
        _early_live_s2_enabled = True

        def maybe_prelaunch_early_live_s2(self, eta_rem_s: float, *, obs_rgb: Any = None, obs_state: Any = None) -> bool:
            gw_events["prelaunches"].append((eta_rem_s, obs_rgb is not None, dict(obs_state or {})))
            return True

        def cancel_early_live_s2(self, reason: str = "") -> bool:
            gw_events["cancels"].append(reason)
            return True

    class _FakeS1:
        config = SimpleNamespace(backend="local_vllm")

        async def select_contingency(self, task: str, active: str, options: Any, **kwargs: Any) -> SelectionVerdict:
            opt_id = f"opt_{str(options[0]['option_id']).strip().lower()}"
            return SelectionVerdict(choice=opt_id, probs={opt_id: 0.94, "none_replan": 0.06}, confidence=0.94, latency_ms=30.0)

    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
        decision2_client=_FakeS1(),
        ik_check_fn=lambda *a, **k: {"ok": True},
    )
    gw = _FakeGateway()
    sess = _FakeSession()
    proxy = PreemptibleSessionProxy(
        sess,
        streamer_getter=lambda: None,  # Zero legacy v3_async streamer!
        cag_getter=lambda: eng,
        gateway_getter=lambda: gw,
        ik_check_fn=lambda *a, **k: {"ok": True},
        chunk_m=0.0,
        max_chunks=1,
        max_switches_per_goto=2,
    )
    try:
        _wait_loop_ready(eng)
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), task_description="Macro bridge", turn_seq=1,
            active_code="robot.goto((0.12, 0.2, 0.3))\nrobot.goto((0.15, 0.2, 0.3))", committed=True
        )
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True

        # Primitive 1 (long 10cm move > 5.5cm drift cap): runs directly to (0.20, 0.2, 0.3) WITHOUT wasting early S2!
        proxy.dispatch("goto", ([0.20, 0.2, 0.3],), {})
        assert dispatched_gotos[0][0] == ([0.20, 0.2, 0.3],)
        assert len(gw_events["prelaunches"]) == 0

        # Admit fresh CAG candidate before Primitive 2 -> unified between-call bridge switches (0.25,0.2,0.3) -> (0.22,0.23,0.3)!
        snap = eng.scheduler.latest_snapshot()
        c_sw = _make_cand(
            "sw-p2", "# TRIGGER: recenter\nrobot.goto((0.22, 0.23, 0.30))",
            hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch, turn_seq=snap.turn_seq, tcp_at_spawn=(0.20, 0.2, 0.3),
        )
        assert eng.pool.admit(c_sw, allowed_tool_names={"python"})[0]

        # Primitive 2 (is_between_call=True): switches target via unified bridge to (0.22, 0.23, 0.3) [dist=0.036m <= 5.5cm],
        # cancels stale early S2, AND since pool is now empty on short <=5.5cm move, prelaunches early Live-S2!
        proxy.dispatch("goto", ([0.25, 0.2, 0.3],), {})
        assert dispatched_gotos[1][0] == ([0.22, 0.23, 0.3],)
        assert "in_motion_switch" in gw_events["cancels"]
        assert eng.telemetry()["in_motion_switch_count"] == 1
        assert len(gw_events["prelaunches"]) == 1
        eta_val, has_rgb, st_dict = gw_events["prelaunches"][0]
        assert 0.0 <= eta_val <= 0.8 and has_rgb is True and st_dict["turn_seq"] == 1
    finally:
        eng.close()


def test_w7b_astra_r2_closures() -> None:
    """Explicit regression coverage for all Wave-7 Track 7B Astra R2 closures
    (POOL-P1-01/02, ENG-P0-01/02/03, ENG-P1-01/02/03/04/05, RUN-P0-01, RUN-P1-01/03/04)."""
    import asyncio

    # POOL-P1-01: strict type(...) is bool (reject "0", "false", NaN, 1)
    cfg_bad = CAGConfig(unified_inmotion_bridge="0", phase_diverse_slots=float("nan"))  # type: ignore[arg-type]
    assert cfg_bad.unified_inmotion_bridge is False
    assert cfg_bad.phase_diverse_slots is False

    # POOL-P1-02: negative & NaN deltas MUST stay None (never clamped to fake 0.0s < 2s!)
    tl = CAGTimelineLogger(ep_t0=100.0)
    tl.log_s0(event="motion", cell_idx=1, turn_seq=1, motion_seq=1, op="goto", t_start=100.0, t_end=105.0, steps=10, source="live_s2_bok")
    tl.log_s0(event="motion", cell_idx=2, turn_seq=2, motion_seq=2, op="goto", t_start=104.0, t_end=106.0, steps=10, source="cag_fresh")  # negative delta
    tl.log_s0(event="motion", cell_idx=3, turn_seq=3, motion_seq=3, op="goto", t_start=float("nan"), t_end=108.0, steps=10, source="cag_fresh")
    cm = tl.continuity_metrics()
    assert cm["cross_turn_gap_count"] == 0
    assert cm["cross_turn_gap_lt_2s"] == 0.0

    # ENG-P0-01/02/03 + ENG-P1-01/02/03/05
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True, s1_timeout_s=0.12, live_fresh_min_prob=0.80, live_fresh_min_margin=0.30)

    class _SlowOrBadS1:
        config = SimpleNamespace(backend="local_vllm")
        mode = "missing_none_replan"

        async def select_contingency(self, task: str, active: str, options: Any, **kwargs: Any) -> SelectionVerdict:
            opt_id = f"opt_{str(options[0]['option_id']).strip().lower()}"
            if self.mode == "slow":
                await asyncio.sleep(0.35)
                return SelectionVerdict(choice=opt_id, probs={opt_id: 0.95, "none_replan": 0.05}, confidence=0.95)
            if self.mode == "missing_none_replan":
                return SelectionVerdict(choice=opt_id, probs={opt_id: 0.95}, confidence=0.95)
            return SelectionVerdict(choice=opt_id, probs={opt_id: 1.5, "none_replan": 0.0}, confidence=1.5)

    s1 = _SlowOrBadS1()
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", decision2_client=s1, ik_check_fn=None)
    try:
        _wait_loop_ready(eng)
        # ENG-P1-01: reset_consec() clears _last_commit_tcp and _last_holding!
        with eng.consumer._lock:
            eng.consumer._last_commit_tcp = (0.1, 0.2, 0.3)
            eng.consumer._last_holding = True
        eng.consumer.reset_consec()
        assert eng.consumer._last_commit_tcp is None
        assert eng.consumer._last_holding is None

        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=1, active_code="robot.goto('right', (0.1, 0.2, 0.3))", committed=True
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        snap = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        c1 = _make_cand("r2-c1", "# TRIGGER: ok\nrobot.goto('right', (0.16, 0.24, 0.30))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch)
        assert eng.pool.admit(c1, allowed_tool_names={"python"})[0]

        # ENG-P0-01: fail-closed when ik_check_fn is None!
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right", ik_check_fn=None) is None

        # ENG-P1-03: explicit invalid arm string rejected (never collapsed to None!)
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="center", ik_check_fn=lambda *a, **k: {"ok": True}) is None

        # ENG-P0-03: missing none_replan OR >1.0 prob rejected!
        s1.mode = "missing_none_replan"
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right", ik_check_fn=lambda *a, **k: {"ok": True}) is None
        s1.mode = "gt1"
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right", ik_check_fn=lambda *a, **k: {"ok": True}) is None

        # ENG-P0-02: slow S1 exceeding 0.12s deadline is cancelled & returns None!
        s1.mode = "slow"
        t0 = time.monotonic()
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right", ik_check_fn=lambda *a, **k: {"ok": True}) is None
        assert (time.monotonic() - t0) < 0.30

        # ENG-P1-05: inflight_arrival_counts respects allow_fresh/allow_stale!
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True
            eng.scheduler._inflight["nom-1"] = _InFlightRecord(
                req_id="nom-1", slot_id=0, branch_type="contingency_nominal", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=time.monotonic() - 1.1, turn_seq=snap.turn_seq, enable_thinking=False,
            )
        tot_f, soon_f = eng.scheduler.inflight_arrival_counts(snap.hard_epoch, turn_seq=snap.turn_seq, eta_rem_s=0.6, allow_fresh=True, allow_stale=False)
        assert (tot_f, soon_f) == (0, 0)
        tot_s, soon_s = eng.scheduler.inflight_arrival_counts(snap.hard_epoch, turn_seq=snap.turn_seq, eta_rem_s=0.6, allow_fresh=False, allow_stale=True)
        assert (tot_s, soon_s) == (1, 1)
    finally:
        eng.close()

    # RUN-P0-01 + RUN-P1-01 + RUN-P1-04: default OFF skips early S2; negative ETA rejected; estimator exception fails safe!
    cancels: List[str] = []
    prelaunches: List[float] = []

    class _GwOff:
        _early_live_s2_enabled = False

        def maybe_prelaunch_early_live_s2(self, eta: float, **kw: Any) -> bool:
            prelaunches.append(eta)
            return True

        def cancel_early_live_s2(self, reason: str = "") -> bool:
            cancels.append(reason)
            return True

    class _Sess:
        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=(0.1, 0.2, 0.3), holding=False)
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            return SimpleNamespace(reached=True, blocked=False, dropped=False, at=(0.12, 0.2, 0.3), steps=5)

    gw_off = _GwOff()
    proxy = PreemptibleSessionProxy(_Sess(), streamer_getter=lambda: None, gateway_getter=lambda: gw_off, ik_check_fn=lambda *a, **k: {"ok": True}, chunk_m=0.0, max_chunks=1)
    assert proxy._maybe_prelaunch_early_s2(SimpleNamespace(), eta_rem_s=0.4, obs_now=time.monotonic(), arm=None, tcp=(0.1, 0.2, 0.3)) is False
    gw_off._early_live_s2_enabled = True
    assert proxy._maybe_prelaunch_early_s2(SimpleNamespace(), eta_rem_s=-0.1, obs_now=time.monotonic(), arm=None, tcp=(0.1, 0.2, 0.3)) is False
    assert proxy._maybe_prelaunch_early_s2(SimpleNamespace(), eta_rem_s=True, obs_now=time.monotonic(), arm=None, tcp=(0.1, 0.2, 0.3)) is False  # type: ignore[arg-type]
    assert len(prelaunches) == 0


def test_w7b_astra_r3_final_six_closures() -> None:
    """Explicit regression coverage for all 6 final R3 Astra closures (#1200)."""
    # 1) POOL-P1-02: NaN t_end clears _last_motion_end_ts so next motion does NOT fabricate a gap from prev motion!
    tl = CAGTimelineLogger(ep_t0=100.0)
    tl.log_s0(event="motion", cell_idx=1, turn_seq=1, motion_seq=1, op="goto", t_start=100.0, t_end=101.0, steps=5, source="live_s2_bok")
    tl.log_s0(event="motion", cell_idx=2, turn_seq=2, motion_seq=2, op="goto", t_start=102.0, t_end=float("nan"), steps=5, source="cag_fresh")
    tl.log_s0(event="motion", cell_idx=3, turn_seq=3, motion_seq=3, op="goto", t_start=102.5, t_end=103.5, steps=5, source="cag_fresh")
    m = tl.continuity_metrics()
    # Only Turn 1->2 (gap=1.0s) is valid; Turn 2->3 MUST have gap=None (NOT 102.5 - 101.0 = 1.5s)!
    assert m["cross_turn_gap_count"] == 1
    assert abs(m["cross_turn_gap_p50"] - 1.0) < 1e-4

    # 2) ENG-P0-01 (exec_ang returned + exact len==3) + ENG-P0-02 (bounded sync blocking rejected on timeout) + ENG-P0-03 (dup key / extra key / bad prob mass)
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True, s1_timeout_s=0.10, live_fresh_min_prob=0.80, live_fresh_min_margin=0.30)

    class _EdgeS1:
        config = SimpleNamespace(backend="local_vllm")
        mode = "bad_mass"

        async def select_contingency(self, task: str, active: str, options: Any, **kwargs: Any) -> SelectionVerdict:
            opt_id = f"opt_{str(options[0]['option_id']).strip().lower()}"
            if self.mode == "bad_mass":
                return SelectionVerdict(choice=opt_id, probs={opt_id: 0.95, "none_replan": 0.50}, confidence=0.95)
            if self.mode == "dup_norm":
                return SelectionVerdict(choice=opt_id, probs={opt_id: 0.95, "none_replan": 0.95, " NONE_REPLAN ": 0.05}, confidence=0.95)
            if self.mode == "extra_key":
                return SelectionVerdict(choice=opt_id, probs={opt_id: 0.90, "none_replan": 0.05, "opt_z": 0.05}, confidence=0.90)
            return SelectionVerdict(choice=opt_id, probs={opt_id: 0.94, "none_replan": 0.06}, confidence=0.94)

    s1 = _EdgeS1()
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", decision2_client=s1, ik_check_fn=lambda *a, **k: {"ok": True})
    try:
        _wait_loop_ready(eng)
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=1, active_code="robot.goto('right', (0.1, 0.2, 0.3))", committed=True
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        snap = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        c1 = _make_cand("r3-c1", "# TRIGGER: ok\nrobot.goto('right', (0.16, 0.24, 0.30))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch)
        assert eng.pool.admit(c1, allowed_tool_names={"python"})[0]

        # ENG-P0-01: reject 4-element active_angles
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), active_angles=(0.0, 0.0, 0.0, 1.0), arm="right") is None  # type: ignore[arg-type]

        # ENG-P0-03: reject bad prob mass, dup normalized keys, extra keys!
        for bad_mode in ("bad_mass", "dup_norm", "extra_key"):
            s1.mode = bad_mode
            assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), active_angles=(0.0, 90.0, 0.0), arm="right") is None

        # ENG-P0-01: valid switch returns exact exec_ang=(0.0, 90.0, 0.0) that IK verified (NOT None)!
        s1.mode = "ok"
        sw = eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), active_angles=(0.0, 90.0, 0.0), arm="right")
        assert sw is not None and sw["angles"] == (0.0, 90.0, 0.0) and sw["arm"] == "right"

        # ENG-P0-02: slow sync blocking S1 is bounded by deadline_mono and returns None!
        class _SlowSyncS1:
            config = SimpleNamespace(backend="local_vllm")
            def select_contingency(self, *a: Any, **k: Any) -> SelectionVerdict:
                time.sleep(0.30)
                return SelectionVerdict(choice="opt_a", probs={"opt_a": 0.95, "none_replan": 0.05}, confidence=0.95)

        eng.consumer._d2 = _SlowSyncS1()
        c2 = _make_cand("r3-c2", "# TRIGGER: ok2\nrobot.goto('right', (0.17, 0.25, 0.30))", hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch)
        assert eng.pool.admit(c2, allowed_tool_names={"python"})[0]
        t0 = time.monotonic()
        assert eng.inspect_in_motion_switch(active_target=(0.1, 0.2, 0.3), arm="right") is None
        assert (time.monotonic() - t0) < 0.25
    finally:
        eng.close()

    # 3) RUN-P1-02 & RUN-P1-03: post-motion drop cancels early S2; _validate_unified_cag_switch enforces arm, holding, len==3, arm-aware IK!
    cancels: List[str] = []

    class _GwTrack:
        def cancel_early_live_s2(self, reason: str = "") -> bool:
            cancels.append(reason)
            return True

    class _DualSess:
        holding_now: Any = True

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(arms={"right": SimpleNamespace(at=(0.1, 0.2, 0.3), holding=self.holding_now)})
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            return SimpleNamespace(reached=True, blocked=False, dropped=False, at=(0.12, 0.2, 0.3), steps=5)

    sess = _DualSess()
    # IK checker that does NOT accept arm= kwarg (raises TypeError when arm passed!)
    proxy_noarm_ik = PreemptibleSessionProxy(
        sess, streamer_getter=lambda: None, gateway_getter=lambda: _GwTrack(),
        ik_check_fn=lambda pt, ang: {"ok": True}, chunk_m=0.0, max_chunks=1,
    )
    # RUN-P1-03(a): omitted "arm" when eff_arm="right" -> rejected!
    assert proxy_noarm_ik._validate_unified_cag_switch(
        {"action": "switch", "target_xyz": (0.15, 0.2, 0.3)},
        arm="right", switches_done=0, pre_holding=True, pre_arms_holding={"right": True}, cur_angles=None,
    ) is None
    # RUN-P1-03(d): dual-arm IK TypeError MUST NOT drop arm="right" -> rejected!
    assert proxy_noarm_ik._validate_unified_cag_switch(
        {"action": "switch", "arm": "right", "target_xyz": (0.15, 0.2, 0.3)},
        arm="right", switches_done=0, pre_holding=True, pre_arms_holding={"right": True}, cur_angles=None,
    ) is None

    proxy_arm_ik = PreemptibleSessionProxy(
        sess, streamer_getter=lambda: None, gateway_getter=lambda: _GwTrack(),
        ik_check_fn=lambda pt, ang, arm=None: {"ok": arm == "right"}, chunk_m=0.0, max_chunks=1,
    )
    # RUN-P1-03(c): 4-element angles rejected!
    assert proxy_arm_ik._validate_unified_cag_switch(
        {"action": "switch", "arm": "right", "target_xyz": (0.15, 0.2, 0.3), "angles": (0.0, 0.0, 0.0, float("nan"))},
        arm="right", switches_done=0, pre_holding=True, pre_arms_holding={"right": True}, cur_angles=None,
    ) is None
    # RUN-P1-03(b): indeterminate holding (None) fails closed!
    assert proxy_arm_ik._validate_unified_cag_switch(
        {"action": "switch", "arm": "right", "target_xyz": (0.15, 0.2, 0.3)},
        arm="right", switches_done=0, pre_holding=True, pre_arms_holding=None, cur_angles=None,
    ) is None
    # Valid dual-arm switch passes!
    assert proxy_arm_ik._validate_unified_cag_switch(
        {"action": "switch", "arm": "right", "target_xyz": (0.15, 0.2, 0.3), "angles": (0.0, 90.0, 0.0)},
        arm="right", switches_done=0, pre_holding=True, pre_arms_holding={"right": True}, cur_angles=None,
    ) is not None

    # RUN-P1-02: post-motion unexpected holding drop cancels early S2 even when mid_preempt_enabled=False!
    sess.holding_now = False
    dummy_cag = SimpleNamespace(
        config=SimpleNamespace(mid_preempt_enabled=False),
        scheduler=SimpleNamespace(publish_live_obs=lambda **kw: None, record_motion_outcome=lambda **kw: None),
        timeline=SimpleNamespace(log_s0=lambda **kw: None),
    )
    proxy_arm_ik._finalize_cag_motion(
        dummy_cag, op="goto", arm="right", m_seq=1, m_cell_idx=1, m_turn_seq=1, m_source="live_s2_bok",
        t_start=time.monotonic() - 0.5, res=SimpleNamespace(reached=True, blocked=False, steps=5),
        early_stopped=False, exc_raised=False, pre_holding=True, pre_arms_holding={"right": True}, released_arms=set(),
    )
    assert "unexpected_holding_drop" in cancels


def test_w7b_astra_r4_overflow_and_between_call_early_stop_cancel() -> None:
    """Explicit regression coverage for POOL-P1-02 (OverflowError 10**400) and RUN-P1-05 (between-call early_stop/slow_thinking)."""
    # POOL-P1-02: OverflowError on huge int t_end resets _last_motion_end_ts = None (no fabricated gap!)
    tl = CAGTimelineLogger(ep_t0=100.0)
    tl.log_s0(event="motion", cell_idx=1, turn_seq=1, motion_seq=1, op="goto", t_start=100.0, t_end=101.0, steps=5, source="live_s2_bok")
    tl.log_s0(event="motion", cell_idx=2, turn_seq=2, motion_seq=2, op="goto", t_start=102.0, t_end=10**400, steps=5, source="cag_fresh")  # type: ignore[arg-type]
    tl.log_s0(event="motion", cell_idx=3, turn_seq=3, motion_seq=3, op="goto", t_start=103.0, t_end=104.0, steps=5, source="cag_fresh")
    m = tl.continuity_metrics()
    assert m["cross_turn_gap_count"] == 1
    assert abs(m["cross_turn_gap_p50"] - 1.0) < 1e-4

    # RUN-P1-05: BOTH atomic & chunked between-call early_stop / slow_thinking cancel early S2 before stopping motion!
    events: List[str] = []

    class _GwCancel:
        def cancel_early_live_s2(self, reason: str = "") -> bool:
            events.append(f"cancel:{reason}")
            return True

    class _FakeStreamer:
        _current_turn_seq = 1
        enabled = True
        def latest_obs(self) -> Any:
            return None
        def publish_obs(self, slot: Any) -> None:
            pass
        def start_motion(self, *a: Any, **k: Any) -> None:
            pass
        def stop_motion(self, **k: Any) -> None:
            events.append("stop_motion")
        def evaluate_in_motion(self, *a: Any, **k: Any) -> Any:
            return SimpleNamespace(action="early_stop" if k.get("between_call") and ("stop_motion" not in events) else "slow_thinking")

    class _Sess:
        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=(0.1, 0.2, 0.3), holding=False)
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            return SimpleNamespace(reached=True, blocked=False, dropped=False, at=(0.12, 0.2, 0.3), steps=5)

    # Atomic between-call early_stop
    st1 = _FakeStreamer()
    p_atomic = PreemptibleSessionProxy(_Sess(), streamer_getter=lambda: st1, gateway_getter=lambda: _GwCancel(), chunk_m=0.0, max_chunks=1)
    p_atomic._cell_turn_seq = 1
    p_atomic._cell_motion_idx = 1  # forces is_between_call=True
    p_atomic.dispatch("goto", ([0.15, 0.2, 0.3],), {})
    assert events[:3] == ["cancel:subsequent_goto", "cancel:early_stop", "stop_motion"]

    # Chunked between-call slow_thinking (dist > chunk_m & max_chunks=2)
    p_chunk = PreemptibleSessionProxy(_Sess(), streamer_getter=lambda: st1, gateway_getter=lambda: _GwCancel(), chunk_m=0.05, max_chunks=2)
    p_chunk._cell_turn_seq = 1
    p_chunk._cell_motion_idx = 1
    p_chunk.dispatch("goto", ([0.30, 0.2, 0.3],), {})
    assert events[3:6] == ["cancel:subsequent_goto", "cancel:slow_thinking", "stop_motion"]


def test_w71b_bug1_snapshot_outcome_and_bug2_short_goto_gripper_bridge_priority() -> None:
    """Wave-7.1 Track 7.1B regressions (#1246):
    - BUG-1: LiveObsSnapshot exposes authoritative last_motion_reached/blocked/outcome_seq, synced by record_motion_outcome
      and strictly cleared on new motion start, new committed turn, invalidate_hard, and invalidate_perception_soft.
    - BUG-2A: Short <=5.5cm single-primitive goto AND gripper trigger Early Live-S2 safely; >5.5cm moves do not.
    - BUG-2C: Unified CAG bridge takes priority over a non-None legacy streamer in PreemptibleSessionProxy."""
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True, dual_speed_enabled=True, deep_max_turn_age=2)

    class _MockS1:
        config = SimpleNamespace(backend="local_vllm")

        async def select_contingency(self, task: str, active: str, options: Any, **kwargs: Any) -> SelectionVerdict:
            opt_id = f"opt_{str(options[0]['option_id']).strip().lower()}"
            return SelectionVerdict(choice=opt_id, probs={opt_id: 0.94, "none_replan": 0.06}, confidence=0.94, latency_ms=20.0)

    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
        decision2_client=_MockS1(),
        ik_check_fn=lambda *a, **k: {"ok": True},
    )
    try:
        _wait_loop_ready(eng)
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=1, active_code="robot.goto((0.12, 0.2, 0.3))", committed=True
        )
        # Start motion 1 -> outcome fields MUST be None/0
        s1 = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        assert s1.last_motion_reached is None and s1.last_motion_blocked is None and s1.last_motion_outcome_seq == 0

        # Finish motion 1 -> record_motion_outcome atomically populates LiveObsSnapshot!
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.12, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=False)
        eng.scheduler.record_motion_outcome(motion_seq=1, duration_s=0.4, exec_status="ok", reached=True, blocked=False, origin_hard_epoch=s1.hard_epoch)
        s_done = eng.scheduler.latest_snapshot()
        assert s_done.last_motion_reached is True
        assert s_done.last_motion_blocked is False
        assert s_done.last_motion_outcome_seq == 1

        # New motion 2 start MUST clear prior outcome (never inherit stale reached=True!)
        s2 = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.12, 0.2, 0.3), holding=False, motion_seq=2, is_in_motion=True)
        assert s2.last_motion_reached is None and s2.last_motion_blocked is None and s2.last_motion_outcome_seq == 0

        # Record outcome on motion 2, then verify soft perception invalidation & committed turn & hard invalidation ALL clear!
        eng.scheduler.record_motion_outcome(motion_seq=2, duration_s=0.3, exec_status="ok", reached=True, blocked=False, origin_hard_epoch=s2.hard_epoch)
        assert eng.scheduler.latest_snapshot().last_motion_reached is True
        eng.scheduler.invalidate_perception_soft("perception_op:look")
        assert eng.scheduler.latest_snapshot().last_motion_reached is None

        # BUG-2A + BUG-2C: short <=5.5cm single-prim goto + gripper trigger Early Live-S2, AND unified bridge beats legacy streamer!
        gw_log: List[str] = []
        streamer_evals: List[str] = []

        class _Gw:
            _early_live_s2_enabled = True
            def maybe_prelaunch_early_live_s2(self, eta: float, *, obs_rgb: Any = None, obs_state: Any = None) -> bool:
                gw_log.append(f"prelaunch:{round(eta, 2)}")
                return True
            def cancel_early_live_s2(self, reason: str = "") -> bool:
                gw_log.append(f"cancel:{reason}")
                return True

        class _LegacyStreamer:
            _current_turn_seq = 2
            enabled = True
            def latest_obs(self) -> Any:
                return None
            def publish_obs(self, slot: Any) -> None:
                pass
            def start_motion(self, *a: Any, **k: Any) -> None:
                pass
            def stop_motion(self, **k: Any) -> None:
                pass
            def record_micro_chunk(self) -> None:
                pass
            def poll_preemption(self, **k: Any) -> Any:
                return None
            def reset_early_stop_streak(self) -> None:
                pass
            def evaluate_in_motion(self, *a: Any, **k: Any) -> Any:
                streamer_evals.append("legacy_called")
                return SimpleNamespace(action="continue_active")

        dispatched: List[Any] = []

        class _Sess:
            def __init__(self) -> None:
                self._tcp = (0.10, 0.20, 0.30)
            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    return SimpleNamespace(at=self._tcp, holding=False)
                if name == "image":
                    return np.zeros((32, 32, 3), dtype=np.uint8)
                if name == "goto":
                    dispatched.append(("goto", args[0]))
                    self._tcp = tuple(float(v) for v in args[0])  # type: ignore[assignment]
                    return SimpleNamespace(reached=True, blocked=False, dropped=False, at=self._tcp, steps=5)
                if name == "gripper":
                    dispatched.append(("gripper", args))
                    return SimpleNamespace(reached=True, blocked=False, holding=False, steps=2)
                return None

        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=2, active_code="robot.goto((0.13, 0.20, 0.30))", committed=True
        )
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True
        proxy = PreemptibleSessionProxy(
            _Sess(),
            streamer_getter=lambda: _LegacyStreamer(),  # Non-None legacy streamer present!
            cag_getter=lambda: eng,
            gateway_getter=lambda: _Gw(),
            ik_check_fn=lambda *a, **k: {"ok": True},
            chunk_m=0.0,
            max_chunks=1,
            max_switches_per_goto=2,
        )
        # Single-primitive short 3cm goto -> MUST trigger Early Live-S2!
        proxy.dispatch("goto", ([0.13, 0.20, 0.30],), {})
        assert any(x.startswith("prelaunch:") for x in gw_log)
        gw_log.clear()

        # New turn 3 (F1): holding-changing ops (`gripper` and `goto(grip=...)`) MUST NOT pre-launch Early Live-S2!
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=3, active_code="robot.gripper('open')", committed=True
        )
        proxy.dispatch("gripper", ("open",), {})
        assert not any(x.startswith("prelaunch:") for x in gw_log)
        proxy.dispatch("goto", ([0.14, 0.20, 0.30],), {"grip": "close"})
        assert not any(x.startswith("prelaunch:") for x in gw_log)

        # Turn 4: 2nd goto (is_between_call=True) with non-None legacy streamer -> unified bridge MUST take priority!
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=4, active_code="robot.goto((0.15, 0.20, 0.30))", committed=True
        )
        proxy._cell_turn_seq = 4
        proxy._cell_motion_idx = 1  # simulate 2nd primitive in cell
        snap4 = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.13, 0.20, 0.30), holding=False, motion_seq=5, is_in_motion=False)
        c_sw4 = _make_cand(
            "sw-prio", "# TRIGGER: bridge\nrobot.goto((0.18, 0.24, 0.30))",
            hard_epoch=snap4.hard_epoch, obs_epoch=snap4.obs_epoch, turn_seq=4, tcp_at_spawn=(0.13, 0.20, 0.30),
        )
        assert eng.pool.admit(c_sw4, allowed_tool_names={"python"})[0]
        streamer_evals.clear()
        proxy.dispatch("goto", ([0.15, 0.20, 0.30],), {})
        # Unified bridge switched target (F3: legacy streamer was still evaluated for safety stop, NOT for switch!)
        assert dispatched[-1] == ("goto", [0.18, 0.24, 0.3])
        assert len(streamer_evals) == 1
    finally:
        eng.close()


def test_w71b_r2_p1_01_02_and_f1_f2_f3_closures() -> None:
    """Explicit regression coverage for W7.1 R2 Astra closures (#1248):
    - P1-01: committed=True with empty active_code clears stale motion outcome; uncommitted same-turn preserves it.
    - P1-02: publish_live_obs with is_in_motion=None while already in motion + incremented motion_seq clears prior outcome.
    - F2: post-launch exception in _start_motion_safe cancels early S2; aborted-cell tail skip cancels early S2.
    - F3: legacy streamer early_stop still halts motion even when CAG_UNIFIED_INMOTION_BRIDGE=1."""
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True, mid_preempt_enabled=True)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", ik_check_fn=lambda *a, **k: {"ok": True})
    try:
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=1, active_code="robot.goto((0.1,0.2,0.3))", committed=True)
        s1 = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        eng.scheduler.record_motion_outcome(motion_seq=1, duration_s=0.3, exec_status="ok", reached=True, blocked=False, origin_hard_epoch=s1.hard_epoch)
        assert eng.scheduler.latest_snapshot().last_motion_reached is True

        # P1-01: uncommitted same-turn refresh preserves outcome; committed=True with empty active_code clears it!
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=1, active_code="", committed=False)
        assert eng.scheduler.latest_snapshot().last_motion_reached is True
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=1, active_code="", committed=True)
        assert eng.scheduler.latest_snapshot().last_motion_reached is None

        # P1-02: is_in_motion=None while prev.is_in_motion=True + incremented motion_seq=2 clears prior outcome!
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        eng.scheduler.record_motion_outcome(motion_seq=1, duration_s=0.3, exec_status="ok", reached=True, blocked=False, origin_hard_epoch=s1.hard_epoch)
        assert eng.scheduler.latest_snapshot().last_motion_reached is True
        s2_none = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=2, is_in_motion=None)
        assert s2_none.last_motion_reached is None and s2_none.last_motion_outcome_seq == 0

        # F2 + F3 on PreemptibleSessionProxy
        cancels: List[str] = []

        class _Gw:
            _early_live_s2_enabled = True
            def maybe_prelaunch_early_live_s2(self, *a: Any, **k: Any) -> bool:
                return True
            def cancel_early_live_s2(self, reason: str = "") -> bool:
                cancels.append(reason)
                return True

        class _Sess:
            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    return SimpleNamespace(at=(0.1, 0.2, 0.3), holding=False)
                if name == "image":
                    return np.zeros((16, 16, 3), dtype=np.uint8)
                return SimpleNamespace(reached=True, blocked=False, dropped=False, at=(0.12, 0.2, 0.3), steps=5)

        class _BoomStreamer:
            _current_turn_seq = 2
            enabled = True
            mode = "early_stop"
            def latest_obs(self) -> Any:
                return None
            def publish_obs(self, slot: Any) -> None:
                pass
            def stop_motion(self, **k: Any) -> None:
                pass
            def start_motion(self, *a: Any, **k: Any) -> None:
                raise RuntimeError("boom_start")
            def evaluate_in_motion(self, *a: Any, **k: Any) -> Any:
                return SimpleNamespace(action=self.mode)

        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=2, active_code="robot.goto((0.12,0.2,0.3))", committed=True)
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True
        st_obj = _BoomStreamer()
        proxy = PreemptibleSessionProxy(
            _Sess(), streamer_getter=lambda: st_obj, cag_getter=lambda: eng, gateway_getter=lambda: _Gw(),
            ik_check_fn=lambda *a, **k: {"ok": True}, chunk_m=0.0, max_chunks=1,
        )
        # F3: legacy early_stop MUST still fire even with unified_inmotion_bridge=True!
        proxy._cell_turn_seq = 2
        proxy._cell_motion_idx = 1
        res_es = proxy.dispatch("goto", ([0.12, 0.2, 0.3],), {})
        assert getattr(res_es, "blocked", False) is True
        assert "early_stop" in cancels

        # F2: post-launch exception in start_motion MUST cancel early S2!
        cancels.clear()
        st_obj.mode = "continue_active"
        proxy._cell_motion_idx = 0
        with pytest.raises(RuntimeError, match="boom_start"):
            proxy.dispatch("goto", ([0.12, 0.2, 0.3],), {})
        assert "post_launch_exc" in cancels

        # F2: aborted-cell tail skip MUST cancel early S2!
        cancels.clear()
        proxy._cag_cell_aborted_turn_seq = 2
        proxy._cag_cell_abort_reason = "unexpected_holding_drop"
        proxy.dispatch("goto", ([0.12, 0.2, 0.3],), {})
        assert "mid_preempt_tail_skip" in cancels
    finally:
        eng.close()


def test_w72b_grip_will_change_holding_and_early_s2_unblock() -> None:
    """Wave-7.2 Track 7.2B Fix 1 (#1273):
    - No-op hold-state `grip=` ('open'/1.0 while holding=False; 'close'/0.0 while holding=True) unblocks Early Live-S2
      on BOTH single-arm (LIBERO) AND dual-arm (RoboDojo).
    - Real grasps ('close' while holding=False), releases ('open' while holding=True), partial numeric (0.5),
      bool (True/False), unknown strings, NaN/Inf, unmeasured holding, or dual-arm missing/other arm ALL fail CLOSED!"""
    fn = PreemptibleSessionProxy._grip_will_change_holding

    # Safe no-ops (returns False -> allow Early Live-S2)
    assert fn(None, pre_holding=None) is False
    assert fn("open", pre_holding=False) is False
    assert fn("OPENED", pre_holding=False) is False
    assert fn(1.0, pre_holding=False) is False
    assert fn(1, pre_holding=False) is False
    assert fn("close", pre_holding=True) is False
    assert fn("shut", pre_holding=True) is False
    assert fn(0.0, pre_holding=True) is False
    assert fn(0, pre_holding=True) is False

    # Actual state flips -> MUST fail closed (returns True -> exclude Early Live-S2)
    assert fn("close", pre_holding=False) is True
    assert fn(0.0, pre_holding=False) is True
    assert fn("open", pre_holding=True) is True
    assert fn(1.0, pre_holding=True) is True

    # Malformed / ambiguous / partial / bool / unmeasured -> MUST fail closed!
    assert fn("open", pre_holding=None) is True
    assert fn("close", pre_holding=None) is True
    assert fn(0.5, pre_holding=False) is True
    assert fn(0.5, pre_holding=True) is True
    assert fn(True, pre_holding=False) is True
    assert fn(False, pre_holding=True) is True
    assert fn("0.0", pre_holding=True) is True
    assert fn("unknown", pre_holding=False) is True
    assert fn(float("nan"), pre_holding=False) is True
    assert fn(float("inf"), pre_holding=False) is True
    assert fn(10**400, pre_holding=False) is True
    assert fn(-(10**400), pre_holding=True) is True

    # Dual-arm isolation (strictly check the moving arm, NEVER fall back to the other arm!)
    assert fn("open", arm="left", pre_arms_holding={"left": False, "right": True}, is_dual=True) is False
    assert fn("close", arm="right", pre_arms_holding={"left": False, "right": True}, is_dual=True) is False
    assert fn("close", arm="left", pre_arms_holding={"left": False, "right": True}, is_dual=True) is True
    assert fn("open", arm="right", pre_arms_holding={"left": False, "right": True}, is_dual=True) is True
    assert fn("open", arm="left", pre_arms_holding={"right": False}, pre_holding=False, is_dual=True) is True
    assert fn("open", arm="both", pre_arms_holding={"left": False, "right": False}, is_dual=True) is True
    assert fn("open", arm=None, pre_arms_holding={"left": False, "right": False}, is_dual=True) is True

    # End-to-end PreemptibleSessionProxy: short goto(..., grip='open') while holding=False UNBLOCKS Early Live-S2;
    # short goto(..., grip='close') while holding=False STILL suppresses Early Live-S2!
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True, phase_diverse_slots=True, bg_max_tokens=384)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", ik_check_fn=lambda *a, **k: {"ok": True})
    try:
        # Also verify CAG_PHASE_DIVERSE_SLOTS=1 caps all 5 slots at <=224 tokens even when bg_max_tokens=384!
        for ph, slots in eng.scheduler._phase_diverse_matrices.items():
            assert len(slots) == 5, f"phase={ph}"
            assert all(s.max_tokens == 224 for s in slots), f"phase={ph} toks={[s.max_tokens for s in slots]}"

        gw_log: List[str] = []

        class _Gw:
            _early_live_s2_enabled = True
            def maybe_prelaunch_early_live_s2(self, eta: float, **k: Any) -> bool:
                gw_log.append(f"prelaunch:{round(eta, 2)}")
                return True
            def cancel_early_live_s2(self, reason: str = "") -> bool:
                gw_log.append(f"cancel:{reason}")
                return True

        class _Sess:
            def __init__(self) -> None:
                self._tcp = (0.10, 0.20, 0.30)
                self._holding = False
            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    return SimpleNamespace(at=self._tcp, holding=self._holding)
                if name == "image":
                    return np.zeros((16, 16, 3), dtype=np.uint8)
                if name == "goto":
                    self._tcp = tuple(float(v) for v in args[0])  # type: ignore[assignment]
                    return SimpleNamespace(reached=True, blocked=False, dropped=False, at=self._tcp, steps=5)
                return None

        sess = _Sess()
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=2, active_code="robot.goto((0.13,0.2,0.3), grip='open')", committed=True)
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True
        proxy = PreemptibleSessionProxy(
            sess, streamer_getter=lambda: None, cag_getter=lambda: eng, gateway_getter=lambda: _Gw(),
            ik_check_fn=lambda *a, **k: {"ok": True}, chunk_m=0.0, max_chunks=1,
        )
        # No-op transit: holding=False + grip='open' -> MUST pre-launch Early Live-S2!
        proxy.dispatch("goto", ([0.13, 0.20, 0.30],), {"grip": "open"})
        assert any(x.startswith("prelaunch:") for x in gw_log)
        gw_log.clear()

        # Real grasp: holding=False + grip='close' -> MUST NOT pre-launch Early Live-S2!
        proxy.dispatch("goto", ([0.14, 0.20, 0.30],), {"grip": "close"})
        assert not any(x.startswith("prelaunch:") for x in gw_log)
        gw_log.clear()

        # No-op carry on next turn: holding=True + grip='close' -> MUST pre-launch Early Live-S2!
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=3, active_code="robot.goto((0.16,0.2,0.3), grip='close')", committed=True)
        sess._holding = True
        proxy.dispatch("goto", ([0.16, 0.20, 0.30],), {"grip": "close"})
        assert any(x.startswith("prelaunch:") for x in gw_log)
        gw_log.clear()

        # Real release on next turn: holding=True + grip='open' -> MUST NOT pre-launch Early Live-S2!
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=4, active_code="robot.goto((0.17,0.2,0.3), grip='open')", committed=True)
        proxy.dispatch("goto", ([0.17, 0.20, 0.30],), {"grip": "open"})
        assert not any(x.startswith("prelaunch:") for x in gw_log)
    finally:
        eng.close()


def test_w72b_streaming_progress_aware_fast_join(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-7.2 Track 7.2B Fix 2 (#1273):
    - Default `CAG_STREAMING_JOIN_CAP_S` is 0.0 (zero regression).
    - When `CAG_STREAMING_JOIN_CAP_S=2.2` (capped at 2.5s) AND >=1 healthy same-epoch/turn NoThink
      non-recovery slot has emitted `first_tok` (or elapsed >= 0.5 * median done dur), `FastJoin` extends
      up to cap and joins the candidate cleanly; skips extension for thinking/recovery-only/stale-turn slots!"""
    import threading
    from robodive_v3.cag_engine import _InFlightRecord, _parse_streaming_join_cap_s

    monkeypatch.delenv("CAG_STREAMING_JOIN_CAP_S", raising=False)
    assert _parse_streaming_join_cap_s() == 0.0
    monkeypatch.setenv("CAG_STREAMING_JOIN_CAP_S", "nan")
    assert _parse_streaming_join_cap_s() == 0.0
    monkeypatch.setenv("CAG_STREAMING_JOIN_CAP_S", "9.9")
    assert _parse_streaming_join_cap_s() == 2.5
    monkeypatch.setenv("CAG_STREAMING_JOIN_CAP_S", "2.2")

    class _MockS1:
        config = SimpleNamespace(backend="local_vllm")
        async def select_contingency(self, task: str, active: str, options: Any, **kwargs: Any) -> SelectionVerdict:
            opt_id = f"opt_{str(options[0]['option_id']).strip().lower()}"
            return SelectionVerdict(choice=opt_id, probs={opt_id: 0.95, "none_replan": 0.05}, confidence=0.95, latency_ms=10.0)

    cfg = CAGConfig(enabled=True, adaptive_join_enabled=False, join_wait_s=0.12)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="m",
        api_key="EMPTY",
        decision2_client=_MockS1(),
        ik_check_fn=lambda *a, **k: {"ok": True},
    )
    try:
        assert eng.consumer.stats()["cag_streaming_join_cap_s"] == 2.2
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=3, active_code="robot.goto((0.1,0.2,0.3))", committed=True)
        snap = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=False)
        now = time.monotonic()

        # 1) Thinking slot, recovery-only slot, and stale-turn slot MUST NOT trigger streaming extension!
        with eng.scheduler._state_lock:
            eng.scheduler._inflight["think-1"] = _InFlightRecord(
                req_id="think-1", slot_id=1, branch_type="live_fresh_fast", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 2.0, turn_seq=3, enable_thinking=True, first_tok_ts=now - 0.5,
            )
            eng.scheduler._inflight["rec-1"] = _InFlightRecord(
                req_id="rec-1", slot_id=4, branch_type="contingency_blocked_retract", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 2.0, turn_seq=3, enable_thinking=False, first_tok_ts=now - 0.5,
            )
            eng.scheduler._inflight["stale-t"] = _InFlightRecord(
                req_id="stale-t", slot_id=2, branch_type="live_fresh_fast", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 2.0, turn_seq=2, enable_thinking=False, first_tok_ts=now - 0.5,
            )
        assert eng.scheduler.has_streaming_nothink_inflight(
            snap.hard_epoch, turn_seq=3, allowed_branch_prefixes=("live_fresh", "contingency_"), exclude_recovery_only=True
        ) is False
        # Recovery-only IS allowed when prefer_recovery=True (`exclude_recovery_only=False`)
        assert eng.scheduler.has_streaming_nothink_inflight(
            snap.hard_epoch, turn_seq=3, allowed_branch_prefixes=("live_fresh", "contingency_"), exclude_recovery_only=False
        ) is True

        # 1b) Elapsed >= 0.5 * median NoThink done duration (without first_tok_ts yet) ALSO qualifies!
        with eng.scheduler._state_lock:
            eng.scheduler._inflight.clear()
            eng.scheduler._nothink_latencies.extend([1.0, 2.0, 3.0])
            eng.scheduler._inflight["nt-half"] = _InFlightRecord(
                req_id="nt-half", slot_id=0, branch_type="contingency_nominal", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 1.1, turn_seq=3, enable_thinking=False, first_tok_ts=None,
            )
        assert eng.scheduler.has_streaming_nothink_inflight(
            snap.hard_epoch, turn_seq=3, allowed_branch_prefixes=("live_fresh", "contingency_"), exclude_recovery_only=True
        ) is True

        # 2) Healthy same-turn NoThink slot with first_tok_ts triggers extension & joins candidate arriving at +0.25s (> join_wait_s=0.12s)!
        with eng.scheduler._state_lock:
            eng.scheduler._inflight.clear()
            eng.scheduler._inflight["nt-1"] = _InFlightRecord(
                req_id="nt-1", slot_id=0, branch_type="contingency_nominal", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 0.8, turn_seq=3, enable_thinking=False, first_tok_ts=now - 0.2,
            )

        def _late_admit() -> None:
            time.sleep(0.24)
            cand = _make_cand(
                "nt-1", "robot.goto((0.22, 0.20, 0.30))",
                hard_epoch=snap.hard_epoch, obs_epoch=snap.obs_epoch, turn_seq=3, tcp_at_spawn=(0.1, 0.2, 0.3),
                branch_type="contingency_nominal",
            )
            eng.pool.admit(cand, allowed_tool_names={"python"})
            with eng.scheduler._state_lock:
                eng.scheduler._inflight.pop("nt-1", None)
                eng.scheduler._arrival_seq += 1
                eng.scheduler._pool_cond.notify_all()

        t = threading.Thread(target=_late_admit, daemon=True)
        t.start()
        res = eng.consumer.select_or_join(
            turn_seq=3,
            active_code="robot.goto((0.1,0.2,0.3))",
            estimated_live_s2_s=12.0,
        )
        t.join(timeout=2.0)
        assert res.hit is True
        assert res.decision == "joined_inflight"
        assert eng.consumer.stats()["cag_streaming_join_extended"] == 1
    finally:
        eng.close()


def test_w72b_r2_p1_closures_rel_arms_est_live_and_obs_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-7.2 Track 7.2B R2 Astra P1 regressions (#1278):
    - runner P1-1: unchunked `goto` switch clears `rel_arms_g` atomically when popping `grip`.
    - cag_engine P1-01: `estimated_live_s2_s` of 0 / -1 / None / NaN MUST NOT extend join wait.
    - cag_engine P1-02: obsolete `obs_epoch` inflight slots MUST NOT extend join wait (both allow_stale=False & True)."""
    from robodive_v3.cag_engine import _InFlightRecord

    monkeypatch.setenv("CAG_STREAMING_JOIN_CAP_S", "2.2")
    cfg = CAGConfig(enabled=True, adaptive_join_enabled=False, join_wait_s=0.05)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", ik_check_fn=lambda *a, **k: {"ok": True})
    try:
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=5, active_code="robot.goto((0.1,0.2,0.3))", committed=True)
        # Advance obs_epoch to 10
        snap = None
        for _ in range(10):
            snap = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=False)
        assert snap is not None and snap.obs_epoch >= 10
        now = time.monotonic()

        # P1-01: healthy streaming slot present, BUT estimated_live_s2_s in (0.0, -1.0, None, nan) -> MUST NOT extend!
        with eng.scheduler._state_lock:
            eng.scheduler._inflight["nt-ok"] = _InFlightRecord(
                req_id="nt-ok", slot_id=0, branch_type="contingency_nominal", obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 0.5, turn_seq=5,
                enable_thinking=False, first_tok_ts=now - 0.1,
            )
        for bad_est in (0.0, -1.0, float("nan"), None):
            eng.consumer.select_or_join(
                turn_seq=5,
                active_code="robot.goto((0.1,0.2,0.3))",
                estimated_live_s2_s=bad_est,  # type: ignore[arg-type]
            )
        assert eng.consumer.stats()["cag_streaming_join_extended"] == 0

        # P1-02 (allow_stale=True): obsolete obs_epoch=1 when snap.obs_epoch>=10 -> MUST NOT extend!
        with eng.scheduler._state_lock:
            eng.scheduler._inflight.clear()
            eng.scheduler._inflight["nt-old-ep"] = _InFlightRecord(
                req_id="nt-old-ep", slot_id=0, branch_type="contingency_nominal", obs_epoch=1,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 0.5, turn_seq=5,
                enable_thinking=False, first_tok_ts=now - 0.1,
            )
        eng.consumer.select_or_join(turn_seq=5, active_code="robot.goto((0.1,0.2,0.3))", estimated_live_s2_s=12.0)
        assert eng.consumer.stats()["cag_streaming_join_extended"] == 0

        # P1-02 (allow_stale=False -> fresh-only): obs_epoch == snap.obs_epoch - 1 MUST NOT extend!
        with eng.consumer._lock:
            eng.consumer._stale_consec = eng.config.max_stale_consec
        with eng.scheduler._state_lock:
            eng.scheduler._inflight.clear()
            eng.scheduler._inflight["nt-fresh-prev"] = _InFlightRecord(
                req_id="nt-fresh-prev", slot_id=1, branch_type="live_fresh_fast", obs_epoch=snap.obs_epoch - 1,
                hard_epoch=snap.hard_epoch, spawn_ts=now - 0.5, turn_seq=5,
                enable_thinking=False, first_tok_ts=now - 0.1,
            )
        eng.consumer.select_or_join(turn_seq=5, active_code="robot.goto((0.1,0.2,0.3))", estimated_live_s2_s=12.0)
        assert eng.consumer.stats()["cag_streaming_join_extended"] == 0

        # Runner P1-1: verify unchunked switch resets planned_release_arms (rel_arms_g) to empty set on 2nd hook entry!
        seen_planned_rel: List[set] = []

        class _HookProbeProxy(PreemptibleSessionProxy):
            def _mid_motion_step_hook(self, *args: Any, **kwargs: Any) -> Any:
                seen_planned_rel.append(set(kwargs.get("planned_release_arms") or ()))
                return super()._mid_motion_step_hook(*args, **kwargs)

        class _SwitchOnceSess:
            def __init__(self) -> None:
                self.calls = 0
            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    return SimpleNamespace(at=(0.10, 0.20, 0.30), holding=True)
                if name == "image":
                    return np.zeros((16, 16, 3), dtype=np.uint8)
                if name == "goto":
                    self.calls += 1
                    if self.calls == 1:
                        from robodive_v3.runner import _InFlightPreempt
                        raise _InFlightPreempt(
                            SimpleNamespace(action="switch", target_xyz=(0.18, 0.22, 0.30), angles=None, obs_ts=time.monotonic()),
                            steps_taken=2,
                        )
                    return SimpleNamespace(reached=True, blocked=False, dropped=False, at=(0.18, 0.22, 0.30), steps=5)
                return None

        proxy = _HookProbeProxy(
            _SwitchOnceSess(),
            streamer_getter=lambda: None,
            cag_getter=lambda: eng,
            ik_check_fn=lambda *a, **k: {"ok": True},
            chunk_m=0.0,
            max_chunks=1,
            max_switches_per_goto=2,
        )
        proxy.dispatch("goto", ([0.15, 0.20, 0.30],), {"grip": "open"})
        assert len(seen_planned_rel) == 2
        assert seen_planned_rel[0] == {"_global"}
        assert seen_planned_rel[1] == set()
    finally:
        eng.close()


def test_w73b_ast_final_motion_gate_and_in_cell_cancel() -> None:
    """Wave-7.3 Track 7.3B (#1316):
    - Read-only AST gate `_is_final_early_s2_motion_in_cell` allows Early Live-S2 ONLY on the final `goto`
      in a clean perception-free straight-line cell (plain `look()` and `dry_run=True` handled accurately).
    - Rejects non-final motion, trailing `gripper`/`goto`, ANY perception op (`find`/`measure`/`to_world`/
      `to_pixel`/`look_crop`/annotated `look(crop=...)`/`wait`/`finish`), loops/branches/try/helper-defs/boolops
      wrapping non-safe calls, dynamic indirection (`getattr`/`dispatch`/`**kwargs`), and unknown bare helpers.
    - Belt-and-suspenders: subsequent `goto`, `gripper`, or perception op cancels any prior in-cell Early Live-S2 handle!"""
    fn = PreemptibleSessionProxy._is_final_early_s2_motion_in_cell

    # Clean allowed cases
    assert fn("robot.goto((0.1, 0.2, 0.3))", 0) is True
    assert fn("m = robot.goto((0.1, 0.2, 0.3), grip='open')\nrobot.look('right_wrist')", 0) is True
    assert fn("robot.goto((0.1, 0.2, 0.3), dry_run=True)\nrobot.goto((0.1, 0.2, 0.3))", 0) is True
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.goto((0.12, 0.2, 0.3))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.goto((0.12, 0.2, 0.3))", 1) is True
    # Strict straight-line allowlist (B-01/B-02/B-03): ALL branches/loops/defs/annassign/walrus/unknown-receivers/callbacks REJECTED!
    assert fn("p = (0.1, 0.2, 0.3)\nm = robot.goto((p[0], p[1], p[2] + 0.02))\nprint('moved', round(p[2], 3))", 0) is True
    assert fn("state = robot.state()\nrobot.goto(state['p'])\nprint(robot.state())", 0) is True
    assert fn("robot.goto((0.1, 0.2, math.sqrt(0.09) + math.hypot(0.0, 0.0) + 0.0 * math.pi))", 0) is True
    assert fn("m = robot.goto((0.1, 0.2, 0.3))\nif m.blocked:\n    print('blocked')", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nhelper.perform_motion()", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.controller.execute_action()", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nhandlers[0].discover()", 0) is False
    assert fn("alias = robot\nrobot.goto((0.1, 0.2, 0.3))\nalias.unknown_method()", 0) is False
    assert fn("print = robot.goto\nrobot.goto((0.1, 0.2, 0.3))\nprint((0.2, 0.2, 0.3))", 0) is False
    assert fn("print: object = robot.goto\nrobot.goto((0.1, 0.2, 0.3))", 0) is False
    assert fn("(print := robot.goto)\nrobot.goto((0.1, 0.2, 0.3))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nsorted(items, key=robot.find)", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nmin(items, key=robot.find)", 0) is False
    assert fn("0 > 1 > robot.goto((0.2, 0.2, 0.3))\nrobot.goto((0.1, 0.2, 0.3))", 0) is False
    assert fn("robot.goto(robot.gripper('open'))", 0) is False
    # B-04: Pre-motion `look()`, `look(*args)`, and any `look` kwarg REJECTED!
    assert fn("robot.look('head')\nrobot.goto((0.1, 0.2, 0.3))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look(*args)", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('head', 'wrist')", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look(cam='head')", 0) is False

    # Condition (a): trailing motion/gripper op -> MUST skip
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.gripper('close')", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.gripper('close')", 1) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.home()", 0) is False

    # Condition (b): perception / discovery / annotated look -> MUST skip
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.find('cup')", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.measure('Mask#1')", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.to_world(10, 20)", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.to_pixel((0.1, 0.2, 0.3))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look_crop('head', (0,0,10,10))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('head', crop=(0,0,10,10))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look(**opts)", 0) is False
    assert fn("robot.find('cup')\nrobot.goto((0.1, 0.2, 0.3))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.wait(5)", 0) is False

    # Condition (c): loops, branches, try, helper defs, boolops, dynamic indirection, bad code -> FAIL CLOSED
    assert fn("for p in pts:\n    robot.goto(p)", 0) is False
    assert fn("m = robot.goto((0.1, 0.2, 0.3))\nif m.reached:\n    robot.gripper('close')", 0) is False
    assert fn("try:\n    robot.goto((0.1, 0.2, 0.3))\nexcept Exception:\n    pass", 0) is False
    assert fn("def step():\n    robot.goto((0.1, 0.2, 0.3))\nstep()", 0) is False
    assert fn("m = robot.goto((0.1, 0.2, 0.3))\nm.reached and robot.gripper('close')", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3), dry_run=flag)", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3), **kw)", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nmy_repl_helper()", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\ngetattr(robot, 'gripper')('close')", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.unknown_method()", 0) is False
    assert fn("", 0) is False
    assert fn("def broken(:", 0) is False

    # End-to-end PreemptibleSessionProxy:
    # 1) 2-goto cell: Motion #1 skips prelaunch; Motion #2 cancels prior + prelaunches!
    # 2) Trailing gripper or perception op cancels any prior in-cell handle unconditionally!
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", ik_check_fn=lambda *a, **k: {"ok": True})
    try:
        gw_events: List[str] = []

        class _Gw:
            _early_live_s2_enabled = True
            def maybe_prelaunch_early_live_s2(self, eta: float, **k: Any) -> bool:
                gw_events.append(f"prelaunch:{k.get('obs_state', {}).get('motion_seq')}")
                return True
            def cancel_early_live_s2(self, reason: str = "") -> bool:
                gw_events.append(f"cancel:{reason}")
                return True

        class _Sess:
            def __init__(self) -> None:
                self._tcp = (0.10, 0.20, 0.30)
            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    return SimpleNamespace(at=self._tcp, holding=False)
                if name == "image":
                    return np.zeros((16, 16, 3), dtype=np.uint8)
                if name == "goto":
                    self._tcp = tuple(float(v) for v in args[0])  # type: ignore[assignment]
                    return SimpleNamespace(reached=True, blocked=False, dropped=False, at=self._tcp, steps=5)
                if name == "gripper":
                    return SimpleNamespace(reached=True, blocked=False, holding=True, steps=2)
                return {"ok": True}

        proxy = PreemptibleSessionProxy(
            _Sess(), streamer_getter=lambda: None, cag_getter=lambda: eng, gateway_getter=lambda: _Gw(),
            ik_check_fn=lambda *a, **k: {"ok": True}, chunk_m=0.0, max_chunks=1,
        )
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True

        # Turn 1: 2-goto cell -> goto #1 MUST NOT prelaunch; goto #2 cancels + MUST prelaunch!
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=1,
            active_code="robot.goto((0.12,0.2,0.3))\nrobot.goto((0.14,0.2,0.3))", committed=True,
        )
        proxy.dispatch("goto", ([0.12, 0.20, 0.30],), {})
        assert not any(e.startswith("prelaunch:") for e in gw_events)
        proxy.dispatch("goto", ([0.14, 0.20, 0.30],), {})
        assert "cancel:subsequent_goto" in gw_events
        assert sum(1 for e in gw_events if e.startswith("prelaunch:")) == 1

        # Subsequent gripper in same cell -> MUST cancel!
        gw_events.clear()
        proxy.dispatch("gripper", ("close",), {})
        assert "cancel:subsequent_op:gripper" in gw_events

        # Subsequent perception op (`find`) -> MUST cancel!
        gw_events.clear()
        proxy.dispatch("find", ("cup",), {})
        assert "cancel:in_cell_op:find" in gw_events

        # Turn 2: `goto(); find()` cell -> goto MUST NOT prelaunch at all!
        gw_events.clear()
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=2,
            active_code="robot.goto((0.15,0.2,0.3))\nrobot.find('cup')", committed=True,
        )
        proxy.dispatch("goto", ([0.15, 0.20, 0.30],), {})
        assert not any(e.startswith("prelaunch:") for e in gw_events)
    finally:
        eng.close()


def test_w73b_r3_hardened_ast_look_parity_passive_exc_and_concurrency(caplog: pytest.LogCaptureFixture) -> None:
    """Wave-7.3 Track 7.3B R3 regressions (#1333):
    - B-01: Reject motion & `look` inside `print(...)`; allow passive `robot.state()` inside `print(...)`.
    - B-04: Reject motion after `look()`, bare `Name` arg to `look(cam)`, and runtime non-plain `look(123)` cancels Early S2.
    - B-02/N-01/N-02/N-03: Reject arbitrary `ast.Attribute`, `np`/`numpy` ufuncs, wrong-arity `math.*`, >256 AST nodes,
      deep >16 nesting, and shadowed bare call `state = robot.state(); state()`.
    - N-04: Passive-op exception cancels Early Live-S2 before raising.
    - N-05/N-06: Concurrent cancel during prelaunch immediately cancels the late launch via generation token; cancel error logs warning."""
    import logging
    import threading

    fn = PreemptibleSessionProxy._is_final_early_s2_motion_in_cell

    # B-01: no motion or look inside print(...)
    assert fn("print(robot.goto((0.1, 0.2, 0.3)))", 0) is True
    assert fn("robot.goto((0.1, 0.2, 0.3))\nprint(robot.look('head'))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nprint(robot.state())", 0) is True

    # B-04: trailing-only look + str literal only
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look()\nrobot.goto((0.12, 0.2, 0.3))", 1) is False
    assert fn("cam = 'head'\nrobot.goto((0.1, 0.2, 0.3))\nrobot.look(cam)", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('head')", 0) is True

    # B-02 / N-01 / N-02 / N-03
    assert fn("robot.goto((0.1, 0.2, 0.3))\nx = helper.trigger", 0) is False
    assert fn("robot.goto((0.1, 0.2, np.clip(0.3, 0, 1, out_buf)))", 0) is False
    assert fn("robot.goto((0.1, 0.2, math.sqrt(0.09, 2)))", 0) is False
    assert fn("robot.goto((0.1, 0.2, math.hypot(0.1)))", 0) is False
    assert fn("state = robot.state()\nrobot.goto((0.1, 0.2, 0.3))\nstate()", 0) is False
    # >256 AST nodes rejected
    big_code = "\n".join([f"x{i} = {i}" for i in range(90)]) + "\nrobot.goto((0.1, 0.2, 0.3))"
    assert fn(big_code, 0) is False
    # depth > 16 rejected
    deep_expr = "(" * 20 + "0.1" + ")" * 20
    deep_add = "+".join(["0.0"] * 20)
    assert fn(f"x = {deep_add}\nrobot.goto((0.1, 0.2, 0.3))", 0) is False
    assert deep_expr  # keep lint clean

    # Runtime B-04 non-plain look, N-04 passive-op exception, and N-05/N-06 concurrent cancel + logged cancel error
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", ik_check_fn=lambda *a, **k: {"ok": True})
    try:
        cancels: List[str] = []
        entered_launch = threading.Event()
        release_launch = threading.Event()
        raise_on_cancel = [False]

        class _GwRace:
            _early_live_s2_enabled = True
            def maybe_prelaunch_early_live_s2(self, eta: float, **k: Any) -> bool:
                entered_launch.set()
                release_launch.wait(timeout=2.0)
                return True
            def cancel_early_live_s2(self, reason: str = "") -> bool:
                cancels.append(reason)
                if raise_on_cancel[0]:
                    raise RuntimeError("gw_cancel_boom")
                return True

        class _Sess:
            def __init__(self) -> None:
                self.fail_state = False
            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    if self.fail_state:
                        raise RuntimeError("state_read_boom")
                    return SimpleNamespace(at=(0.10, 0.20, 0.30), holding=False)
                if name == "image":
                    return np.zeros((16, 16, 3), dtype=np.uint8)
                return SimpleNamespace(reached=True, blocked=False, dropped=False, at=(0.12, 0.20, 0.30), steps=5)

        sess = _Sess()
        proxy = PreemptibleSessionProxy(
            sess, streamer_getter=lambda: None, cag_getter=lambda: eng, gateway_getter=lambda: _GwRace(),
            ik_check_fn=lambda *a, **k: {"ok": True}, chunk_m=0.0, max_chunks=1,
        )
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=1, active_code="robot.goto((0.12,0.2,0.3))", committed=True,
        )
        eng.scheduler.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True

        # B-04 runtime: non-plain post-motion look (kwargs or non-str arg) MUST cancel Early S2!
        proxy._cell_turn_seq = 1
        proxy._cell_motion_idx = 1
        proxy.dispatch("look", (123,), {})
        assert "non_plain_look" in cancels

        # N-04: passive-op exception (`state` raises) MUST cancel Early S2 before re-raising!
        cancels.clear()
        sess.fail_state = True
        with pytest.raises(RuntimeError, match="state_read_boom"):
            proxy.dispatch("state", (), {})
        assert "passive_op_exc" in cancels
        sess.fail_state = False

        # N-05: Concurrent `_cancel_early_s2` while `_maybe_prelaunch_early_s2` is inside `prelaunch_fn` MUST cancel late launch!
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=2, active_code="robot.goto((0.12,0.2,0.3))", committed=True,
        )
        eng.scheduler.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=2, is_in_motion=True)
        cancels.clear()
        res_holder: List[bool] = []
        t = threading.Thread(
            target=lambda: res_holder.append(
                proxy._maybe_prelaunch_early_s2(eng, eta_rem_s=0.3, obs_now=time.monotonic(), arm=None, tcp=(0.1, 0.2, 0.3), call_idx=0)
            ),
            daemon=True,
        )
        t.start()
        assert entered_launch.wait(timeout=2.0)
        proxy._cancel_early_s2(reason="mid_launch_interrupt")
        release_launch.set()
        t.join(timeout=2.0)
        assert res_holder == [False]
        assert "mid_launch_interrupt" in cancels and "concurrent_cancel_race" in cancels

        # N-06: Cancel exception logs warning instead of silent pass!
        raise_on_cancel[0] = True
        with caplog.at_level(logging.WARNING):
            proxy._cancel_early_s2(reason="test_warn")
        assert any("cancel_early_live_s2(test_warn) failed" in rec.message for rec in caplog.records)
    finally:
        eng.close()


def test_w731_ast_print_goto_r_var_and_look_tile_parity() -> None:
    """Wave-7.3.1 (#1357) regressions:
    - `r = robot.goto(...); print(r)` allowed (while `r.goto(...)` still rejected!).
    - Single robot call inside `print(...)` allowed (`print(robot.goto(...))`, `print('lbl', robot.goto(...))`),
      while 2 robot calls inside `print(...)`, `print(robot.look(...))`, trailing `print(robot.gripper(...))`,
      or `print(robot.goto(...))` after `look()` remain strictly REJECTED.
    - Plain `look('all', tile=True/False)` allowed in BOTH AST & runtime; non-bool `tile=1`, dynamic `tile=flag`,
      or `crop=...` remain strictly REJECTED/cancelled."""
    fn = PreemptibleSessionProxy._is_final_early_s2_motion_in_cell

    # Positive idioms unlocked by W7.3.1
    assert fn("r = robot.goto((0.1, 0.2, 0.3))\nprint(r)", 0) is True
    assert fn("print('over caddy', robot.goto((0.1, 0.2, 0.3), pitch=90, yaw=0, grip='open'))", 0) is True
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('all', tile=True)", 0) is True
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('all', tile=False)", 0) is True
    assert fn("print(robot.goto((0.1, 0.2, 0.3)))\nprint(robot.goto((0.12, 0.2, 0.3)))", 0) is False
    assert fn("print(robot.goto((0.1, 0.2, 0.3)))\nprint(robot.goto((0.12, 0.2, 0.3)))", 1) is True

    # Negative fail-closed guards
    assert fn("r.goto((0.1, 0.2, 0.3))", 0) is False
    assert fn("print(robot.goto((0.1, 0.2, 0.3)), robot.goto((0.12, 0.2, 0.3)))", 0) is False
    assert fn("print(robot.goto((0.1, 0.2, 0.3)), robot.goto((0.12, 0.2, 0.3)))", 1) is False
    assert fn("print(robot.goto((0.1, 0.2, 0.3)), robot.state())", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nprint(robot.look('all', tile=True))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nprint(robot.gripper('close'))", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('head')\nprint(robot.goto((0.12, 0.2, 0.3)))", 1) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('all', tile=1)", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('all', tile=flag)", 0) is False
    assert fn("robot.goto((0.1, 0.2, 0.3))\nrobot.look('all', crop=(0, 0, 10, 10))", 0) is False

    # Runtime parity for `look('all', tile=True)` vs `look('all', tile=1)`
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18400/v1"], model="m", api_key="EMPTY", ik_check_fn=lambda *a, **k: {"ok": True})
    try:
        cancels: List[str] = []

        class _Gw:
            _early_live_s2_enabled = True
            def cancel_early_live_s2(self, reason: str = "") -> bool:
                cancels.append(reason)
                return True

        class _Sess:
            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    return SimpleNamespace(at=(0.1, 0.2, 0.3), holding=False)
                if name == "image":
                    return np.zeros((16, 16, 3), dtype=np.uint8)
                return {"ok": True}

        proxy = PreemptibleSessionProxy(
            _Sess(), streamer_getter=lambda: None, cag_getter=lambda: eng, gateway_getter=lambda: _Gw(),
            ik_check_fn=lambda *a, **k: {"ok": True}, chunk_m=0.0, max_chunks=1,
        )
        eng.scheduler.update_conversation_context(_make_conv(), _make_tools(), turn_seq=1, active_code="robot.goto((0.12,0.2,0.3))", committed=True)
        proxy._cell_turn_seq = 1
        proxy._cell_motion_idx = 1

        # Plain `look('all', tile=True)` preserves Early S2 (0 cancels!)
        proxy.dispatch("look", ("all",), {"tile": True})
        assert cancels == []

        # Non-bool `tile=1` cancels Early S2 with `non_plain_look`!
        proxy.dispatch("look", ("all",), {"tile": 1})
        assert cancels == ["non_plain_look"]
    finally:
        eng.close()


def test_w75b_look_7key_kwargs_and_owner_parity() -> None:
    """Wave-7.5 Track 7.5B (#1441/#1442/#1445):
    - `hexashell/robot/proxy.py:look()` ALWAYS dispatches all 7 kwargs (`grid`, `marks`, `masks`, `crop`, `zoom`, `tile`, `note`).
      Plain `look('head')` / `look('all', tile=True)` with default inactive values MUST preserve Early Live-S2 (0 cancels!).
    - `grid=True`, `note='x'`, `crop=...` MUST cancel Early Live-S2 (`in_cell_op:look`) & reset `_cell_motion_idx = 0`.
    - Non-bool `tile=1`, non-bool `grid=0`, non-None falsy `crop=()` / `marks=[]` / `zoom=0` / `note=""`, or unknown kwargs MUST cancel (`non_plain_look`).
    - `owner` parity: when `unified_inmotion_bridge=True` and a legacy `streamer` has stale `_current_turn_seq=0` while `cag._current_turn_seq=5`,
      trailing plain `look()` matches `cag._current_turn_seq` (matching `L2449`/`L2662`) and preserves Early Live-S2!"""
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="m",
        api_key="EMPTY",
        ik_check_fn=lambda *a, **k: {"ok": True},
    )
    try:
        cancels: List[str] = []

        class _Gw:
            _early_live_s2_enabled = True

            def cancel_early_live_s2(self, reason: str = "") -> bool:
                cancels.append(reason)
                return True

        class _StaleStreamer:
            _current_turn_seq = 0

            def stop_motion(self, *a: Any, **k: Any) -> None:
                pass

            def update_live_obs(self, *a: Any, **k: Any) -> None:
                pass

        class _Sess:
            over = False

            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    return SimpleNamespace(at=(0.1, 0.2, 0.3), holding=False)
                if name == "image":
                    return np.zeros((16, 16, 3), dtype=np.uint8)
                return "[picture attached: head]"

        proxy = PreemptibleSessionProxy(
            _Sess(),
            streamer_getter=lambda: _StaleStreamer(),
            cag_getter=lambda: eng,
            gateway_getter=lambda: _Gw(),
            ik_check_fn=lambda *a, **k: {"ok": True},
            chunk_m=0.0,
            max_chunks=1,
        )
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=5, active_code="robot.goto((0.12,0.2,0.3))", committed=True
        )
        proxy._cell_turn_seq = 5
        proxy._cell_motion_idx = 1

        # Exact 7-key dict dispatched by hexashell/robot/proxy.py:look()
        hex_plain_false = dict(grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None)
        hex_plain_true = dict(grid=False, marks=None, masks=None, crop=None, zoom=None, tile=True, note=None)
        proxy.dispatch("look", ("head",), hex_plain_false)
        proxy.dispatch("look", ("all",), hex_plain_true)
        assert cancels == [], f"Plain 7-key hexashell look() falsely cancelled: {cancels}"
        assert proxy._cell_motion_idx == 1

        # Fail-closed non-plain look kwargs that enter outer look branch -> `non_plain_look` cancel
        for bad_kw in (
            dict(hex_plain_false, tile=1),
            dict(hex_plain_false, crop=False),
            dict(hex_plain_false, note=False),
            dict(hex_plain_false, extra_flag=False),
        ):
            cancels.clear()
            proxy._cell_turn_seq = 5
            proxy._cell_motion_idx = 1
            proxy.dispatch("look", ("head",), bad_kw)
            assert cancels == ["non_plain_look"], f"Expected non_plain_look for {bad_kw}, got {cancels}"

        # Annotated / perception / non-default / NumPy-array looks MUST NOT raise ValueError on truthiness;
        # all fail closed with `in_cell_op:look` & reset `_cell_motion_idx = 0`!
        for perc_kw in (
            dict(hex_plain_false, grid=True),
            dict(hex_plain_false, grid=0),
            dict(hex_plain_false, crop=()),
            dict(hex_plain_false, marks=[]),
            dict(hex_plain_false, zoom=0),
            dict(hex_plain_false, note=""),
            dict(hex_plain_false, note="check alignment"),
            dict(hex_plain_false, crop=(10, 10, 80, 80)),
            dict(hex_plain_false, note=np.array([1, 2])),
            dict(hex_plain_false, marks=np.array([1, 2])),
        ):
            cancels.clear()
            proxy._cell_turn_seq = 5
            proxy._cell_motion_idx = 1
            proxy.dispatch("look", ("head",), perc_kw)
            assert cancels == ["in_cell_op:look"], f"Expected in_cell_op:look for {perc_kw}, got {cancels}"
            assert proxy._cell_motion_idx == 0
    finally:
        eng.close()


def test_w75b_ast_terminal_if_state_attrs_and_fail_closed() -> None:
    """Wave-7.5 Track 7.5B (#1441/#1442/#1445):
    - Unlocks real LIBERO & RoboDojo perception-free terminal-branch `if` grasp-then-lift cells,
      safe `robot.state().left`/`.holding` reads, and explicit default `look(..., grid=False)`.
    - Strictly fails closed on `grid=True`, `robot.things`, unknown object attrs, reassigned result vars,
      ambiguous diamond branches, perception in any branch, post-`call_idx` `if`, `in`/`not in`, depth > 3, paths > 8."""
    fn = PreemptibleSessionProxy._is_final_early_s2_motion_in_cell

    # 1. Real A800 LIBERO single-if grasp-then-lift
    libero_if1 = (
        "m=robot.goto((0.629,0.011,0.088),pitch=90,yaw=-41,grip='open',speed=0.15)\n"
        "print(m)\n"
        "g=robot.gripper('close')\n"
        "print(g)\n"
        "if g.holding:\n"
        "    m=robot.goto((0.629,0.011,0.30),pitch=90,yaw=-41,grip='close',speed=0.2)\n"
        "    print(m)\n"
        "    robot.look('all',tile=True)\n"
    )
    assert fn(libero_if1, 0) is False
    assert fn(libero_if1, 1) is False
    assert fn(libero_if1, 2) is True

    # 2. Real A800 LIBERO nested `if m.ok: ... if g.holding:` + `robot.state().holding`
    libero_if2 = (
        "m=robot.goto((0.532,0.171,0.09), pitch=90, yaw=-40, grip='open', speed=0.15)\n"
        "print(m)\n"
        "if m.ok:\n"
        "    g=robot.gripper('close')\n"
        "    print(g)\n"
        "    if g.holding:\n"
        "        m2=robot.goto(by=(0,0,0.15), grip='close', speed=0.2)\n"
        "        print(m2)\n"
        "        print('held after lift', robot.state().holding)\n"
        "        robot.look('all', tile=True)\n"
    )
    assert fn(libero_if2, 0) is False
    assert fn(libero_if2, 1) is False
    assert fn(libero_if2, 2) is True

    # 3. Real 5kpro RoboDojo dual-arm `if g1.holding and g2.holding:` & `g.width_m < 0.05`
    rd_dual = (
        "g1=robot.gripper('left','close'); g2=robot.gripper('right','close')\n"
        "print(g1); print(g2)\n"
        "if g1.holding and g2.holding:\n"
        "    robot.goto('left',by=(0,0,0.09),grip='close')\n"
        "    robot.goto('right',by=(0,0,0.09),grip='close')\n"
        "    robot.look('all',tile=True)\n"
    )
    assert fn(rd_dual, 2) is False
    assert fn(rd_dual, 3) is True

    rd_width = (
        "robot.goto('right',(0.044,-0.059,0.776),pitch=90,yaw=-73,grip='open')\n"
        "g=robot.gripper('right','close'); print('w', g.width_m, 'h', g.holding)\n"
        "if g.holding and g.width_m < 0.05:\n"
        "    robot.goto('right',by=(0,0,0.09),grip='close')\n"
        "    robot.look('right_wrist')\n"
    )
    assert fn(rd_width, 0) is False
    assert fn(rd_width, 1) is False
    assert fn(rd_width, 2) is True

    # 4. Read-only `robot.state().left` / `s.left.holding` and explicit default `grid=False`
    assert fn("robot.goto('left',(-0.075,-0.221,0.94),pitch=90,yaw=133)\nprint(robot.state().left)", 0) is True
    assert fn("s = robot.state()\nrobot.goto((0.1,0.2,0.3))\nprint(s.left.holding)", 0) is True
    assert fn("robot.goto((0.1,0.2,0.3))\nrobot.look('head', grid=False)", 0) is True

    # 5. Strict fail-closed negative guards
    assert fn("robot.goto((0.1,0.2,0.3))\nrobot.look('head', grid=True)", 0) is False
    assert fn("robot.goto((0.1,0.2,0.3))\nprint(robot.state().evil_prop)", 0) is False
    assert fn("t = robot.things[8]\nrobot.goto((0.1,0.2,0.3))", 0) is False
    assert fn("if unknown_obj.holding:\n    robot.goto((0.1,0.2,0.3))", 0) is False
    assert fn("g = robot.gripper('close')\ng = unknown_obj\nif g.holding:\n    robot.goto((0.1,0.2,0.3))", 1) is False
    assert fn("m = robot.goto((0.1,0.2,0.3))\nif m.ok:\n    print(robot.gripper('open'))", 0) is False
    assert fn("m = robot.goto((0.1,0.2,0.3))\nif m.ok:\n    print('ok')", 0) is False
    assert fn("g = robot.gripper('close')\nif g.holding:\n    robot.goto((0.1,0.2,0.3))\nelse:\n    robot.find('cup')", 1) is False
    assert fn("if flag in items:\n    robot.goto((0.1,0.2,0.3))", 0) is False
    # Ambiguous diamond CFG: call_idx=0 has both len=2 and len=1 -> MUST fail closed at 0, allow at 1!
    diamond = "if flag:\n    robot.goto((0.1,0.2,0.3))\n    robot.goto((0.2,0.2,0.3))\nelse:\n    robot.goto((0.3,0.2,0.3))\n"
    assert fn(diamond, 0) is False
    assert fn(diamond, 1) is True
    # Nesting depth > 3 rejected
    deep_if = "if a:\n  if b:\n    if c:\n      if d:\n        robot.goto((0.1,0.2,0.3))\n"
    assert fn(deep_if, 0) is False
    # Path count > 8 (4 sequential ifs = 16 paths) rejected
    many_ifs = "if a:\n  x=1\nif b:\n  x=2\nif c:\n  x=3\nif d:\n  robot.goto((0.1,0.2,0.3))\n"
    assert fn(many_ifs, 0) is False


def test_w75b_macro_chunk_prefinal_early_s2() -> None:
    """Wave-7.5 Track 7.5B (#1442/#1444):
    When `CAG_MACRO_CHUNK=1` (chunk_m > 0, max_chunks >= 2) and no `driver.transmit` step hook exists:
    - Does NOT prelaunch on non-final chunk (`step_i < n_chunks`).
    - DOES prelaunch cleanly right before final chunk (`step_i == n_chunks`) when live remaining distance <= 0.055m.
    - Does NOT prelaunch when live remaining distance > 0.055m (protects `gateway.py`'s `0.06m` `consume_drift` cap!).
    - Does NOT prelaunch when final chunk changes holding (`grip='close'` while `holding=False`)."""
    cfg = CAGConfig(enabled=True, unified_inmotion_bridge=True)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="m",
        api_key="EMPTY",
        ik_check_fn=lambda *a, **k: {"ok": True},
    )
    try:
        launches: List[Tuple[float, Any]] = []

        class _Gw:
            _early_live_s2_enabled = True

            def maybe_prelaunch_early_live_s2(self, eta: float, **kw: Any) -> bool:
                launches.append((eta, kw.get("obs_state", {}).get("tcp_xyz")))
                return True

            def cancel_early_live_s2(self, reason: str = "") -> bool:
                return True

        class _ChunkSess:
            over = False

            def __init__(self) -> None:
                self.tcp = (0.10, 0.20, 0.30)
                self.holding = False
                self.chunk_calls: List[Tuple[Any, Any]] = []

            def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
                if name == "state":
                    return SimpleNamespace(at=self.tcp, holding=self.holding)
                if name == "image":
                    return np.zeros((16, 16, 3), dtype=np.uint8)
                if name == "goto":
                    self.chunk_calls.append((args, kwargs))
                    pt = tuple(float(v) for v in args[0])
                    self.tcp = pt
                    return SimpleNamespace(ok=True, reached=True, blocked=False, dropped=False, at=pt, steps=5, holding=self.holding)
                return {"ok": True}

        sess = _ChunkSess()
        proxy = PreemptibleSessionProxy(
            sess,
            streamer_getter=lambda: None,
            cag_getter=lambda: eng,
            gateway_getter=lambda: _Gw(),
            ik_check_fn=lambda *a, **k: {"ok": True},
            chunk_m=0.05,
            max_chunks=2,
        )
        with eng.scheduler._state_lock:
            eng.scheduler._armed = True

        # Case 1: 0.09m move split into 2 chunks of 0.045m each -> prelaunches ONCE right before final chunk (tcp at 0.145)!
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=1, active_code="robot.goto((0.19,0.2,0.3))", committed=True
        )
        proxy.dispatch("goto", ([0.19, 0.20, 0.30],), {})
        assert len(sess.chunk_calls) == 2
        assert len(launches) == 1
        assert abs(launches[0][1][0] - 0.145) < 1e-3, f"Expected prelaunch at midpoint 0.145, got {launches[0]}"

        # Case 2: 0.14m move split into 2 chunks of 0.070m each (> 0.055m cap!) -> MUST NOT prelaunch!
        launches.clear()
        sess.tcp = (0.10, 0.20, 0.30)
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=2, active_code="robot.goto((0.24,0.2,0.3))", committed=True
        )
        proxy.dispatch("goto", ([0.24, 0.20, 0.30],), {})
        assert launches == [], f"Expected 0 launches when final chunk > 0.055m, got {launches}"

        # Case 3: 0.09m move with grip='close' while holding=False -> will_change_grip_chunk=True -> MUST NOT prelaunch!
        launches.clear()
        sess.tcp = (0.10, 0.20, 0.30)
        sess.holding = False
        eng.scheduler.update_conversation_context(
            _make_conv(), _make_tools(), turn_seq=3, active_code="robot.goto((0.19,0.2,0.3), grip='close')", committed=True
        )
        proxy.dispatch("goto", ([0.19, 0.20, 0.30],), {"grip": "close"})
        assert launches == [], f"Expected 0 launches on holding-changing final chunk, got {launches}"
    finally:
        eng.close()
