"""CAG regression tests: planned-release gating (`ast_rel_unmet_*` & `_holding_flipped`)
MUST NEVER falsely evict valid CAG candidates on normal live LIBERO / RoboDojo cells (`grip='open'`
on already-empty arm, `goto + close + if g.holding:`, `print/measure`), while remaining 100%
fail-closed on unauthorized `True -> False` drops and failed `True -> True` planned releases."""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import pytest

from robodive_v3.cag_pool import CAGConfig, CAGCandidate, CandidatePool, LiveObsSnapshot, Reply


class _FakeTimeline:
    def emit(self, *a, **kw) -> None:
        pass

    def log_s2(self, *a, **kw) -> None:
        pass

    def log_s1(self, *a, **kw) -> None:
        pass


class _FakeOwner:
    def __init__(self, snap: LiveObsSnapshot, single_arm: bool = False) -> None:
        self._live_snap = snap
        self._closed = False
        self._context_invalidated = False
        self._prev_motion_outcome_tuple = None
        self._single_arm_topology = single_arm

    def latest_snapshot(self) -> LiveObsSnapshot:
        return self._live_snap


def _mk_cand(
    req_id: str,
    now: float,
    *,
    holding_at_spawn: bool,
    arms_holding_at_spawn: Optional[Dict[str, bool]] = None,
    expected_holding: Optional[bool] = None,
    expected_arms_holding: Optional[Dict[str, bool]] = None,
    branch_type: str = "live_fresh_fast",
    obs_epoch: int = 10,
    hard_epoch: int = 5,
    motion_seq: int = 2,
    turn_seq: int = 6,
    code: str = "robot.goto([0.45, 0.05, 0.22])",
) -> CAGCandidate:
    return CAGCandidate(
        req_id=req_id,
        slot_id=0,
        model="m",
        endpoint="http://127.0.0.1:18500",
        branch_type=branch_type,
        scenario_label="nominal",
        obs_epoch=obs_epoch,
        hard_epoch=hard_epoch,
        motion_seq=motion_seq,
        turn_seq=turn_seq,
        spawn_ts=now - 0.5,
        first_tok_ts=now - 0.3,
        done_ts=now - 0.1,
        obs_ts=now - 0.5,
        rgb_ts=now - 0.5,
        expected_tcp=None,
        tcp_at_spawn=(0.30, 0.10, 0.25),
        arms_tcp_at_spawn=({"left": (0.30, 0.10, 0.25), "right": (0.30, -0.10, 0.25)} if arms_holding_at_spawn and "left" in arms_holding_at_spawn else None),
        holding_at_spawn=holding_at_spawn,
        arms_holding_at_spawn=arms_holding_at_spawn,
        expected_holding=expected_holding,
        expected_arms_holding=expected_arms_holding,
        trigger="ready",
        code=code,
        reply=Reply(text=f"```python\n{code}\n```", calls=[], finish_reason="stop", usage={}),
        kind="action",
        actions=[{"fn": "goto", "target_xyz": [0.45, 0.05, 0.22]}],
    )


def _mk_snap(
    now: float,
    *,
    active_code: str,
    holding: bool,
    arms_holding: Optional[Dict[str, bool]] = None,
    is_in_motion: bool = False,
    obs_epoch: int = 10,
    hard_epoch: int = 5,
    motion_seq: int = 2,
    turn_seq: int = 6,
) -> LiveObsSnapshot:
    return LiveObsSnapshot(
        hard_epoch=hard_epoch,
        obs_epoch=obs_epoch,
        turn_seq=turn_seq,
        motion_seq=motion_seq,
        is_in_motion=is_in_motion,
        holding=holding,
        arms_holding=arms_holding,
        tcp_xyz=(0.30, 0.10, 0.25),
        arms_tcp=({"left": (0.30, 0.10, 0.25), "right": (0.30, -0.10, 0.25)} if arms_holding and "left" in arms_holding else None),
        rgb_ts=now,
        obs_ts=now,
        active_code=active_code,
    )


def _assert_3way_accept(pool: CandidatePool, snap: LiveObsSnapshot, req_id: str) -> None:
    chr_res = pool.count_healthy_ready(snap)
    assert chr_res["ready_total"] >= 1, f"count_healthy_ready rejected valid cand {req_id}: {chr_res}"
    sel, _ = pool.select_eligible(
        snap,
        active_code=snap.active_code,
        ik_check_fn=lambda *a, **kw: {"ok": True},
    )
    assert any(c.req_id == req_id for c in sel), f"select_eligible rejected valid cand {req_id}: evicts={pool.stats().get('cag_pool_eviction_hist')}"
    got = pool.consume(
        req_id,
        expected_hard_epoch=snap.hard_epoch,
        expected_obs_epoch=snap.obs_epoch,
        current_turn_seq=snap.turn_seq,
        current_motion_seq=snap.motion_seq,
        live_in_motion=snap.is_in_motion,
        live_holding=snap.holding,
        live_arms_holding=snap.arms_holding,
        live_tcp=snap.tcp_xyz,
        live_arms_tcp=snap.arms_tcp,
        active_code=snap.active_code,
    )
    assert got is not None and got.req_id == req_id, f"consume rejected valid cand {req_id}"


def _assert_3way_reject(pool: CandidatePool, snap: LiveObsSnapshot, req_id: str) -> None:
    chr_res = pool.count_healthy_ready(snap)
    assert chr_res["ready_total"] == 0, f"count_healthy_ready MUST reject {req_id}, got {chr_res}"
    sel, _ = pool.select_eligible(
        snap,
        active_code=snap.active_code,
        ik_check_fn=lambda *a, **kw: {"ok": True},
    )
    assert not any(c.req_id == req_id for c in sel), f"select_eligible MUST reject {req_id}"


def test_w87b_robodojo_empty_arm_grip_open_approach_survives_3way() -> None:
    """Exact dual-arm classify_objects 006.py: dual-arm empty approach with `grip='open'` (`False -> False`)."""
    now = time.monotonic()
    code = (
        "robot.goto('left',(-0.30,-0.35,1.04),pitch=60,yaw=0,grip='open')\n"
        "robot.goto('right',(0.30,-0.35,1.04),pitch=60,yaw=0,grip='open')"
    )
    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, allow_planned_release_handoff=True, ttl_s=30.0, max_obs_age_s=30.0)
    snap = _mk_snap(now, active_code=code, holding=False, arms_holding={"left": False, "right": False})
    pool = CandidatePool(cfg, _FakeTimeline())
    pool._authoritative_outcome_owner = _FakeOwner(snap, single_arm=False)
    c = _mk_cand("rd_empty_open", now, holding_at_spawn=False, arms_holding_at_spawn={"left": False, "right": False})
    assert pool.admit(c)[0]
    _assert_3way_accept(pool, snap, "rd_empty_open")


def test_w87b_libero_empty_arm_grip_open_with_measure_and_print_survives_3way() -> None:
    """Exact A800 libero_10 004.py: single-arm empty approach with `grip='open'` + `print` + `robot.measure`."""
    now = time.monotonic()
    code = (
        "m=robot.goto((0.530,0.173,0.173),pitch=90,yaw=-40,grip='open',speed=0.25)\n"
        "print(m)\n"
        "print('book remeasured:',robot.measure('book'))\n"
        "robot.look('all',tile=True)"
    )
    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, allow_planned_release_handoff=True, single_arm_topology=True, ttl_s=30.0, max_obs_age_s=30.0)
    snap = _mk_snap(now, active_code=code, holding=False, arms_holding=None)
    pool = CandidatePool(cfg, _FakeTimeline())
    pool._authoritative_outcome_owner = _FakeOwner(snap, single_arm=True)
    c = _mk_cand("lib_empty_open", now, holding_at_spawn=False)
    assert pool.admit(c)[0]
    _assert_3way_accept(pool, snap, "lib_empty_open")


def test_w87b_libero_grasp_with_if_holding_survives_3way() -> None:
    """Exact A800 libero_10 005.py: `goto(..., grip='open')` + `gripper('close')` + `if g.holding:` (`False -> True`)."""
    now = time.monotonic()
    code = (
        "m=robot.goto((0.533,0.172,0.047),pitch=90,yaw=-41,grip='open',speed=0.25)\n"
        "print(m)\n"
        "g=robot.gripper('close'); print(g)\n"
        "if g.holding:\n"
        "    m=robot.goto(by=(0,0,0.12),speed=0.25); print(m)\n"
        "    robot.look('all',tile=True)"
    )
    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, allow_planned_release_handoff=True, single_arm_topology=True, ttl_s=30.0, max_obs_age_s=30.0)
    snap = _mk_snap(now, active_code=code, holding=True, arms_holding=None)
    pool = CandidatePool(cfg, _FakeTimeline())
    pool._authoritative_outcome_owner = _FakeOwner(snap, single_arm=True)
    c = _mk_cand("lib_grasp_ok", now, holding_at_spawn=False, expected_holding=True)
    assert pool.admit(c)[0]
    _assert_3way_accept(pool, snap, "lib_grasp_ok")


def test_w87b_steady_carry_with_print_and_measure_survives_3way() -> None:
    """Steady carry (`True -> True`) with `print` / `robot.measure` and no explicit release MUST survive."""
    now = time.monotonic()
    code = (
        "m=robot.goto((0.548,0.187,0.285),speed=0.25); print(m)\n"
        "print('caddy:', robot.measure('caddy'))\n"
        "robot.look('all',tile=True)"
    )
    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, allow_planned_release_handoff=True, single_arm_topology=True, ttl_s=30.0, max_obs_age_s=30.0)
    snap = _mk_snap(now, active_code=code, holding=True, arms_holding=None)
    pool = CandidatePool(cfg, _FakeTimeline())
    pool._authoritative_outcome_owner = _FakeOwner(snap, single_arm=True)
    c = _mk_cand("lib_carry_ok", now, holding_at_spawn=True)
    assert pool.admit(c)[0]
    _assert_3way_accept(pool, snap, "lib_carry_ok")


def test_w87b_explicit_gripper_open_on_already_empty_arm_survives_3way() -> None:
    """Explicit `robot.gripper('open')` on an ALREADY-EMPTY arm (`False -> False`) is a no-op open, NOT a failed release!"""
    now = time.monotonic()
    code = "robot.gripper('open', arm='left')"
    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, allow_planned_release_handoff=True, ttl_s=30.0, max_obs_age_s=30.0)
    snap = _mk_snap(now, active_code=code, holding=False, arms_holding={"left": False, "right": False})
    pool = CandidatePool(cfg, _FakeTimeline())
    pool._authoritative_outcome_owner = _FakeOwner(snap, single_arm=False)
    c = _mk_cand("da_empty_gripper_open", now, holding_at_spawn=False, arms_holding_at_spawn={"left": False, "right": False})
    assert pool.admit(c)[0]
    _assert_3way_accept(pool, snap, "da_empty_gripper_open")


def test_w87b_unauthorized_drop_and_failed_planned_release_still_fail_closed() -> None:
    """Safety invariants MUST stay 100% fail-closed:
    1) Unauthorized drop `True -> False` (even with `print`/`measure`) is rejected & evicted as `holding_flipped`.
    2) Failed planned release `True -> True` (holding at spawn + explicit `gripper('open')` -> still holding!) is rejected."""
    now = time.monotonic()
    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, allow_planned_release_handoff=True, single_arm_topology=True, ttl_s=30.0, max_obs_age_s=30.0)

    # 1. Unauthorized drop True -> False
    code_carry = "m=robot.goto((0.548,0.187,0.285),speed=0.25); print(m)"
    snap_drop = _mk_snap(now, active_code=code_carry, holding=False, arms_holding=None)
    pool1 = CandidatePool(cfg, _FakeTimeline())
    pool1._authoritative_outcome_owner = _FakeOwner(snap_drop, single_arm=True)
    c_drop = _mk_cand("unauth_drop", now, holding_at_spawn=True)
    assert pool1.admit(c_drop)[0]
    _assert_3way_reject(pool1, snap_drop, "unauth_drop")
    assert pool1.stats()["cag_pool_eviction_hist"].get("holding_flipped", 0) >= 1

    # 2. Failed explicit planned release True -> True
    code_rel = "robot.gripper('open')"
    snap_stuck = _mk_snap(now, active_code=code_rel, holding=True, arms_holding=None)
    pool2 = CandidatePool(cfg, _FakeTimeline())
    pool2._authoritative_outcome_owner = _FakeOwner(snap_stuck, single_arm=True)
    c_stuck = _mk_cand("failed_rel", now, holding_at_spawn=True, expected_holding=False)
    assert pool2.admit(c_stuck)[0]
    _assert_3way_reject(pool2, snap_stuck, "failed_rel")
    assert pool2.stats()["cag_pool_eviction_hist"].get("holding_flipped", 0) >= 1

    # 3. Failed explicit dual-arm planned release True -> True (even without expected_holding=False)
    cfg_da = CAGConfig(enabled=True, depth2_chain_enabled=True, allow_planned_release_handoff=True, ttl_s=30.0, max_obs_age_s=30.0)
    code_rel_da = "robot.gripper('open', arm='left')"
    snap_stuck_da = _mk_snap(now, active_code=code_rel_da, holding=True, arms_holding={"left": True, "right": False})
    pool3 = CandidatePool(cfg_da, _FakeTimeline())
    pool3._authoritative_outcome_owner = _FakeOwner(snap_stuck_da, single_arm=False)
    c_stuck_da = _mk_cand("failed_rel_da", now, holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": False})
    assert pool3.admit(c_stuck_da)[0]
    _assert_3way_reject(pool3, snap_stuck_da, "failed_rel_da")
    assert pool3.stats()["cag_pool_eviction_hist"].get("holding_flipped", 0) >= 1


def test_w87b_depth2_with_real_load_admission_controller_sends_http_quarantines_and_promotes() -> None:
    """CAG : Real `LoadAdmissionController` has NO `try_acquire`/`release` methods;
    Depth-2 MUST NOT fail with AttributeError — it must send HTTP, quarantine, and promote cleanly!"""
    import json
    import httpx
    import numpy as np
    from robodive_v3.admission import LoadAdmissionController
    from robodive_v3.cag_engine import CAGEngine
    from robodive_v3.contingency import extract_structured_actions

    adm = LoadAdmissionController(endpoint_urls=["http://ep0:18500/v1"])
    assert not hasattr(adm, "try_acquire")
    assert not hasattr(adm, "release")

    http_hits = {"n": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        http_hits["n"] += 1
        code = "# TRIGGER: after parent goto\nrobot.goto([0.52, 0.08, 0.18])"
        c1 = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_d2",
                                "type": "function",
                                "function": {"name": "python", "arguments": json.dumps({"code": code})},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        c2 = {
            "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 20},
        }
        body = f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n".encode("utf-8")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        depth2_slots=1,
        single_arm_topology=True,
        ttl_s=30.0,
        max_obs_age_s=30.0,
        depth2_max_ttl_s=30.0,
        depth2_max_drift_m=0.08,
    )
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        admission=adm,
        async_transport=httpx.MockTransport(handler),
    )
    try:
        rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "python",
                    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
                },
            }
        ]
        msgs = [{"role": "user", "content": [{"type": "text", "text": "Task: pick object"}]}]
        parent_code = "robot.goto([0.42, 0.06, 0.24])"
        parent_acts = extract_structured_actions(parent_code)
        t_boot = time.monotonic() + 3.0
        while getattr(eng.scheduler, '_async_client', None) is None and time.monotonic() < t_boot:
            time.sleep(0.01)
        assert getattr(eng.scheduler, '_async_client', None) is not None
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb,
            wrist_rgb=rgb,
            tcp_xyz=(0.30, 0.05, 0.28),
            holding=False,
            is_in_motion=False,
            motion_seq=1,
        )
        snap1 = eng.scheduler.update_conversation_context(
            msgs,
            tools,
            turn_seq=2,
            active_code=parent_code,
            active_actions=parent_acts,
            committed=True,
        )
        assert snap1 is not None
        now = time.monotonic()
        parent_cand = CAGCandidate(
            req_id="cag-parent-real-adm",
            slot_id=0,
            model="sensenova-roborosi-27b",
            endpoint="http://ep0:18500/v1",
            branch_type="live_fresh_fast",
            scenario_label="nominal",
            obs_epoch=snap1.obs_epoch,
            hard_epoch=snap1.hard_epoch,
            motion_seq=snap1.motion_seq,
            turn_seq=snap1.turn_seq,
            spawn_ts=now - 0.4,
            first_tok_ts=now - 0.2,
            done_ts=now - 0.05,
            obs_ts=now - 0.4,
            rgb_ts=now - 0.4,
            expected_tcp=(0.42, 0.06, 0.24),
            tcp_at_spawn=(0.30, 0.05, 0.28),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ready",
            code=parent_code,
            reply=Reply(text=f"```python\n{parent_code}\n```", calls=[], finish_reason="stop", usage={}),
            kind="action",
            actions=parent_acts,
        )
        launched = eng.on_cag_turn_committed(
            parent_cand,
            turn_seq=snap1.turn_seq,
            expected_hard_epoch=snap1.hard_epoch,
            expected_committed_seq=snap1.committed_seq,
        )
        assert launched >= 1

        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and eng.depth2_quarantine_size("cag-parent-real-adm") < 1:
            time.sleep(0.02)
        assert http_hits["n"] >= 1, "Depth-2 MUST send HTTP request with real LoadAdmissionController!"
        assert eng.depth2_quarantine_size("cag-parent-real-adm") >= 1
        assert eng.telemetry()["d2_failed"] == 0

        # Simulate clean physical motion & arrival of parent at planned_end
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb,
            wrist_rgb=rgb,
            tcp_xyz=(0.36, 0.055, 0.26),
            holding=False,
            is_in_motion=True,
            motion_seq=2,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=rgb,
            wrist_rgb=rgb,
            tcp_xyz=(0.421, 0.060, 0.241),
            holding=False,
            is_in_motion=False,
            motion_seq=2,
        )
        eng.scheduler.note_active_motion_seq(2)
        eng.scheduler.record_motion_outcome(
            motion_seq=2,
            duration_s=0.5,
            reached=True,
            blocked=False,
            origin_hard_epoch=snap1.hard_epoch,
        )
        snap_arr = eng.scheduler.latest_snapshot()
        promoted = eng.promote_depth2_if_clean(
            live_snap=snap_arr,
            active_code=parent_code,
            active_actions=parent_acts,
            tool_completion_ok=True,
            executed_parent_req_id="cag-parent-real-adm",
        )
        assert promoted >= 1
        tel = eng.telemetry()
        assert tel["d2_failed"] == 0
        assert tel["d2_promoted"] >= 1
        sel, _ = eng.pool.select_eligible(
            snap_arr,
            active_code=parent_code,
            ik_check_fn=lambda *a, **kw: {"ok": True},
        )
        assert any(c.branch_type == "depth2_chained" for c in sel)
    finally:
        eng.close()


def test_w87b_depth2_still_respects_mock_admission_try_acquire_denial() -> None:
    """Mock admission controllers implementing `try_acquire -> False` MUST still block Depth-2."""
    import httpx
    import numpy as np
    from robodive_v3.cag_engine import CAGEngine
    from robodive_v3.contingency import extract_structured_actions

    class _DenyAdm:
        def __init__(self) -> None:
            self.acq_calls = 0

        def waiting(self, _u: str) -> float:
            return 0.0

        def running(self, _u: str) -> float:
            return 0.0

        def try_acquire(self, _u: str, _role: str) -> bool:
            self.acq_calls += 1
            return False

        def release(self, _u: str, _role: str) -> None:
            pass

    deny_adm = _DenyAdm()
    d2_http_hits = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if b"Depth-2" in req.content or b"QUEUED NEXT ACTION" in req.content or b"planned_end" in req.content:
            d2_http_hits["n"] += 1
        return httpx.Response(500)

    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, depth2_slots=1, single_arm_topology=True)
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        admission=deny_adm,
        async_transport=httpx.MockTransport(handler),
    )
    try:
        rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
        tools = [{"type": "function", "function": {"name": "python", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}}]
        msgs = [{"role": "user", "content": [{"type": "text", "text": "Task: pick"}]}]
        parent_code = "robot.goto([0.42, 0.06, 0.24])"
        parent_acts = extract_structured_actions(parent_code)
        t_boot = time.monotonic() + 3.0
        while getattr(eng.scheduler, '_async_client', None) is None and time.monotonic() < t_boot:
            time.sleep(0.01)
        assert getattr(eng.scheduler, '_async_client', None) is not None
        eng.scheduler.publish_live_obs(primary_rgb=rgb, wrist_rgb=rgb, tcp_xyz=(0.30, 0.05, 0.28), holding=False, is_in_motion=False, motion_seq=1)
        snap1 = eng.scheduler.update_conversation_context(msgs, tools, turn_seq=2, active_code=parent_code, active_actions=parent_acts, committed=True)
        assert snap1 is not None
        now = time.monotonic()
        parent_cand = CAGCandidate(
            req_id="cag-parent-deny-adm",
            slot_id=0,
            model="sensenova-roborosi-27b",
            endpoint="http://ep0:18500/v1",
            branch_type="live_fresh_fast",
            scenario_label="nominal",
            obs_epoch=snap1.obs_epoch,
            hard_epoch=snap1.hard_epoch,
            motion_seq=snap1.motion_seq,
            turn_seq=snap1.turn_seq,
            spawn_ts=now - 0.2,
            first_tok_ts=now - 0.1,
            done_ts=now - 0.05,
            obs_ts=now - 0.2,
            rgb_ts=now - 0.2,
            expected_tcp=(0.42, 0.06, 0.24),
            tcp_at_spawn=(0.30, 0.05, 0.28),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ready",
            code=parent_code,
            reply=Reply(text=f"```python\n{parent_code}\n```", calls=[], finish_reason="stop", usage={}),
            kind="action",
            actions=parent_acts,
        )
        eng.on_cag_turn_committed(
            parent_cand,
            turn_seq=snap1.turn_seq,
            expected_hard_epoch=snap1.hard_epoch,
            expected_committed_seq=snap1.committed_seq,
        )
        dl = time.monotonic() + 3.0
        while time.monotonic() < dl and eng.telemetry()["d2_failed"] < 1:
            time.sleep(0.02)
        tel = eng.telemetry()
        assert tel["d2_spawned"] >= 1
        assert tel["d2_failed"] >= 1
        assert deny_adm.acq_calls >= 1
        assert d2_http_hits["n"] == 0
    finally:
        eng.close()
