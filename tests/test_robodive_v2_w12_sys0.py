"""Wave-12 System-0 L0 Unit, Preemption & Compliance Tests (`w12/sys0-chunk-motion-insert`).

Covers:
1. S0 Native Action Chunking (`ChunkedBridge`, `ChunkPolicyConfig`, `compute_chunk_schedule`,
   `ChunkedDriver`) — `#9` chunk bounds, final ramp/settle/contact/gentle/descent K=1,
   wire-level `deploy.py` loop parity, mid-cruise dynamic preemption, telemetry counters.
2. S1 Adaptive `ik.Speed` (`ROBODIVE_MOTION_PROFILE=v4_adaptive` vs `v2` ablation).
3. S6 `SpiralSearchInsertPrimitive` / `AutoInsertPrimitive` simulated rim-jam recovery,
   `Sys0PreDescendAdapter` `<20ms` CPU wrist refinement & 1-shot safety, `bimanual_fuse`
   AST/runtime `both()` fusion & collision/dependency guards, and `xpl_policy.py` toggles.
4. Compliance gate: `git diff --name-only hexashell/ xpolicylab/` == empty and zero
   task/object/oracle/depth hardcoding in `robodive_v2/sys0/*` and `robodive_v2/eval/xpl_policy.py`.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from hexashell.motion import ik
from hexashell.motion.driver import Driver, EpisodeOver
from hexashell.motion.rig import ROBODOJO
from hexashell.state import parse_obs
from hexashell.xpl.bridge import Bridge

from robodive_v2.eval import xpl_policy
from robodive_v2.sys0.bimanual_fuse import (
    BimanualFuseConfig,
    BimanualFuseCoordinator,
    fuse_bimanual_cell_source,
)
from robodive_v2.sys0.chunked_bridge import (
    HARD_MAX_K_CARRY,
    HARD_MAX_K_EMPTY,
    ChunkPolicyConfig,
    ChunkPreemptedError,
    ChunkedBridge,
    ChunkedDriver,
    compute_chunk_schedule,
    compute_descent_mask,
    install_chunked_driver,
)
from robodive_v2.sys0.compliant_contact import (
    AutoInsertConfig,
    AutoInsertPrimitive,
    SpiralSearchInsertPrimitive,
)
from robodive_v2.sys0.hexashell_bridge import build_robodojo_sys0_engine
from robodive_v2.sys0.live_driver import (
    AdaptiveSpeedController,
    LiveMotionHookConfig,
    Sys0LiveMotionHook,
)
from robodive_v2.sys0.pre_descend import Sys0PreDescendAdapter, Sys0PreDescendConfig


# ---------------------------------------------------------------------------
# Helpers for synthetic RoboDojo observations / mock deploy.py client
# ---------------------------------------------------------------------------
def _make_synthetic_obs(
    left_q: np.ndarray,
    right_q: np.ndarray,
    *,
    left_grip: float = 1.0,
    right_grip: float = 1.0,
    step: int = 0,
    step_limit: int = 400,
) -> Dict[str, Any]:
    from hexashell.motion.chain import arm_chain

    def _ee_pose(arm: str, q: np.ndarray) -> List[float]:
        ch = arm_chain(arm, ROBODOJO)
        T = ch.flange(np.asarray(q, float))
        p = T[:3, 3]
        R = T[:3, :3]
        # Convert rotation matrix to wxyz quaternion
        tr = float(R[0, 0] + R[1, 1] + R[2, 2])
        if tr > 0:
            s = math.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
        return [float(p[0]), float(p[1]), float(p[2]), float(qw), float(qx), float(qy), float(qz)]

    return {
        "state": {
            "left_arm_joint_state": [float(x) for x in left_q],
            "right_arm_joint_state": [float(x) for x in right_q],
            "left_ee_joint_state": [float(left_grip)],
            "right_ee_joint_state": [float(right_grip)],
            "left_ee_pose": _ee_pose("left", left_q),
            "right_ee_pose": _ee_pose("right", right_q),
        },
        "images": {},
        "additional_info": {
            "hexashell": {
                "step": int(step),
                "step_limit": int(step_limit),
                "pictures_behind": 0,
            }
        },
    }


# ---------------------------------------------------------------------------
# 1. S0: Native Action Chunking Tests
# ---------------------------------------------------------------------------
def test_s0_chunk_policy_hard_compliance_clamps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compliance `#9`: K_empty <= 6, K_carry <= 2, tail >= 2, sync_baseline strictly OFF."""
    monkeypatch.setenv("ROBODIVE_ENABLE_ACTION_CHUNKING", "1")
    monkeypatch.setenv("ROBODIVE_CHUNK_K_EMPTY", "99")
    monkeypatch.setenv("ROBODIVE_CHUNK_K_CARRY", "12")
    monkeypatch.setenv("ROBODIVE_CHUNK_TAIL_K1_STEPS", "0")

    pol_v2 = ChunkPolicyConfig.from_env(mode="robodive_v2")
    assert pol_v2.enabled is True
    assert pol_v2.k_empty == HARD_MAX_K_EMPTY == 6
    assert pol_v2.k_carry == HARD_MAX_K_CARRY == 2
    assert pol_v2.tail_k1_steps == 2

    pol_sync = ChunkPolicyConfig.from_env(mode="sync_baseline")
    assert pol_sync.enabled is False
    assert pol_sync.k_empty == 1
    assert pol_sync.k_carry == 1


def test_s0_compute_chunk_schedule_enforces_all_safety_rules() -> None:
    """Verify K_empty, K_carry, final >=2 ramp K=1, descent K=1, settle/contact/gentle K=1."""
    pol = ChunkPolicyConfig(enabled=True, k_empty=5, k_carry=2, tail_k1_steps=2)

    # Empty cruise 12 steps (k_empty=5) -> [5, 5, 1, 1] (last 2 ramp steps forced K=1!)
    sched_empty = compute_chunk_schedule(12, carrying=False, policy=pol)
    assert sum(sched_empty) == 12
    assert sched_empty == [5, 5, 1, 1]
    assert sched_empty[-2:] == [1, 1]

    # Default k_empty=6 eliminates stranded remainder-1 on 8-step moves -> [6, 1, 1] (3 RPCs vs 4!)
    pol6 = ChunkPolicyConfig(enabled=True)
    assert pol6.k_empty == 6
    assert compute_chunk_schedule(8, carrying=False, policy=pol6) == [6, 1, 1]

    # compute_descent_mask: 6-19mm Z jitter on horizontal cruise must NOT trigger all-K=1,
    # while genuine >=20mm descent forces K=1 in final DESCENT_M!
    class _StubChain:
        def grasp_pose(self, q: np.ndarray) -> np.ndarray:
            T = np.eye(4)
            T[2, 3] = float(q[0])
            return T

    chain_stub = _StubChain()
    jitter_qs = [np.array([0.958 - 0.0016 * i]) for i in range(5)]  # 0.958 -> 0.950 (-8mm jitter)
    assert compute_descent_mask(chain_stub, jitter_qs, start_z=0.958, final_z=0.950) == [False] * 5
    real_desc_qs = [np.array([0.95 - 0.025 * i]) for i in range(5)]  # 0.95 -> 0.85 (-10cm descent)
    dm_real = compute_descent_mask(chain_stub, real_desc_qs, start_z=0.95, final_z=0.85)
    assert dm_real[:3] == [False, False, False] and dm_real[4] is True

    # Carrying cruise 9 steps -> [2, 2, 2, 1, 1, 1] (every chunk <= 2, last 2 forced K=1!)
    sched_carry = compute_chunk_schedule(9, carrying=True, policy=pol)
    assert sum(sched_carry) == 9
    assert max(sched_carry) <= 2
    assert sched_carry[-2:] == [1, 1]

    # Contact, settle, disabled -> strictly all K=1; non-contact gentle=True -> K<=2 mid-cruise + K=1 tail/descent (#130)!
    assert compute_chunk_schedule(10, contact=True, policy=pol) == [1] * 10
    assert compute_chunk_schedule(10, contact=True, gentle=True, policy=pol) == [1] * 10
    sched_gentle = compute_chunk_schedule(10, gentle=True, contact=False, policy=pol)
    assert sum(sched_gentle) == 10 and max(sched_gentle) <= 2 and sched_gentle[-2:] == [1, 1]
    assert sched_gentle == [2, 2, 2, 2, 1, 1]
    assert compute_chunk_schedule(10, is_settle=True, policy=pol) == [1] * 10
    assert compute_chunk_schedule(10, policy=ChunkPolicyConfig(enabled=False)) == [1] * 10

    # Final descent mask: steps 7..11 inside DESCENT_M must ALL be K=1 and never crossed by a chunk!
    dmask = [False] * 7 + [True] * 5
    sched_desc = compute_chunk_schedule(12, carrying=False, descent_mask=dmask, policy=pol)
    assert sum(sched_desc) == 12
    assert sched_desc == [5, 2, 1, 1, 1, 1, 1]


def test_s0_chunked_bridge_deploy_loop_and_telemetry() -> None:
    """Simulate unmodified `xpolicylab/HexaShell/deploy.py:87-101` multi-step action loop."""
    pol = ChunkPolicyConfig(enabled=True, k_empty=5, k_carry=2)
    bridge = ChunkedBridge(poll_s=2.0, policy=pol)
    take_actions_log: List[Dict[str, Any]] = []
    get_obs_count = [0]

    def _sim_deploy_loop() -> None:
        step = 0
        # Initial observation before loop
        get_obs_count[0] += 1
        bridge.offer_obs({"step": step})
        while True:
            answer = bridge.next_actions()
            if not answer:
                break
            for action in answer:
                take_actions_log.append(action)
                step += 1
            get_obs_count[0] += 1
            bridge.offer_obs({"step": step})

    th = threading.Thread(target=_sim_deploy_loop, daemon=True)
    th.start()
    try:
        # Wait for first obs
        while bridge.latest()[1] is None:
            time.sleep(0.005)
        # Dispatch chunk of 5, chunk of 5, then 2 K=1 tail steps (= 12 actions in 4 RPCs!)
        seq1, obs1 = bridge.step_chunk([{"a": i} for i in range(5)])
        assert obs1["step"] == 5 and seq1 == 2
        seq2, obs2 = bridge.step_chunk([{"a": i} for i in range(5, 10)])
        assert obs2["step"] == 10 and seq2 == 3
        bridge.act({"a": 10})
        bridge.act({"a": 11})
    finally:
        bridge.finish()
        th.join(timeout=2.0)

    assert len(take_actions_log) == 12
    tel = bridge.telemetry_dict()
    assert tel["take_action_calls"] == 12
    assert tel["chunk_dispatches"] == 4
    assert tel["get_obs_calls"] == 5  # 1 initial + 4 post-chunk obs (saved 8 full renders!)
    assert tel["obs_saved"] == 8
    assert tel["chunk_k_mean"] == pytest.approx(3.0, abs=1e-4)
    assert tel["max_chunk_sent"] == 5


def test_s0_chunked_driver_mid_cruise_dynamic_preemption() -> None:
    """Verify `preempt_event` aborts between chunks cleanly without sending remaining chunks."""
    pol = ChunkPolicyConfig(enabled=True, k_empty=4, k_carry=2)
    bridge = ChunkedBridge(poll_s=2.0, policy=pol)
    q0 = np.zeros(6, dtype=float)
    obs0 = _make_synthetic_obs(q0, q0, step=0)
    first = parse_obs(obs0, 1)

    class _FakeHost:
        def __init__(self) -> None:
            self.snap = first
            self.on_step_calls = 0

        def act(self, action: dict) -> Any:
            seq, obs = bridge.act(action)
            self.snap = parse_obs(obs, seq, previous=self.snap)
            return self.snap

        def on_step(self, seq: int, obs: dict, action: dict) -> None:
            self.on_step_calls += 1

    host = _FakeHost()
    drv = Driver(host, first, speed=ik.SPEEDS["v2"], rig=ROBODOJO)
    preempt_ev = threading.Event()
    cdrv = ChunkedDriver(drv, host, bridge, policy=pol, preempt_event=preempt_ev)

    dispatched_chunks: List[int] = []

    def _sim_client() -> None:
        step = 0
        bridge.offer_obs(obs0)
        while True:
            ans = bridge.next_actions()
            if not ans:
                break
            dispatched_chunks.append(len(ans))
            step += len(ans)
            last_act = ans[-1]
            lq = np.asarray(last_act["left_arm_joint_state"], float)
            rq = np.asarray(last_act["right_arm_joint_state"], float)
            bridge.offer_obs(_make_synthetic_obs(lq, rq, step=step))
            # Fire dynamic preemption immediately after the 1st chunk completes!
            if len(dispatched_chunks) == 1:
                preempt_ev.set()

    th = threading.Thread(target=_sim_client, daemon=True)
    th.start()
    try:
        while bridge.latest()[1] is None:
            time.sleep(0.005)
        steps = [{"left": np.full(6, 0.01 * i)} for i in range(1, 15)]  # 14 steps -> [4, 4, 4, 1, 1]
        res = cdrv.execute_chunked_steps(steps, carrying=False, preserve_tail_k1=True)
    finally:
        bridge.finish()
        th.join(timeout=2.0)

    assert res.preempted is True
    assert res.stop == "preempt"
    assert res.sent == 4  # Stopped right after chunk 1; remaining 10 steps NEVER sent!
    assert dispatched_chunks == [4]
    assert cdrv.total_preempts >= 1


def test_s0_chunked_driver_wait_and_real_driver_wrap() -> None:
    """Verify `install_chunked_driver` wraps `Driver` and chunks `wait(10)` into [5, 5]."""
    pol = ChunkPolicyConfig(enabled=True, k_empty=5, k_carry=2)
    bridge = ChunkedBridge(poll_s=2.0, policy=pol)
    q0 = np.zeros(6, dtype=float)
    obs0 = _make_synthetic_obs(q0, q0, step=0)
    first = parse_obs(obs0, 1)

    class _MiniHost:
        def __init__(self) -> None:
            self.snap = first
            self.bridge = bridge
            self.driver = Driver(self, first, speed=ik.SPEEDS["v2"], rig=ROBODOJO)

        def act(self, action: dict) -> Any:
            seq, obs = bridge.act(action)
            self.snap = parse_obs(obs, seq, previous=self.snap)
            return self.snap

        def on_step(self, seq: int, obs: dict, action: dict) -> None:
            pass

    host = _MiniHost()
    cdrv = install_chunked_driver(host, bridge, policy=pol)
    assert host.driver is cdrv

    chunks_seen: List[int] = []

    def _sim() -> None:
        step = 0
        bridge.offer_obs(obs0)
        while True:
            ans = bridge.next_actions()
            if not ans:
                break
            chunks_seen.append(len(ans))
            step += len(ans)
            bridge.offer_obs(_make_synthetic_obs(q0, q0, step=step))

    th = threading.Thread(target=_sim, daemon=True)
    th.start()
    try:
        while bridge.latest()[1] is None:
            time.sleep(0.005)
        waited = host.driver.wait(10)
    finally:
        bridge.finish()
        th.join(timeout=2.0)

    assert waited == 10
    assert chunks_seen == [5, 5]
    assert bridge.telemetry_dict()["chunk_k_mean"] == pytest.approx(5.0)
    assert bridge.telemetry_dict()["take_action_calls"] == 10


def test_s0_chunked_driver_gripper_close_and_open_release_chunking() -> None:
    """Verify `ChunkedDriver.gripper()` chunks BOTH empty close (K=4) AND carrying open/release + leads (K=2)."""
    pol = ChunkPolicyConfig(enabled=True, k_empty=6, k_carry=2, k_gripper=4)
    bridge = ChunkedBridge(poll_s=2.0, policy=pol)
    q0 = np.zeros(6, dtype=float)
    obs0 = _make_synthetic_obs(q0, q0, left_grip=1.0, step=0)
    first = parse_obs(obs0, 1)

    class _MiniHost:
        def __init__(self) -> None:
            self.snap = first
            self.bridge = bridge
            self.driver = Driver(self, first, speed=ik.SPEEDS["v2"], rig=ROBODOJO)

        def act(self, action: dict) -> Any:
            seq, obs = bridge.act(action)
            self.snap = parse_obs(obs, seq, previous=self.snap)
            return self.snap

        def on_step(self, seq: int, obs: dict, action: dict) -> None:
            pass

    host = _MiniHost()
    cdrv = install_chunked_driver(host, bridge, policy=pol)
    chunks_seen: List[int] = []

    def _sim() -> None:
        step = 0
        lg = 1.0
        bridge.offer_obs(obs0)
        while True:
            ans = bridge.next_actions()
            if not ans:
                break
            chunks_seen.append(len(ans))
            for act in ans:
                step += 1
                goal = float(act["left_ee_joint_state"][0])
                # ARX X5 gripper moves 0.20/step; stops at 0.25 on object when closing
                if goal < lg:
                    lg = max(0.25, lg - 0.20)
                elif goal > lg:
                    lg = min(goal, lg + 0.20)
            bridge.offer_obs(_make_synthetic_obs(q0, q0, left_grip=lg, step=step))

    th = threading.Thread(target=_sim, daemon=True)
    th.start()
    try:
        while bridge.latest()[1] is None:
            time.sleep(0.005)
        # 1) Empty close (1.0 -> 0.0): initial K=4 chunk + K=1 confirmation
        g_close = cdrv.gripper("left", "close")
        assert g_close.holding is True
        assert cdrv.carrying("left") is True
        close_chunks = list(chunks_seen)
        assert close_chunks[0] == 4  # Initial 4-step stroke batched in 1 RPC!

        # 2) Open release while carrying (0.25 -> 1.0): initial K=3 chunk + K=1 confirm + K=2 leads!
        chunks_seen.clear()
        g_open = cdrv.gripper("left", "open")
        assert g_open.opening >= 0.99
        open_chunks = list(chunks_seen)
        assert open_chunks[0] == 3  # Initial release travel batched in 1 RPC!
        assert 2 in open_chunks or sum(open_chunks) <= 7
    finally:
        bridge.finish()
        th.join(timeout=2.0)


def test_s0_chunked_driver_both_dual_gripper_and_mixed_grip_goto() -> None:
    """Verify `ChunkedDriver.both()` chunks dual-gripper close/open AND mixed grip+goto without K=1 fallback."""
    pol = ChunkPolicyConfig(enabled=True, k_empty=6, k_carry=2, k_gripper=4)
    bridge = ChunkedBridge(poll_s=2.0, policy=pol)
    q0 = np.zeros(6, dtype=float)
    obs0 = _make_synthetic_obs(q0, q0, left_grip=1.0, right_grip=1.0, step=0)
    first = parse_obs(obs0, 1)

    class _MiniHost:
        def __init__(self) -> None:
            self.snap = first
            self.bridge = bridge
            self.driver = Driver(self, first, speed=ik.SPEEDS["v2"], rig=ROBODOJO)

        def act(self, action: dict) -> Any:
            seq, obs = bridge.act(action)
            self.snap = parse_obs(obs, seq, previous=self.snap)
            return self.snap

        def on_step(self, seq: int, obs: dict, action: dict) -> None:
            pass

    host = _MiniHost()
    cdrv = install_chunked_driver(host, bridge, policy=pol)
    chunks_seen: List[int] = []

    def _sim() -> None:
        step = 0
        lq = q0.copy()
        rq = q0.copy()
        lg, rg = 1.0, 1.0
        bridge.offer_obs(obs0)
        while True:
            ans = bridge.next_actions()
            if not ans:
                break
            chunks_seen.append(len(ans))
            for act in ans:
                step += 1
                lq = np.asarray(act["left_arm_joint_state"], float)
                rq = np.asarray(act["right_arm_joint_state"], float)
                gl = float(act["left_ee_joint_state"][0])
                gr = float(act["right_ee_joint_state"][0])
                lg = max(0.25, lg - 0.20) if gl < lg else min(gl, lg + 0.20)
                rg = max(0.25, rg - 0.20) if gr < rg else min(gr, rg + 0.20)
            bridge.offer_obs(_make_synthetic_obs(lq, rq, left_grip=lg, right_grip=rg, step=step))

    th = threading.Thread(target=_sim, daemon=True)
    th.start()
    try:
        while bridge.latest()[1] is None:
            time.sleep(0.005)
        # 1) Dual-gripper close: both(left=dict(grip='close'), right=dict(grip='close')) -> K=4 first chunk!
        res_close = cdrv.both({"grip": "close"}, {"grip": "close"})
        assert res_close["left"].holding is True and res_close["right"].holding is True
        assert chunks_seen[0] == 4

        # 2) Dual-gripper open release while carrying -> K=3 first chunk + K=2 leads!
        chunks_seen.clear()
        res_open = cdrv.both({"grip": "open"}, {"grip": "open"})
        assert res_open["left"].opening >= 0.99 and res_open["right"].opening >= 0.99
        assert chunks_seen[0] == 3

        # 3) Mixed grip + goto: left closes while right lifts 14cm -> chunks cleanly (no K=1 Pair fallback!)
        chunks_seen.clear()
        res_mix = cdrv.both({"grip": "close"}, {"by": (0.0, 0.0, 0.14)})
        assert res_mix["left"].holding is True
        assert res_mix["right"].moved is True
        assert any(c >= 2 for c in chunks_seen)
    finally:
        bridge.finish()
        th.join(timeout=2.0)


def test_s0_empty_cruise_fast_settle_boundaries_and_preemption() -> None:
    """#186/#188: verify tail_k1=1 + [q_final, q_final] K=2 ONLY on pure empty non-descending cruise,
    strictly preserving tail_k1>=2 on carrying/descending/contact/gentle + mid-cruise preemption!"""
    pol = ChunkPolicyConfig(enabled=True, k_empty=6, k_carry=2, enable_empty_cruise_fast_settle=True)

    # 1) compute_chunk_schedule boundaries
    assert compute_chunk_schedule(7, carrying=False, empty_cruise_tail1=True, policy=pol) == [6, 1]
    # Carrying / descent / contact / gentle MUST ignore empty_cruise_tail1 and keep tail_k1 >= 2!
    assert compute_chunk_schedule(7, carrying=True, empty_cruise_tail1=True, policy=pol)[-2:] == [1, 1]
    assert compute_chunk_schedule(7, gentle=True, empty_cruise_tail1=True, policy=pol)[-2:] == [1, 1]
    assert compute_chunk_schedule(7, contact=True, empty_cruise_tail1=True, policy=pol) == [1] * 7
    dmask = [False, False, False, False, False, True, True]
    assert compute_chunk_schedule(7, descent_mask=dmask, empty_cruise_tail1=True, policy=pol)[-2:] == [1, 1]

    # 2) ChunkedDriver.execute_chunked_steps fast arrival pair `[q_final, q_final]` + preemption before arrival!
    bridge = ChunkedBridge(poll_s=2.0, policy=pol)
    q0 = np.zeros(6, dtype=float)
    obs0 = _make_synthetic_obs(q0, q0, step=0)
    first = parse_obs(obs0, 1)

    class _MiniHost:
        def __init__(self) -> None:
            self.snap = first
            self.bridge = bridge
            self.driver = Driver(self, first, speed=ik.SPEEDS["v2"], rig=ROBODOJO)

        def act(self, action: dict) -> Any:
            seq, obs = bridge.act(action)
            self.snap = parse_obs(obs, seq, previous=self.snap)
            return self.snap

        def on_step(self, seq: int, obs: dict, action: dict) -> None:
            pass

    host = _MiniHost()
    preempt_ev = threading.Event()
    cdrv = install_chunked_driver(host, bridge, policy=pol, preempt_event=preempt_ev)
    dispatched: List[List[float]] = []
    preempt_after_first = [False]

    def _sim() -> None:
        step = 0
        bridge.offer_obs(obs0)
        while True:
            ans = bridge.next_actions()
            if not ans:
                break
            dispatched.append([a["left_arm_joint_state"][0] for a in ans])
            step += len(ans)
            lq = np.asarray(ans[-1]["left_arm_joint_state"], float)
            rq = np.asarray(ans[-1]["right_arm_joint_state"], float)
            bridge.offer_obs(_make_synthetic_obs(lq, rq, step=step))
            if preempt_after_first[0] and len(dispatched) == 1:
                preempt_ev.set()

    th = threading.Thread(target=_sim, daemon=True)
    th.start()
    try:
        while bridge.latest()[1] is None:
            time.sleep(0.005)
        steps5 = [{"left": np.full(6, 0.01 * i)} for i in range(1, 6)]  # 5 steps

        # A) Pure empty non-descending cruise: 4-step cruise + [q_final, q_final] K=2 = 2 RPCs!
        res_ok = cdrv.execute_chunked_steps(steps5, carrying=False, empty_cruise_fast_settle=True)
        assert res_ok.sent == 5 and res_ok.chunk_sizes == [4, 2]
        assert dispatched == [[0.01, 0.02, 0.03, 0.04], [0.05, 0.05]]

        # B) Carrying cruise MUST NOT use fast arrival -> keeps [2, 1, 1, 1] (tail >= 2)!
        dispatched.clear()
        res_carry = cdrv.execute_chunked_steps(steps5, carrying=True, empty_cruise_fast_settle=True)
        assert res_carry.chunk_sizes == [2, 1, 1, 1]

        # C) Preemption right after cruise chunk aborts cleanly BEFORE sending [q_final, q_final]!
        dispatched.clear()
        preempt_after_first[0] = True
        res_pre = cdrv.execute_chunked_steps(steps5, carrying=False, empty_cruise_fast_settle=True)
        assert res_pre.preempted is True and res_pre.sent == 4
        assert len(dispatched) == 1
    finally:
        bridge.finish()
        th.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 2. S1: Dynamic `ik.Speed` (`v4_adaptive`) Tests
# ---------------------------------------------------------------------------
def test_s1_v4_adaptive_speed_switching_and_bounds() -> None:
    """Verify proprioception-only switching: empty cruise -> v4_empty; carrying/approach/contact/gentle -> v2/v1."""
    ctrl = AdaptiveSpeedController(profile="v4_adaptive")
    assert ctrl.v4_empty_speed.cruise_m == pytest.approx(0.065)
    assert ctrl.v4_empty_speed.joint_cruise == pytest.approx(0.34)
    assert ctrl.v4_empty_speed.ramp_empty == 2
    assert ctrl.v4_empty_speed.cruise_m <= 0.080
    assert ctrl.v4_empty_speed.joint_cruise <= 0.400

    # Empty-hand long cruise -> v4_empty
    sp_empty, tag_empty = ctrl.select_speed(carrying=False, contact=False, gentle=False, dist_m=0.25, dz_m=0.0, horiz_m=0.25)
    assert tag_empty == "v4_empty"
    assert sp_empty.cruise_m == pytest.approx(0.065)

    # Carrying -> strictly v2
    sp_carry, tag_carry = ctrl.select_speed(carrying=True, contact=False, gentle=False, dist_m=0.25, dz_m=0.0, horiz_m=0.25)
    assert tag_carry == "v2_carrying"
    assert sp_carry == ik.SPEEDS["v2"]

    # Final approach (< 6cm) -> strictly v2
    sp_app, tag_app = ctrl.select_speed(carrying=False, contact=False, gentle=False, dist_m=0.04, dz_m=-0.02, horiz_m=0.03)
    assert tag_app == "v2_final_approach"
    assert sp_app == ik.SPEEDS["v2"]

    # Short vertical descent -> strictly v2
    sp_desc, tag_desc = ctrl.select_speed(carrying=False, contact=False, gentle=False, dist_m=0.08, dz_m=-0.08, horiz_m=0.01)
    assert tag_desc == "v2_final_descent"
    assert sp_desc == ik.SPEEDS["v2"]

    # Contact or gentle -> strictly baseline v2 (never downgrade contact=True to v1, #129;
    # upstream Driver.goto:654 itself applies v1 iff gentle=True)
    sp_c, tag_c = ctrl.select_speed(carrying=False, contact=True, gentle=False, dist_m=0.20)
    assert tag_c == "v2_contact_gentle" and sp_c == ik.SPEEDS["v2"]
    sp_g, tag_g = ctrl.select_speed(carrying=False, contact=False, gentle=True, dist_m=0.20)
    assert tag_g == "v2_contact_gentle" and sp_g == ik.SPEEDS["v2"]

    # Ablation toggle: profile="v2" stays strictly at v2 everywhere
    ctrl_v2 = AdaptiveSpeedController(profile="v2")
    sp_ab, _ = ctrl_v2.select_speed(carrying=False, dist_m=0.30, horiz_m=0.30)
    assert sp_ab == ik.SPEEDS["v2"]

    # scoped_speed always restores driver.speed even on exception
    mock_drv = SimpleNamespace(speed=ik.SPEEDS["v2"])
    with pytest.raises(RuntimeError):
        with ctrl.scoped_speed(mock_drv, carrying=False, dist_m=0.25, horiz_m=0.25) as tag:
            assert tag == "v4_empty"
            assert mock_drv.speed.cruise_m == pytest.approx(0.065)
            raise RuntimeError("boom")
    assert mock_drv.speed == ik.SPEEDS["v2"]


# ---------------------------------------------------------------------------
# 3. S6: Auto-Insert Rim-Jam Recovery, Pre-Descend & Bimanual AST Fusion Tests
# ---------------------------------------------------------------------------
def test_s6_auto_insert_simulated_rim_jam_recovery_and_check_lift() -> None:
    """Simulate a chamfer/rim jam (p_cmd - p_actual lag spike) followed by hole yield drop."""
    assert AutoInsertPrimitive is SpiralSearchInsertPrimitive

    start_pose = np.array([0.30, 0.00, 0.15, 0.0, math.pi / 2.0, 0.20], dtype=float)
    prim = SpiralSearchInsertPrimitive(
        start_pose,
        insert_axis=(0.0, 0.0, -1.0),
        config=AutoInsertConfig(search_radius_m=0.050, max_steps=30),  # Verify compliance clamps <=12mm & <=20 steps!
    )
    assert prim.cfg.search_radius_m <= 0.012
    assert prim.cfg.max_steps <= 20

    # Simulated hole is offset by (-4mm, -4mm) in XY at rim height z = 0.150m so multiple
    # alternating micro-twist (+0.04 / -0.04) + spiral steps run before hitting the bore!
    hole_xy = np.array([0.296, -0.004], dtype=float)
    hole_capture_r = 0.0040
    meas = start_pose.copy()
    cmd = start_pose.copy()
    cmd[2] -= 0.006  # Initial 6mm axial lag against chamfer rim

    succeeded = False
    for step_idx in range(20):
        out = prim.step(meas, cmd)
        if out.done:
            assert out.status == "succeeded"
            assert "axial_yield_drop" in out.notes
            # Neutral origin yaw restored on exit!
            assert out.target_tcp_pose[5] == pytest.approx(start_pose[5], abs=1e-6)
            succeeded = True
            break
        cmd = out.target_tcp_pose.copy()
        # Simulate plant: TCP tracks lateral XY & yaw, but Z stays jammed on rim until aligned with hole_xy
        meas[0] = cmd[0]
        meas[1] = cmd[1]
        meas[5] = cmd[5]
        if float(np.linalg.norm(meas[:2] - hole_xy)) <= hole_capture_r:
            # Aligned with bore -> peg drops smoothly to commanded Z (axial lag drops to ~0.3mm!)
            meas[2] = cmd[2] + 0.0003
        else:
            # Still jammed on rim at z = 0.150m
            meas[2] = start_pose[2]

    assert succeeded is True
    assert prim.jam_detected is True
    assert prim.yield_detected is True
    # Alternating micro-twist +/- 0.04 rad/step verified
    assert len(prim.twist_history_rad) >= 2
    assert abs(prim.twist_history_rad[0]) == pytest.approx(0.04)
    assert prim.twist_history_rad[0] == -prim.twist_history_rad[1]
    assert all(r <= 0.012 + 1e-9 for r in prim.spiral_radii_m)

    # Optional 20mm proof check-lift
    lift_pose = prim.check_lift_target(meas)
    assert lift_pose[2] - meas[2] == pytest.approx(0.020, abs=1e-6)
    ok_hold, _ = prim.verify_check_lift(meas, lift_pose, is_holding=True)
    ok_drop, _ = prim.verify_check_lift(meas, lift_pose, is_holding=False)
    assert ok_hold is True
    assert ok_drop is False

    # Pure proprioception joint torque overload guard
    prim_ov = SpiralSearchInsertPrimitive(start_pose)
    out_ov = prim_ov.step(start_pose, cmd, joint_torques=[1.0, 2.0, 25.0, 0.5, 0.5, 0.5])
    assert out_ov.done is True and out_ov.status == "aborted_overload"


def test_s6_live_driver_auto_insert_and_v4_adaptive_hook() -> None:
    """Verify `Sys0LiveMotionHook` triggers S6 Auto-Insert on blocked contact descent and S1 v4_adaptive."""
    engine = build_robodojo_sys0_engine({"left": np.zeros(6, dtype=float), "right": np.zeros(6, dtype=float)})
    hook = Sys0LiveMotionHook(
        engine,
        config=LiveMotionHookConfig(
            benchmark="robodojo",
            motion_profile="v4_adaptive",
            enable_auto_insert=True,
            enable_loaded_lift_soft_breakaway=False,
        ),
    )
    mock_driver = SimpleNamespace(
        speed=ik.SPEEDS["v2"],
        carrying=lambda arm: False,
        rig=SimpleNamespace(table_known=True, table_z=0.05),
    )
    hook.bind_host(SimpleNamespace(driver=mock_driver))

    seen_speeds: List[float] = []
    goto_calls: List[Dict[str, Any]] = []
    lock = threading.Lock()
    holding_flag = [False]

    def _raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "state":
            return SimpleNamespace(
                step=10,
                step_limit=400,
                left=SimpleNamespace(at=(0.20, 0.15, 0.25), angles=(90.0, 0.0, 0.0), holding=holding_flag[0], width_m=0.03),
                right=SimpleNamespace(at=(0.20, -0.15, 0.25), angles=(90.0, 0.0, 0.0), holding=False, width_m=0.0),
            )
        if name == "goto":
            seen_speeds.append(float(mock_driver.speed.cruise_m))
            goto_calls.append({"args": args, "kwargs": dict(kwargs)})
            if kwargs.get("contact") and len(goto_calls) == 2:
                # Simulate initial rim jam on vertical contact descent
                return SimpleNamespace(
                    arm="left", reached=False, moved=True, blocked=True, dropped=False,
                    lag_mm=7.5, err_mm=7.5, steps=5, at=(0.20, 0.15, 0.24), target=(0.20, 0.15, 0.21), notes=[]
                )
            if kwargs.get("contact") and len(goto_calls) >= 4:
                # Second micro-twist step yields smoothly to target Z!
                tgt = args[1]
                return SimpleNamespace(
                    arm="left", reached=True, moved=True, blocked=False, dropped=False,
                    lag_mm=0.4, err_mm=0.4, steps=2, at=tgt, target=tgt, notes=[]
                )
            if kwargs.get("contact"):
                # Still jammed on first micro-twist step
                tgt = args[1]
                return SimpleNamespace(
                    arm="left", reached=False, moved=True, blocked=True, dropped=False,
                    lag_mm=6.5, err_mm=6.5, steps=2, at=(tgt[0], tgt[1], 0.24), target=tgt, notes=[]
                )
            return SimpleNamespace(
                arm="left", reached=True, moved=True, blocked=False, dropped=False,
                lag_mm=0.5, err_mm=0.5, steps=4, at=(0.40, 0.15, 0.25), target=(0.40, 0.15, 0.25), notes=[]
            )
        return None

    wrapped = hook.wrap_dispatch(_raw_dispatch, lock)

    # 1) Empty-hand 20cm horizontal cruise -> uses v4_empty (0.065 m/step) and restores v2!
    wrapped("goto", ("left", (0.40, 0.15, 0.25)), {})
    assert seen_speeds[0] == pytest.approx(0.065)
    assert mock_driver.speed == ik.SPEEDS["v2"]
    assert hook.stats["v4_adaptive_fast_moves"] == 1

    # 2) Carrying + contact=True vertical descent hitting rim jam (7.5mm in [4, 25]mm) -> keeps baseline v2 & recovers via Auto-Insert!
    holding_flag[0] = True
    mock_driver.carrying = lambda arm: arm == "left"
    mv_ins = wrapped("goto", ("left", (0.20, 0.15, 0.21)), {"contact": True})
    assert seen_speeds[1] == pytest.approx(ik.SPEEDS["v2"].cruise_m)
    assert hook.stats["auto_insert_attempts"] == 1
    assert hook.stats["auto_insert_recoveries"] == 1
    assert any("sys0_auto_insert" in str(n) for n in mv_ins.notes)

    # 3) Gross 85mm collision (>25mm upper bound) MUST NOT trigger Auto-Insert (#124/#127)!
    def _gross_collision_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "state":
            return SimpleNamespace(
                step=20,
                step_limit=400,
                left=SimpleNamespace(at=(0.20, 0.15, 0.25), angles=(90.0, 0.0, 0.0), holding=True, width_m=0.03),
                right=SimpleNamespace(at=(0.20, -0.15, 0.25), angles=(90.0, 0.0, 0.0), holding=False, width_m=0.0),
            )
        if name == "goto":
            return SimpleNamespace(
                arm="left", reached=False, moved=True, blocked=True, dropped=False,
                lag_mm=85.0, err_mm=85.0, steps=6, at=(0.20, 0.15, 0.24), target=(0.20, 0.15, 0.21), notes=[]
            )
        return None

    wrapped_gross = hook.wrap_dispatch(_gross_collision_dispatch, lock)
    wrapped_gross("goto", ("left", (0.20, 0.15, 0.21)), {"contact": True})
    assert hook.stats["auto_insert_attempts"] == 1  # Unchanged!


def test_s0_no_quadratic_dry_run_storm_when_upstream_alternatives_present() -> None:
    """#83/#84: 0 dry_run probes when upstream `Driver._refused()` already reported `reachable instead:`."""
    from hexashell.kernel.host import CallFailed

    engine = build_robodojo_sys0_engine({"left": np.zeros(6, dtype=float), "right": np.zeros(6, dtype=float)})
    hook = Sys0LiveMotionHook(engine, config=LiveMotionHookConfig(benchmark="robodojo"))
    dry_run_calls = [0]

    def _raw(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "state":
            return SimpleNamespace(
                step=12,
                step_limit=400,
                left=SimpleNamespace(at=(0.20, 0.15, 0.25), angles=(90.0, 0.0, 0.0), holding=False),
                right=SimpleNamespace(at=(0.20, -0.15, 0.25), angles=(90.0, 0.0, 0.0), holding=False),
            )
        if name == "goto":
            if kwargs.get("dry_run"):
                dry_run_calls[0] += 1
                return SimpleNamespace(reached=False)
            raise CallFailed(
                "NotExecuted",
                "Move right: NOT executed\n  out of the right arm's reach\n"
                "  reachable instead: pitch 45 at the same point; yaw 90 at the same point and pitch",
            )
        return None

    wrapped = hook.wrap_dispatch(_raw, threading.Lock())
    with pytest.raises(CallFailed) as ctx:
        wrapped("goto", ("right", (0.50, -0.40, 0.90)), {"pitch": 90, "yaw": 0})
    assert ctx.value.kind == "NotExecuted"
    assert dry_run_calls[0] == 0
    assert hook.stats["ik_probe_skips_upstream_alts"] == 1


def test_s6_pre_descend_fast_cpu_refinement_and_safety() -> None:
    """Verify `<20ms` CPU wrist visual refinement, 1-shot guard, and carrying/contact safety."""
    adapter = Sys0PreDescendAdapter(Sys0PreDescendConfig(enabled=True))

    # Synthetic top-down wrist camera at (0.30, 0.00, 0.30) looking straight down (-Z in world = +Z in CV cam)
    K = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera CV frame: +X = +X_world, +Y = -Y_world, +Z = -Z_world
    T_world_cam = np.array(
        [
            [1.0, 0.0, 0.0, 0.30],
            [0.0, -1.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.30],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cam = {"K": K, "T_frame_cam": T_world_cam}

    # True object center is at (0.308, 0.000, 0.10) -> 8mm offset from planned (0.300, 0.000, 0.10)
    # At depth z_cam = 0.20m, dx = +0.008m -> u = 80 + 200*(0.008/0.20) = 88, v = 60
    rgb = np.full((120, 160, 3), 220, dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=bool)
    mask[52:69, 80:97] = True  # centered at (u=88, v=60)
    rgb[mask] = (20, 180, 40)

    # Forensic guard (#66/#67): blind LAB fallback (mask_override=None) MUST be refused by default!
    refined_blind, res_blind = adapter.maybe_refine_target(
        "left",
        cur_xyz=(0.30, 0.00, 0.22),
        target_xyz=(0.30, 0.00, 0.10),
        grasp_id="left:g0_blind",
        carrying=False,
        contact=False,
        wrist_rgb=rgb,
        wrist_camera=cam,
        mask_override=None,
    )
    assert res_blind is None and refined_blind == (0.30, 0.00, 0.10)

    refined, res = adapter.maybe_refine_target(
        "left",
        cur_xyz=(0.30, 0.00, 0.22),
        target_xyz=(0.30, 0.00, 0.10),
        grasp_id="left:g1",
        carrying=False,
        contact=False,
        wrist_rgb=rgb,
        wrist_camera=cam,
        mask_override=mask,
    )
    assert res is not None and res.applied is True
    assert res.latency_ms < 20.0
    assert refined[0] == pytest.approx(0.308, abs=0.002)
    assert refined[1] == pytest.approx(0.000, abs=0.002)
    assert refined[2] == pytest.approx(0.100, abs=1e-6)

    # Strictly 1-shot per grasp_id: duplicate call must NOT apply!
    refined2, res2 = adapter.maybe_refine_target(
        "left",
        cur_xyz=(0.30, 0.00, 0.22),
        target_xyz=(0.30, 0.00, 0.10),
        grasp_id="left:g1",
        carrying=False,
        contact=False,
        wrist_rgb=rgb,
        wrist_camera=cam,
        mask_override=mask,
    )
    assert res2 is not None and res2.applied is False
    assert refined2 == (0.30, 0.00, 0.10)

    # Carrying or contact moves are NEVER eligible
    _, res_carry = adapter.maybe_refine_target(
        "left",
        cur_xyz=(0.30, 0.00, 0.22),
        target_xyz=(0.30, 0.00, 0.10),
        grasp_id="left:g2",
        carrying=True,
        wrist_rgb=rgb,
        wrist_camera=cam,
        mask_override=mask,
    )
    assert res_carry is None


def test_s6_bimanual_ast_and_runtime_fusion_safety() -> None:
    """Verify safe AST fusion of independent left/right `goto` into `robot.both()`, rejecting unsafe pairs."""
    cfg = BimanualFuseConfig(enabled=True, two_hands_available=True, min_target_separation_m=0.10)

    # 1) Independent far-apart left + right gotos -> fused!
    src_ok = (
        "robot.goto('left', (0.25, 0.20, 0.22), pitch=90)\n"
        "robot.goto('right', (0.25, -0.20, 0.22), pitch=90)\n"
    )
    r_ok = fuse_bimanual_cell_source(src_ok, config=cfg)
    assert r_ok.changed is True and r_ok.fused_count == 1
    assert "robot.both(" in r_ok.code
    assert "together=False" in r_ok.code

    # 2) Assigned variables preserved accurately (even in right-then-left order)
    src_assign = (
        "mr = robot.goto('right', (0.25, -0.20, 0.22))\n"
        "ml = robot.goto('left', (0.25, 0.20, 0.22))\n"
        "print(ml, mr)\n"
    )
    r_as = fuse_bimanual_cell_source(src_assign, config=cfg)
    assert r_as.changed is True and r_as.fused_count == 1
    assert "ml = _fused_both_0.left" in r_as.code
    assert "mr = _fused_both_0.right" in r_as.code

    # 3) Data dependency -> MUST NOT fuse!
    src_dep = (
        "ml = robot.goto('left', (0.25, 0.20, 0.22))\n"
        "mr = robot.goto('right', ml.at)\n"
    )
    r_dep = fuse_bimanual_cell_source(src_dep, config=cfg)
    assert r_dep.changed is False and "data_dependency" in r_dep.skipped_reasons

    # 4) Colliding static targets (< 10cm apart) -> MUST NOT fuse!
    src_close = (
        "robot.goto('left', (0.25, 0.02, 0.22))\n"
        "robot.goto('right', (0.25, -0.02, 0.22))\n"
    )
    r_close = fuse_bimanual_cell_source(src_close, config=cfg)
    assert r_close.changed is False
    assert any("targets_too_close" in s for s in r_close.skipped_reasons)

    # 5) contact=True or gentle=True or same arm -> MUST NOT fuse!
    for bad_src in (
        "robot.goto('left', (0.25, 0.20, 0.22), contact=True)\nrobot.goto('right', (0.25, -0.20, 0.22))\n",
        "robot.goto('left', (0.25, 0.20, 0.22), gentle=True)\nrobot.goto('right', (0.25, -0.20, 0.22))\n",
        "robot.goto('left', (0.25, 0.20, 0.22))\nrobot.goto('left', (0.25, 0.15, 0.22))\n",
    ):
        rb = fuse_bimanual_cell_source(bad_src, config=cfg)
        assert rb.changed is False

    # 6) Runtime coordinator check
    coord = BimanualFuseCoordinator(cfg)
    kw = coord.build_both_kwargs({"xyz": (0.25, 0.20, 0.22)}, {"xyz": (0.25, -0.20, 0.22)})
    assert kw is not None and kw["together"] is False
    assert coord.build_both_kwargs({"xyz": (0.25, 0.01, 0.22)}, {"xyz": (0.25, -0.01, 0.22)}) is None


def test_xpl_policy_wave12_toggles_and_result_json_telemetry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify `xpl_policy.py` cleanly supports all W12 Sys0 toggles, `two_hands=True`, and `result.json`."""
    monkeypatch.setenv("ROBODIVE_MODE", "robodive_v2")
    monkeypatch.setenv("ROBODIVE_ENABLE_ACTION_CHUNKING", "1")
    monkeypatch.setenv("ROBODIVE_CHUNK_K_EMPTY", "5")
    monkeypatch.setenv("ROBODIVE_CHUNK_K_CARRY", "2")
    monkeypatch.setenv("ROBODIVE_MOTION_PROFILE", "v4_adaptive")
    monkeypatch.setenv("ROBODIVE_ENABLE_AUTO_INSERT", "1")
    monkeypatch.setenv("ROBODIVE_ENABLE_PRE_DESCEND", "1")
    monkeypatch.setenv("ROBODIVE_ENABLE_BIMANUAL_FUSE", "1")
    monkeypatch.setenv("ROBODIVE_TWO_HANDS", "1")

    icfg = xpl_policy.build_robodojo_integrated_config({})
    assert icfg.robodojo_motion_profile == "v4_adaptive"
    assert icfg.enable_pre_descend_refine is True
    assert icfg.effective_robodojo_two_hands() is True

    host_v2 = xpl_policy.RoboDivePolicyHost({"action_type": "joint", "result_dir": str(tmp_path)})
    assert isinstance(host_v2.bridge, ChunkedBridge)
    assert host_v2.bridge.policy.k_empty == 5
    assert host_v2.bridge.policy.k_carry == 2

    # Telemetry persistence into result.json
    res_json = tmp_path / "result.json"
    res_json.write_text(json.dumps({"success": True}), encoding="utf-8")
    toggles = xpl_policy.Sys0Wave12RuntimeToggles.from_cfg({}, mode="robodive_v2", two_hands=True)
    hook = Sys0LiveMotionHook(
        build_robodojo_sys0_engine({"left": np.zeros(6, dtype=float), "right": np.zeros(6, dtype=float)}),
        config=LiveMotionHookConfig(benchmark="robodojo"),
    )
    xpl_policy._persist_sys0_wave12_telemetry(tmp_path, host_v2.bridge, hook, toggles)
    saved = json.loads(res_json.read_text(encoding="utf-8"))
    assert "chunk_k_mean" in saved
    assert "get_obs_calls" in saved
    assert "take_action_calls" in saved
    assert saved["sys0_wave12_switches"]["motion_profile"] == "v4_adaptive"
    assert saved["sys0_wave12_switches"]["enable_auto_insert"] is True
    assert saved["sys0_wave12_switches"]["enable_pre_descend"] is True
    assert saved["sys0_wave12_switches"]["enable_bimanual_fuse"] is True
    assert saved["sys0_wave12_switches"]["two_hands"] is True

    # In sync_baseline, RoboDivePolicyHost MUST stay verbatim K=1 plain Bridge and two_hands=False!
    monkeypatch.setenv("ROBODIVE_MODE", "sync_baseline")
    host_sync = xpl_policy.RoboDivePolicyHost({"action_type": "joint", "result_dir": str(tmp_path)})
    assert type(host_sync.bridge) is Bridge
    icfg_sync = xpl_policy.build_robodojo_integrated_config({})
    assert icfg_sync.effective_robodojo_two_hands() is False
    assert icfg_sync.robodojo_motion_profile is None


# ---------------------------------------------------------------------------
# 4. Compliance Gate Tests (Zero Upstream Diff & Zero Hardcoding)
# ---------------------------------------------------------------------------
def test_compliance_zero_upstream_diff_and_static_scan() -> None:
    """Verify `git diff hexashell/ xpolicylab/` == empty and zero task/object/oracle hardcoding."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    diff_work = subprocess.check_output(
        ["git", "diff", "--name-only", "--", "hexashell/", "xpolicylab/"],
        cwd=repo_root,
        text=True,
    ).strip()
    assert diff_work == "", f"Upstream files modified in working tree: {diff_work}"

    owned_files = [
        repo_root / "robodive_v2/sys0/chunked_bridge.py",
        repo_root / "robodive_v2/sys0/live_driver.py",
        repo_root / "robodive_v2/sys0/compliant_contact.py",
        repo_root / "robodive_v2/sys0/bimanual_fuse.py",
        repo_root / "robodive_v2/sys0/pre_descend.py",
        repo_root / "robodive_v2/eval/xpl_policy.py",
    ]
    bad_tasks = re.compile(
        r"\b(insert_tubes|insert_key|plug_in_charger|fasten_screws|press_by_number|"
        r"stack_blocks|organize_table|arrange_largest|fill_egg_holder|open_drawer|"
        r"close_drawer|sort_blocks|fold_cloth|screwdriver|charger|egg_holder)\b",
        re.I,
    )
    bad_persist = re.compile(r"\b(pickle|sqlite3|shelve|memory_bank|skill_bank)\b|skills\s*=\s*True")
    bad_oracle = re.compile(r"\b(get_contact_forces|get_world_pose|check_success|is_success|use_depth\s*=\s*True)\b")
    errs: List[str] = []
    for fpath in owned_files:
        for lineno, line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), 1):
            for tag, rx in (("TASK_HARDCODE", bad_tasks), ("PERSIST", bad_persist), ("ORACLE", bad_oracle)):
                if rx.search(line):
                    errs.append(f"[{tag}] {fpath.name}:{lineno}: {line.strip()[:100]}")
    assert errs == [], "Compliance violations:\n" + "\n".join(errs)


def test_w12_4_low_altitude_zsafe_gating_speed_and_chunking():
    """Verify `#238/#240` physical `z_safe = table_z + 0.13m` gating on S1 speed & S0 chunking."""
    import types
    import numpy as np
    from hexashell.motion import ik
    from robodive_v2.sys0.chunked_bridge import (
        ChunkPolicyConfig,
        ChunkedBridge,
        ChunkedDriver,
        compute_chunk_schedule,
        compute_descent_mask,
        compute_low_altitude_mask,
        driver_safe_z,
    )
    from robodive_v2.sys0.live_driver import AdaptiveSpeedController

    # 1. Static physical table_z threshold (no task/object oracle)
    drv_known = types.SimpleNamespace(rig=types.SimpleNamespace(table_known=True, table_z=0.768))
    drv_unknown = types.SimpleNamespace(rig=types.SimpleNamespace(table_known=False, table_z=None))
    assert abs(driver_safe_z(drv_known) - 0.898) < 1e-6
    assert abs(driver_safe_z(drv_unknown) - 0.90) < 1e-6

    # 2. AdaptiveSpeedController: v4_empty ONLY in high-altitude free space (start_z & final_z >= z_safe)
    ctrl = AdaptiveSpeedController(profile="v4_adaptive")
    spd_hi, tag_hi = ctrl.select_speed(
        carrying=False, contact=False, gentle=False, dist_m=0.20, dz_m=0.0, horiz_m=0.20,
        start_z=0.92, final_z=0.92, z_safe=0.898,
    )
    assert tag_hi == "v4_empty"
    assert spd_hi is ctrl.v4_empty_speed

    # Low-altitude horizontal sweep -> forced baseline v2
    spd_lo, tag_lo = ctrl.select_speed(
        carrying=False, contact=False, gentle=False, dist_m=0.20, dz_m=0.0, horiz_m=0.20,
        start_z=0.82, final_z=0.82, z_safe=0.898,
    )
    assert tag_lo == "v2_low_altitude"
    assert spd_lo is ik.SPEEDS["v2"]

    # Plunge from high (0.92) into low clutter (0.785) -> forced baseline v2
    spd_plunge, tag_plunge = ctrl.select_speed(
        carrying=False, contact=False, gentle=False, dist_m=0.14, dz_m=-0.135, horiz_m=0.02,
        start_z=0.92, final_z=0.785, z_safe=0.898,
    )
    assert tag_plunge == "v2_low_altitude"
    assert spd_plunge is ik.SPEEDS["v2"]

    # 3. compute_descent_mask with z_safe marks ALL descending waypoints below z_safe as K=1
    class _FakeChain:
        def grasp_pose(self, q):
            T = np.eye(4)
            T[2, 3] = float(q[0])
            return T

    chain = _FakeChain()
    plunge_qs = [np.array([z]) for z in (0.91, 0.88, 0.85, 0.82, 0.785)]
    dmask = compute_descent_mask(chain, plunge_qs, start_z=0.92, final_z=0.785, z_safe=0.898)
    assert dmask == [False, True, True, True, True]
    lmask = compute_low_altitude_mask(chain, plunge_qs, z_safe=0.898)
    assert lmask == [False, True, True, True, True]

    # 4. compute_chunk_schedule: low-altitude empty non-descending capped K<=2, no tail1, no boundary merge
    pol = ChunkPolicyConfig(enabled=True, k_empty=6, k_carry=2, k_gentle=2, enable_empty_cruise_fast_settle=True)
    sched_lo = compute_chunk_schedule(
        6, carrying=False, contact=False, gentle=False,
        low_altitude_mask=[True] * 6, policy=pol, preserve_tail_k1=True, empty_cruise_tail1=True,
    )
    assert sched_lo == [2, 2, 1, 1]

    # High->low transition never merges across boundary
    sched_cross = compute_chunk_schedule(
        6, carrying=False, contact=False, gentle=False,
        low_altitude_mask=[False, False, True, True, True, True],
        policy=pol, preserve_tail_k1=True, empty_cruise_tail1=True,
    )
    assert sched_cross == [2, 2, 1, 1]

    # Low-altitude gentle=True -> strictly K=1; high-altitude gentle=True -> K<=2 mid-cruise
    sched_gentle_lo = compute_chunk_schedule(
        6, carrying=True, contact=False, gentle=True,
        low_altitude_mask=[True] * 6, policy=pol, preserve_tail_k1=True,
    )
    assert sched_gentle_lo == [1, 1, 1, 1, 1, 1]

    sched_gentle_hi = compute_chunk_schedule(
        6, carrying=True, contact=False, gentle=True,
        low_altitude_mask=[False] * 6, policy=pol, preserve_tail_k1=True,
    )
    assert sched_gentle_hi == [2, 2, 1, 1]

    # 5. execute_chunked_steps disables empty_cruise_fast_settle whenever low_altitude_mask has True
    sent_chunks: list[list] = []

    class _DummyBridge:
        pass

    class _DummyDriver:
        def __init__(self):
            self.actions = 0
            self.rig = types.SimpleNamespace(table_known=True, table_z=0.768)

    cdrv = ChunkedDriver(_DummyDriver(), types.SimpleNamespace(), _DummyBridge(), policy=pol)
    cdrv.transmit_chunk = lambda chunk, preempt_event=None: (sent_chunks.append(list(chunk)), None)[1]
    steps5 = [{"left": np.array([float(i)])} for i in range(5)]

    res_lo = cdrv.execute_chunked_steps(
        steps5, carrying=False, contact=False, gentle=False,
        low_altitude_mask=[True] * 5, preserve_tail_k1=True, empty_cruise_fast_settle=True,
    )
    assert res_lo.chunk_sizes == [2, 1, 1, 1]
    assert sum(len(c) for c in sent_chunks) == 5  # no duplicated q_final

    sent_chunks.clear()
    res_hi = cdrv.execute_chunked_steps(
        steps5, carrying=False, contact=False, gentle=False,
        low_altitude_mask=[False] * 5, preserve_tail_k1=True, empty_cruise_fast_settle=True,
    )
    assert res_hi.chunk_sizes == [4, 2]
    assert sum(len(c) for c in sent_chunks) == 6  # [q_final, q_final] K=2 hold in high free space


def test_w12_4_auto_insert_default_off_and_physics_step_cap():
    """Verify `#238/#240`: AutoInsert default OFF, rejects dropped=True, and caps physics steps <= 12."""
    import threading
    import types
    import numpy as np
    from robodive_v2.eval.xpl_policy import Sys0Wave12RuntimeToggles
    from robodive_v2.sys0.live_driver import LiveMotionHookConfig, Sys0LiveMotionHook

    assert LiveMotionHookConfig().enable_auto_insert is False
    assert Sys0Wave12RuntimeToggles.from_cfg({}, mode="robodive_v2").enable_auto_insert is False

    # Even when explicitly enabled, physics step budget stops spiral before burning 90 steps!
    engine = build_robodojo_sys0_engine({"left": np.zeros(6, dtype=float), "right": np.zeros(6, dtype=float)})
    cfg = LiveMotionHookConfig(
        benchmark="robodojo",
        enable_auto_insert=True,
        auto_insert_max_steps=10,
        auto_insert_max_total_physics_steps=12,
    )
    ctrl = Sys0LiveMotionHook(engine, config=cfg)
    calls = []

    def _fake_dispatch(op, args, kwargs):
        calls.append((op, args, kwargs))
        # Simulate Xylophone blocked contact move taking 9 physics steps each (1 planned + 8 settle)
        return types.SimpleNamespace(
            ok=False, blocked=True, dropped=False, steps=9, lag_mm=10.0,
            at=(-0.13, -0.09, 0.80), notes=[],
        )

    init_mv = types.SimpleNamespace(
        ok=False, blocked=True, dropped=False, steps=11, lag_mm=6.5,
        at=(-0.13, -0.09, 0.801), notes=[],
    )
    out_mv = ctrl._run_auto_insert_recovery(
        _fake_dispatch,
        threading.Lock(),
        arm="left",
        move_obj=init_mv,
        target_xyz=np.array([-0.13, -0.09, 0.795]),
        base_kwargs={"contact": True, "yaw": -28.0},
        cur_angles_deg=(75.0, -28.0, 0.0),
    )
    # 2 calls * 9 steps = 18 >= 12 -> MUST stop at 2 calls instead of burning 10 * 9 = 90 steps!
    assert len(calls) <= 2
    assert out_mv.steps <= 11 + 18

    # Also stops immediately after 1 step if dropped=True occurs during recovery
    calls_drop = []

    def _drop_dispatch(op, args, kwargs):
        calls_drop.append(1)
        return types.SimpleNamespace(
            ok=False, blocked=True, dropped=True, steps=4, lag_mm=12.0,
            at=(-0.13, -0.09, 0.80), notes=[],
        )

    ctrl._run_auto_insert_recovery(
        _drop_dispatch,
        threading.Lock(),
        arm="left",
        move_obj=init_mv,
        target_xyz=np.array([-0.13, -0.09, 0.795]),
        base_kwargs={"contact": True, "yaw": -28.0},
        cur_angles_deg=(75.0, -28.0, 0.0),
    )
    assert len(calls_drop) == 1
