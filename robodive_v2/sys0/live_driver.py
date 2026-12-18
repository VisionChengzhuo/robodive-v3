"""Zero-invasion live HexaShell dispatch hook for RoboDive v2 System-0.

Bridges `Sys0ControlEngine` + `PureRGBMotionMonitor` directly into live HexaShell
`session.dispatch(...)` calls in `robodive_v2` mode (never touched in `sync_baseline`):

1. **Segmented Preemptible `goto`** (LIBERO-Pro 2.0 Dynamic & RoboDojo):
   Splits long-range (`>= 10cm`), non-contact, non-gentle `async_cruise` `goto` moves into
   bounded smooth segments (~8cm each). Between segments (zero sim pause, zero cloud wait),
   polls pure-RGB camera frames (`image(...)` + `state()`, NEVER `depth()`), routes them
   through `FrameValidityGate` -> `PureRGBMotionMonitor` -> `Sys0ControlEngine.request_preempt`:
   - Small/medium target displacement (`2.5–12cm`, `D01`): hot-swaps remaining segment target
     mid-flight inside the SAME `goto()` call!
   - Large displacement (`>= 12cm`), sudden obstacle (`D05`), or carry drop (`D18`): aborts
     remaining blind segments immediately, saving 15–40 wasted steps and returning fresh pose
     notes for immediate System-2 replanning.
2. **Pre-Close / Pre-Open Commit-Time Gate & D17 Grasp-Failure Backoff** on `gripper(...)`:
   Polls one fresh pure-RGB frame right before locking into `commit_lock`, and mitigates
   consecutive D17 forced grasp-failure windows via bounded object-agnostic backoff.
3. **RoboDojo Real `X5A.urdf` `both()` K=4 Collision Recovery & Per-Arm Fault Isolation**:
   If native straight-line `both()` refuses due to inter-arm proximity (`< 8cm`), automatically
   computes a `K=4` collision-free homotopy midpoint pair via `Sys0ControlEngine.both(...)` and
   executes it transparently; isolates single-arm faults with atomic gripper rollback.
"""

from __future__ import annotations

import math
import re
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace as dataclass_replace
import os
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .bimanual_fuse import BimanualFuseConfig, BimanualFuseCoordinator
from .compliant_contact import AutoInsertConfig, SpiralSearchInsertPrimitive
from .contracts import PreemptReceipt, PreemptSignal
from .engine import Sys0ControlEngine
from .otg import euler_xyz_to_mat, mat_to_euler_xyz, prune_backward_waypoints
from .pre_descend import Sys0PreDescendAdapter, Sys0PreDescendConfig


# ---------------------------------------------------------------------------
# S1: Adaptive Proprioceptive `ik.Speed` Controller (`ROBODIVE_MOTION_PROFILE=v4_adaptive`)
# ---------------------------------------------------------------------------
#: Hard physical/sim limits for ARX X5 empty-hand cruise (S1 compliance `#9`).
V4_EMPTY_MAX_CRUISE_M = 0.080
V4_EMPTY_MAX_JOINT_CRUISE = 0.400


def build_v4_empty_speed(
    *,
    cruise_m: float = 0.065,
    cruise_rad: float = math.radians(16.0),
    joint_cruise: float = 0.34,
    ramp_empty: int = 2,
) -> Any:
    """Build physically bounded `ik.Speed` for empty-hand free-space cruise (`v4_adaptive`)."""
    from hexashell.motion import ik

    cm = max(0.040, min(V4_EMPTY_MAX_CRUISE_M, float(cruise_m)))
    cr = max(math.radians(12.0), min(math.radians(22.0), float(cruise_rad)))
    jc = max(0.220, min(V4_EMPTY_MAX_JOINT_CRUISE, float(joint_cruise)))
    re_steps = max(1, min(2, int(ramp_empty)))
    return ik.Speed(
        line_m=ik.LINE_STEP_M,
        line_rad=ik.LINE_STEP_RAD,
        cruise_m=cm,
        cruise_rad=cr,
        joint=0.15,
        joint_cruise=jc,
        ramp=2,
        fine_m=0.01,
        fine_rad=math.radians(4.0),
        ramp_empty=re_steps,
    )


class AdaptiveSpeedController:
    """100% object/task-agnostic proprioceptive `ik.Speed` selector (`v2` vs `v4_adaptive`).

    Compliance `#9` §7 S1 guarantees:
    - Switches strictly on generic robot state (`carrying`, `contact`, `gentle`, final approach
      distance, vertical final descent, gripper close) within ARX X5 actuator/sim limits.
    - Loaded/carrying, final approach, final descent, `contact=True`, `gentle=True` ALWAYS
      stay at baseline `v2` (NEVER downgrade `contact=True` below baseline `v2`; upstream
      `Driver.goto:654` itself applies `v1` strictly when `gentle=True`).
    - Restores previous `driver.speed` cleanly in `finally`.
    """

    def __init__(
        self,
        profile: str = "v2",
        *,
        cruise_m: float = 0.065,
        joint_cruise: float = 0.34,
        ramp_empty: int = 2,
        final_approach_m: float = 0.06,
    ) -> None:
        self.profile = str(profile or "v2").strip().lower()
        self.final_approach_m = max(0.03, float(final_approach_m))
        self.v4_empty_speed = build_v4_empty_speed(
            cruise_m=cruise_m,
            joint_cruise=joint_cruise,
            ramp_empty=ramp_empty,
        )
        self.fast_moves: int = 0
        self.v2_moves: int = 0
        self.v1_moves: int = 0

    def reset_episode(self) -> None:
        self.fast_moves = 0
        self.v2_moves = 0
        self.v1_moves = 0

    def select_speed(
        self,
        *,
        carrying: bool = False,
        contact: bool = False,
        gentle: bool = False,
        dist_m: Optional[float] = None,
        dz_m: Optional[float] = None,
        horiz_m: Optional[float] = None,
        closing_grip: bool = False,
        start_z: Optional[float] = None,
        final_z: Optional[float] = None,
        z_safe: Optional[float] = None,
    ) -> Tuple[Any, str]:
        from hexashell.motion import ik

        if self.profile != "v4_adaptive":
            name = self.profile if self.profile in ik.SPEEDS else "v2"
            return ik.SPEEDS[name], f"static_{name}"

        if gentle or contact:
            # Parity with baseline `motion="v2"` (`#129`): never downgrade `contact=True` to `v1`
            # (2x more steps!); upstream `Driver.goto:654` already applies `v1` iff `gentle=True`.
            return ik.SPEEDS["v2"], "v2_contact_gentle"
        if carrying or closing_grip:
            return ik.SPEEDS["v2"], "v2_carrying"
        # `#238/#240` physical altitude zone: `v4_empty` ONLY in high-altitude free space
        # (`start_z >= z_safe` AND `final_z >= z_safe`); low-altitude or descending moves stay `v2`.
        if z_safe is not None:
            zs = float(z_safe)
            if (start_z is not None and float(start_z) < zs) or (
                final_z is not None and float(final_z) < zs
            ):
                return ik.SPEEDS["v2"], "v2_low_altitude"
        if dist_m is not None and float(dist_m) < self.final_approach_m:
            return ik.SPEEDS["v2"], "v2_final_approach"
        # Any significant downward descent stays at safe v2
        if dz_m is not None and float(dz_m) <= -0.020:
            return ik.SPEEDS["v2"], "v2_final_descent"
        if (
            dz_m is not None
            and float(dz_m) < -0.010
            and horiz_m is not None
            and float(horiz_m) < 0.040
            and (dist_m is None or float(dist_m) < 0.120)
        ):
            return ik.SPEEDS["v2"], "v2_final_descent"
        return self.v4_empty_speed, "v4_empty"

    @contextmanager
    def scoped_speed(
        self,
        driver: Any,
        *,
        carrying: bool = False,
        contact: bool = False,
        gentle: bool = False,
        dist_m: Optional[float] = None,
        dz_m: Optional[float] = None,
        horiz_m: Optional[float] = None,
        closing_grip: bool = False,
        start_z: Optional[float] = None,
        final_z: Optional[float] = None,
        z_safe: Optional[float] = None,
    ) -> Iterator[str]:
        if driver is None or self.profile != "v4_adaptive" or not hasattr(driver, "speed"):
            yield self.profile
            return
        chosen, tag = self.select_speed(
            carrying=carrying,
            contact=contact,
            gentle=gentle,
            dist_m=dist_m,
            dz_m=dz_m,
            horiz_m=horiz_m,
            closing_grip=closing_grip,
            start_z=start_z,
            final_z=final_z,
            z_safe=z_safe,
        )
        if tag == "v4_empty":
            self.fast_moves += 1
        elif tag.startswith("v1"):
            self.v1_moves += 1
        else:
            self.v2_moves += 1
        prev = driver.speed
        driver.speed = chosen
        try:
            yield tag
        finally:
            driver.speed = prev

    def telemetry_dict(self) -> Dict[str, Any]:
        return {
            "motion_profile": self.profile,
            "v4_adaptive_fast_moves": int(self.fast_moves),
            "v4_adaptive_v2_moves": int(self.v2_moves),
            "v4_adaptive_v1_moves": int(self.v1_moves),
        }


@dataclass(frozen=True)
class LiveMotionHookConfig:
    """Configuration for `Sys0LiveMotionHook` (100% object-agnostic, benchmark-general)."""

    benchmark: str = "liberopro2"  # "liberopro2" | "robodojo"
    # Opt-in mid-motion goto splitting (default False: 31-ep LIBERO-Pro 2.0 telemetry showed
    # 55 splits -> 0 midmotion swaps/aborts while adding ~12 settle steps per split; real D01
    # shifts are caught with 0 static step tax via post-goto on_after_dispatch + Pre-Close chase).
    enable_segmented_preempt: bool = False
    enable_pre_commit_gate: bool = True
    enable_pre_commit_chase: bool = True
    # Wave-8 opt-in Pre-Open chase/gate for carry-phase receptacle shift (D02) when paired with
    # Sam3TrackerBase carry-receptacle tracking (strictly default False; empty-hand opens never gated).
    enable_pre_open_chase: bool = False
    # Wave-9/10 Codex P0-2 / P0-C fail-closed receipt provenance binding: reject receipts missing
    # episode_uid, arm, grasp_rev, anchor_id, goal_rev, obs_step, future step/generation, or stale age.
    require_strict_receipt_binding: bool = True
    max_receipt_age_steps: int = 32
    # Wave-10 Dynamic #3: suspicious nearly-full-open holding grasp verification threshold (m).
    suspicious_wide_grasp_width_m: float = 0.072
    # Wave-10 RoboDojo micro-step contact stall detector (catches 20x9=180 step micro-move loops).
    micro_stall_min_steps: int = 6
    micro_stall_max_disp_m: float = 0.012
    micro_stall_warn_streak: int = 3
    micro_stall_abort_streak: int = 4
    enable_d17_grasp_backoff: bool = True
    enable_bimanual_k4_recovery: bool = True
    # Wave-3 v1-proven object-agnostic guards (directly targeting 8/11 sync48 failures):
    enable_corridor_obstruction_guard: bool = True  # T4j: repeated blocked/short corridor note (>=2 in 5cm XY)
    enable_loaded_lift_soft_breakaway: bool = True  # T5o: softer speed on pure vertical post-grasp lift
    # Wave-5 zero-step IK unreachable nearby pitch/z hint (prevents NotExecuted -> home() 123-step burns)
    enable_ik_unreachable_hint: bool = True
    # Wave-5 <1ms cached-support Release Floor guard (opt-in default False: multi-level scenes with
    # elevated drawers/shelves/racks can match lower table objects in 12cm XY radius and falsely block
    # legitimate high releases).
    enable_release_floor_guard: bool = False
    release_floor_max_height_m: float = 0.18
    # Wave-6 P0-3 & P1-1: per-episode rejected pose memory + digit-normalized Blocked-Inventory +
    # read-only wrist headroom advisory (<0.65 rad) & empty-hand Rz(pi) yaw+/-180 zero-step probe.
    enable_blocked_inventory: bool = True
    blocked_inventory_max_buckets: int = 6
    blocked_inventory_pos_bucket_m: float = 0.02
    blocked_inventory_ang_bucket_rad: float = 0.10
    enable_wrist_headroom_hint: bool = True
    wrist_headroom_warn_rad: float = 0.65
    # Wave-7: empty-hand NotExecuted same-turn yaw+/-180 auto-retry, BiKC 35% time-phase stagger
    # before sequential fallback, ReKep dropped path-invariant abort, and RoboLive altitude-hold air re-align.
    enable_empty_yaw_flip_retry: bool = True
    enable_bimanual_stagger_recovery: bool = True
    bimanual_stagger_frac: float = 0.35
    enable_rekep_drop_invariant_abort: bool = True
    # Wave-9d (ER-34): P0-A drop abort applies ONLY to solid-object grasps (>= 1.2 cm initial finger gap).
    # Thin-walled/rim grasps (< 1.2 cm) frequently emit false "fingers closed fully: slipped out" notes
    # in armhost.py while remaining securely pinched and MUST NOT force-abort the cell.
    rekep_drop_min_grasp_width_m: float = 0.012
    enable_air_realign_hotswap: bool = True
    # Wave-9d (ER-34): permanently default False (empirical L3 339 showed 16/17 = 94.1% mortality and
    # s153 8/8 = 100% mortality from mid-turn +7.5cm hijack burning ~50 steps and hitting BLOCKED).
    enable_low_wrist_reorient_clearance: bool = False
    low_wrist_max_z_m: float = 0.24
    low_wrist_max_cur_pitch_deg: float = 55.0
    low_wrist_min_horiz_m: float = 0.06
    low_wrist_min_dpitch_deg: float = 30.0
    low_wrist_min_droll_deg: float = 40.0
    low_wrist_lift_dz_m: float = 0.075
    low_wrist_distal_r_xy_m: float = 0.74
    low_wrist_distal_z_cap_m: float = 0.22
    # Wave-7b/7c pure-FK compliant horizontal pull speed cap: on tight step-budget episodes (<=350),
    # only activate reactive 0.09 m/s pull slowdown after a tilted-holding move is actually obstructed
    # (saves 25-35 steps on clean first-try pulls while preserving resistance fallback).
    enable_compliant_pull_ramp: bool = True
    compliant_pull_speed_mps: float = 0.09
    compliant_pull_reactive_only_step_limit: int = 350
    # Wave-7c/7e pure-geometry overhead overhang detector (opt-in default False: empirical Galbot w7d
    # 48-ep A/B showed prescriptive pitch 0-25 deg directives misfired on 8 non-overhang tabletop
    # grasps under D01/D07/D10/D16/D17, causing 5/6 Dynamic losses vs w7b +4.17pp / 2.07x).
    enable_overhead_blocked_guard: bool = False
    # Skip LIBERO 0.14 m/s loaded-lift slowdown when episode step_limit <= 350 (tight step budget).
    loaded_lift_min_step_limit_libero: int = 351
    corridor_cluster_xy_m: float = 0.05
    corridor_min_repeats: int = 2
    loaded_lift_speed_mps: float = 0.14
    loaded_lift_min_dz_m: float = 0.025
    loaded_lift_max_dz_m: float = 0.14
    loaded_lift_max_horiz_m: float = 0.04
    # Only segment very long horizontal async_cruise traverses >= 22cm (max 2 segments = at most 1
    # midpoint settle stop!) so normal 10–21cm moves and vertical descents incur ZERO extra step tax!
    segment_min_trigger_m: float = 0.22
    segment_min_horiz_m: float = 0.035
    segment_length_m: float = 0.14
    max_segments: int = 2
    # Vertical clearance lift during one-shot pre-close/pre-open chase (m)
    chase_clearance_lift_m: float = 0.05
    chase_min_disp_m: float = 0.025
    chase_max_disp_m: float = 0.12
    # Cameras polled for pure-RGB mid-motion monitoring (never depth!)
    monitor_cams_liberopro2: Tuple[str, ...] = ("agentview",)
    monitor_cams_robodojo: Tuple[str, ...] = ("head",)
    # Wave-12 S1/S6 toggles (all object/task-agnostic, cleanly ablatable)
    motion_profile: str = "v2"  # "v1" | "v2" | "v3" | "v4_adaptive"
    enable_auto_insert: bool = False  # ROBODIVE_ENABLE_AUTO_INSERT=1 (default OFF per `#238/#240`)
    auto_insert_min_lag_mm: float = 4.0
    auto_insert_max_lag_mm: float = 25.0  # Reject gross 50-90mm arm collisions (`#124/#127`)
    auto_insert_max_steps: int = 10
    auto_insert_max_total_physics_steps: int = 12  # Hard physics step cap (`#238/#240`, never burn 90 steps!)
    auto_insert_search_radius_m: float = 0.010
    auto_insert_enable_check_lift: bool = True
    enable_pre_descend: bool = False  # ROBODIVE_ENABLE_PRE_DESCEND=1
    enable_bimanual_fuse: bool = False  # ROBODIVE_ENABLE_BIMANUAL_FUSE=1


class RepeatedCorridorObstructionTracker:
    """T4j object-agnostic repeated collision/short-stop corridor tracker (0ms on healthy moves).

    Detects when an arm repeatedly hits `blocked` or `short of target` (>=12mm residual) within
    the same 5cm XY corridor and emits a pure-geometry retraction/clearance note to break
    repeated stall loops without any task or object hardcoding. Cleared every episode.
    """

    def __init__(self, *, cluster_xy_m: float = 0.05, min_repeats: int = 2) -> None:
        self.cluster_xy_m = float(cluster_xy_m)
        self.min_repeats = max(2, int(min_repeats))
        self._hits_by_arm: Dict[str, List[Tuple[float, float, float]]] = {}

    def reset(self) -> None:
        self._hits_by_arm.clear()

    def observe_move(
        self,
        arm: str,
        move_obj: Any,
        *,
        target_xyz: Optional[Sequence[float]] = None,
    ) -> Optional[str]:
        if move_obj is None:
            return None
        blocked = bool(getattr(move_obj, "blocked", False))
        reached = getattr(move_obj, "reached", True)
        err_mm = float(getattr(move_obj, "err_mm", 0.0) or 0.0)
        lag_mm = float(getattr(move_obj, "lag_mm", 0.0) or 0.0)
        is_obstructed = blocked or (reached is False and max(err_mm, lag_mm) >= 10.0)
        if not is_obstructed:
            return None

        tgt = target_xyz if target_xyz is not None else getattr(move_obj, "target", None)
        at = getattr(move_obj, "at", None)
        ref = tgt if (tgt is not None and len(tgt) >= 3) else at
        if ref is None or len(ref) < 3:
            return None
        rx, ry, rz = float(ref[0]), float(ref[1]), float(ref[2])
        if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)):
            return None

        hist = self._hits_by_arm.setdefault(str(arm), [])
        hist.append((rx, ry, rz))
        near = [h for h in hist if math.hypot(h[0] - rx, h[1] - ry) <= self.cluster_xy_m]
        if len(near) < self.min_repeats:
            return None
        at_z = float(at[2]) if (at is not None and len(at) >= 3) else rz
        return (
            f"[sys0_corridor_guard] repeated obstruction (N={len(near)}) within "
            f"{self.cluster_xy_m*100:.0f}cm XY of ({rx:.3f}, {ry:.3f}) (stopped near z={at_z:.3f}): "
            "do not repeat the same straight-line approach; back out along the blocked axis and "
            "adjust approach height (+4-6cm or clear vertical offset) or lateral entry angle before retrying."
        )


_NUM_TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?")
_WS_RE = re.compile(r"\s+")


class BlockedInventoryTracker:
    """Wave-6 P0-3 consolidated per-episode failure deduplicator & rejected pose memory (<1ms).

    - Digit-normalizes physical error text (replaces numeric coords/distances with `#`) to detect
      repeated identical failure causes across minor coordinate tweaks (`>=3` repeats).
    - Buckets rejected poses at `2cm / 0.1rad` (FIFO max 6 entries, strictly cleared per episode).
    - Tracks consecutive contact/motion failures per arm (`stagnation_alert` at `>=2`).
    - Emits 0 bytes / 0ms output on healthy moves.
    """

    def __init__(
        self,
        *,
        max_buckets: int = 6,
        pos_bucket_m: float = 0.02,
        ang_bucket_rad: float = 0.10,
    ) -> None:
        self.max_buckets = max(1, int(max_buckets))
        self.pos_bucket_m = max(0.005, float(pos_bucket_m))
        self.ang_bucket_rad = max(0.02, float(ang_bucket_rad))
        self._pose_buckets: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
        self._sig_counts: Dict[Tuple[str, str], int] = {}
        self._contact_fail_streak_by_arm: Dict[str, int] = {}

    def reset(self) -> None:
        self._pose_buckets.clear()
        self._sig_counts.clear()
        self._contact_fail_streak_by_arm.clear()

    @staticmethod
    def normalize_failure_sig(text: str) -> str:
        norm = _NUM_TOKEN_RE.sub("#", str(text or "").strip().lower())
        norm = _WS_RE.sub(" ", norm).strip()
        return norm[:96]

    def record_progress(self, arm: str) -> None:
        """Reset consecutive contact-failure stagnation streak on any healthy move/grasp."""
        self._contact_fail_streak_by_arm[str(arm)] = 0

    def _bucket_key(
        self,
        arm: str,
        pose_xyz: Optional[Sequence[float]],
        pitch_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
    ) -> Optional[Tuple[Any, ...]]:
        if pose_xyz is None or len(pose_xyz) < 3:
            return None
        x, y, z = float(pose_xyz[0]), float(pose_xyz[1]), float(pose_xyz[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return None
        bx = int(round(x / self.pos_bucket_m))
        by = int(round(y / self.pos_bucket_m))
        bz = int(round(z / self.pos_bucket_m))
        bp = int(round(math.radians(float(pitch_deg)) / self.ang_bucket_rad)) if pitch_deg is not None else 0
        bw = int(round(math.radians(float(yaw_deg)) / self.ang_bucket_rad)) if yaw_deg is not None else 0
        return (str(arm), bx, by, bz, bp, bw)

    def record_failure(
        self,
        arm: str,
        reason_text: str,
        *,
        pose_xyz: Optional[Sequence[float]] = None,
        pitch_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
        reachable_hint: Optional[str] = None,
        is_contact_failure: bool = True,
    ) -> Optional[str]:
        """Record a physical failure and return a single consolidated note only when repeated/stagnant."""
        arm_k = str(arm)
        sig = self.normalize_failure_sig(reason_text)
        sig_count = 0
        if sig:
            sk = (arm_k, sig)
            sig_count = self._sig_counts.get(sk, 0) + 1
            self._sig_counts[sk] = sig_count

        bucket_count = 0
        cached_hint = reachable_hint
        bkey = self._bucket_key(arm_k, pose_xyz, pitch_deg=pitch_deg, yaw_deg=yaw_deg)
        if bkey is not None:
            entry = self._pose_buckets.get(bkey)
            if entry is None:
                while len(self._pose_buckets) >= self.max_buckets:
                    self._pose_buckets.popitem(last=False)
                entry = {"count": 1, "sig": sig, "hint": reachable_hint}
                self._pose_buckets[bkey] = entry
            else:
                entry["count"] = int(entry["count"]) + 1
                if reachable_hint:
                    entry["hint"] = reachable_hint
                self._pose_buckets.move_to_end(bkey)
            bucket_count = int(entry["count"])
            cached_hint = entry.get("hint") or cached_hint

        streak = self._contact_fail_streak_by_arm.get(arm_k, 0)
        if is_contact_failure:
            streak += 1
            self._contact_fail_streak_by_arm[arm_k] = streak

        if bucket_count < 2 and sig_count < 3 and streak < 2:
            return None

        tags: List[str] = []
        if bucket_count >= 2:
            tags.append(f"rejected_pose_repeat={bucket_count}x")
        if sig_count >= 3:
            tags.append(f"same_error={sig_count}x")
        if streak >= 2:
            tags.append(f"stagnation_alert={streak}")
        hint_suffix = f"; cached_alt={cached_hint}" if cached_hint else ""
        return (
            f"[sys0_blocked_inventory] ({', '.join(tags)}) "
            "do not repeat the same blocked/unreachable pose; switch approach angle, clearance, or "
            f"yaw±180° (when empty), and prefer local retract by=(0,0,+0.10) over robot.home(){hint_suffix}"
        )


class Sys0LiveMotionHook:
    """Zero-invasion HexaShell `session.dispatch` wrapper activating live System-0 control."""

    def __init__(
        self,
        engine: Sys0ControlEngine,
        *,
        config: Optional[LiveMotionHookConfig] = None,
        on_rgb_frame_cb: Optional[Callable[[Dict[str, Any]], Tuple[Any, Optional[Any]]]] = None,
        is_commit_locked_fn: Optional[Callable[[], bool]] = None,
        consume_pending_receipt_fn: Optional[Callable[[], Optional[Any]]] = None,
        is_tracking_armed_fn: Optional[Callable[[], bool]] = None,
        get_frame_id_fn: Optional[Callable[[], int]] = None,
        get_support_surface_z_fn: Optional[Callable[[Tuple[float, float]], Optional[float]]] = None,
        is_dynamic_motion_detected_fn: Optional[Callable[[], bool]] = None,
        get_active_anchor_fn: Optional[Callable[[str], Optional[str]]] = None,
        get_sim_step_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self.engine = engine
        self.cfg = config if config is not None else LiveMotionHookConfig()
        self._on_rgb_frame_cb = on_rgb_frame_cb
        self._is_commit_locked_fn = is_commit_locked_fn
        self._consume_pending_receipt_fn = consume_pending_receipt_fn
        self._is_tracking_armed_fn = is_tracking_armed_fn
        self._get_frame_id_fn = get_frame_id_fn
        self._get_support_surface_z_fn = get_support_surface_z_fn
        self._is_dynamic_motion_detected_fn = is_dynamic_motion_detected_fn
        self._get_active_anchor_fn = get_active_anchor_fn
        self._get_sim_step_fn = get_sim_step_fn
        self._pending_cell_abort_reason: Optional[str] = None
        self._episode_uid: str = uuid.uuid4().hex[:12]
        self._frame_seq: int = 0
        self._generation: int = 0
        self._last_known_sim_step: int = 0
        self._lock = threading.Lock()
        # Codex P0-2/P0-3 per-arm revision & provenance state (strictly cleared in reset_episode()):
        self._grasp_rev_by_arm: Dict[str, int] = {}
        self._goal_rev_by_arm: Dict[str, int] = {}
        self._anchor_id_by_arm: Dict[str, str] = {}
        self._last_motion_end_step_by_arm: Dict[str, int] = {}
        self._applied_midmotion_shift_by_arm: Dict[str, Tuple[int, int, Tuple[float, float]]] = {}
        # Per-(pose, grasp_rev, goal_rev, anchor_id, obs_step, frame_seq) once-only Pre-Close / Pre-Open guards:
        # retry suppresses refusal ONLY for the SAME grasp, goal, and anchor revision (and fresh obs on open)!
        self._last_pre_close_key_by_arm: Dict[str, Tuple[float, float, int, int, str, int, int]] = {}
        self._last_pre_open_key_by_arm: Dict[str, Tuple[float, float, int, int, str, int, int]] = {}
        # Codex #5 P0-C: persistent fresh-observation lock after ANY refused loaded release,
        # independent of whether another receipt is queued: `(grasp_rev, sim_step, frame_seq, reason)`.
        self._pending_open_verify_by_arm: Dict[str, Tuple[int, int, int, str]] = {}
        self._last_release_floor_xy_by_arm: Dict[str, Tuple[float, float]] = {}
        self._last_safe_tcp_by_arm: Dict[str, Tuple[float, float, float]] = {}
        self._pull_obstructed_by_arm: Dict[str, bool] = {}
        self._grasp_width_m_by_arm: Dict[str, float] = {}
        self._micro_stall_streak_by_arm: Dict[str, int] = {}
        self._overhead_block_streak_by_arm: Dict[str, int] = {}
        self.engine.preempt_engine.set_binding_validator(self._validate_signal_binding)
        self.corridor_tracker = RepeatedCorridorObstructionTracker(
            cluster_xy_m=self.cfg.corridor_cluster_xy_m,
            min_repeats=self.cfg.corridor_min_repeats,
        )
        self.blocked_inventory = BlockedInventoryTracker(
            max_buckets=self.cfg.blocked_inventory_max_buckets,
            pos_bucket_m=self.cfg.blocked_inventory_pos_bucket_m,
            ang_bucket_rad=self.cfg.blocked_inventory_ang_bucket_rad,
        )
        self.stats: Dict[str, int] = {
            "segmented_gotos": 0,
            "midmotion_rgb_polls": 0,
            "midmotion_hot_swaps": 0,
            "midmotion_aborts": 0,
            "pre_commit_chase_swaps": 0,
            "pre_commit_intercepts": 0,
            "d17_backoffs": 0,
            "both_calls": 0,
            "k4_recoveries": 0,
            "k4_sequential_fallbacks": 0,
            "corridor_guard_notes": 0,
            "loaded_lift_soft_ramps": 0,
            "ik_unreachable_hints": 0,
            "release_floor_guards": 0,
            "blocked_inventory_notes": 0,
            "first_block_retract_notes": 0,
            "wrist_headroom_notes": 0,
            "yaw_flip_probes_ok": 0,
            "yaw_flip_auto_retries": 0,
            "k4_stagger_recoveries": 0,
            "rekep_invariant_aborts": 0,
            "air_realign_hotswaps": 0,
            "low_wrist_clearance_lifts": 0,
            "compliant_pull_ramps": 0,
            "overhead_blocked_notes": 0,
            "overhead_inventory_notes": 0,
            "suspicious_wide_grasps": 0,
            "micro_stall_warnings": 0,
            "micro_stall_aborts": 0,
            "k4_midpoint_aborts": 0,
            "embedded_open_intercepts": 0,
            "stale_binding_receipts_dropped": 0,
            "v4_adaptive_fast_moves": 0,
            "v4_adaptive_v2_moves": 0,
            "auto_insert_attempts": 0,
            "auto_insert_recoveries": 0,
            "pre_descend_applied": 0,
            "bimanual_ast_pairs_fused": 0,
            "ik_probe_skips_upstream_alts": 0,
        }
        self._bound_host: Any = None
        self._bound_bridge: Any = None
        self.speed_controller = AdaptiveSpeedController(profile=self.cfg.motion_profile)
        self.pre_descend = Sys0PreDescendAdapter(
            Sys0PreDescendConfig(enabled=bool(self.cfg.enable_pre_descend))
        )
        self.bimanual_fuser = BimanualFuseCoordinator(
            BimanualFuseConfig(enabled=bool(self.cfg.enable_bimanual_fuse))
        )

    def bind_host(self, host: Any, *, bridge: Any = None) -> None:
        """Attach live HexaShell `RobotHost` and optional `ChunkedBridge` for S0/S1/S6."""
        self._bound_host = host
        if bridge is not None:
            self._bound_bridge = bridge
        elif host is not None and getattr(host, "bridge", None) is not None:
            self._bound_bridge = getattr(host, "bridge", None)

    def _live_driver(self) -> Any:
        if self._bound_host is None:
            return None
        return getattr(self._bound_host, "driver", None)

    def configure_wave12(
        self,
        *,
        motion_profile: Optional[str] = None,
        enable_auto_insert: Optional[bool] = None,
        enable_pre_descend: Optional[bool] = None,
        enable_bimanual_fuse: Optional[bool] = None,
    ) -> None:
        """Apply Wave-12 S1/S6 feature toggles cleanly at episode setup time."""
        updates: Dict[str, Any] = {}
        if motion_profile is not None:
            prof = str(motion_profile).strip().lower()
            updates["motion_profile"] = prof
            self.speed_controller = AdaptiveSpeedController(profile=prof)
        if enable_auto_insert is not None:
            updates["enable_auto_insert"] = bool(enable_auto_insert)
        if enable_pre_descend is not None:
            updates["enable_pre_descend"] = bool(enable_pre_descend)
            self.pre_descend = Sys0PreDescendAdapter(
                Sys0PreDescendConfig(enabled=bool(enable_pre_descend))
            )
        if enable_bimanual_fuse is not None:
            updates["enable_bimanual_fuse"] = bool(enable_bimanual_fuse)
            self.bimanual_fuser = BimanualFuseCoordinator(
                BimanualFuseConfig(enabled=bool(enable_bimanual_fuse))
            )
        if updates:
            self.cfg = dataclass_replace(self.cfg, **updates)

    def trigger_chunk_preempt(self) -> None:
        """Signal `ChunkedDriver` to abort cleanly before dispatching the next chunk."""
        drv = self._live_driver()
        if drv is not None and hasattr(drv, "trigger_preempt"):
            drv.trigger_preempt()

    def clear_chunk_preempt(self) -> None:
        drv = self._live_driver()
        if drv is not None and hasattr(drv, "clear_preempt"):
            drv.clear_preempt()

    def telemetry_snapshot(self) -> Dict[str, Any]:
        """Return full System-0 telemetry including S0 chunking, S1 speed, and S6 compliance."""
        out: Dict[str, Any] = dict(self.stats)
        out.update(self.speed_controller.telemetry_dict())
        out.update(self.pre_descend.telemetry_dict())
        out.update(self.bimanual_fuser.telemetry_dict())
        if self._bound_bridge is not None and hasattr(self._bound_bridge, "telemetry_dict"):
            out.update(self._bound_bridge.telemetry_dict())
        drv = self._live_driver()
        if drv is not None and hasattr(drv, "telemetry_dict"):
            out.update(drv.telemetry_dict())
        return out

    def reset_episode(self) -> None:
        """Clear all per-episode state and counters (zero cross-episode memory)."""
        with self._lock:
            self._episode_uid = uuid.uuid4().hex[:12]
            self._frame_seq = 0
            self._generation = 0
            self._last_known_sim_step = 0
            self._pending_cell_abort_reason = None
            self._grasp_rev_by_arm.clear()
            self._goal_rev_by_arm.clear()
            self._anchor_id_by_arm.clear()
            self._last_motion_end_step_by_arm.clear()
            self._applied_midmotion_shift_by_arm.clear()
            self._last_pre_close_key_by_arm.clear()
            self._last_pre_open_key_by_arm.clear()
            self._pending_open_verify_by_arm.clear()
            self._last_release_floor_xy_by_arm.clear()
            self._last_safe_tcp_by_arm.clear()
            self._pull_obstructed_by_arm.clear()
            self._grasp_width_m_by_arm.clear()
            self._micro_stall_streak_by_arm.clear()
            self._overhead_block_streak_by_arm.clear()
            self.corridor_tracker.reset()
            self.blocked_inventory.reset()
            self.engine.preempt_engine.reset()
            self.speed_controller.reset_episode()
            self.pre_descend.reset_episode()
            self.bimanual_fuser.reset_episode()
            for k in self.stats:
                self.stats[k] = 0

    def set_active_anchor(self, arm: str, anchor_id: Optional[str]) -> None:
        """Bind current active target/receptacle anchor_id for receipt provenance validation (P0-2)."""
        with self._lock:
            self._anchor_id_by_arm[str(arm)] = "" if anchor_id is None else str(anchor_id)

    def _current_anchor_id(self, arm: str) -> str:
        if self._get_active_anchor_fn is not None:
            try:
                val = self._get_active_anchor_fn(str(arm))
                if val is not None:
                    return str(val)
            except Exception:
                pass
        return self._anchor_id_by_arm.get(str(arm), "")

    def get_binding_tuple(self, arm: str, obs_step: int = -1) -> Tuple[str, str, int, str, int, int]:
        """Return `(episode_uid, arm, grasp_rev, anchor_id, goal_rev, obs_step)` for P0-2 binding."""
        arm_k = str(arm)
        with self._lock:
            ep_uid = self._episode_uid
            g_rev = self._grasp_rev_by_arm.get(arm_k, 0)
            goal_rev = self._goal_rev_by_arm.get(arm_k, 0)
        return (ep_uid, arm_k, g_rev, self._current_anchor_id(arm_k), goal_rev, int(obs_step))

    def _validate_signal_binding(self, sig: PreemptSignal) -> Tuple[bool, str]:
        """Pre-mutation provenance check wired into `MidMotionPreemptEngine.evaluate_signal` (Codex #5 P0-C)."""
        ok = self._is_receipt_valid_for_binding(
            sig,
            arm=str(getattr(sig, "arm", "") or ""),
            cur_sim_step=None,
        )
        return (True, "") if ok else (False, "invalid_binding_provenance")

    def _is_receipt_valid_for_binding(
        self,
        receipt: Any,
        *,
        arm: str,
        cur_sim_step: Optional[int] = None,
    ) -> bool:
        """Fail-closed validation of receipt provenance against `(episode, arm, grasp_rev, anchor_id, goal_rev, obs_step, generation)`."""
        if receipt is None:
            return False
        arm_k = str(arm)
        eff_cur_step = (
            int(cur_sim_step)
            if (
                cur_sim_step is not None
                and not isinstance(cur_sim_step, bool)
                and isinstance(cur_sim_step, int)
                and cur_sim_step >= 0
            )
            else self._current_sim_step(None)
        )
        ep_uid, _, cur_grasp_rev, cur_anchor, cur_goal_rev, _ = self.get_binding_tuple(arm_k, eff_cur_step)
        strict = bool(self.cfg.require_strict_receipt_binding)

        r_ep = str(getattr(receipt, "episode_uid", "") or "")
        if (strict and not r_ep) or (r_ep and r_ep != ep_uid):
            self.stats["stale_binding_receipts_dropped"] += 1
            return False
        r_arm = str(getattr(receipt, "arm", "") or "")
        if (strict and not r_arm) or (r_arm and r_arm != arm_k):
            self.stats["stale_binding_receipts_dropped"] += 1
            return False
        r_grasp = getattr(receipt, "grasp_rev", -1)
        if (
            isinstance(r_grasp, bool)
            or not isinstance(r_grasp, int)
            or (strict and r_grasp < 0)
            or (r_grasp >= 0 and r_grasp != cur_grasp_rev)
        ):
            self.stats["stale_binding_receipts_dropped"] += 1
            return False
        r_goal = getattr(receipt, "goal_rev", -1)
        if (
            isinstance(r_goal, bool)
            or not isinstance(r_goal, int)
            or (strict and r_goal < 0)
            or (r_goal >= 0 and r_goal != cur_goal_rev)
        ):
            self.stats["stale_binding_receipts_dropped"] += 1
            return False
        r_anc = str(getattr(receipt, "anchor_id", "") or "")
        if (strict and (not r_anc or not cur_anchor)) or ((r_anc or cur_anchor) and r_anc != cur_anchor):
            self.stats["stale_binding_receipts_dropped"] += 1
            return False
        r_step = getattr(receipt, "obs_step", -1)
        last_end_step = self._last_motion_end_step_by_arm.get(arm_k, 0)
        max_age = int(self.cfg.max_receipt_age_steps)
        if (
            isinstance(r_step, bool)
            or not isinstance(r_step, int)
            or (strict and r_step < 0)
            or (r_step >= 0 and last_end_step > 0 and r_step < last_end_step)
            or (r_step > eff_cur_step)
            or (max_age > 0 and r_step >= 0 and (eff_cur_step - r_step) > max_age)
        ):
            self.stats["stale_binding_receipts_dropped"] += 1
            return False
        # Codex #3/#4/#5 P0-2/P0-C: decouple observation validity from K=2 standby cancellation bumps
        # (`0 <= r_gen <= self._generation` allowed), while ALWAYS rejecting negative OR future generations
        # even when `self._generation == 0`!
        r_gen = getattr(receipt, "generation", 0)
        if isinstance(r_gen, bool) or not isinstance(r_gen, int) or r_gen < 0 or r_gen > self._generation:
            self.stats["stale_binding_receipts_dropped"] += 1
            return False
        # P0-2 A / P0-3 #3: prevent double-applying the SAME mid-motion shift at pre-commit while
        # still allowing a genuinely NEW distinct shift observed at a newer obs_step!
        if str(getattr(receipt, "action_taken", "") or "") == "hot_swap":
            prev_shift = self._applied_midmotion_shift_by_arm.get(arm_k)
            if prev_shift is not None and prev_shift[0] == cur_goal_rev and cur_goal_rev > 0:
                prev_step, prev_xy = prev_shift[1], prev_shift[2]
                res_g = getattr(receipt, "residual_goal", None)
                same_xy = (
                    res_g is not None
                    and len(res_g) >= 2
                    and math.hypot(float(res_g[0]) - prev_xy[0], float(res_g[1]) - prev_xy[1]) < 0.015
                )
                if r_step <= prev_step or same_xy:
                    self.stats["stale_binding_receipts_dropped"] += 1
                    return False
        return True

    def consume_cell_abort_reason(self) -> Optional[str]:
        """Pop any latched ReKep path-invariant abort reason for `@duplex-core` cell cancellation."""
        with self._lock:
            reason = self._pending_cell_abort_reason
            self._pending_cell_abort_reason = None
            return reason

    def _should_segment_goto(self) -> bool:
        """Enable 1-midpoint dynamic preemption ONLY when explicitly enabled or Sys1 flags dynamic motion."""
        if self.cfg.enable_segmented_preempt:
            return True
        if self._is_dynamic_motion_detected_fn is not None:
            try:
                return bool(self._is_dynamic_motion_detected_fn())
            except Exception:
                return False
        return False

    def on_generation_change(self, generation: int) -> None:
        """Synchronize Sys0 preemption epoch with Duplex / Sys1 monotonic generation."""
        gen = max(0, int(generation))
        with self._lock:
            self._generation = gen
        arms = set(self.engine.dual_arm.channels.keys()) | {"single", "left", "right"}
        for arm in arms:
            self.engine.preempt_engine.set_generation(arm, gen)

    def _next_frame_id(self) -> int:
        if self._get_frame_id_fn is not None:
            try:
                ext_fid = int(self._get_frame_id_fn())
                if ext_fid > 0:
                    with self._lock:
                        self._frame_seq = max(self._frame_seq, ext_fid)
                    return ext_fid
            except Exception:
                pass
        with self._lock:
            self._frame_seq += 1
            return self._frame_seq

    def _cams_to_poll(self) -> Tuple[str, ...]:
        if self.cfg.benchmark == "robodojo":
            return self.cfg.monitor_cams_robodojo
        return self.cfg.monitor_cams_liberopro2

    @staticmethod
    def _extract_arm_at(state_obj: Any, arm: str) -> Optional[Tuple[float, float, float]]:
        """Extract current 3D TCP position `(x, y, z)` from HexaShell LIBERO or RoboDojo State."""
        if state_obj is None:
            return None
        if isinstance(state_obj, Mapping):
            sub = state_obj.get(arm, state_obj)
            if isinstance(sub, Mapping) and "at" in sub and sub["at"] is not None:
                v = sub["at"]
                return (float(v[0]), float(v[1]), float(v[2]))
            return None
        # RoboDojo State has `.left` / `.right` ArmState objects; LIBERO State has `.at` directly
        sub = getattr(state_obj, arm, None) if arm in ("left", "right") else None
        target = sub if sub is not None else state_obj
        at = getattr(target, "at", None)
        if at is not None and len(at) >= 3:
            return (float(at[0]), float(at[1]), float(at[2]))
        return None

    @staticmethod
    def _extract_arm_angles_deg(state_obj: Any, arm: str) -> Optional[Tuple[float, float, float]]:
        """Extract current `(pitch_deg, yaw_deg, roll_deg)` from HexaShell LIBERO or RoboDojo State."""
        if state_obj is None:
            return None
        if isinstance(state_obj, Mapping):
            sub = state_obj.get(arm, state_obj)
            ang = sub.get("angles") if isinstance(sub, Mapping) else None
        else:
            sub = getattr(state_obj, arm, None) if arm in ("left", "right") else None
            target = sub if sub is not None else state_obj
            ang = getattr(target, "angles", None)
        if ang is not None and len(ang) >= 3:
            p, y, r = float(ang[0]), float(ang[1]), float(ang[2])
            if math.isfinite(p) and math.isfinite(y) and math.isfinite(r):
                return (p, y, r)
        return None

    @staticmethod
    def _extract_holding(state_obj: Any, arm: str) -> Optional[bool]:
        if state_obj is None:
            return None
        sub = getattr(state_obj, arm, None) if arm in ("left", "right") else None
        target = sub if sub is not None else state_obj
        h = getattr(target, "holding", None)
        if h is True:
            return True
        if h is False:
            # Thin-object holding guard: if fingers were commanded closed (goal<=0.05) and stayed
            # partially separated (0.01 <= gripper < 0.90), treat as holding thin handle/utensil!
            goal = getattr(target, "goal", None)
            grip = getattr(target, "gripper", None)
            if (
                isinstance(goal, (int, float))
                and isinstance(grip, (int, float))
                and float(goal) <= 0.05
                and 0.01 <= float(grip) < 0.90
            ):
                return True
            return False
        return None

    @staticmethod
    def _extract_step_opt(state_obj: Any) -> Optional[int]:
        if state_obj is None:
            return None
        for attr in ("step", "steps", "steps_used"):
            val = getattr(state_obj, attr, None)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
                return max(0, int(val))
        return None

    @staticmethod
    def _extract_step(state_obj: Any) -> int:
        val = Sys0LiveMotionHook._extract_step_opt(state_obj)
        return 0 if val is None else val

    def _current_sim_step(self, state_obj: Any = None) -> int:
        """Read true monotonic absolute sim step (supports step-0 starts and LIBERO `R.Status`)."""
        st_step = self._extract_step_opt(state_obj)
        fn_step: Optional[int] = None
        if self._get_sim_step_fn is not None:
            try:
                val = self._get_sim_step_fn()
                if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                    fn_step = int(val)
            except Exception:
                fn_step = None
        if fn_step is not None:
            cur = max(fn_step, st_step) if st_step is not None else fn_step
            self._last_known_sim_step = cur
            return cur
        if st_step is not None:
            self._last_known_sim_step = st_step
            return st_step
        return self._last_known_sim_step

    def _measure_sim_step(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
    ) -> int:
        """Measure live simulator step (uses `get_sim_step_fn` when wired, else read-only `state()`)."""
        if self._get_sim_step_fn is not None:
            return self._current_sim_step(None)
        try:
            with dispatch_lock:
                st = raw_dispatch("state", (), {})
            return self._current_sim_step(st)
        except Exception as exc:
            if self._is_episode_termination_exc(exc):
                raise
            return self._current_sim_step(None)

    @staticmethod
    def _extract_joints(state_obj: Any, arm: str) -> Optional[np.ndarray]:
        if state_obj is None:
            return None
        sub = getattr(state_obj, arm, None) if arm in ("left", "right") else None
        target = sub if sub is not None else state_obj
        j = getattr(target, "joints", None)
        if j is not None and len(j) > 0:
            arr = np.asarray(j, dtype=np.float64)
            if np.all(np.isfinite(arr)):
                return arr
        return None

    def _sync_engine_state(self, state_obj: Any, arm: str) -> Optional[Tuple[float, float, float]]:
        at = self._extract_arm_at(state_obj, arm)
        hold = self._extract_holding(state_obj, arm)
        joints = self._extract_joints(state_obj, arm)
        if arm in self.engine.dual_arm.channels:
            ch = self.engine.dual_arm.channels[arm]
            if at is not None:
                prev_rpy = ch.actual_tcp[3:6] if len(ch.actual_tcp) >= 6 else (0.0, 0.0, 0.0)
                ch.actual_tcp = (at[0], at[1], at[2], float(prev_rpy[0]), float(prev_rpy[1]), float(prev_rpy[2]))
            if hold is not None:
                ch.is_holding = hold
            if joints is not None and arm in self.engine.q_by_arm and joints.shape == self.engine.q_by_arm[arm].shape:
                self.engine.q_by_arm[arm] = joints.copy()
                kin = self.engine.kin_by_arm.get(arm)
                if kin is not None:
                    fk_p, fk_R = kin.fk_tcp(self.engine.q_by_arm[arm])
                    fk_rpy = mat_to_euler_xyz(fk_R)
                    px, py, pz = at if at is not None else (float(fk_p[0]), float(fk_p[1]), float(fk_p[2]))
                    ch.actual_tcp = (
                        float(px),
                        float(py),
                        float(pz),
                        float(fk_rpy[0]),
                        float(fk_rpy[1]),
                        float(fk_rpy[2]),
                    )
        return at

    def _poll_pure_rgb_monitor(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        *,
        arm: str,
        is_heartbeat: bool = False,
    ) -> Optional[Any]:
        """Poll pure-RGB camera frame(s) + FK state (ZERO depth!) and invoke preemption callback."""
        if self._on_rgb_frame_cb is None:
            return None
        rgb_by_cam: Dict[str, Any] = {}
        state_obj = None
        try:
            with dispatch_lock:
                state_obj = raw_dispatch("state", (), {})
                for cam in self._cams_to_poll():
                    img = raw_dispatch("image", (cam,), {})
                    if img is not None:
                        rgb_by_cam[cam] = img
        except Exception as exc:
            if self._is_episode_termination_exc(exc):
                raise
            return None

        if not rgb_by_cam:
            return None

        at = self._sync_engine_state(state_obj, arm)
        sim_step = self._current_sim_step(state_obj)
        ep_uid, _, g_rev, anc_id, goal_rev, _ = self.get_binding_tuple(arm, sim_step)
        fid = self._next_frame_id()
        self.stats["midmotion_rgb_polls"] += 1
        payload = {
            "frame_id": fid,
            "generation": self._generation,
            "mono_ts": time.monotonic(),
            "sim_step": sim_step,
            "obs_step": sim_step,
            "episode_uid": ep_uid,
            "arm": str(arm),
            "grasp_rev": g_rev,
            "anchor_id": anc_id,
            "goal_rev": goal_rev,
            "rgb_by_cam": rgb_by_cam,
            "fk_state": {"at": at, "arm": arm} if at is not None else {"arm": arm},
            "is_heartbeat": bool(is_heartbeat),
        }
        try:
            _, receipt = self._on_rgb_frame_cb(payload)
            return receipt
        except Exception as exc:
            if self._is_episode_termination_exc(exc):
                raise
            return None

    def _parse_goto_signature(
        self,
        args: tuple,
        kwargs: dict,
    ) -> Tuple[str, Optional[Sequence[float]], Optional[Sequence[float]], dict]:
        """Normalize LIBERO (`goto(xyz, ...)`) and RoboDojo (`goto(arm, xyz, ...)`) signatures."""
        kw = dict(kwargs)
        if self.cfg.benchmark == "robodojo":
            arm = str(args[0]) if len(args) >= 1 else str(kw.get("arm", "left"))
            xyz = args[1] if len(args) >= 2 else kw.get("xyz")
        else:
            arm = "single"
            xyz = args[0] if len(args) >= 1 else kw.get("xyz")
        by = kw.get("by")
        return arm, xyz, by, kw

    def _call_goto_segment(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        *,
        arm: str,
        seg_xyz: Tuple[float, float, float],
        base_kwargs: Mapping[str, Any],
        grip_override: Optional[Any] = None,
    ) -> Any:
        kw = dict(base_kwargs)
        kw.pop("xyz", None)
        kw.pop("by", None)
        if grip_override is not None:
            kw["grip"] = grip_override
        elif "grip" in kw:
            kw["grip"] = None
        if self.cfg.benchmark == "robodojo":
            kw.pop("arm", None)
            with dispatch_lock:
                return raw_dispatch("goto", (arm, seg_xyz), kw)
        with dispatch_lock:
            return raw_dispatch("goto", (seg_xyz,), kw)

    def _check_wrist_headroom_note(self, arm: str) -> Optional[str]:
        """Wave-6 P1-1 read-only wrist joint limit headroom note (<0.65 rad; called on failure only)."""
        if not self.cfg.enable_wrist_headroom_hint:
            return None
        q = self.engine.q_by_arm.get(arm)
        kin = self.engine.kin_by_arm.get(arm)
        if q is None or kin is None:
            return None
        q_min = getattr(kin, "q_min", None)
        q_max = getattr(kin, "q_max", None)
        if q_min is None or q_max is None or len(q) < 3 or len(q_min) != len(q) or len(q_max) != len(q):
            return None
        # Last 3 revolute joints are the wrist joints on both 7-DoF fr3.urdf and 6-DoF X5A.urdf
        wrist_start = max(0, len(q) - 3)
        headrooms = [
            min(float(q[j] - q_min[j]), float(q_max[j] - q[j]))
            for j in range(wrist_start, len(q))
        ]
        min_hr = min(headrooms)
        if not math.isfinite(min_hr) or min_hr >= float(self.cfg.wrist_headroom_warn_rad):
            return None
        self.stats["wrist_headroom_notes"] += 1
        return (
            f"[sys0_wrist_headroom] wrist joint near limit (headroom={min_hr:.2f} rad < "
            f"{self.cfg.wrist_headroom_warn_rad:.2f}); consider yaw±180° when empty or smaller wrist turn"
        )

    @staticmethod
    def _classify_grip_cmd(grip_val: Any) -> Tuple[bool, bool]:
        """Return `(is_open_cmd, is_close_cmd)` matching HexaShell LIBERO/RoboDojo semantics (`armhost.py:898`)."""
        if grip_val is None:
            return (False, False)
        if isinstance(grip_val, bool):
            return (True, False) if grip_val else (False, True)
        if isinstance(grip_val, str):
            g = grip_val.strip().lower()
            if g in ("open", "opened"):
                return (True, False)
            if g in ("close", "closed"):
                return (False, True)
            try:
                v = float(g)
                if math.isfinite(v):
                    return (v > 0.05, v <= 0.05)
            except ValueError:
                return (False, False)
            return (False, False)
        if isinstance(grip_val, (int, float)) and math.isfinite(float(grip_val)):
            v = float(grip_val)
            return (v > 0.05, v <= 0.05)
        return (False, False)

    @staticmethod
    def _extract_grasp_width_m(state_or_grip: Any, arm: str) -> Optional[float]:
        """Extract initial grasp finger gap in meters (`grasp_m` preferred, fallback `width_m`)."""
        if state_or_grip is None:
            return None
        sub = getattr(state_or_grip, arm, None) if arm in ("left", "right") else None
        target = sub if sub is not None else state_or_grip
        for attr in ("grasp_m", "width_m"):
            val = getattr(target, attr, None)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                f = float(val)
                if math.isfinite(f) and f >= 0.0:
                    return f
        return None

    @staticmethod
    def _detect_payload_drop(
        move_obj: Any,
        *,
        holding_before: Optional[bool] = None,
        holding_after: Optional[bool] = None,
        intentional_release: bool = False,
        grasp_width_m: Optional[float] = None,
        min_grasp_width_m: float = 0.012,
    ) -> bool:
        """Detect live payload slip/drop for solid-object grasps (`grasp_width_m >= min_grasp_width_m`).

        Thin-walled/rim grasps (`grasp_width_m < 1.2 cm`) frequently trigger false `"slipped out"`
        sensor notes in upstream `armhost.py` while still pinched, so they NEVER force-abort a cell.
        """
        if move_obj is None:
            return False
        if (
            grasp_width_m is not None
            and math.isfinite(float(grasp_width_m))
            and float(grasp_width_m) < float(min_grasp_width_m)
        ):
            return False
        if bool(getattr(move_obj, "dropped", False)):
            return True
        notes = getattr(move_obj, "notes", None)
        if isinstance(notes, (list, tuple)):
            for entry in notes:
                low = str(entry).lower()
                if "slipped out" in low or "dropped during motion" in low:
                    return True
        if holding_before is True and holding_after is False and not intentional_release:
            return True
        return False

    def _annotate_corridor_guard(
        self,
        arm: str,
        move_obj: Any,
        *,
        target_xyz: Optional[Sequence[float]] = None,
        pitch_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
        start_z: Optional[float] = None,
        start_xyz: Optional[Sequence[float]] = None,
        is_contact_cmd: bool = False,
        holding_before: Optional[bool] = None,
        holding_after: Optional[bool] = None,
        intentional_release: bool = False,
        grasp_width_m: Optional[float] = None,
    ) -> Any:
        if move_obj is None:
            return move_obj
        notes_list = move_obj.notes if (hasattr(move_obj, "notes") and isinstance(move_obj.notes, list)) else None
        payload_dropped = self._detect_payload_drop(
            move_obj,
            holding_before=holding_before,
            holding_after=holding_after,
            intentional_release=intentional_release,
            grasp_width_m=grasp_width_m,
            min_grasp_width_m=float(self.cfg.rekep_drop_min_grasp_width_m),
        )
        if self.cfg.enable_rekep_drop_invariant_abort and payload_dropped:
            ch_drop = self.engine.dual_arm.channels.get(arm)
            if ch_drop is not None:
                ch_drop.is_holding = False
            with self._lock:
                self._pending_cell_abort_reason = f"rekep_drop_invariant:{arm}"
                self._grasp_rev_by_arm[str(arm)] = self._grasp_rev_by_arm.get(str(arm), 0) + 1
                self._grasp_width_m_by_arm.pop(str(arm), None)
            self.stats["rekep_invariant_aborts"] += 1
            if notes_list is not None and not any("[sys0_invariant_abort]" in str(x) for x in notes_list):
                notes_list.append(
                    "[sys0_invariant_abort] object dropped during motion; aborting current cell for immediate recovery"
                )
        blocked = bool(getattr(move_obj, "blocked", False))
        reached = getattr(move_obj, "reached", True)
        err_mm = float(getattr(move_obj, "err_mm", 0.0) or 0.0)
        lag_mm = float(getattr(move_obj, "lag_mm", 0.0) or 0.0)
        is_obstructed = blocked or (reached is False and max(err_mm, lag_mm) >= 10.0)

        # Wave-10 RoboDojo/general diminishing-progress micro-step contact stall detector:
        # Catches repeated 1-step-planned / 9-step-executed contact micro-moves (<1.2cm displacement)
        # that otherwise burn 20x9=180 steps in a single cell!
        move_dur = int(getattr(move_obj, "steps", 0) or 0)
        at_now_m = getattr(move_obj, "at", None)
        if start_xyz is not None and at_now_m is not None and len(start_xyz) >= 3 and len(at_now_m) >= 3:
            try:
                disp_3d = float(
                    math.sqrt(
                        (float(at_now_m[0]) - float(start_xyz[0])) ** 2
                        + (float(at_now_m[1]) - float(start_xyz[1])) ** 2
                        + (float(at_now_m[2]) - float(start_xyz[2])) ** 2
                    )
                )
            except Exception:
                disp_3d = 1.0
            if (
                math.isfinite(disp_3d)
                and move_dur >= int(self.cfg.micro_stall_min_steps)
                and disp_3d < float(self.cfg.micro_stall_max_disp_m)
                and (is_obstructed or is_contact_cmd)
            ):
                m_streak = self._micro_stall_streak_by_arm.get(str(arm), 0) + 1
                self._micro_stall_streak_by_arm[str(arm)] = m_streak
                if m_streak >= int(self.cfg.micro_stall_warn_streak):
                    self.stats["micro_stall_warnings"] += 1
                    if notes_list is not None:
                        notes_list.append(
                            f"[sys0_micro_stall] diminishing contact progress ({m_streak} consecutive moves "
                            f"<{self.cfg.micro_stall_max_disp_m*100:.1f}cm each, {move_dur} steps/move); "
                            "stop micro-stepping, retract slightly and re-plan approach"
                        )
                if m_streak >= int(self.cfg.micro_stall_abort_streak):
                    with self._lock:
                        if self._pending_cell_abort_reason is None:
                            self._pending_cell_abort_reason = f"contact_micro_stall:{arm}"
            elif math.isfinite(disp_3d) and disp_3d >= 0.025:
                self._micro_stall_streak_by_arm.pop(str(arm), None)
        if not is_obstructed:
            # Healthy move: reset stagnation streak in <0.01ms with 0 bytes added!
            self.blocked_inventory.record_progress(arm)
            self._pull_obstructed_by_arm.pop(str(arm), None)
            self._overhead_block_streak_by_arm.pop(str(arm), None)
            if not is_contact_cmd:
                self._micro_stall_streak_by_arm.pop(str(arm), None)
            at_ok = getattr(move_obj, "at", None)
            if at_ok is not None and len(at_ok) >= 3:
                try:
                    sx, sy, sz = float(at_ok[0]), float(at_ok[1]), float(at_ok[2])
                    if math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz):
                        self._last_safe_tcp_by_arm[str(arm)] = (sx, sy, sz)
                except Exception:
                    pass
            return move_obj

        ch_obs = self.engine.dual_arm.channels.get(arm)
        is_holding_obs = bool(ch_obs.is_holding) if ch_obs is not None else False
        # Codex #5 P1-5: only enable reactive horizontal compliant pull ramp when an obstructed
        # loaded move was actually HORIZONTAL (`horiz >= 3cm` and `|dz| <= 4cm`), NOT an unrelated vertical block!
        if is_holding_obs:
            tgt_obs = target_xyz if target_xyz is not None else getattr(move_obj, "target", None)
            if (
                start_xyz is not None
                and tgt_obs is not None
                and len(start_xyz) >= 3
                and len(tgt_obs) >= 3
            ):
                try:
                    obs_horiz = math.hypot(
                        float(tgt_obs[0]) - float(start_xyz[0]),
                        float(tgt_obs[1]) - float(start_xyz[1]),
                    )
                    obs_dz = float(tgt_obs[2]) - float(start_xyz[2])
                    if math.isfinite(obs_horiz) and math.isfinite(obs_dz) and obs_horiz >= 0.03 and abs(obs_dz) <= 0.04:
                        self._pull_obstructed_by_arm[str(arm)] = True
                except Exception:
                    pass

        # Wave-7c/7d pure-geometry 1st-hit overhead overhang detector (empty-hand descent only):
        # When an empty-hand steep vertical descent (pitch>=75deg, start_z > target_z + 2cm) is
        # obstructed (blocked OR short of target) above target (horiz_err < 8cm to account for
        # upstream collision pullback, dz_above > 1.5cm), warn immediately on the FIRST hit!
        if (
            self.cfg.enable_overhead_blocked_guard
            and (not is_holding_obs)
            and is_obstructed
            and notes_list is not None
        ):
            eff_p = pitch_deg
            if eff_p is None:
                ang_m = getattr(move_obj, "angles", None)
                if ang_m is not None and len(ang_m) >= 1:
                    try:
                        eff_p = float(ang_m[0])
                    except Exception:
                        eff_p = None
            at_b = getattr(move_obj, "at", None)
            tgt_b = target_xyz if target_xyz is not None else getattr(move_obj, "target", None)
            if (
                eff_p is not None
                and float(eff_p) >= 75.0
                and at_b is not None
                and tgt_b is not None
                and len(at_b) >= 3
                and len(tgt_b) >= 3
            ):
                try:
                    ax, ay, az = float(at_b[0]), float(at_b[1]), float(at_b[2])
                    tx, ty, tz = float(tgt_b[0]), float(tgt_b[1]), float(tgt_b[2])
                    horiz_err = math.hypot(ax - tx, ay - ty)
                    dz_above = az - tz
                    is_top_down_descent = (start_z is None) or (float(start_z) > tz + 0.02)
                    if (
                        is_top_down_descent
                        and math.isfinite(horiz_err)
                        and math.isfinite(dz_above)
                        and horiz_err < 0.08
                        and dz_above > 0.015
                    ):
                        notes_list.append(
                            f"[sys0_overhead_blocked] vertical descent stopped {dz_above*100:.1f}cm above target "
                            f"(horiz_err={horiz_err*100:.1f}cm): overhang/obstacle directly above target; "
                            "do NOT retry pitch≈90° — retract horizontally 6-8cm and switch to a low-pitch "
                            "side approach (pitch 0-25°)"
                        )
                        self.stats["overhead_blocked_notes"] += 1
                except Exception:
                    pass

        if self.cfg.enable_corridor_obstruction_guard:
            note = self.corridor_tracker.observe_move(arm, move_obj, target_xyz=target_xyz)
            if note and notes_list is not None:
                notes_list.append(note)
                self.stats["corridor_guard_notes"] += 1
        if self.cfg.enable_blocked_inventory:
            # Codex #5 dedicated overhead streak isolation: track consecutive qualifying overhead
            # blocks independently from general contact failures so unrelated prior obstructions
            # can NEVER trigger overhead diagnosis or abort on the 1st qualifying overhead hit!
            oh_qualifies = False
            oh_dz_abv = 0.0
            oh_pitch_val = 0.0
            if blocked:
                eff_p_inv = pitch_deg
                if eff_p_inv is None:
                    ang_inv = getattr(move_obj, "angles", None)
                    if ang_inv is not None and len(ang_inv) >= 1:
                        try:
                            eff_p_inv = float(ang_inv[0])
                        except Exception:
                            eff_p_inv = None
                at_inv = getattr(move_obj, "at", None)
                tgt_inv = target_xyz if target_xyz is not None else getattr(move_obj, "target", None)
                if (
                    eff_p_inv is not None
                    and float(eff_p_inv) >= 75.0
                    and at_inv is not None
                    and tgt_inv is not None
                    and len(at_inv) >= 3
                    and len(tgt_inv) >= 3
                ):
                    try:
                        ax_i, ay_i, az_i = float(at_inv[0]), float(at_inv[1]), float(at_inv[2])
                        tx_i, ty_i, tz_i = float(tgt_inv[0]), float(tgt_inv[1]), float(tgt_inv[2])
                        h_err_i = math.hypot(ax_i - tx_i, ay_i - ty_i)
                        dz_abv_i = az_i - tz_i
                        if (
                            math.isfinite(h_err_i)
                            and math.isfinite(dz_abv_i)
                            and az_i >= 0.14
                            and dz_abv_i >= 0.035
                            and h_err_i <= 0.08
                            and (is_holding_obs or tz_i >= 0.08)
                        ):
                            oh_qualifies = True
                            oh_dz_abv = dz_abv_i
                            oh_pitch_val = float(eff_p_inv)
                    except Exception:
                        oh_qualifies = False
            if oh_qualifies:
                oh_streak = self._overhead_block_streak_by_arm.get(str(arm), 0) + 1
                self._overhead_block_streak_by_arm[str(arm)] = oh_streak
            else:
                self._overhead_block_streak_by_arm.pop(str(arm), None)
                oh_streak = 0

            inv_note = self.blocked_inventory.record_failure(
                arm,
                f"blocked={blocked} err={err_mm:.0f}mm lag={lag_mm:.0f}mm",
                pose_xyz=target_xyz if target_xyz is not None else getattr(move_obj, "target", None),
                pitch_deg=pitch_deg,
                yaw_deg=yaw_deg,
                is_contact_failure=True,
            )
            if inv_note and notes_list is not None:
                # Wave-10/11 Dynamic #1 (#681): 0/208 tabletop-FPR overhead obstruction diagnosis strictly
                # INSIDE repeated [sys0_blocked_inventory] (>=2 consecutive qualifying overhead hits;
                # >=3 consecutive qualifying overhead hits abort; NEVER fires on 1st overhead hit!).
                if oh_qualifies and oh_streak >= 2:
                    inv_note = (
                        f"{inv_note}; overhead obstruction (+{oh_dz_abv*100:.1f}cm above target "
                        f"at pitch={oh_pitch_val:.0f}°): retract horizontally and try a "
                        "lower-pitch side approach (pitch<=45°) rather than repeating vertical "
                        "descent or calling robot.home()"
                    )
                    self.stats["overhead_inventory_notes"] += 1
                    if oh_streak >= 3:
                        with self._lock:
                            if self._pending_cell_abort_reason is None:
                                self._pending_cell_abort_reason = f"repeated_overhead_block:{arm}"
                notes_list.append(inv_note)
                self.stats["blocked_inventory_notes"] += 1
            elif (
                blocked
                and notes_list is not None
                and not any("stretched almost straight now" in str(x).lower() for x in notes_list)
            ):
                # Wave-12 Bucket-A first-block recovery hint (#883/#896): on the very first hard
                # BLOCKED collision (never on harmless short-of-target, never contradicting hard
                # elbow-lock), nudge local retract / pitch adjustment before the agent panics into
                # a 90-121 step `robot.home()` burn!
                notes_list.append(
                    "[sys0_first_block_retract] arm blocked on approach; prefer local retract "
                    "by=(0,0,+0.10) or adjusted pitch/approach angle over robot.home() to preserve step budget"
                )
                self.stats["first_block_retract_notes"] += 1
        hr_note = self._check_wrist_headroom_note(arm)
        if hr_note and notes_list is not None:
            notes_list.append(hr_note)
        return move_obj

    @staticmethod
    def _so3_finger_flip(
        pitch_deg: Optional[float],
        yaw_deg: Optional[float],
        roll_deg: Optional[float],
    ) -> Optional[Tuple[Optional[float], Optional[float], Optional[float], str]]:
        """Compute exact SO(3) empty-gripper twin (`R @ Rx(pi)`) preserving approach axis (`Bug 11`).

        - When near vertical (`|pitch| >= 89 deg`), `Rz(yaw) @ Ry(90) @ Rx(roll + 180) == Rz(yaw +/- 180) @ Ry(90) @ Rx(roll)`,
          so `yaw +/- 180` is SO(3)-exact with `0 deg` approach-axis deviation.
        - When tilted (`|pitch| < 89 deg`), blindly changing `yaw` shifts the approach vector by `2*(90-pitch)`;
          only rotating `roll +/- 180` about the tool's own approach axis (`Rx(pi)`) preserves the approach vector!
        - Returns `None` if `pitch_deg` is unknown (cannot verify SO(3) equivalence).
        """
        if pitch_deg is None or not math.isfinite(float(pitch_deg)):
            return None
        p = float(pitch_deg)
        y = 0.0 if yaw_deg is None else float(yaw_deg)
        r = 0.0 if roll_deg is None else float(roll_deg)
        if not (math.isfinite(y) and math.isfinite(r)):
            return None
        if abs(p) >= 89.0:
            yaw_flip = ((y + 180.0 + 180.0) % 360.0) - 180.0
            return (p, yaw_flip, roll_deg, f"yaw={yaw_flip:.0f}(Rz180)")
        roll_flip = ((r + 180.0 + 180.0) % 360.0) - 180.0
        return (p, yaw_deg, roll_flip, f"roll={roll_flip:.0f}(finger_flip)")

    def _maybe_apply_loaded_lift_soft_ramp(
        self,
        arm: str,
        p_cur: np.ndarray,
        p_goal: np.ndarray,
        kwargs: dict,
        *,
        step_limit: Optional[int] = None,
        cur_angles_deg: Optional[Tuple[float, float, float]] = None,
    ) -> dict:
        """T5o loaded lift soft-breakaway + Wave-7b tilted-grasp horizontal compliant pull speed ramp."""
        if bool(kwargs.get("dry_run", False)):
            return kwargs
        ch = self.engine.dual_arm.channels.get(arm)
        if ch is None or not ch.is_holding:
            self._pull_obstructed_by_arm.pop(str(arm), None)
            return kwargs
        dz = float(p_goal[2] - p_cur[2])
        horiz = math.hypot(float(p_goal[0] - p_cur[0]), float(p_goal[1] - p_cur[1]))

        # Wave-7b/7c pure-FK compliant horizontal pull ramp: when holding in a tilted/side grasp
        # (cur_pitch <= 55 deg) and pulling/pushing horizontally >= 6cm, bound speed to ~0.09 m/s.
        # On tight step-budget episodes (step_limit <= 350), only trigger reactively after an
        # obstructed pull so clean first-try pulls save 25-35 steps!
        tight_pull_budget = (
            step_limit is not None
            and int(step_limit) <= int(self.cfg.compliant_pull_reactive_only_step_limit)
        )
        allow_pull_ramp = (not tight_pull_budget) or bool(self._pull_obstructed_by_arm.get(str(arm), False))
        if (
            self.cfg.enable_compliant_pull_ramp
            and allow_pull_ramp
            and self.cfg.benchmark != "robodojo"
            and cur_angles_deg is not None
            and float(cur_angles_deg[0]) <= float(self.cfg.low_wrist_max_cur_pitch_deg)
            and horiz >= 0.06
            and abs(dz) <= 0.04
            and kwargs.get("speed") is None
        ):
            out_pull = dict(kwargs)
            out_pull["speed"] = float(self.cfg.compliant_pull_speed_mps)
            self.stats["compliant_pull_ramps"] += 1
            return out_pull

        if not self.cfg.enable_loaded_lift_soft_breakaway:
            return kwargs
        if not (
            self.cfg.loaded_lift_min_dz_m <= dz <= self.cfg.loaded_lift_max_dz_m
            and horiz <= self.cfg.loaded_lift_max_horiz_m
        ):
            return kwargs
        out_kw = dict(kwargs)
        if self.cfg.benchmark == "robodojo":
            if "gentle" not in out_kw or out_kw["gentle"] is None:
                out_kw["gentle"] = True
                self.stats["loaded_lift_soft_ramps"] += 1
        else:
            # Wave-7b: skip 0.14 m/s slowdown on tight step-budget episodes (step_limit <= 350)
            if step_limit is not None and int(step_limit) < int(self.cfg.loaded_lift_min_step_limit_libero):
                return kwargs
            if out_kw.get("speed") is None:
                out_kw["speed"] = float(self.cfg.loaded_lift_speed_mps)
                self.stats["loaded_lift_soft_ramps"] += 1
        return out_kw

    @staticmethod
    def _has_upstream_alternatives(exc_text: Any) -> bool:
        """Return True when upstream `Driver._refused()` already computed `Move.alternatives`.

        On RoboDojo, `Driver._refused()` runs `_alternatives()` (~15-25 LM IK solves) and prints
        `reachable instead: ...`. Re-running `raw_dispatch('goto', ..., dry_run=True)` triggers
        O(N^2) recursive `_alternatives()` storms costing 4-30s per refusal (`#83/#84`).
        """
        low = str(exc_text or "").lower()
        return ("reachable instead:" in low) or ("nothing close:" in low)

    def _probe_nearby_reachable_hint(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        *,
        arm: str,
        p_goal: np.ndarray,
        base_kwargs: Mapping[str, Any],
        p_cur: Optional[np.ndarray] = None,
        cur_angles_deg: Optional[Tuple[float, float, float]] = None,
        exc_text: Optional[str] = None,
        max_probe_budget_s: float = 0.25,
    ) -> Optional[str]:
        """Probe fast zero-step `dry_run=True` nearby alternatives on `NotExecuted` (<5ms).

        Includes exact SO(3) empty-hand `finger_flip()` (`yaw±180°` at vertical `|pitch|>=89°`,
        `roll±180°` about approach axis when tilted `|pitch|<89°`) FIRST when not holding
        (strictly on `NotExecuted`, NEVER hijacking reachable grasps), approach-axis retract
        probes `[-1.5cm, -3.0cm]`, pitch sweep `[65, 45, 30, 0]`, and `z+4cm`/`z-3cm`/`z-6cm`/`retract+4cm`.
        """
        if not self.cfg.enable_ik_unreachable_hint:
            return None
        # `#83/#84`: never trigger O(N^2) dry_run -> _alternatives() storm when upstream already reported alternatives!
        if exc_text is not None and self._has_upstream_alternatives(exc_text):
            self.stats["ik_probe_skips_upstream_alts"] += 1
            return None
        gx, gy, gz = float(p_goal[0]), float(p_goal[1]), float(p_goal[2])
        cur_pitch = base_kwargs.get("pitch")
        cur_yaw = base_kwargs.get("yaw")
        cur_roll = base_kwargs.get("roll")
        eff_pitch = cur_pitch if cur_pitch is not None else (cur_angles_deg[0] if cur_angles_deg is not None else None)
        eff_yaw = cur_yaw if cur_yaw is not None else (cur_angles_deg[1] if cur_angles_deg is not None else None)
        eff_roll = cur_roll if cur_roll is not None else (cur_angles_deg[2] if cur_angles_deg is not None else None)
        ch = self.engine.dual_arm.channels.get(arm)
        is_holding = bool(ch.is_holding) if ch is not None else False

        # Tuple: (label, xyz, pitch_override, yaw_override, roll_override, is_finger_flip)
        probes: List[Tuple[str, Tuple[float, float, float], Optional[float], Optional[float], Optional[float], bool]] = []
        if not is_holding:
            flip = self._so3_finger_flip(eff_pitch, eff_yaw, eff_roll)
            if flip is not None:
                fp, fy, fr, flbl = flip
                probes.append((flbl, (gx, gy, gz), fp, fy, fr, True))
        # RoboCodeX approach-axis retract probes [-1.5cm, -3.0cm] along -u
        if p_cur is not None and len(p_cur) >= 3:
            d_vec = p_goal[:3] - np.asarray(p_cur[:3], dtype=np.float64)
            d_norm = float(np.linalg.norm(d_vec))
            if math.isfinite(d_norm) and d_norm >= 0.04:
                u_app = d_vec / d_norm
                for back_m, lbl in ((0.015, "approach-1.5cm"), (0.030, "approach-3.0cm")):
                    pb = p_goal[:3] - back_m * u_app
                    probes.append(
                        (
                            lbl,
                            (float(pb[0]), float(pb[1]), float(pb[2])),
                            None if cur_pitch is None else float(cur_pitch),
                            None,
                            None,
                            False,
                        )
                    )
        probes.extend(
            [
                ("pitch=65", (gx, gy, gz), 65.0, None, None, False),
                ("pitch=45", (gx, gy, gz), 45.0, None, None, False),
                ("pitch=30", (gx, gy, gz), 30.0, None, None, False),
                ("pitch=0", (gx, gy, gz), 0.0, None, None, False),
                ("z+4cm", (gx, gy, gz + 0.04), None if cur_pitch is None else float(cur_pitch), None, None, False),
                ("z-3cm", (gx, gy, gz - 0.03), None if cur_pitch is None else float(cur_pitch), None, None, False),
                ("z-6cm", (gx, gy, gz - 0.06), None if cur_pitch is None else float(cur_pitch), None, None, False),
                ("retract+4cm", (gx * 0.88, gy * 0.88, gz + 0.04), 65.0, None, None, False),
            ]
        )
        found: List[str] = []
        t_probe_start = time.monotonic()
        n_probed = 0
        for label, probe_xyz, probe_pitch, probe_yaw, probe_roll, is_flip in probes:
            if n_probed > 0 and (time.monotonic() - t_probe_start) >= float(max_probe_budget_s):
                break
            if (
                not is_flip
                and cur_pitch is not None
                and probe_pitch is not None
                and abs(float(cur_pitch) - probe_pitch) < 5.0
                and "z+" not in label
                and "z-" not in label
                and "retract" not in label
                and "approach-" not in label
            ):
                continue
            kw = dict(base_kwargs)
            kw.pop("xyz", None)
            kw.pop("by", None)
            kw.pop("arm", None)
            kw["dry_run"] = True
            if probe_pitch is not None:
                kw["pitch"] = probe_pitch
            if probe_yaw is not None:
                kw["yaw"] = probe_yaw
            if probe_roll is not None:
                kw["roll"] = probe_roll
            try:
                n_probed += 1
                with dispatch_lock:
                    probe_args = (arm, probe_xyz) if self.cfg.benchmark == "robodojo" else (probe_xyz,)
                    res = raw_dispatch("goto", probe_args, kw)
                if bool(getattr(res, "reached", False)):
                    found.append(label)
                    if is_flip:
                        self.stats["yaw_flip_probes_ok"] += 1
                    if len(found) >= 2:
                        break
            except Exception as exc_probe:
                if self._is_episode_termination_exc(exc_probe):
                    raise
                continue
        if not found:
            return None
        self.stats["ik_unreachable_hints"] += 1
        return (
            f"[sys0_ik_hint] nearby reachable alternative(s) (0-step dry_run): {', '.join(found)}; "
            "adjust yaw/pitch/clearance instead of calling home()"
        )

    def _run_auto_insert_recovery(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        *,
        arm: str,
        move_obj: Any,
        target_xyz: np.ndarray,
        base_kwargs: Mapping[str, Any],
        cur_angles_deg: Optional[Tuple[float, float, float]],
    ) -> Any:
        """S6 pure-proprioception alternating micro-twist + micro-spiral rim-jam recovery."""
        at0 = getattr(move_obj, "at", None)
        if at0 is None or len(at0) < 3:
            return move_obj
        p0 = np.asarray([float(at0[0]), float(at0[1]), float(at0[2])], dtype=np.float64)
        p_tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        rem_vec = p_tgt - p0
        rem_norm = float(np.linalg.norm(rem_vec))
        insert_axis = rem_vec / rem_norm if rem_norm > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

        pitch_deg = base_kwargs.get("pitch")
        if pitch_deg is None and cur_angles_deg is not None:
            pitch_deg = cur_angles_deg[0]
        yaw_deg = base_kwargs.get("yaw")
        if yaw_deg is None and cur_angles_deg is not None:
            yaw_deg = cur_angles_deg[1]
        roll_deg = base_kwargs.get("roll")
        if roll_deg is None and cur_angles_deg is not None:
            roll_deg = cur_angles_deg[2]

        origin_yaw_rad = math.radians(float(yaw_deg or 0.0))
        start_pose6 = np.array(
            [p0[0], p0[1], p0[2], math.radians(float(roll_deg or 0.0)), math.radians(float(pitch_deg or 90.0)), origin_yaw_rad],
            dtype=np.float64,
        )
        prim = SpiralSearchInsertPrimitive(
            start_pose6,
            insert_axis,
            config=AutoInsertConfig(
                max_travel_m=max(0.015, min(0.045, rem_norm + 0.010)),
                search_radius_m=float(self.cfg.auto_insert_search_radius_m),
                max_steps=int(self.cfg.auto_insert_max_steps),
                enable_check_lift=bool(self.cfg.auto_insert_enable_check_lift),
            ),
        )
        self.stats["auto_insert_attempts"] += 1
        # Seed initial rim jam from the blocked move's commanded vs actual pose
        cmd_pose6 = start_pose6.copy()
        cmd_pose6[:3] = p_tgt
        meas_pose6 = start_pose6.copy()
        last_mv = move_obj
        extra_steps = 0

        for _ in range(int(self.cfg.auto_insert_max_steps)):
            out = prim.step(meas_pose6, cmd_pose6)
            if out.done and out.status != "running":
                if out.status == "succeeded":
                    self.stats["auto_insert_recoveries"] += 1
                    # Restore neutral yaw gently on exit if twisted
                    if abs(float(meas_pose6[5]) - origin_yaw_rad) > 0.01:
                        kw_neu = {
                            "contact": True,
                            "gentle": True,
                            "yaw": float(yaw_deg or 0.0),
                        }
                        if pitch_deg is not None:
                            kw_neu["pitch"] = float(pitch_deg)
                        if roll_deg is not None:
                            kw_neu["roll"] = float(roll_deg)
                        args_neu = (
                            (arm, (float(out.target_tcp_pose[0]), float(out.target_tcp_pose[1]), float(out.target_tcp_pose[2])))
                            if self.cfg.benchmark == "robodojo"
                            else ((float(out.target_tcp_pose[0]), float(out.target_tcp_pose[1]), float(out.target_tcp_pose[2])),)
                        )
                        try:
                            with dispatch_lock:
                                mv_n = raw_dispatch("goto", args_neu, kw_neu)
                            extra_steps += int(getattr(mv_n, "steps", 0) or 0)
                            last_mv = mv_n
                        except Exception as exc_n:
                            if self._is_episode_termination_exc(exc_n):
                                raise
                    if hasattr(last_mv, "notes") and isinstance(last_mv.notes, list):
                        last_mv.notes.append(f"[sys0_auto_insert] recovered rim jam: {out.notes}")
                break

            cmd_pose6 = out.target_tcp_pose.copy()
            step_kw: Dict[str, Any] = {
                "contact": True,
                "gentle": True,
                "yaw": math.degrees(float(cmd_pose6[5])),
            }
            if pitch_deg is not None:
                step_kw["pitch"] = float(pitch_deg)
            if roll_deg is not None:
                step_kw["roll"] = float(roll_deg)
            step_xyz = (float(cmd_pose6[0]), float(cmd_pose6[1]), float(cmd_pose6[2]))
            step_args = (arm, step_xyz) if self.cfg.benchmark == "robodojo" else (step_xyz,)
            try:
                with dispatch_lock:
                    mv_step = raw_dispatch("goto", step_args, step_kw)
            except Exception as exc_s:
                if self._is_episode_termination_exc(exc_s):
                    raise
                break
            extra_steps += int(getattr(mv_step, "steps", 0) or 0)
            last_mv = mv_step
            if bool(getattr(mv_step, "dropped", False)):
                break
            if extra_steps >= int(self.cfg.auto_insert_max_total_physics_steps):
                break
            at_s = getattr(mv_step, "at", None)
            if at_s is not None and len(at_s) >= 3:
                meas_pose6 = cmd_pose6.copy()
                meas_pose6[:3] = np.asarray([float(at_s[0]), float(at_s[1]), float(at_s[2])], dtype=np.float64)
            else:
                meas_pose6 = cmd_pose6.copy()

        if extra_steps > 0 and hasattr(last_mv, "steps"):
            try:
                base_steps = int(getattr(move_obj, "steps", 0) or 0)
                last_mv.steps = base_steps + extra_steps
            except Exception:
                pass
        return last_mv

    def _dispatch_preemptible_goto(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """Execute `goto` with T5o loaded lift soft-breakaway, T4j corridor guard & optional preemption."""
        if bool(kwargs.get("dry_run", False)):
            with dispatch_lock:
                return raw_dispatch("goto", args, kwargs)

        arm, xyz, by, kw = self._parse_goto_signature(args, kwargs)
        want_segment = self._should_segment_goto() and self.cfg.benchmark != "robodojo"
        st0: Any = None
        cur_at: Optional[Tuple[float, float, float]] = None
        cur_angles_deg: Optional[Tuple[float, float, float]] = None
        ep_step_limit: Optional[int] = None
        sim_step_before = 0
        holding_before: Optional[bool] = None
        grasp_width_before: Optional[float] = None
        if (
            self.cfg.enable_loaded_lift_soft_breakaway
            or self.cfg.enable_compliant_pull_ramp
            or self.cfg.enable_rekep_drop_invariant_abort
            or self.cfg.enable_pre_commit_gate
            or want_segment
            or (self.cfg.enable_low_wrist_reorient_clearance and self.cfg.benchmark != "robodojo")
        ):
            try:
                with dispatch_lock:
                    st0 = raw_dispatch("state", (), {})
                cur_at = self._sync_engine_state(st0, arm)
                cur_angles_deg = self._extract_arm_angles_deg(st0, arm)
                sim_step_before = self._current_sim_step(st0)
                holding_before = self._extract_holding(st0, arm)
                # Prefer upstream exact initial grasp gap (`Status.grasp_m`), then cached close width, then live `width_m`
                sub0 = getattr(st0, arm, None) if arm in ("left", "right") else None
                tgt0 = sub0 if sub0 is not None else st0
                raw_gm = getattr(tgt0, "grasp_m", None)
                if isinstance(raw_gm, (int, float)) and not isinstance(raw_gm, bool) and math.isfinite(float(raw_gm)) and float(raw_gm) >= 0.0:
                    grasp_width_before = float(raw_gm)
                else:
                    cached_gw = self._grasp_width_m_by_arm.get(str(arm))
                    if cached_gw is not None:
                        grasp_width_before = cached_gw
                    elif holding_before is True:
                        grasp_width_before = self._extract_grasp_width_m(st0, arm)
                sl = getattr(st0, "step_limit", None)
                if isinstance(sl, (int, float)) and sl > 0:
                    ep_step_limit = int(sl)
            except Exception as exc:
                if self._is_episode_termination_exc(exc):
                    raise
                st0 = None
                cur_at = None
                cur_angles_deg = None
        if holding_before is None and arm in self.engine.dual_arm.channels:
            holding_before = bool(self.engine.dual_arm.channels[arm].is_holding)
        if grasp_width_before is None and holding_before is True:
            grasp_width_before = self._grasp_width_m_by_arm.get(str(arm))
        embedded_open, embedded_close = self._classify_grip_cmd(kwargs.get("grip"))

        # Codex #4/#5 P0-C: route loaded embedded `goto(..., grip='open'|True|>0.05)` through BOTH
        # the persistent fresh-observation lock AND the Pre-Open gate so embedded releases can NEVER
        # bypass protection (independent of receipt availability or movement distance)!
        embedded_open_blocked_note: Optional[str] = None
        embedded_open_block_reason: Optional[str] = None
        _, _, cur_grasp_rev_emb, _, _, _ = self.get_binding_tuple(arm, sim_step_before)
        if (
            embedded_open
            and holding_before is True
            and self.cfg.enable_pre_open_chase
            and self.cfg.enable_pre_commit_gate
            and self.cfg.benchmark != "robodojo"
        ):
            pv_emb = self._pending_open_verify_by_arm.get(arm)
            if pv_emb is not None:
                pv_grasp, pv_step, pv_frame, pv_reason = pv_emb
                if pv_grasp != cur_grasp_rev_emb or sim_step_before > pv_step or self._frame_seq > pv_frame:
                    self._pending_open_verify_by_arm.pop(arm, None)
                else:
                    self.stats["pre_commit_intercepts"] += 1
                    self.stats["embedded_open_intercepts"] += 1
                    embedded_open_block_reason = pv_reason
                    embedded_open_blocked_note = (
                        f"[sys0_pre_commit_gate] embedded release blocked before goto(..., grip={kwargs.get('grip')!r}): "
                        f"fresh observation required after prior refusal ({pv_reason}); moved without opening — "
                        "call look()/measure() before releasing"
                    )
                    kwargs = dict(kwargs)
                    kwargs["grip"] = None
                    kw = dict(kwargs)
                    embedded_open = False
        if (
            embedded_open
            and holding_before is True
            and self.cfg.enable_pre_open_chase
            and self.cfg.enable_pre_commit_gate
            and self.cfg.benchmark != "robodojo"
            and (self._consume_pending_receipt_fn is not None or self._on_rgb_frame_cb is not None)
        ):
            emb_rc = None
            if self._consume_pending_receipt_fn is not None:
                try:
                    try:
                        emb_rc = self._consume_pending_receipt_fn(arm)
                    except TypeError:
                        emb_rc = self._consume_pending_receipt_fn()
                except Exception:
                    emb_rc = None
            if emb_rc is None and self._on_rgb_frame_cb is not None:
                emb_rc = self._poll_pure_rgb_monitor(raw_dispatch, dispatch_lock, arm=arm)
            if (
                emb_rc is not None
                and bool(getattr(emb_rc, "accepted", False))
                and str(getattr(emb_rc, "action_taken", "") or "") in ("hot_swap", "abort_replan")
                and self._is_receipt_valid_for_binding(emb_rc, arm=arm, cur_sim_step=sim_step_before)
            ):
                self.stats["pre_commit_intercepts"] += 1
                self.stats["embedded_open_intercepts"] += 1
                res_g_emb = getattr(emb_rc, "residual_goal", None)
                hint_emb = ""
                if res_g_emb is not None and len(res_g_emb) >= 2:
                    hint_emb = f" (observed_new_xy=({float(res_g_emb[0]):.3f}, {float(res_g_emb[1]):.3f}))"
                embedded_open_block_reason = str(getattr(emb_rc, "reason", "") or "embedded_open_disturbance")
                embedded_open_blocked_note = (
                    f"[sys0_pre_commit_gate] embedded release blocked before goto(..., grip={kwargs.get('grip')!r}): "
                    f"{embedded_open_block_reason}{hint_emb}; moved without opening — verify target before releasing"
                )
                self._pending_open_verify_by_arm[arm] = (
                    cur_grasp_rev_emb,
                    sim_step_before,
                    self._frame_seq,
                    embedded_open_block_reason,
                )
                kwargs = dict(kwargs)
                kwargs["grip"] = None
                kw = dict(kwargs)
                embedded_open = False

        p_cur_est: Optional[np.ndarray] = None
        p_goal_est: Optional[np.ndarray] = None
        eff_kwargs = kwargs
        eff_args = args
        if cur_at is not None:
            p_cur = np.asarray(cur_at, dtype=np.float64)
            p_cur_est = p_cur
            p_goal = (
                np.asarray([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64)
                if xyz is not None
                else p_cur.copy()
            )
            if by is not None:
                p_goal = p_goal + np.asarray([float(by[0]), float(by[1]), float(by[2])], dtype=np.float64)
            if np.all(np.isfinite(p_goal)):
                p_goal_est = p_goal
                eff_kwargs = self._maybe_apply_loaded_lift_soft_ramp(
                    arm,
                    p_cur,
                    p_goal,
                    kwargs,
                    step_limit=ep_step_limit,
                    cur_angles_deg=cur_angles_deg,
                )
                kw = dict(eff_kwargs)

        # Codex P0-2 B: advance goal_rev and synchronize shared_state target on EVERY non-dry goto
        # (including ordinary non-segmented moves) so pre-commit evaluation never reads stale targets!
        with self._lock:
            cur_goal_rev = self._goal_rev_by_arm.get(str(arm), 0) + 1
            self._goal_rev_by_arm[str(arm)] = cur_goal_rev
        if p_goal_est is not None and arm in self.engine.dual_arm.channels:
            ch_sync = self.engine.dual_arm.channels[arm]
            prev_rpy_s = ch_sync.actual_tcp[3:6] if len(ch_sync.actual_tcp) >= 6 else (0.0, 0.0, 0.0)
            goal6_s = (
                float(p_goal_est[0]),
                float(p_goal_est[1]),
                float(p_goal_est[2]),
                float(prev_rpy_s[0]),
                float(prev_rpy_s[1]),
                float(prev_rpy_s[2]),
            )
            ch_sync.shared_state.hot_swap(goal6_s, phase_name="live_goto_cruise", respect_commit_lock=False)

        # Wave-7b Pure-FK Low-Altitude Side->Top Wrist Reorientation Clearance Lift (0 triggers on top-down grasps):
        # Fires ONLY when starting from a low tilted/side pose (z<=24cm, cur_pitch<=55deg) and a single
        # non-contact goto combines horizontal travel (>=6cm) with large wrist reorientation
        # (|dpitch|>=30deg or |droll|>=40deg). Never fires when already top-down (cur_pitch~90deg)!
        low_wrist_lift_steps = 0
        low_wrist_lift_note: Optional[str] = None
        if (
            self.cfg.enable_low_wrist_reorient_clearance
            and self.cfg.benchmark != "robodojo"
            and cur_at is not None
            and cur_angles_deg is not None
            and p_cur_est is not None
            and p_goal_est is not None
            and not bool(eff_kwargs.get("contact", False))
            and not bool(eff_kwargs.get("gentle", False))
        ):
            cur_p, cur_y, cur_r = cur_angles_deg
            tgt_p = float(kw["pitch"]) if kw.get("pitch") is not None else cur_p
            tgt_r = float(kw["roll"]) if kw.get("roll") is not None else cur_r
            dp_deg = abs(((tgt_p - cur_p + 180.0) % 360.0) - 180.0)
            dr_deg = abs(((tgt_r - cur_r + 180.0) % 360.0) - 180.0)
            horiz_pre = float(math.hypot(float(p_goal_est[0] - p_cur_est[0]), float(p_goal_est[1] - p_cur_est[1])))
            if (
                float(p_cur_est[2]) <= float(self.cfg.low_wrist_max_z_m)
                and float(cur_p) <= float(self.cfg.low_wrist_max_cur_pitch_deg)
                and horiz_pre >= float(self.cfg.low_wrist_min_horiz_m)
                and (
                    dp_deg >= float(self.cfg.low_wrist_min_dpitch_deg)
                    or dr_deg >= float(self.cfg.low_wrist_min_droll_deg)
                )
            ):
                z_lift = float(p_cur_est[2]) + float(self.cfg.low_wrist_lift_dz_m)
                r_xy = float(math.hypot(float(p_cur_est[0]), float(p_cur_est[1])))
                if r_xy > float(self.cfg.low_wrist_distal_r_xy_m):
                    z_lift = min(z_lift, float(self.cfg.low_wrist_distal_z_cap_m))
                if z_lift > float(p_cur_est[2]) + 0.02:
                    try:
                        lift_kw = {
                            "pitch": cur_p,
                            "yaw": cur_y,
                            "roll": cur_r,
                        }
                        mv_lift = self._call_goto_segment(
                            raw_dispatch,
                            dispatch_lock,
                            arm=arm,
                            seg_xyz=(float(p_cur_est[0]), float(p_cur_est[1]), z_lift),
                            base_kwargs=lift_kw,
                            grip_override=None,
                        )
                        low_wrist_lift_steps = int(getattr(mv_lift, "steps", 0) or 0)
                        at_l = getattr(mv_lift, "at", None)
                        if at_l is not None and len(at_l) >= 3:
                            cur_at = (float(at_l[0]), float(at_l[1]), float(at_l[2]))
                            p_cur_est = np.asarray(cur_at, dtype=np.float64)
                        else:
                            cur_at = (float(p_cur_est[0]), float(p_cur_est[1]), z_lift)
                            p_cur_est = np.asarray(cur_at, dtype=np.float64)
                        # If original call used relative `by=`, resolve to absolute `p_goal_est` so lift doesn't shift target!
                        if by is not None:
                            eff_kwargs = dict(eff_kwargs)
                            eff_kwargs.pop("by", None)
                            eff_kwargs.pop("xyz", None)
                            eff_args = ((float(p_goal_est[0]), float(p_goal_est[1]), float(p_goal_est[2])),)
                            kw = dict(eff_kwargs)
                        self.stats["low_wrist_clearance_lifts"] += 1
                        low_wrist_lift_note = (
                            f"[sys0_low_wrist_lift] lifted to z={z_lift:.3f}m before large wrist reorient "
                            f"(|Δpitch|={dp_deg:.0f}°, |Δroll|={dr_deg:.0f}°)"
                        )
                    except Exception as exc:
                        if self._is_episode_termination_exc(exc):
                            raise

        dist_m = (
            float(np.linalg.norm(p_goal_est - p_cur_est))
            if (p_cur_est is not None and p_goal_est is not None)
            else 0.0
        )
        horiz_m = (
            float(math.hypot(float(p_goal_est[0] - p_cur_est[0]), float(p_goal_est[1] - p_cur_est[1])))
            if (p_cur_est is not None and p_goal_est is not None)
            else 0.0
        )

        # Unified non-segmented gate: ensures short (<22cm) or vertical moves NEVER bypass
        # NotExecuted recovery (`yaw_flip_auto_retry` / zero-step IK hints / `blocked_inventory`).
        do_segmented = (
            want_segment
            and self._on_rgb_frame_cb is not None
            and not (self._is_tracking_armed_fn is not None and not self._is_tracking_armed_fn())
            and not bool(eff_kwargs.get("contact", False))
            and not bool(eff_kwargs.get("gentle", False))
            and cur_at is not None
            and p_goal_est is not None
            and dist_m >= self.cfg.segment_min_trigger_m
            and horiz_m >= self.cfg.segment_min_horiz_m
        )

        # S6 1-Shot Pre-Descend wrist visual XY refinement (<20ms CPU, pure RGB, empty pre-grasp descent only)
        pre_descend_note: Optional[str] = None
        if (
            self.pre_descend.cfg.enabled
            and not do_segmented
            and p_cur_est is not None
            and p_goal_est is not None
            and not bool(holding_before)
            and not bool(eff_kwargs.get("contact", False))
        ):
            _, _, g_rev_pd, _, _, _ = self.get_binding_tuple(arm, sim_step_before)
            grasp_id_pd = (
                f"{arm}:{g_rev_pd}:{round(float(p_goal_est[0]), 2):.2f}:{round(float(p_goal_est[1]), 2):.2f}"
            )
            refined_xyz, pd_res = self.pre_descend.maybe_refine_target(
                arm,
                p_cur_est,
                p_goal_est,
                grasp_id=grasp_id_pd,
                carrying=bool(holding_before),
                contact=bool(eff_kwargs.get("contact", False)),
                dry_run=False,
                host=self._bound_host,
            )
            if pd_res is not None and pd_res.applied:
                self.stats["pre_descend_applied"] += 1
                p_goal_est = np.asarray(refined_xyz, dtype=np.float64)
                eff_kwargs = dict(eff_kwargs)
                eff_kwargs.pop("by", None)
                eff_kwargs.pop("xyz", None)
                eff_args = (arm, refined_xyz) if self.cfg.benchmark == "robodojo" else (refined_xyz,)
                pre_descend_note = (
                    f"[sys0_pre_descend] wrist-RGB 1-shot XY refine ({pd_res.correction_norm_mm:.1f}mm, "
                    f"{pd_res.latency_ms:.1f}ms)"
                )

        if not do_segmented:
            dz_est = (
                float(p_goal_est[2] - p_cur_est[2])
                if (p_cur_est is not None and p_goal_est is not None)
                else None
            )
            drv_live = self._live_driver()
            carrying_s1 = bool(holding_before)
            if not carrying_s1 and drv_live is not None and hasattr(drv_live, "carrying"):
                try:
                    carrying_s1 = bool(drv_live.carrying(arm))
                except Exception:
                    pass
            try:
                from robodive_v2.sys0.chunked_bridge import driver_safe_z

                _z_safe_goto = driver_safe_z(drv_live)
                with self.speed_controller.scoped_speed(
                    drv_live,
                    carrying=carrying_s1,
                    contact=bool(eff_kwargs.get("contact", False)),
                    gentle=bool(eff_kwargs.get("gentle", False)),
                    dist_m=dist_m if (p_cur_est is not None and p_goal_est is not None) else None,
                    dz_m=dz_est,
                    horiz_m=horiz_m if (p_cur_est is not None and p_goal_est is not None) else None,
                    closing_grip=bool(embedded_close),
                    start_z=float(p_cur_est[2]) if p_cur_est is not None else None,
                    final_z=float(p_goal_est[2]) if p_goal_est is not None else None,
                    z_safe=_z_safe_goto,
                ) as _spd_tag:
                    if _spd_tag == "v4_empty":
                        self.stats["v4_adaptive_fast_moves"] += 1
                    elif _spd_tag.startswith("v2"):
                        self.stats["v4_adaptive_v2_moves"] += 1
                    with dispatch_lock:
                        mv = raw_dispatch("goto", eff_args, eff_kwargs)
            except Exception as exc:
                if (
                    p_goal_est is not None
                    and getattr(exc, "kind", None) == "NotExecuted"
                    and hasattr(exc, "text")
                ):
                    exc_low = str(getattr(exc, "text", "")).lower()
                    # Wave-7b (`Bug 11`): empty-hand NotExecuted transparent same-turn SO(3) `finger_flip()`
                    # auto-retry: uses `yaw±180°` ONLY when vertical (`|pitch|>=89°`) and `roll±180°` about
                    # tool approach axis when tilted (`|pitch|<89°`); skips if pitch unknown or holding.
                    ch_cur = self.engine.dual_arm.channels.get(arm)
                    is_holding_now = bool(ch_cur.is_holding) if ch_cur is not None else False
                    has_up_alts = self._has_upstream_alternatives(exc_low)
                    if (
                        self.cfg.enable_empty_yaw_flip_retry
                        and (not is_holding_now)
                        and (not (self.cfg.benchmark == "robodojo" and has_up_alts))
                        and ("stretched almost straight now" not in exc_low)
                    ):
                        eff_p = kw.get("pitch") if kw.get("pitch") is not None else (cur_angles_deg[0] if cur_angles_deg is not None else None)
                        eff_y = kw.get("yaw") if kw.get("yaw") is not None else (cur_angles_deg[1] if cur_angles_deg is not None else None)
                        eff_r = kw.get("roll") if kw.get("roll") is not None else (cur_angles_deg[2] if cur_angles_deg is not None else None)
                        flip_res = self._so3_finger_flip(eff_p, eff_y, eff_r)
                        if flip_res is not None:
                            fp, fy, fr, flbl = flip_res
                            try:
                                kw_dry = dict(kw)
                                kw_dry.pop("xyz", None)
                                kw_dry.pop("by", None)
                                kw_dry.pop("arm", None)
                                kw_dry["dry_run"] = True
                                if fp is not None:
                                    kw_dry["pitch"] = fp
                                if fy is not None:
                                    kw_dry["yaw"] = fy
                                if fr is not None:
                                    kw_dry["roll"] = fr
                                probe_args = (
                                    (arm, (float(p_goal_est[0]), float(p_goal_est[1]), float(p_goal_est[2])))
                                    if self.cfg.benchmark == "robodojo"
                                    else ((float(p_goal_est[0]), float(p_goal_est[1]), float(p_goal_est[2])),)
                                )
                                with dispatch_lock:
                                    dry_res = raw_dispatch("goto", probe_args, kw_dry)
                                if bool(getattr(dry_res, "reached", False)):
                                    kw_live = dict(eff_kwargs)
                                    if fy is not None:
                                        kw_live["yaw"] = fy
                                    if fr is not None:
                                        kw_live["roll"] = fr
                                    with dispatch_lock:
                                        mv_flip = raw_dispatch("goto", eff_args, kw_live)
                                    self.stats["yaw_flip_auto_retries"] += 1
                                    if low_wrist_lift_steps > 0 and hasattr(mv_flip, "steps"):
                                        try:
                                            mv_flip.steps = int(getattr(mv_flip, "steps", 0) or 0) + low_wrist_lift_steps
                                        except Exception:
                                            pass
                                    if hasattr(mv_flip, "notes") and isinstance(mv_flip.notes, list):
                                        if low_wrist_lift_note:
                                            mv_flip.notes.append(low_wrist_lift_note)
                                        mv_flip.notes.append(
                                            f"[sys0_yaw_flip_retry] auto-recovered empty-hand NotExecuted via {flbl}"
                                        )
                                    return self._finalize_goto_move(
                                        raw_dispatch,
                                        dispatch_lock,
                                        arm=arm,
                                        move_obj=mv_flip,
                                        target_xyz=p_goal_est,
                                        pitch_deg=kw_live.get("pitch"),
                                        yaw_deg=kw_live.get("yaw"),
                                        start_z=float(p_cur_est[2]) if p_cur_est is not None else None,
                                        start_xyz=p_cur_est,
                                        is_contact_cmd=bool(kw_live.get("contact", False)),
                                        st0_present=(st0 is not None),
                                        sim_step_before=sim_step_before,
                                        holding_before=holding_before,
                                        embedded_open=embedded_open,
                                        embedded_close=embedded_close,
                                        grasp_width_before=grasp_width_before,
                                    )
                            except Exception as exc_flip:
                                if self._is_episode_termination_exc(exc_flip):
                                    raise
                    if "stretched almost straight now" in exc_low:
                        self.stats["ik_unreachable_hints"] += 1
                        hint = (
                            "[sys0_ik_hint] elbow is locked near straight by arm controller; "
                            "after recovering with home(), re-approach with a slightly closer XY or "
                            "tilted pitch (60-75 deg) to avoid re-entering full extension"
                        )
                    else:
                        hint = self._probe_nearby_reachable_hint(
                            raw_dispatch,
                            dispatch_lock,
                            arm=arm,
                            p_goal=p_goal_est,
                            base_kwargs=kw,
                            p_cur=p_cur_est,
                            cur_angles_deg=cur_angles_deg,
                            exc_text=exc_low,
                        )
                    extra_lines: List[str] = []
                    if hint:
                        extra_lines.append(hint)
                    elif str(arm) in self._last_safe_tcp_by_arm:
                        ls = self._last_safe_tcp_by_arm[str(arm)]
                        extra_lines.append(
                            f"[sys0_last_safe_tcp] retreat to last known safe pose ({ls[0]:.3f}, {ls[1]:.3f}, {ls[2]:.3f}) "
                            "instead of burning steps on home()"
                        )
                    if self.cfg.enable_blocked_inventory:
                        inv_note = self.blocked_inventory.record_failure(
                            arm,
                            str(getattr(exc, "text", "")),
                            pose_xyz=p_goal_est,
                            pitch_deg=kw.get("pitch"),
                            yaw_deg=kw.get("yaw"),
                            reachable_hint=hint,
                            is_contact_failure=True,
                        )
                        if inv_note:
                            self.stats["blocked_inventory_notes"] += 1
                            extra_lines.append(inv_note)
                    hr_note = self._check_wrist_headroom_note(arm)
                    if hr_note:
                        extra_lines.append(hr_note)
                    if extra_lines:
                        new_text = f"{exc.text}\n  " + "\n  ".join(extra_lines)
                        exc.text = new_text
                        exc.args = (new_text,)
                raise
            if low_wrist_lift_steps > 0 and hasattr(mv, "steps"):
                try:
                    mv.steps = int(getattr(mv, "steps", 0) or 0) + low_wrist_lift_steps
                except Exception:
                    pass
            if low_wrist_lift_note and hasattr(mv, "notes") and isinstance(mv.notes, list):
                mv.notes.append(low_wrist_lift_note)
            if pre_descend_note and hasattr(mv, "notes") and isinstance(mv.notes, list):
                mv.notes.append(pre_descend_note)
            if embedded_open_blocked_note and hasattr(mv, "notes") and isinstance(mv.notes, list):
                mv.notes.append(embedded_open_blocked_note)
            # S6 Auto-Insert: pure-proprioception alternating micro-twist + micro-spiral on rim jam
            if (
                self.cfg.enable_auto_insert
                and bool(holding_before)
                and (bool(eff_kwargs.get("contact", False)) or bool(eff_kwargs.get("gentle", False)))
                and p_cur_est is not None
                and p_goal_est is not None
                and -0.065 <= float(p_goal_est[2] - p_cur_est[2]) < -0.005
                and horiz_m <= 0.045
                and bool(getattr(mv, "blocked", False))
                and (not bool(getattr(mv, "dropped", False)))
                and float(self.cfg.auto_insert_min_lag_mm)
                <= float(getattr(mv, "lag_mm", 0.0) or 0.0)
                <= float(self.cfg.auto_insert_max_lag_mm)
            ):
                mv = self._run_auto_insert_recovery(
                    raw_dispatch,
                    dispatch_lock,
                    arm=arm,
                    move_obj=mv,
                    target_xyz=p_goal_est,
                    base_kwargs=eff_kwargs,
                    cur_angles_deg=cur_angles_deg,
                )
            return self._finalize_goto_move(
                raw_dispatch,
                dispatch_lock,
                arm=arm,
                move_obj=mv,
                target_xyz=p_goal_est,
                pitch_deg=kw.get("pitch"),
                yaw_deg=kw.get("yaw"),
                start_z=float(p_cur_est[2]) if p_cur_est is not None else None,
                start_xyz=p_cur_est,
                is_contact_cmd=bool(eff_kwargs.get("contact", False)),
                st0_present=(st0 is not None),
                sim_step_before=sim_step_before,
                holding_before=holding_before,
                embedded_open=embedded_open,
                embedded_close=embedded_close,
                grasp_width_before=grasp_width_before,
                embedded_open_block_reason=embedded_open_block_reason,
            )

        p_cur = np.asarray(cur_at, dtype=np.float64)
        p_goal = p_goal_est.copy()
        n_segs = min(self.cfg.max_segments, max(2, int(math.ceil(dist_m / max(0.03, self.cfg.segment_length_m)))))
        self.stats["segmented_gotos"] += 1

        # Keep Sys0 shared_state synced to active target for sub-ms hot_swap math
        if arm in self.engine.dual_arm.channels:
            ch = self.engine.dual_arm.channels[arm]
            prev_rpy = ch.actual_tcp[3:6] if len(ch.actual_tcp) >= 6 else (0.0, 0.0, 0.0)
            goal6 = (float(p_goal[0]), float(p_goal[1]), float(p_goal[2]), prev_rpy[0], prev_rpy[1], prev_rpy[2])
            ch.shared_state.hot_swap(goal6, phase_name="live_goto_cruise", respect_commit_lock=False)

        orig_grip = kw.get("grip")
        total_steps = low_wrist_lift_steps
        accumulated_notes: List[str] = [low_wrist_lift_note] if low_wrist_lift_note else []
        last_move = None
        pending_waypoints: List[np.ndarray] = [
            p_cur + (float(i + 1) / float(n_segs)) * (p_goal - p_cur)
            for i in range(n_segs)
        ]
        seg_idx = 0
        hotswaps_this_goto = 0
        seg_holding_after: Optional[bool] = None
        seg_step_after = 0
        while pending_waypoints:
            seg_pt = pending_waypoints.pop(0)
            is_last_seg = len(pending_waypoints) == 0
            seg_xyz = (float(seg_pt[0]), float(seg_pt[1]), float(seg_pt[2]))
            # Send grip only on first segment (empty-hand open on approach) or last segment (close or loaded release!)
            grip_arg = None
            if orig_grip is not None:
                is_open_cmd, _ = self._classify_grip_cmd(orig_grip)
                if is_open_cmd and holding_before is True:
                    if is_last_seg:
                        grip_arg = orig_grip
                elif (is_open_cmd and seg_idx == 0) or ((not is_open_cmd) and is_last_seg):
                    grip_arg = orig_grip

            last_move = self._call_goto_segment(
                raw_dispatch,
                dispatch_lock,
                arm=arm,
                seg_xyz=seg_xyz,
                base_kwargs=kw,
                grip_override=grip_arg,
            )
            total_steps += int(getattr(last_move, "steps", 0) or 0)
            at_now = getattr(last_move, "at", None)
            if at_now is not None and len(at_now) >= 3:
                p_cur = np.asarray([float(at_now[0]), float(at_now[1]), float(at_now[2])], dtype=np.float64)

            if (holding_before is True and not embedded_open) or (grip_arg is not None):
                try:
                    with dispatch_lock:
                        st_seg = raw_dispatch("state", (), {})
                    self._sync_engine_state(st_seg, arm)
                    seg_holding_after = self._extract_holding(st_seg, arm)
                    seg_step_after = max(seg_step_after, self._current_sim_step(st_seg))
                except Exception as exc_seg:
                    if self._is_episode_termination_exc(exc_seg):
                        raise

            # Stop immediately if HexaShell reported blocked/dropped/slipped-out (solid grasps >= 1.2cm)
            seg_dropped = self._detect_payload_drop(
                last_move,
                holding_before=holding_before,
                holding_after=seg_holding_after,
                intentional_release=embedded_open,
                grasp_width_m=grasp_width_before,
                min_grasp_width_m=float(self.cfg.rekep_drop_min_grasp_width_m),
            )
            if bool(getattr(last_move, "blocked", False)) or seg_dropped:
                break

            # Between segments: poll live pure-RGB monitor for dynamic target shift / sudden obstacle!
            if pending_waypoints and hotswaps_this_goto < 2 and seg_idx < self.cfg.max_segments + 1:
                receipt = self._poll_pure_rgb_monitor(raw_dispatch, dispatch_lock, arm=arm)
                if (
                    receipt is not None
                    and bool(getattr(receipt, "accepted", False))
                    and self._is_receipt_valid_for_binding(
                        receipt,
                        arm=arm,
                        cur_sim_step=max(seg_step_after, self._current_sim_step(None)),
                    )
                ):
                    action_taken = str(getattr(receipt, "action_taken", "") or "")
                    if (
                        action_taken in ("hot_swap", "abort_replan")
                        and holding_before is True
                        and embedded_open
                        and self.cfg.enable_pre_open_chase
                        and self.cfg.enable_pre_commit_gate
                    ):
                        self.stats["pre_commit_intercepts"] += 1
                        self.stats["embedded_open_intercepts"] += 1
                        embedded_open_block_reason = str(getattr(receipt, "reason", "") or "midmotion_disturbance")
                        embedded_open_blocked_note = (
                            f"[sys0_pre_commit_gate] embedded release blocked mid-motion: "
                            f"{embedded_open_block_reason}; verify target before releasing"
                        )
                        orig_grip = None
                        embedded_open = False
                    if action_taken == "hot_swap":
                        res_goal = getattr(receipt, "residual_goal", None)
                        if res_goal is not None and len(res_goal) >= 3:
                            new_goal = np.asarray([float(res_goal[0]), float(res_goal[1]), float(res_goal[2])], dtype=np.float64)
                            if float(np.linalg.norm(new_goal - p_goal)) >= 0.01:
                                p_goal = new_goal
                                hotswaps_this_goto += 1
                                self.stats["midmotion_hot_swaps"] += 1
                                # Codex P0-2 A / P0-3 #3: record (goal_rev, obs_step, xy) so identical shift
                                # is not double-applied at pre-commit while a genuinely NEW later shift still runs!
                                self._applied_midmotion_shift_by_arm[str(arm)] = (
                                    cur_goal_rev,
                                    int(getattr(receipt, "obs_step", 0) or 0),
                                    (float(p_goal[0]), float(p_goal[1])),
                                )
                                horiz_err = float(math.hypot(float(p_goal[0] - p_cur[0]), float(p_goal[1] - p_cur[1])))
                                # Wave-7 RoboLive altitude-hold air re-alignment + VoxPoser backward-waypoint pruning
                                if (
                                    self.cfg.enable_air_realign_hotswap
                                    and float(p_cur[2]) > float(p_goal[2]) + 0.03
                                    and horiz_err >= 0.015
                                ):
                                    z_hold = max(float(p_cur[2]), float(p_goal[2]) + 0.04)
                                    wp_hold = np.array([float(p_goal[0]), float(p_goal[1]), z_hold], dtype=np.float64)
                                    pruned = prune_backward_waypoints(p_cur, [wp_hold, p_goal], goal_xyz=p_goal)
                                    pending_waypoints = pruned
                                    self.stats["air_realign_hotswaps"] += 1
                                    accumulated_notes.append(
                                        f"[sys0_preempt] altitude-hold air re-align (z={z_hold:.3f}) -> "
                                        f"({p_goal[0]:.3f}, {p_goal[1]:.3f}, {p_goal[2]:.3f})"
                                    )
                                else:
                                    rem_n = max(1, len(pending_waypoints))
                                    raw_wps = [
                                        p_cur + (float(k + 1) / float(rem_n)) * (p_goal - p_cur)
                                        for k in range(rem_n)
                                    ]
                                    pending_waypoints = prune_backward_waypoints(p_cur, raw_wps, goal_xyz=p_goal)
                                    accumulated_notes.append(
                                        f"[sys0_preempt] mid-flight hot_swap chase -> ({p_goal[0]:.3f}, {p_goal[1]:.3f}, {p_goal[2]:.3f})"
                                    )
                    elif action_taken == "abort_replan":
                        self.stats["midmotion_aborts"] += 1
                        accumulated_notes.append(
                            f"[sys0_preempt] aborted remaining {len(pending_waypoints)} segment(s) for replan: "
                            f"{getattr(receipt, 'reason', 'disturbance')}"
                        )
                        if hasattr(last_move, "reached"):
                            try:
                                last_move.reached = False
                            except Exception:
                                pass
                        break
            seg_idx += 1

        if last_move is not None:
            if hasattr(last_move, "steps"):
                try:
                    last_move.steps = total_steps
                except Exception:
                    pass
            if accumulated_notes and hasattr(last_move, "notes") and isinstance(last_move.notes, list):
                last_move.notes.extend(accumulated_notes)
            if embedded_open_blocked_note and hasattr(last_move, "notes") and isinstance(last_move.notes, list):
                last_move.notes.append(embedded_open_blocked_note)
        return self._finalize_goto_move(
            raw_dispatch,
            dispatch_lock,
            arm=arm,
            move_obj=last_move,
            target_xyz=p_goal,
            pitch_deg=kw.get("pitch"),
            yaw_deg=kw.get("yaw"),
            start_z=float(p_cur_est[2]) if p_cur_est is not None else None,
            start_xyz=p_cur_est,
            is_contact_cmd=bool(eff_kwargs.get("contact", False)),
            st0_present=(st0 is not None),
            sim_step_before=sim_step_before,
            holding_before=holding_before,
            embedded_open=embedded_open,
            embedded_close=embedded_close,
            known_holding_after=seg_holding_after,
            known_step_after=seg_step_after,
            grasp_width_before=grasp_width_before,
            embedded_open_block_reason=embedded_open_block_reason,
        )

    def _finalize_goto_move(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        *,
        arm: str,
        move_obj: Any,
        target_xyz: Optional[Sequence[float]],
        pitch_deg: Optional[float],
        yaw_deg: Optional[float],
        start_z: Optional[float],
        start_xyz: Optional[Sequence[float]] = None,
        is_contact_cmd: bool = False,
        st0_present: bool,
        sim_step_before: int,
        holding_before: Optional[bool],
        embedded_open: bool,
        embedded_close: bool,
        known_holding_after: Optional[bool] = None,
        known_step_after: int = 0,
        grasp_width_before: Optional[float] = None,
        embedded_open_block_reason: Optional[str] = None,
    ) -> Any:
        """Sync live TCP, true absolute sim step, embedded grip rev, and P0-A drop detection after `goto`."""
        holding_after = known_holding_after
        sim_step_after = int(known_step_after or 0)
        st_after: Any = None
        at_end = getattr(move_obj, "at", None) if move_obj is not None else None
        if at_end is not None and len(at_end) >= 3 and arm in self.engine.dual_arm.channels:
            ch_e = self.engine.dual_arm.channels[arm]
            prev_rpy_e = ch_e.actual_tcp[3:6] if len(ch_e.actual_tcp) >= 6 else (0.0, 0.0, 0.0)
            ch_e.actual_tcp = (
                float(at_end[0]),
                float(at_end[1]),
                float(at_end[2]),
                float(prev_rpy_e[0]),
                float(prev_rpy_e[1]),
                float(prev_rpy_e[2]),
            )

        need_post_state = (
            holding_after is None
            and (
                (holding_before is True and not embedded_open and self.cfg.enable_rekep_drop_invariant_abort)
                or embedded_open
                or embedded_close
            )
        )
        if need_post_state:
            try:
                with dispatch_lock:
                    st_after = raw_dispatch("state", (), {})
                self._sync_engine_state(st_after, arm)
                holding_after = self._extract_holding(st_after, arm)
                sim_step_after = max(sim_step_after, self._current_sim_step(st_after))
            except Exception as exc:
                if self._is_episode_termination_exc(exc):
                    raise

        # P0-2 / P0-3: ALWAYS store TRUE absolute sim step (NEVER bare `Move.steps` duration or stale pre-move cache!).
        live_fn_step = self._current_sim_step(None) if self._get_sim_step_fn is not None else 0
        sim_step_after = max(sim_step_after, live_fn_step)
        move_dur = int(getattr(move_obj, "steps", 0) or 0) if move_obj is not None else 0
        abs_end_step = max(
            sim_step_after,
            (sim_step_before + move_dur) if st0_present else 0,
        )
        if abs_end_step > 0:
            self._last_motion_end_step_by_arm[str(arm)] = max(
                self._last_motion_end_step_by_arm.get(str(arm), 0), abs_end_step
            )
            self._last_known_sim_step = max(self._last_known_sim_step, abs_end_step)

        # Codex #5 P0-C: stamp persistent fresh-observation lock at post-move step when embedded open
        # was stripped so an immediate `gripper('open')` right after the grip-stripped move still requires
        # a fresh observation (`look()`/`measure()` or another move)!
        if embedded_open_block_reason is not None:
            _, _, g_rev_now, _, _, _ = self.get_binding_tuple(arm, abs_end_step)
            self._pending_open_verify_by_arm[arm] = (
                g_rev_now,
                abs_end_step,
                self._frame_seq,
                embedded_open_block_reason,
            )

        # P0-3 #2: embedded `goto(..., grip=...)` advances grasp_rev & clears stale retry keys just like `gripper()`.
        if embedded_open:
            self._last_pre_open_key_by_arm.pop(arm, None)
            self._pending_open_verify_by_arm.pop(arm, None)
            with self._lock:
                self._grasp_rev_by_arm[str(arm)] = self._grasp_rev_by_arm.get(str(arm), 0) + 1
                self._grasp_width_m_by_arm.pop(str(arm), None)
        elif embedded_close:
            self._last_pre_close_key_by_arm.pop(arm, None)
            if holding_after is True:
                w_emb = self._extract_grasp_width_m(st_after, arm)
                with self._lock:
                    self._grasp_rev_by_arm[str(arm)] = self._grasp_rev_by_arm.get(str(arm), 0) + 1
                    if w_emb is not None:
                        self._grasp_width_m_by_arm[str(arm)] = w_emb

        res_mv = self._annotate_corridor_guard(
            arm,
            move_obj,
            target_xyz=target_xyz,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            start_z=start_z,
            start_xyz=start_xyz,
            is_contact_cmd=is_contact_cmd,
            holding_before=holding_before,
            holding_after=holding_after,
            intentional_release=embedded_open,
            grasp_width_m=grasp_width_before,
        )
        # Codex #5 P0-D: intercept `contact_micro_stall` directly inside dispatch so a Python `for` loop
        # inside one cell CANNOT run 20 consecutive contact micro-moves burning 180 steps!
        stall_n = self._micro_stall_streak_by_arm.get(str(arm), 0)
        if stall_n >= int(self.cfg.micro_stall_abort_streak):
            self.stats["micro_stall_aborts"] += 1
            msg = (
                f"[sys0_micro_stall] aborted diminishing contact micro-step stall loop on arm={arm} "
                f"({stall_n} consecutive moves <{self.cfg.micro_stall_max_disp_m*100:.1f}cm each); "
                "stop micro-stepping, retract slightly and re-plan approach"
            )
            try:
                from hexashell.kernel.host import CallFailed

                raise CallFailed("RobotError", msg)
            except ImportError:
                raise RuntimeError(msg)
        return res_mv

    def _make_refused_grip(
        self,
        *,
        arm: str,
        note: str,
        steps_left: Optional[int] = None,
        holding: bool = False,
        opening: float = 1.0,
        steps: int = 0,
        state_obj: Any = None,
    ) -> Any:
        """Build a 100% wire-compatible HexaShell `Grip` preserving measured state & consumed steps (P0-3)."""
        eff_holding = bool(holding)
        eff_opening = float(opening)
        eff_width = 0.03 if eff_holding else (0.089 if self.cfg.benchmark == "robodojo" else 0.08)
        eff_steps_left = steps_left
        if state_obj is not None:
            sub = getattr(state_obj, arm, None) if arm in ("left", "right") else None
            tgt_st = sub if sub is not None else state_obj
            h_m = getattr(tgt_st, "holding", None)
            if h_m is not None:
                eff_holding = bool(h_m)
            g_m = getattr(tgt_st, "gripper", None)
            if isinstance(g_m, (int, float)) and math.isfinite(float(g_m)):
                eff_opening = float(g_m)
            w_m = getattr(tgt_st, "width_m", None)
            if isinstance(w_m, (int, float)) and math.isfinite(float(w_m)):
                eff_width = float(w_m)
            sl_m = getattr(state_obj, "steps_left", None)
            if eff_steps_left is None and isinstance(sl_m, int):
                eff_steps_left = sl_m

        if self.cfg.benchmark == "robodojo":
            from hexashell.robot.results import Grip as RdGrip

            return RdGrip(
                arm=arm,
                opening=eff_opening,
                width_m=eff_width,
                holding=eff_holding,
                steps=int(steps),
                goal=0.0 if eff_holding else 1.0,
                steps_left=eff_steps_left,
                notes=[note],
                refused=True,
            )
        from hexashell.benches.results import Grip as BenchGrip

        return BenchGrip(
            opening=eff_opening,
            width_m=eff_width,
            holding=eff_holding,
            goal=0.0 if eff_holding else 1.0,
            steps=int(steps),
            steps_left=eff_steps_left,
            notes=[note],
        )

    @staticmethod
    def _is_episode_termination_exc(exc: BaseException) -> bool:
        if isinstance(exc, (StopIteration, SystemExit, KeyboardInterrupt)):
            return True
        if type(exc).__name__ == "Stop":
            return True
        try:
            from hexashell.kernel.host import Stop as HexaShellStop

            if isinstance(exc, HexaShellStop):
                return True
        except Exception:
            pass
        low = str(exc).lower()
        return any(tok in low for tok in ("episode_over", "episode ended", "step limit", "budget exhausted"))

    def _dispatch_gripper(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """Run Pre-Close / Pre-Open commit-time gate before locking into gripper, plus D17 backoff."""
        if self.cfg.benchmark == "robodojo":
            arm = str(args[0]) if len(args) >= 1 else str(kwargs.get("arm", "left"))
            opening = args[1] if len(args) >= 2 else kwargs.get("opening", "close")
        else:
            arm = "single"
            opening = args[0] if len(args) >= 1 else kwargs.get("opening", "close")

        is_open, is_close = self._classify_grip_cmd(opening)

        # Wave-5 <1ms Cached-Support Release Floor guard (prevents accidental high mid-air release):
        # Strictly passive unless `get_support_surface_z_fn` returns a known local surface Z at (x, y);
        # once-only per-pose rule guarantees intentional elevated drops are NEVER deadlocked.
        if (
            is_open
            and self.cfg.enable_release_floor_guard
            and self._get_support_surface_z_fn is not None
        ):
            try:
                with dispatch_lock:
                    st_open = raw_dispatch("state", (), {})
                at_open = self._sync_engine_state(st_open, arm)
                ch_open = self.engine.dual_arm.channels.get(arm)
                is_holding_now = bool(ch_open.is_holding) if ch_open is not None else False
                if is_holding_now and at_open is not None:
                    cur_xy_open = (float(at_open[0]), float(at_open[1]))
                    prev_rf_xy = self._last_release_floor_xy_by_arm.get(arm)
                    skip_rf = False
                    if prev_rf_xy is not None:
                        if math.hypot(cur_xy_open[0] - prev_rf_xy[0], cur_xy_open[1] - prev_rf_xy[1]) <= 0.035:
                            skip_rf = True
                            self._last_release_floor_xy_by_arm.pop(arm, None)
                        else:
                            self._last_release_floor_xy_by_arm.pop(arm, None)
                    if not skip_rf:
                        sup_z = self._get_support_surface_z_fn(cur_xy_open)
                        if sup_z is not None and math.isfinite(float(sup_z)):
                            clearance_m = float(at_open[2]) - float(sup_z)
                            if clearance_m > float(self.cfg.release_floor_max_height_m):
                                self.stats["release_floor_guards"] += 1
                                self._last_release_floor_xy_by_arm[arm] = cur_xy_open
                                note = (
                                    f"[sys0_release_floor] arm is {clearance_m*100:.1f}cm above cached support "
                                    f"(z={float(sup_z):.3f}) while holding; descend before opening "
                                    "(opening again here will release)"
                                )
                                return self._make_refused_grip(
                                    arm=arm,
                                    note=note,
                                    holding=True,
                                    opening=0.25,
                                )
            except Exception as exc:
                if self._is_episode_termination_exc(exc):
                    raise

        # Pre-Close / Pre-Open visual check BEFORE entering commit_lock (Codex P0-2 & P0-3 hardened):
        # 1) Retry suppression is bound to `(xy, grasp_rev, goal_rev, anchor_id, obs_step)` — ONLY suppresses
        #    a refusal for the SAME grasp, target revision, and active anchor!
        # 2) Every receipt is provenance-validated against `(episode, arm, grasp_rev, anchor_id, goal_rev, obs_step, generation)`.
        # 3) Pre-Open NEVER auto-shifts-and-drops (refuse-once + observed_new_xy); Pre-Close chase verifies
        #    BOTH legs (`reached and not blocked`), tracks real consumed steps, and never falls through on failure.
        chase_note = ""
        chase_steps = 0
        cur_xy_pre: Optional[Tuple[float, float]] = None
        st_chk: Any = None
        cur_sim_step = 0
        skip_gate_retry = False
        want_pre_open_gate = False
        _, _, cur_grasp_rev, cur_anchor, cur_goal_rev, _ = self.get_binding_tuple(arm)
        if is_close or (is_open and self.cfg.enable_pre_open_chase):
            try:
                with dispatch_lock:
                    st_chk = raw_dispatch("state", (), {})
                cur_sim_step = self._current_sim_step(st_chk)
                at_chk = self._sync_engine_state(st_chk, arm)
                ch_chk = self.engine.dual_arm.channels.get(arm)
                is_holding_pre = bool(ch_chk.is_holding) if ch_chk is not None else False
                want_pre_open_gate = bool(is_open and self.cfg.enable_pre_open_chase and is_holding_pre)
                if want_pre_open_gate and self.cfg.enable_pre_commit_gate and self.cfg.benchmark != "robodojo":
                    # Codex #5 P0-C: enforce persistent fresh-observation lock after ANY prior
                    # refused loaded open, completely INDEPENDENT of whether another receipt exists!
                    pv_open = self._pending_open_verify_by_arm.get(arm)
                    if pv_open is not None:
                        pv_grasp, pv_step, pv_frame, pv_reason = pv_open
                        if pv_grasp != cur_grasp_rev or cur_sim_step > pv_step or self._frame_seq > pv_frame:
                            self._pending_open_verify_by_arm.pop(arm, None)
                        else:
                            self.stats["pre_commit_intercepts"] += 1
                            if at_chk is not None:
                                self._last_pre_open_key_by_arm[arm] = (
                                    float(at_chk[0]),
                                    float(at_chk[1]),
                                    cur_grasp_rev,
                                    cur_goal_rev,
                                    cur_anchor,
                                    cur_sim_step,
                                    self._frame_seq,
                                )
                            note_pv = (
                                f"[sys0_pre_commit_gate] fresh observation required before retrying "
                                f"gripper({opening!r}) after refusal ({pv_reason}); "
                                "call look()/measure() or reposition before releasing"
                            )
                            return self._make_refused_grip(
                                arm=arm,
                                holding=True,
                                opening=0.25,
                                steps=0,
                                state_obj=st_chk,
                                note=note_pv,
                            )
                if at_chk is not None and (is_close or want_pre_open_gate):
                    cur_xy_pre = (float(at_chk[0]), float(at_chk[1]))
                    key_map = self._last_pre_close_key_by_arm if is_close else self._last_pre_open_key_by_arm
                    prev_key = key_map.get(arm)
                    if prev_key is not None:
                        px, py, p_grasp, p_goal, p_anc, p_obs_step, p_frame_seq = prev_key
                        d_retry = math.hypot(cur_xy_pre[0] - px, cur_xy_pre[1] - py)
                        # Codex #4 P0-C: refused `open` (irreversible release) MUST require strictly fresh
                        # evidence (sim_step advanced OR fresh look/image/measure frame observed) before retry!
                        has_fresh_obs = (
                            (cur_sim_step > p_obs_step or self._frame_seq > p_frame_seq)
                            if want_pre_open_gate
                            else (cur_sim_step >= p_obs_step)
                        )
                        if (
                            d_retry <= 0.035
                            and p_grasp == cur_grasp_rev
                            and p_goal == cur_goal_rev
                            and p_anc == cur_anchor
                            and has_fresh_obs
                        ):
                            skip_gate_retry = True
                            key_map.pop(arm, None)
                        elif (
                            d_retry >= 0.05
                            or p_grasp != cur_grasp_rev
                            or p_goal != cur_goal_rev
                            or p_anc != cur_anchor
                        ):
                            key_map.pop(arm, None)
            except Exception as exc:
                if self._is_episode_termination_exc(exc):
                    raise

        if (
            self.cfg.enable_pre_commit_gate
            and self.cfg.benchmark != "robodojo"
            and (is_close or want_pre_open_gate)
            and (not skip_gate_retry)
            and (self._consume_pending_receipt_fn is not None or self._on_rgb_frame_cb is not None)
        ):
            receipt = None
            if self._consume_pending_receipt_fn is not None:
                try:
                    try:
                        receipt = self._consume_pending_receipt_fn(arm)
                    except TypeError:
                        receipt = self._consume_pending_receipt_fn()
                except Exception:
                    receipt = None
            if receipt is None and self._on_rgb_frame_cb is not None:
                receipt = self._poll_pure_rgb_monitor(raw_dispatch, dispatch_lock, arm=arm)

            if (
                receipt is not None
                and bool(getattr(receipt, "accepted", False))
                and self._is_receipt_valid_for_binding(receipt, arm=arm, cur_sim_step=cur_sim_step)
            ):
                action_taken = str(getattr(receipt, "action_taken", "") or "")
                res_goal = getattr(receipt, "residual_goal", None)
                key_map = self._last_pre_close_key_by_arm if is_close else self._last_pre_open_key_by_arm
                retry_verb = "closing again here will close" if is_close else "opening again here will open"

                # Pre-Open safety rule (irreversible release, Codex #383-2 / #493 / P0-2 / P0-3):
                # NEVER auto-shift-and-drop while holding! On ANY accepted `hot_swap` or `abort_replan`
                # during `is_open`, refuse ONCE preserving measured state with `observed_new_xy`
                # so System-2 verifies placement (explicit retry for same grasp/goal opens immediately).
                if want_pre_open_gate and action_taken in ("hot_swap", "abort_replan"):
                    self.stats["pre_commit_intercepts"] += 1
                    open_refuse_reason = str(getattr(receipt, "reason", "") or "disturbance")
                    self._pending_open_verify_by_arm[arm] = (
                        cur_grasp_rev,
                        cur_sim_step,
                        self._frame_seq,
                        open_refuse_reason,
                    )
                    if cur_xy_pre is not None:
                        key_map[arm] = (
                            cur_xy_pre[0],
                            cur_xy_pre[1],
                            cur_grasp_rev,
                            cur_goal_rev,
                            cur_anchor,
                            cur_sim_step,
                            self._frame_seq,
                        )
                    res_hint = ""
                    if res_goal is not None and len(res_goal) >= 2:
                        res_hint = f" (observed_new_xy=({float(res_goal[0]):.3f}, {float(res_goal[1]):.3f}))"
                    note = (
                        f"[sys0_pre_commit_gate] receptacle shift/disturbance before gripper({opening!r}): "
                        f"{open_refuse_reason}{res_hint}; verify target before releasing "
                        f"({retry_verb})"
                    )
                    return self._make_refused_grip(
                        arm=arm,
                        holding=True,
                        opening=0.25,
                        steps=0,
                        state_obj=st_chk,
                        note=note,
                    )

                # One-Shot Pre-Close Chase (D01 2.5–12cm shift; reversible grasp; Codex P0-3 hardened):
                # Must verify BOTH legs (`reached and not blocked`), track real consumed steps, and
                # NEVER fall through to blind close on out-of-radius shift, missing TCP, or blocked leg!
                if (
                    is_close
                    and action_taken == "hot_swap"
                    and self.cfg.enable_pre_commit_chase
                ):
                    st_pre = st_chk
                    try:
                        if res_goal is None or len(res_goal) < 2:
                            raise RuntimeError("malformed_chase_residual_goal")
                        with dispatch_lock:
                            st_pre = raw_dispatch("state", (), {})
                        cur_at = self._sync_engine_state(st_pre, arm)
                        if cur_at is None:
                            raise RuntimeError("missing_live_tcp_before_chase")
                        nx, ny = float(res_goal[0]), float(res_goal[1])
                        if not (math.isfinite(nx) and math.isfinite(ny)):
                            raise RuntimeError("nonfinite_chase_residual_goal")
                        cx, cy, cz = float(cur_at[0]), float(cur_at[1]), float(cur_at[2])
                        pdist = math.hypot(nx - cx, ny - cy)
                        if not (
                            math.isfinite(pdist)
                            and self.cfg.chase_min_disp_m <= pdist <= self.cfg.chase_max_disp_m
                        ):
                            # P0-3: accepted correction outside chase radius MUST NOT fall through to blind close
                            if math.isfinite(pdist) and pdist > self.cfg.chase_max_disp_m:
                                raise RuntimeError(f"chase_out_of_radius:{pdist*100:.1f}cm")
                        else:
                            z_clear = cz + float(self.cfg.chase_clearance_lift_m)
                            mv_leg1 = self._call_goto_segment(
                                raw_dispatch,
                                dispatch_lock,
                                arm=arm,
                                seg_xyz=(nx, ny, z_clear),
                                base_kwargs={},
                            )
                            chase_steps += int(getattr(mv_leg1, "steps", 0) or 0)
                            if bool(getattr(mv_leg1, "blocked", False)) or not bool(getattr(mv_leg1, "reached", True)):
                                raise RuntimeError("chase_leg1_blocked_or_unreached")
                            mv_leg2 = self._call_goto_segment(
                                raw_dispatch,
                                dispatch_lock,
                                arm=arm,
                                seg_xyz=(nx, ny, cz),
                                base_kwargs={},
                            )
                            chase_steps += int(getattr(mv_leg2, "steps", 0) or 0)
                            if bool(getattr(mv_leg2, "blocked", False)) or not bool(getattr(mv_leg2, "reached", True)):
                                raise RuntimeError("chase_leg2_blocked_or_unreached")
                            self.stats["pre_commit_chase_swaps"] += 1
                            key_map[arm] = (nx, ny, cur_grasp_rev, cur_goal_rev, cur_anchor, cur_sim_step, self._frame_seq)
                            chase_note = (
                                f"[sys0_pre_commit_chase] shifted {pdist*100:.1f}cm to "
                                f"({nx:.3f}, {ny:.3f}, {cz:.3f}) before gripper({opening!r})"
                            )
                    except Exception as exc:
                        if self._is_episode_termination_exc(exc):
                            raise
                        # Fail safe: refuse close preserving real consumed steps & measured state (P0-3)
                        self.stats["pre_commit_intercepts"] += 1
                        try:
                            with dispatch_lock:
                                st_pre = raw_dispatch("state", (), {})
                            self._sync_engine_state(st_pre, arm)
                        except Exception as exc2:
                            if self._is_episode_termination_exc(exc2):
                                raise
                        if cur_xy_pre is not None:
                            key_map[arm] = (
                                cur_xy_pre[0],
                                cur_xy_pre[1],
                                cur_grasp_rev,
                                cur_goal_rev,
                                cur_anchor,
                                cur_sim_step,
                                self._frame_seq,
                            )
                        return self._make_refused_grip(
                            arm=arm,
                            holding=False,
                            opening=1.0,
                            steps=chase_steps,
                            state_obj=st_pre,
                            note=(
                                f"[sys0_pre_commit_gate] chase unresolved ({exc}) before gripper({opening!r}); "
                                f"replan needed ({retry_verb})"
                            ),
                        )

                elif action_taken == "abort_replan":
                    self.stats["pre_commit_intercepts"] += 1
                    if cur_xy_pre is not None:
                        key_map[arm] = (
                            cur_xy_pre[0],
                            cur_xy_pre[1],
                            cur_grasp_rev,
                            cur_goal_rev,
                            cur_anchor,
                            cur_sim_step,
                            self._frame_seq,
                        )
                    res_hint = ""
                    if res_goal is not None and len(res_goal) >= 2:
                        res_hint = f" (observed_new_xy=({float(res_goal[0]):.3f}, {float(res_goal[1]):.3f}))"
                    note = (
                        f"[sys0_pre_commit_gate] disturbance before gripper({opening!r}): "
                        f"{getattr(receipt, 'reason', '')}{res_hint} ({retry_verb})"
                    )
                    return self._make_refused_grip(
                        arm=arm,
                        holding=not is_close,
                        opening=1.0 if is_close else 0.25,
                        steps=chase_steps,
                        state_obj=st_chk,
                        note=note,
                    )

        with dispatch_lock:
            res = raw_dispatch("gripper", args, kwargs)
        if chase_steps > 0 and hasattr(res, "steps"):
            try:
                res.steps = int(getattr(res, "steps", 0) or 0) + chase_steps
            except Exception:
                pass
        if is_close:
            self._last_pre_close_key_by_arm.pop(arm, None)
            if getattr(res, "holding", None) is True:
                w_close = self._extract_grasp_width_m(res, arm)
                with self._lock:
                    self._grasp_rev_by_arm[str(arm)] = self._grasp_rev_by_arm.get(str(arm), 0) + 1
                    if w_close is not None:
                        self._grasp_width_m_by_arm[str(arm)] = w_close
                # Wave-10 Dynamic #3: suspicious nearly-full-open grasp verify warning (e.g. 7.8cm empty hold!)
                if (
                    w_close is not None
                    and self.cfg.benchmark != "robodojo"
                    and w_close >= float(self.cfg.suspicious_wide_grasp_width_m)
                ):
                    self.stats["suspicious_wide_grasps"] += 1
                    if hasattr(res, "notes") and isinstance(res.notes, list):
                        res.notes.append(
                            f"[sys0_grasp_verify] gripper reported holding at nearly-open width "
                            f"({w_close*100:.1f}cm >= {self.cfg.suspicious_wide_grasp_width_m*100:.1f}cm); "
                            "verify grasp in wrist view or test with a short +4cm lift before long transit"
                        )
        elif is_open:
            self._last_pre_open_key_by_arm.pop(arm, None)
            self._pending_open_verify_by_arm.pop(arm, None)
            with self._lock:
                self._grasp_rev_by_arm[str(arm)] = self._grasp_rev_by_arm.get(str(arm), 0) + 1
                self._grasp_width_m_by_arm.pop(str(arm), None)
        if chase_note and hasattr(res, "notes") and isinstance(res.notes, list):
            res.notes.append(chase_note)

        # Clear any stale pending preempt receipt immediately on successful grasp (`holding=True`)
        if is_close and getattr(res, "holding", None) is True and self._consume_pending_receipt_fn is not None:
            try:
                self._consume_pending_receipt_fn()
            except Exception:
                pass
        # D17 consecutive grasp-failure backoff + Wave-6 stagnation tracking
        if is_close:
            holding = getattr(res, "holding", None)
            if holding is True:
                self.blocked_inventory.record_progress(arm)
                self._overhead_block_streak_by_arm.pop(str(arm), None)
                self._micro_stall_streak_by_arm.pop(str(arm), None)
                if self.cfg.enable_d17_grasp_backoff:
                    self.engine.preempt_engine.record_grasp_outcome(arm, succeeded=True)
            elif holding is False:
                if self.cfg.enable_blocked_inventory:
                    ch_g = self.engine.dual_arm.channels.get(arm)
                    pose_g = ch_g.actual_tcp[:3] if ch_g is not None else None
                    inv_g = self.blocked_inventory.record_failure(
                        arm,
                        "empty_grasp_miss",
                        pose_xyz=pose_g,
                        is_contact_failure=True,
                    )
                    if inv_g and hasattr(res, "notes") and isinstance(res.notes, list):
                        res.notes.append(inv_g)
                        self.stats["blocked_inventory_notes"] += 1
                if self.cfg.enable_d17_grasp_backoff and self.cfg.benchmark != "robodojo":
                    wait_steps, retract_z = self.engine.preempt_engine.record_grasp_outcome(arm, succeeded=False)
                    if wait_steps >= 24:
                        self.stats["d17_backoffs"] += 1
                        if hasattr(res, "notes") and isinstance(res.notes, list):
                            res.notes.append(
                                f"[sys0_d17_backoff] consecutive grasp failure detected; "
                                f"recommend +{retract_z*100:.0f}cm lift & ~{wait_steps} step settle before retry"
                            )
        return res

    @staticmethod
    def _resolve_both_target_xyz(
        spec: Mapping[str, Any],
        cur_at: Optional[Tuple[float, float, float]],
    ) -> Optional[Tuple[float, float, float]]:
        xyz = spec.get("xyz")
        by = spec.get("by")
        if xyz is not None and len(xyz) >= 3:
            px, py, pz = float(xyz[0]), float(xyz[1]), float(xyz[2])
        elif cur_at is not None:
            px, py, pz = float(cur_at[0]), float(cur_at[1]), float(cur_at[2])
        else:
            return None
        if by is not None and len(by) >= 3:
            px += float(by[0])
            py += float(by[1])
            pz += float(by[2])
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
            return None
        return (px, py, pz)

    @staticmethod
    def _spec_target_rpy(
        spec: Mapping[str, Any],
        fallback_rpy: Sequence[float],
    ) -> Tuple[float, float, float]:
        """Resolve target orientation `(roll, pitch, yaw)` in radians from a HexaShell `both()` arm spec."""
        r0 = float(fallback_rpy[0]) if len(fallback_rpy) >= 1 else 0.0
        p0 = float(fallback_rpy[1]) if len(fallback_rpy) >= 2 else 0.0
        y0 = float(fallback_rpy[2]) if len(fallback_rpy) >= 3 else 0.0
        r = math.radians(float(spec["roll"])) if spec.get("roll") is not None else r0
        p = math.radians(float(spec["pitch"])) if spec.get("pitch") is not None else p0
        y = math.radians(float(spec["yaw"])) if spec.get("yaw") is not None else y0
        return (
            r if math.isfinite(r) else r0,
            p if math.isfinite(p) else p0,
            y if math.isfinite(y) else y0,
        )

    @staticmethod
    def _run_arm_spec_sequential(
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        arm: str,
        spec: Mapping[str, Any],
    ) -> Any:
        if set(spec.keys()) == {"grip"}:
            with dispatch_lock:
                return raw_dispatch("gripper", (arm, spec["grip"]), {})
        kw = dict(spec)
        xyz = kw.pop("xyz", None)
        args = (arm, xyz) if xyz is not None else (arm,)
        with dispatch_lock:
            return raw_dispatch("goto", args, kw)

    @staticmethod
    def _make_both_result(left_res: Any, right_res: Any) -> Any:
        steps = int(getattr(left_res, "steps", 0) or 0) + int(getattr(right_res, "steps", 0) or 0)
        steps_left = getattr(right_res, "steps_left", None)
        if steps_left is None:
            steps_left = getattr(left_res, "steps_left", None)
        from hexashell.robot.results import Both as RobotBoth

        return RobotBoth(left=left_res, right=right_res, steps=steps, steps_left=steps_left)

    @classmethod
    def _is_zero_motion_arm_clash(cls, exc: BaseException) -> bool:
        """Return True ONLY for typed zero-motion bimanual arm-clash `NotExecuted` rejections (Codex #4 P0-D)."""
        if cls._is_episode_termination_exc(exc):
            return False
        if getattr(exc, "kind", None) != "NotExecuted":
            return False
        msg = str(exc).lower()
        return ("come within" in msg) or ("each other" in msg)

    def _check_both_leg_unhealthy(
        self,
        res_both: Any,
        *,
        holding_before_by_arm: Optional[Mapping[str, Optional[bool]]] = None,
    ) -> Optional[str]:
        """Inspect a returned bimanual `Both` result for blocked, unreached, or dropped outcome (Codex #5 P0-D)."""
        if res_both is None:
            return None
        if bool(getattr(res_both, "blocked", False)):
            return "both_blocked"
        if getattr(res_both, "reached", True) is False:
            return "both_unreached"
        if self._detect_payload_drop(res_both, min_grasp_width_m=float(self.cfg.rekep_drop_min_grasp_width_m)):
            return "both_dropped"
        h_map = holding_before_by_arm or {}
        for arm_name in ("left", "right"):
            sub = getattr(res_both, arm_name, None)
            if sub is None:
                continue
            if bool(getattr(sub, "blocked", False)):
                return f"{arm_name}_blocked"
            if getattr(sub, "reached", True) is False:
                return f"{arm_name}_unreached"
            hold_before = h_map.get(arm_name)
            hold_after = getattr(sub, "holding", None)
            gw_arm = self._grasp_width_m_by_arm.get(arm_name)
            if self._detect_payload_drop(
                sub,
                holding_before=hold_before,
                holding_after=hold_after,
                intentional_release=False,
                grasp_width_m=gw_arm,
                min_grasp_width_m=float(self.cfg.rekep_drop_min_grasp_width_m),
            ):
                return f"{arm_name}_dropped"
        return None

    def _dispatch_both(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """RoboDojo `both()` with live-joint K=4 homotopy recovery & safe sequential fallback."""
        self.stats["both_calls"] += 1
        step_before_both = self._measure_sim_step(raw_dispatch, dispatch_lock)
        left_sp0 = kwargs.get("left") if "left" in kwargs else (args[0] if len(args) >= 1 else None)
        right_sp0 = kwargs.get("right") if "right" in kwargs else (args[1] if len(args) >= 2 else None)
        drv_both = self._live_driver()
        both_carrying = False
        if drv_both is not None and hasattr(drv_both, "carrying"):
            try:
                both_carrying = bool(drv_both.carrying("left") or drv_both.carrying("right"))
            except Exception:
                both_carrying = True
        both_contact = any(
            isinstance(sp, Mapping) and bool(sp.get("contact", False))
            for sp in (left_sp0, right_sp0)
        )
        both_gentle = any(
            isinstance(sp, Mapping) and bool(sp.get("gentle", False))
            for sp in (left_sp0, right_sp0)
        )
        both_closing = any(
            isinstance(sp, Mapping) and self._classify_grip_cmd(sp.get("grip"))[1]
            for sp in (left_sp0, right_sp0)
        )
        from robodive_v2.sys0.chunked_bridge import driver_safe_z

        _z_safe_both = driver_safe_z(drv_both)
        _both_start_zs: List[float] = []
        _both_final_zs: List[float] = []
        for _ba, _bsp in (("left", left_sp0), ("right", right_sp0)):
            if not isinstance(_bsp, Mapping):
                continue
            _cur_z: Optional[float] = None
            if drv_both is not None and hasattr(drv_both, "grasp_pose"):
                try:
                    _cur_z = float(drv_both.grasp_pose(_ba)[2, 3])
                    _both_start_zs.append(_cur_z)
                except Exception:
                    pass
            _xyz_b = _bsp.get("xyz")
            _by_b = _bsp.get("by")
            if _xyz_b is not None and len(_xyz_b) >= 3:
                try:
                    _both_final_zs.append(float(_xyz_b[2]))
                except Exception:
                    pass
            elif _by_b is not None and len(_by_b) >= 3 and _cur_z is not None:
                try:
                    _both_final_zs.append(_cur_z + float(_by_b[2]))
                except Exception:
                    pass
        try:
            with self.speed_controller.scoped_speed(
                drv_both,
                carrying=both_carrying,
                contact=both_contact,
                gentle=both_gentle,
                dist_m=0.15,
                closing_grip=both_closing,
                start_z=min(_both_start_zs) if _both_start_zs else None,
                final_z=min(_both_final_zs) if _both_final_zs else None,
                z_safe=_z_safe_both,
            ) as _b_tag:
                if _b_tag == "v4_empty":
                    self.stats["v4_adaptive_fast_moves"] += 1
                elif _b_tag.startswith("v2"):
                    self.stats["v4_adaptive_v2_moves"] += 1
                with dispatch_lock:
                    return raw_dispatch("both", args, kwargs)
        except Exception as exc:
            if self._is_episode_termination_exc(exc):
                raise
            msg = str(exc).lower()
            step_after_exc = self._measure_sim_step(raw_dispatch, dispatch_lock)
            # Codex #5 P0-D: strictly require ZERO physical step delta (NEVER exempt step_before == 0!).
            zero_steps_taken = (step_after_exc == step_before_both)
            is_arm_clash = zero_steps_taken and self._is_zero_motion_arm_clash(exc)
            left_spec = kwargs.get("left") if "left" in kwargs else (args[0] if len(args) >= 1 else None)
            right_spec = kwargs.get("right") if "right" in kwargs else (args[1] if len(args) >= 2 else None)
            if not (self.cfg.enable_bimanual_k4_recovery and is_arm_clash):
                if (
                    self.cfg.enable_ik_unreachable_hint
                    and getattr(exc, "kind", None) == "NotExecuted"
                    and hasattr(exc, "text")
                ):
                    try:
                        with dispatch_lock:
                            st_ik = raw_dispatch("state", (), {})
                    except Exception as exc_st:
                        if self._is_episode_termination_exc(exc_st):
                            raise
                        st_ik = None
                    hints: List[str] = []
                    for arm_name, sp in (("left", left_spec), ("right", right_spec)):
                        if not isinstance(sp, Mapping) or set(sp.keys()) == {"grip"}:
                            continue
                        if arm_name in msg or ("left" not in msg and "right" not in msg):
                            cur_a = self._sync_engine_state(st_ik, arm_name) if st_ik is not None else None
                            cur_ang_a = self._extract_arm_angles_deg(st_ik, arm_name) if st_ik is not None else None
                            tgt_a = self._resolve_both_target_xyz(sp, cur_a)
                            h = None
                            if tgt_a is not None:
                                h = self._probe_nearby_reachable_hint(
                                    raw_dispatch,
                                    dispatch_lock,
                                    arm=arm_name,
                                    p_goal=np.asarray(tgt_a, dtype=np.float64),
                                    base_kwargs=sp,
                                    p_cur=np.asarray(cur_a, dtype=np.float64) if cur_a is not None else None,
                                    cur_angles_deg=cur_ang_a,
                                    exc_text=str(getattr(exc, "text", "")),
                                )
                                if h:
                                    hints.append(f"({arm_name}) {h}")
                            if self.cfg.enable_blocked_inventory:
                                inv_b = self.blocked_inventory.record_failure(
                                    arm_name,
                                    str(getattr(exc, "text", "")),
                                    pose_xyz=tgt_a,
                                    pitch_deg=sp.get("pitch"),
                                    yaw_deg=sp.get("yaw"),
                                    reachable_hint=h,
                                    is_contact_failure=True,
                                )
                                if inv_b:
                                    self.stats["blocked_inventory_notes"] += 1
                                    hints.append(f"({arm_name}) {inv_b}")
                            hr_b = self._check_wrist_headroom_note(arm_name)
                            if hr_b:
                                hints.append(f"({arm_name}) {hr_b}")
                    if hints:
                        new_text = f"{exc.text}\n  " + "\n  ".join(hints)
                        exc.text = new_text
                        exc.args = (new_text,)
                raise
            if not (isinstance(left_spec, Mapping) and isinstance(right_spec, Mapping)):
                raise

            # Sync live arm TCP + joint angles + holding before planning K=4 collision-free homotopy
            l_cur: Optional[Tuple[float, float, float]] = None
            r_cur: Optional[Tuple[float, float, float]] = None
            l_hold_before: Optional[bool] = None
            r_hold_before: Optional[bool] = None
            try:
                with dispatch_lock:
                    st_now = raw_dispatch("state", (), {})
                l_cur = self._sync_engine_state(st_now, "left")
                r_cur = self._sync_engine_state(st_now, "right")
                l_hold_before = self._extract_holding(st_now, "left")
                r_hold_before = self._extract_holding(st_now, "right")
            except Exception as exc_st2:
                if self._is_episode_termination_exc(exc_st2):
                    raise
            if l_hold_before is None and "left" in self.engine.dual_arm.channels:
                l_hold_before = bool(self.engine.dual_arm.channels["left"].is_holding)
            if r_hold_before is None and "right" in self.engine.dual_arm.channels:
                r_hold_before = bool(self.engine.dual_arm.channels["right"].is_holding)

            k4_leg1_executed = False
            l_xyz = self._resolve_both_target_xyz(left_spec, l_cur)
            r_xyz = self._resolve_both_target_xyz(right_spec, r_cur)
            if (
                l_xyz is not None
                and r_xyz is not None
                and "left" in self.engine.kin_by_arm
                and "right" in self.engine.kin_by_arm
            ):
                l_rpy_fb = self.engine.dual_arm.get_channel("left").actual_tcp[3:6]
                r_rpy_fb = self.engine.dual_arm.get_channel("right").actual_tcp[3:6]
                l_rpy = self._spec_target_rpy(left_spec, l_rpy_fb)
                r_rpy = self._spec_target_rpy(right_spec, r_rpy_fb)
                k4 = self.engine.both(
                    (l_xyz[0], l_xyz[1], l_xyz[2], float(l_rpy[0]), float(l_rpy[1]), float(l_rpy[2])),
                    (r_xyz[0], r_xyz[1], r_xyz[2], float(r_rpy[0]), float(r_rpy[1]), float(r_rpy[2])),
                )
                if (
                    k4.ok
                    and k4.left_plan
                    and k4.right_plan
                    and k4.left_plan.joint_waypoints
                    and k4.right_plan.joint_waypoints
                ):
                    mid_ql = k4.left_plan.joint_waypoints[len(k4.left_plan.joint_waypoints) // 2]
                    mid_qr = k4.right_plan.joint_waypoints[len(k4.right_plan.joint_waypoints) // 2]
                    mid_pl, _ = self.engine.kin_by_arm["left"].fk_tcp(mid_ql)
                    mid_pr, _ = self.engine.kin_by_arm["right"].fk_tcp(mid_qr)
                    via_l = dict(left_spec)
                    via_r = dict(right_spec)
                    via_l["xyz"] = (float(mid_pl[0]), float(mid_pl[1]), float(mid_pl[2]))
                    via_r["xyz"] = (float(mid_pr[0]), float(mid_pr[1]), float(mid_pr[2]))
                    via_l.pop("by", None)
                    via_r.pop("by", None)
                    # Never fire grip open/close prematurely at the midpoint waypoint!
                    via_l.pop("grip", None)
                    via_r.pop("grip", None)
                    final_l = dict(left_spec)
                    final_r = dict(right_spec)
                    final_l["xyz"] = l_xyz
                    final_r["xyz"] = r_xyz
                    final_l.pop("by", None)
                    final_r.pop("by", None)
                    k4_leg1_steps = 0
                    req_together = bool(kwargs.get("together", False))
                    step_before_k4 = self._measure_sim_step(raw_dispatch, dispatch_lock)
                    try:
                        with dispatch_lock:
                            res_leg1 = raw_dispatch(
                                "both",
                                (),
                                {"left": via_l, "right": via_r, "together": True if req_together else bool(kwargs.get("together", True))},
                            )
                        k4_leg1_executed = True
                        k4_leg1_steps = int(getattr(res_leg1, "steps", 0) or 0)
                        # Codex #5 P0-D: inspect returned midpoint outcome BEFORE executing final leg
                        # (which may include `grip='open'`); abort immediately if blocked/unreached/dropped!
                        mid_err = self._check_both_leg_unhealthy(
                            res_leg1,
                            holding_before_by_arm={"left": l_hold_before, "right": r_hold_before},
                        )
                        if mid_err is not None:
                            self.stats["k4_midpoint_aborts"] += 1
                            for sub_name in ("left", "right"):
                                sub_mv = getattr(res_leg1, sub_name, None)
                                if sub_mv is not None and hasattr(sub_mv, "notes") and isinstance(sub_mv.notes, list):
                                    sub_mv.notes.append(
                                        f"[sys0_k4_midpoint_aborted] midpoint {mid_err}; "
                                        "skipped final leg to prevent unsafe continuation/release"
                                    )
                            if "dropped" in mid_err and self.cfg.enable_rekep_drop_invariant_abort:
                                with self._lock:
                                    self._pending_cell_abort_reason = f"rekep_drop_invariant:{mid_err}"
                                self.stats["rekep_invariant_aborts"] += 1
                            return res_leg1
                        with dispatch_lock:
                            res = raw_dispatch(
                                "both",
                                (),
                                {"left": final_l, "right": final_r, "together": req_together},
                            )
                        if k4_leg1_steps > 0 and hasattr(res, "steps"):
                            try:
                                res.steps = int(getattr(res, "steps", 0) or 0) + k4_leg1_steps
                            except Exception:
                                pass
                        self.stats["k4_recoveries"] += 1
                        return res
                    except Exception as exc_k4:
                        # Codex #4/#5 P0-D: if ANY partial physical leg already executed (returned OR
                        # advanced sim step before raising!), OR if `together=True` synchronization was
                        # requested, OR on any non-zero-motion-clash failure, stop & re-raise immediately —
                        # NEVER fall through to stagger or sequential fallback!
                        step_after_k4_exc = self._measure_sim_step(raw_dispatch, dispatch_lock)
                        if step_after_k4_exc > step_before_k4:
                            k4_leg1_executed = True
                        if k4_leg1_executed or req_together or not self._is_zero_motion_arm_clash(exc_k4):
                            raise

            # Codex #4 P0-D: NEVER decompose requested `together=True` into async stagger or sequential!
            if bool(kwargs.get("together", False)):
                raise

            # Prepare absolute resolved specs so `by=` is NEVER double-applied after a partial leg (`Bug 10`).
            fb_left = dict(left_spec)
            fb_right = dict(right_spec)
            if l_xyz is not None:
                fb_left["xyz"] = l_xyz
                fb_left.pop("by", None)
            if r_xyz is not None:
                fb_right["xyz"] = r_xyz
                fb_right.pop("by", None)

            # Wave-7 BiKC 35% time-phase stagger BEFORE full sequential fallback:
            # Only reachable when `together=False` AND zero prior physical steps ran!
            if (
                not k4_leg1_executed
                and self.cfg.enable_bimanual_stagger_recovery
                and l_cur is not None
                and r_cur is not None
                and l_xyz is not None
                and r_xyz is not None
                and set(left_spec.keys()) != {"grip"}
                and set(right_spec.keys()) != {"grip"}
            ):
                p_lc = np.asarray(l_cur, dtype=np.float64)
                p_rc = np.asarray(r_cur, dtype=np.float64)
                p_lt = np.asarray(l_xyz, dtype=np.float64)
                p_rt = np.asarray(r_xyz, dtype=np.float64)
                d_l = float(np.linalg.norm(p_lt - p_lc))
                d_r = float(np.linalg.norm(p_rt - p_rc))
                if max(d_l, d_r) >= 0.06:
                    lead_arm = "left" if d_l >= d_r else "right"
                    p_lead_c = p_lc if lead_arm == "left" else p_rc
                    p_lead_t = p_lt if lead_arm == "left" else p_rt
                    lead_spec = dict(fb_left if lead_arm == "left" else fb_right)
                    frac = float(np.clip(self.cfg.bimanual_stagger_frac, 0.20, 0.55))
                    p_stag = p_lead_c + frac * (p_lead_t - p_lead_c)
                    lead_spec["xyz"] = (float(p_stag[0]), float(p_stag[1]), float(p_stag[2]))
                    lead_spec.pop("by", None)
                    lead_spec.pop("grip", None)
                    # Execute single-arm lead stagger: ANY exception MUST propagate immediately!
                    mv_stag = self._run_arm_spec_sequential(raw_dispatch, dispatch_lock, lead_arm, lead_spec)
                    stag_steps = int(getattr(mv_stag, "steps", 0) or 0)
                    lead_hold_before = l_hold_before if lead_arm == "left" else r_hold_before
                    lead_gw = self._grasp_width_m_by_arm.get(lead_arm)
                    if (
                        bool(getattr(mv_stag, "blocked", False))
                        or getattr(mv_stag, "reached", True) is False
                        or self._detect_payload_drop(
                            mv_stag,
                            holding_before=lead_hold_before,
                            holding_after=getattr(mv_stag, "holding", None),
                            intentional_release=False,
                            grasp_width_m=lead_gw,
                            min_grasp_width_m=float(self.cfg.rekep_drop_min_grasp_width_m),
                        )
                    ):
                        raise RuntimeError(f"bimanual_stagger_lead_aborted:{lead_arm}")
                    try:
                        with dispatch_lock:
                            res_stag = raw_dispatch(
                                "both",
                                (),
                                {"left": fb_left, "right": fb_right, "together": False},
                            )
                        if stag_steps > 0 and hasattr(res_stag, "steps"):
                            try:
                                res_stag.steps = int(getattr(res_stag, "steps", 0) or 0) + stag_steps
                            except Exception:
                                pass
                        self.stats["k4_stagger_recoveries"] += 1
                        return res_stag
                    except Exception:
                        # Codex #4 P0-D: lead stagger already moved physically -> NEVER fall through to
                        # uncounted serial left/right fallback; stop and propagate for fresh observation!
                        raise

            # Fail-safe sequential fallback ONLY when `together=False` and ZERO prior physical legs executed.
            res_l = self._run_arm_spec_sequential(raw_dispatch, dispatch_lock, "left", fb_left)
            l_open_fb, _ = self._classify_grip_cmd(fb_left.get("grip"))
            if (
                bool(getattr(res_l, "blocked", False))
                or getattr(res_l, "reached", True) is False
                or self._detect_payload_drop(
                    res_l,
                    holding_before=l_hold_before,
                    holding_after=getattr(res_l, "holding", None),
                    intentional_release=l_open_fb,
                    grasp_width_m=self._grasp_width_m_by_arm.get("left"),
                    min_grasp_width_m=float(self.cfg.rekep_drop_min_grasp_width_m),
                )
            ):
                raise RuntimeError("bimanual_sequential_left_aborted")
            res_r = self._run_arm_spec_sequential(raw_dispatch, dispatch_lock, "right", fb_right)
            self.stats["k4_sequential_fallbacks"] += 1
            return self._make_both_result(res_l, res_r)

    def wrap_dispatch(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
    ) -> Callable[[str, tuple, dict], Any]:
        """Return a wrapped `dispatch(name, args, kwargs)` activating live System-0 control."""

        def _wrapped(name: str, args: tuple, kwargs: dict) -> Any:
            op = str(name or "").strip().lower()
            if op == "goto":
                return self._dispatch_preemptible_goto(raw_dispatch, dispatch_lock, args, kwargs)
            if op == "gripper":
                return self._dispatch_gripper(raw_dispatch, dispatch_lock, args, kwargs)
            if op == "both" and self.cfg.benchmark == "robodojo":
                return self._dispatch_both(raw_dispatch, dispatch_lock, args, kwargs)
            if op == "home" and self.cfg.benchmark == "robodojo":
                drv_h = self._live_driver()
                home_carrying = False
                if drv_h is not None and hasattr(drv_h, "carrying"):
                    try:
                        home_carrying = bool(drv_h.carrying("left") or drv_h.carrying("right"))
                    except Exception:
                        home_carrying = True
                with self.speed_controller.scoped_speed(
                    drv_h,
                    carrying=home_carrying,
                    contact=False,
                    gentle=False,
                    dist_m=0.30,
                ) as _h_tag:
                    if _h_tag == "v4_empty":
                        self.stats["v4_adaptive_fast_moves"] += 1
                    elif _h_tag.startswith("v2"):
                        self.stats["v4_adaptive_v2_moves"] += 1
                    with dispatch_lock:
                        return raw_dispatch(name, args, kwargs)
            with dispatch_lock:
                res = raw_dispatch(name, args, kwargs)
            if op in ("look", "image", "measure"):
                self._next_frame_id()
            return res

        return _wrapped
