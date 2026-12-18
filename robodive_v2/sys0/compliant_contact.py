"""100% Object-Agnostic Compliant Contact Primitives & Proprioceptive Telemetry (System-0).

Ported and unified from verified RoboDive T5o (`5f2a848`) & T5p (`a095cd3`) with ZERO SciPy
dependency (pure NumPy + stdlib), ZERO object/task names, ZERO simulator oracle/depth reads.

Modules included:
- `classify_contact_force_decoupled`: axial (intentional press/push/insert, 22N) vs lateral
  (orthogonal collision guard, 7.5N).
- `PrecisionLiftProfile`: post-grasp contact-settling dwell + 5th-order minimum-jerk S-curve
  micro-lift (`25mm`) + incipient-slip jaw-collapse guard + cruise lift.
- `PhysicalExecutionMonitor`: held-object shift (`3mm`), pressed-against-obstacle anti-release
  guard (`12mm`), held tilt drift (`3 deg`), dual-arm bump attribution (`0.5mm` within `8cm`).
- `rollback_latched_gripper_on_truncation`: atomic per-arm gripper rollback on preemption/truncation.
- `AxialCompliantPressPrimitive`, `SpiralSearchInsertPrimitive`, `MinResistancePullPushPrimitive`,
  `CompliantSeatedPlacePrimitive`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .otg import euler_xyz_to_mat

DEFAULT_AXIAL_CONTACT_LIMIT_N: float = 22.0
DEFAULT_LATERAL_COLLISION_LIMIT_N: float = 7.5
DEFAULT_FREE_MOTION_FORCE_LIMIT_N: float = 12.0

HELD_SHIFT_M: float = 0.003
PRESSED_HOLD_M: float = 0.012
TILT_NOTE_DEG: float = 3.0
NUDGE_M: float = 0.0005
NUDGE_PROXIMITY_M: float = 0.080


@dataclass(frozen=True)
class ContactForceDecomposition:
    axial_force_n: float
    lateral_force_n: float
    total_force_n: float
    axial_limit_n: float
    lateral_limit_n: float
    status: str  # "clear" | "axial_contact" | "lateral_collision" | "axial_overload"
    lateral_escape_dir: Tuple[float, float, float]


def classify_contact_force_decoupled(
    force_vec: Sequence[float],
    motion_axis: Sequence[float],
    *,
    is_contact_phase: bool = False,
    axial_limit_n: float = DEFAULT_AXIAL_CONTACT_LIMIT_N,
    lateral_limit_n: float = DEFAULT_LATERAL_COLLISION_LIMIT_N,
    axial_touch_n: float = 6.0,
) -> ContactForceDecomposition:
    """Decompose 3D external contact force into axial (along motion) vs lateral (orthogonal)."""
    f = np.asarray(force_vec, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(f)):
        f = np.zeros(3, dtype=np.float64)
    u = np.asarray(motion_axis, dtype=np.float64).reshape(3)
    un = float(np.linalg.norm(u))
    if un < 1e-9 or not np.all(np.isfinite(u)):
        u = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        u = u / un

    f_total = float(np.linalg.norm(f))
    f_ax_signed = float(np.dot(f, u))
    f_axial = abs(f_ax_signed)
    f_lat_vec = f - f_ax_signed * u
    f_lateral = float(np.linalg.norm(f_lat_vec))
    lat_dir = (f_lat_vec / f_lateral) if f_lateral > 1e-6 else np.zeros(3, dtype=np.float64)

    eff_ax_lim = (
        float(axial_limit_n) if is_contact_phase else min(float(axial_limit_n), DEFAULT_FREE_MOTION_FORCE_LIMIT_N)
    )
    eff_lat_lim = float(lateral_limit_n)

    if f_lateral > eff_lat_lim:
        status = "lateral_collision"
    elif f_axial > eff_ax_lim:
        status = "axial_overload"
    elif is_contact_phase and f_axial >= float(axial_touch_n):
        status = "axial_contact"
    else:
        status = "clear"

    return ContactForceDecomposition(
        axial_force_n=f_axial,
        lateral_force_n=f_lateral,
        total_force_n=f_total,
        axial_limit_n=eff_ax_lim,
        lateral_limit_n=eff_lat_lim,
        status=status,
        lateral_escape_dir=(float(lat_dir[0]), float(lat_dir[1]), float(lat_dir[2])),
    )


@dataclass
class PrecisionLiftStepOutput:
    """Per-tick output of `PrecisionLiftProfile` (50–100Hz non-blocking, zero extra VLM turn)."""

    target_tcp_pose: np.ndarray
    gripper_cmd: float
    stage: str  # "settle_dwell" | "min_jerk_micro_lift" | "cruise_lift" | "incipient_slip" | "done"
    done: bool
    normalized_s: float = 0.0
    instantaneous_accel_mps2: float = 0.0
    notes: str = ""


class PrecisionLiftProfile:
    """Object-agnostic post-grasp settling dwell + 5th-order min-jerk S-curve lift-off controller."""

    def __init__(
        self,
        grasp_pose: Sequence[float],
        target_z_m: float,
        *,
        dt_s: float = 0.02,
        settle_ticks: int = 4,
        micro_lift_m: float = 0.025,
        micro_lift_ticks: int = 10,
        cruise_step_z_m: float = 0.006,
        empty_width_thresh_m: float = 0.0025,
        slip_collapse_ratio: float = 0.55,
    ) -> None:
        self.grasp_pose = np.asarray(grasp_pose, dtype=np.float64).reshape(6).copy()
        self.start_z_m = float(self.grasp_pose[2])
        self.target_z_m = max(self.start_z_m, float(target_z_m))
        self.total_dz_m = max(0.0, self.target_z_m - self.start_z_m)
        self.dt_s = max(1e-3, float(dt_s))
        self.settle_ticks = max(1, int(settle_ticks))
        self.micro_lift_m = min(self.total_dz_m, max(0.0, float(micro_lift_m)))
        self.micro_lift_ticks = max(2, int(micro_lift_ticks))
        self.cruise_step_z_m = max(0.001, float(cruise_step_z_m))
        self.empty_width_thresh_m = float(empty_width_thresh_m)
        self.slip_collapse_ratio = float(slip_collapse_ratio)

        self._dwell_ticks = 0
        self._stable_width_streak = 0
        self._prev_width_m: Optional[float] = None
        self._settled_width_m: Optional[float] = None
        self._settled = False
        self._micro_idx = 0
        self._cur_z_m = self.start_z_m
        self._slip_streak = 0

    @staticmethod
    def min_jerk_s(tau: float) -> Tuple[float, float]:
        t = min(1.0, max(0.0, float(tau)))
        t2 = t * t
        t3 = t2 * t
        s = 10.0 * t3 - 15.0 * t3 * t + 6.0 * t3 * t2
        s_dd = 60.0 * t - 180.0 * t2 + 120.0 * t3
        return s, s_dd

    def step(self, meas_tcp_pose: Sequence[float], measured_gripper_width_m: float) -> PrecisionLiftStepOutput:
        w = float(measured_gripper_width_m)
        cmd = self.grasp_pose.copy()

        if not self._settled:
            self._dwell_ticks += 1
            if self._prev_width_m is not None and abs(w - self._prev_width_m) < 0.0004:
                self._stable_width_streak += 1
            else:
                self._stable_width_streak = 0
            self._prev_width_m = w
            if self._dwell_ticks >= self.settle_ticks or (self._dwell_ticks >= 2 and self._stable_width_streak >= 2):
                self._settled = True
                self._settled_width_m = w
            cmd[2] = self.start_z_m
            return PrecisionLiftStepOutput(
                target_tcp_pose=cmd,
                gripper_cmd=0.0,
                stage="settle_dwell",
                done=False,
                notes=f"dwell_tick={self._dwell_ticks}/{self.settle_ticks}",
            )

        # Incipient-slip guard in the first 15mm micro-lift zone
        lifted_m = self._cur_z_m - self.start_z_m
        if (
            self._settled_width_m is not None
            and self._settled_width_m > self.empty_width_thresh_m + 0.002
            and lifted_m <= 0.015
        ):
            if w < self.slip_collapse_ratio * self._settled_width_m and w < self.empty_width_thresh_m + 0.002:
                self._slip_streak += 1
                if self._slip_streak >= 2:
                    cmd[2] = self._cur_z_m
                    return PrecisionLiftStepOutput(
                        target_tcp_pose=cmd,
                        gripper_cmd=0.0,
                        stage="incipient_slip",
                        done=True,
                        notes=f"incipient_slip_detected(w={w*1000:.1f}mm)",
                    )
            else:
                self._slip_streak = 0

        if self._micro_idx < self.micro_lift_ticks and self.micro_lift_m > 1e-6:
            self._micro_idx += 1
            tau = float(self._micro_idx) / float(self.micro_lift_ticks)
            s, s_dd = self.min_jerk_s(tau)
            self._cur_z_m = self.start_z_m + s * self.micro_lift_m
            T = self.micro_lift_ticks * self.dt_s
            accel = self.micro_lift_m * s_dd / max(1e-6, T * T)
            cmd[2] = self._cur_z_m
            done = self._cur_z_m >= self.target_z_m - 1e-4
            return PrecisionLiftStepOutput(
                target_tcp_pose=cmd,
                gripper_cmd=0.0,
                stage="done" if done else "min_jerk_micro_lift",
                done=done,
                normalized_s=s,
                instantaneous_accel_mps2=accel,
            )

        self._cur_z_m = min(self.target_z_m, self._cur_z_m + self.cruise_step_z_m)
        cmd[2] = self._cur_z_m
        done = self._cur_z_m >= self.target_z_m - 1e-4
        return PrecisionLiftStepOutput(
            target_tcp_pose=cmd,
            gripper_cmd=0.0,
            stage="done" if done else "cruise_lift",
            done=done,
            normalized_s=1.0,
        )


@dataclass(frozen=True)
class PhysicalTelemetryAlert:
    held_shift_detected: bool
    held_shift_mm: float
    pressed_against_obstacle: bool
    pressed_lag_mm: float
    allow_blind_release: bool
    tilt_drift_alert: bool
    tilt_drift_deg: float
    inter_arm_nudge_detected: bool
    other_arm_nudge_mm: float
    warnings: Tuple[str, ...] = ()


class PhysicalExecutionMonitor:
    """Object-agnostic proprioceptive monitor for held shift, pressed lag, tilt drift, and arm bump."""

    def __init__(self) -> None:
        self._baseline_width_by_arm: Dict[str, float] = {}
        self._shift_streak_by_arm: Dict[str, int] = {}

    def reset(self, arm: Optional[str] = None) -> None:
        if arm is None:
            self._baseline_width_by_arm.clear()
            self._shift_streak_by_arm.clear()
        else:
            self._baseline_width_by_arm.pop(str(arm), None)
            self._shift_streak_by_arm.pop(str(arm), None)

    def record_settled_grasp_width(self, arm: str, width_m: float) -> None:
        if math.isfinite(float(width_m)):
            self._baseline_width_by_arm[str(arm)] = float(width_m)
            self._shift_streak_by_arm[str(arm)] = 0

    def evaluate_step(
        self,
        arm: str,
        cmd_tcp_pose: Sequence[float],
        meas_tcp_pose: Sequence[float],
        *,
        is_holding: bool,
        measured_width_m: Optional[float] = None,
        other_arm_cmd_pos: Optional[Sequence[float]] = None,
        other_arm_meas_pos: Optional[Sequence[float]] = None,
        inter_arm_gap_m: Optional[float] = None,
    ) -> PhysicalTelemetryAlert:
        cmd = np.asarray(cmd_tcp_pose, dtype=np.float64).reshape(6)
        meas = np.asarray(meas_tcp_pose, dtype=np.float64).reshape(6)
        warnings: List[str] = []

        held_shift = False
        held_shift_mm = 0.0
        if is_holding and measured_width_m is not None and math.isfinite(float(measured_width_m)):
            w_now = float(measured_width_m)
            w_base = self._baseline_width_by_arm.get(str(arm))
            if w_base is None:
                self._baseline_width_by_arm[str(arm)] = w_now
            else:
                dw = abs(w_now - w_base)
                held_shift_mm = dw * 1000.0
                if dw >= HELD_SHIFT_M:
                    self._shift_streak_by_arm[str(arm)] = self._shift_streak_by_arm.get(str(arm), 0) + 1
                    if self._shift_streak_by_arm[str(arm)] >= 2:
                        held_shift = True
                        warnings.append(
                            f"held_object_shifted(dw={held_shift_mm:.1f}mm,w={w_base*1000:.1f}->{w_now*1000:.1f}mm)"
                        )
                else:
                    self._shift_streak_by_arm[str(arm)] = 0
        elif not is_holding:
            self.reset(str(arm))

        lag_m = float(np.linalg.norm(cmd[:3] - meas[:3]))
        pressed = bool(is_holding and lag_m >= PRESSED_HOLD_M)
        if pressed:
            warnings.append(f"PRESSED_AGAINST_OBSTACLE(lag={lag_m*1000.0:.1f}mm>=12mm;do_not_blind_release)")

        tilt_alert = False
        tilt_deg = 0.0
        if is_holding:
            R_cmd = euler_xyz_to_mat(cmd[3:6])
            R_meas = euler_xyz_to_mat(meas[3:6])
            dot_z = float(np.clip(np.dot(R_cmd[:, 2], R_meas[:, 2]), -1.0, 1.0))
            tilt_deg = math.degrees(math.acos(dot_z))
            if tilt_deg >= TILT_NOTE_DEG:
                tilt_alert = True
                warnings.append(f"held_tilt_drift({tilt_deg:.1f}deg>={TILT_NOTE_DEG:.1f}deg)")

        nudge = False
        nudge_mm = 0.0
        if (
            other_arm_cmd_pos is not None
            and other_arm_meas_pos is not None
            and (inter_arm_gap_m is None or float(inter_arm_gap_m) <= NUDGE_PROXIMITY_M)
        ):
            o_cmd = np.asarray(other_arm_cmd_pos, dtype=np.float64).reshape(3)
            o_meas = np.asarray(other_arm_meas_pos, dtype=np.float64).reshape(3)
            if np.all(np.isfinite(o_cmd)) and np.all(np.isfinite(o_meas)):
                o_disp = float(np.linalg.norm(o_meas - o_cmd))
                nudge_mm = o_disp * 1000.0
                if o_disp >= NUDGE_M:
                    nudge = True
                    warnings.append(f"inter_arm_nudge(other_disp={nudge_mm:.2f}mm>=0.50mm)")

        return PhysicalTelemetryAlert(
            held_shift_detected=held_shift,
            held_shift_mm=round(held_shift_mm, 2),
            pressed_against_obstacle=pressed,
            pressed_lag_mm=round(lag_m * 1000.0, 2),
            allow_blind_release=not pressed,
            tilt_drift_alert=tilt_alert,
            tilt_drift_deg=round(tilt_deg, 2),
            inter_arm_nudge_detected=nudge,
            other_arm_nudge_mm=round(nudge_mm, 3),
            warnings=tuple(warnings),
        )


@dataclass(frozen=True)
class ProprioStallStatus:
    stalled: bool
    stall_streak: int
    pos_progress_mm: float
    rot_progress_deg: float
    joint_progress_rad: float
    reason: str = "progressing"


class RotationAwareProprioStallDetector:
    """Object-agnostic proprioceptive stall detector that respects pure wrist rotation.

    Prevents false stall alarms when the TCP translates <1.5mm because the arm is executing
    an in-place pitch/yaw/roll wrist rotation (or joint re-orientation). Cleared per episode.
    """

    def __init__(
        self,
        *,
        min_pos_progress_m: float = 0.0015,
        min_rot_progress_deg: float = 1.5,
        min_joint_progress_rad: float = 0.025,
        goal_pos_tol_m: float = 0.010,
        goal_rot_tol_deg: float = 5.0,
        min_stall_ticks: int = 4,
    ) -> None:
        self.min_pos_progress_m = float(min_pos_progress_m)
        self.min_rot_progress_deg = float(min_rot_progress_deg)
        self.min_joint_progress_rad = float(min_joint_progress_rad)
        self.goal_pos_tol_m = float(goal_pos_tol_m)
        self.goal_rot_tol_deg = float(goal_rot_tol_deg)
        self.min_stall_ticks = max(2, int(min_stall_ticks))
        self._prev_pose_by_arm: Dict[str, np.ndarray] = {}
        self._prev_q_by_arm: Dict[str, np.ndarray] = {}
        self._streak_by_arm: Dict[str, int] = {}

    def reset(self, arm: Optional[str] = None) -> None:
        if arm is None:
            self._prev_pose_by_arm.clear()
            self._prev_q_by_arm.clear()
            self._streak_by_arm.clear()
        else:
            key = str(arm)
            self._prev_pose_by_arm.pop(key, None)
            self._prev_q_by_arm.pop(key, None)
            self._streak_by_arm.pop(key, None)

    @staticmethod
    def _so3_angle_deg(rpy_a: Sequence[float], rpy_b: Sequence[float]) -> float:
        Ra = euler_xyz_to_mat(rpy_a)
        Rb = euler_xyz_to_mat(rpy_b)
        tr = float(np.trace(Ra.T @ Rb))
        cos_ang = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
        return math.degrees(math.acos(cos_ang))

    def observe(
        self,
        arm: str,
        meas_tcp_pose: Sequence[float],
        target_tcp_pose: Sequence[float],
        *,
        meas_joints: Optional[Sequence[float]] = None,
    ) -> ProprioStallStatus:
        key = str(arm)
        meas = np.asarray(meas_tcp_pose, dtype=np.float64).reshape(6)
        tgt = np.asarray(target_tcp_pose, dtype=np.float64).reshape(6)
        q_now = None if meas_joints is None else np.asarray(meas_joints, dtype=np.float64).reshape(-1)

        err_pos = float(np.linalg.norm(tgt[:3] - meas[:3]))
        err_rot = self._so3_angle_deg(meas[3:6], tgt[3:6])
        if err_pos <= self.goal_pos_tol_m and err_rot <= self.goal_rot_tol_deg:
            self._prev_pose_by_arm[key] = meas.copy()
            if q_now is not None:
                self._prev_q_by_arm[key] = q_now.copy()
            self._streak_by_arm[key] = 0
            return ProprioStallStatus(False, 0, 0.0, 0.0, 0.0, "at_goal")

        prev = self._prev_pose_by_arm.get(key)
        prev_q = self._prev_q_by_arm.get(key)
        self._prev_pose_by_arm[key] = meas.copy()
        if q_now is not None:
            self._prev_q_by_arm[key] = q_now.copy()

        if prev is None:
            self._streak_by_arm[key] = 0
            return ProprioStallStatus(False, 0, 0.0, 0.0, 0.0, "initial_sample")

        dp_m = float(np.linalg.norm(meas[:3] - prev[:3]))
        drot_deg = self._so3_angle_deg(prev[3:6], meas[3:6])
        dq_rad = 0.0
        if q_now is not None and prev_q is not None and q_now.shape == prev_q.shape:
            dq_rad = float(np.max(np.abs(q_now - prev_q)))

        if (
            dp_m >= self.min_pos_progress_m
            or drot_deg >= self.min_rot_progress_deg
            or dq_rad >= self.min_joint_progress_rad
        ):
            self._streak_by_arm[key] = 0
            reason = "rotating_in_place" if dp_m < self.min_pos_progress_m else "progressing"
            return ProprioStallStatus(False, 0, dp_m * 1000.0, drot_deg, dq_rad, reason)

        streak = self._streak_by_arm.get(key, 0) + 1
        self._streak_by_arm[key] = streak
        stalled = streak >= self.min_stall_ticks
        return ProprioStallStatus(
            stalled=stalled,
            stall_streak=streak,
            pos_progress_mm=dp_m * 1000.0,
            rot_progress_deg=drot_deg,
            joint_progress_rad=dq_rad,
            reason="proprio_stall" if stalled else "low_progress",
        )


def rollback_latched_gripper_on_truncation(
    pending_gripper_goals: Dict[str, float],
    last_executed_gripper_by_arm: Mapping[str, float],
    arms: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Atomically roll back pre-latched gripper goals to last actually executed values on truncation."""
    target_arms = list(arms) if arms is not None else list(pending_gripper_goals.keys())
    rolled: Dict[str, float] = {}
    for a in target_arms:
        if a in last_executed_gripper_by_arm and math.isfinite(float(last_executed_gripper_by_arm[a])):
            val = float(last_executed_gripper_by_arm[a])
            pending_gripper_goals[a] = val
            rolled[a] = val
    return rolled


# ---------------------------------------------------------------------------
# Closed-Loop Object-Agnostic Contact Primitives (<5cm contact regime)
# ---------------------------------------------------------------------------
@dataclass
class PrimitiveStepOutput:
    target_tcp_pose: np.ndarray
    done: bool
    status: str  # "running" | "succeeded" | "aborted_lateral" | "aborted_overload" | "max_steps"
    notes: str = ""


class AxialCompliantPressPrimitive:
    """Push/press along unit `axis` until axial contact force reaches `target_force_n` or travel completes."""

    def __init__(
        self,
        start_pose: Sequence[float],
        axis: Sequence[float],
        *,
        max_travel_m: float = 0.04,
        step_m: float = 0.003,
        target_force_n: float = 8.0,
        axial_limit_n: float = DEFAULT_AXIAL_CONTACT_LIMIT_N,
        lateral_limit_n: float = DEFAULT_LATERAL_COLLISION_LIMIT_N,
        max_steps: int = 40,
    ) -> None:
        self.start_pose = np.asarray(start_pose, dtype=np.float64).reshape(6).copy()
        u = np.asarray(axis, dtype=np.float64).reshape(3)
        self.axis = u / max(1e-9, float(np.linalg.norm(u)))
        self.max_travel_m = max(0.002, float(max_travel_m))
        self.step_m = max(0.0005, float(step_m))
        self.target_force_n = float(target_force_n)
        self.axial_limit_n = float(axial_limit_n)
        self.lateral_limit_n = float(lateral_limit_n)
        self.max_steps = max(1, int(max_steps))
        self._travel = 0.0
        self._steps = 0

    def step(self, meas_tcp_pose: Sequence[float], ext_force: Sequence[float]) -> PrimitiveStepOutput:
        self._steps += 1
        fd = classify_contact_force_decoupled(
            ext_force,
            self.axis,
            is_contact_phase=True,
            axial_limit_n=self.axial_limit_n,
            lateral_limit_n=self.lateral_limit_n,
            axial_touch_n=self.target_force_n,
        )
        cmd = self.start_pose.copy()
        if fd.status == "lateral_collision":
            cmd[:3] = np.asarray(meas_tcp_pose[:3], dtype=np.float64)
            return PrimitiveStepOutput(cmd, True, "aborted_lateral", f"lateral={fd.lateral_force_n:.1f}N")
        if fd.status == "axial_overload":
            cmd[:3] = np.asarray(meas_tcp_pose[:3], dtype=np.float64)
            return PrimitiveStepOutput(cmd, True, "aborted_overload", f"axial={fd.axial_force_n:.1f}N")
        if fd.axial_force_n >= self.target_force_n:
            cmd[:3] = self.start_pose[:3] + self._travel * self.axis
            return PrimitiveStepOutput(cmd, True, "succeeded", f"contact_reached:{fd.axial_force_n:.1f}N")
        self._travel = min(self.max_travel_m, self._travel + self.step_m)
        cmd[:3] = self.start_pose[:3] + self._travel * self.axis
        if self._travel >= self.max_travel_m - 1e-6:
            return PrimitiveStepOutput(cmd, True, "succeeded", "max_travel_reached")
        if self._steps >= self.max_steps:
            return PrimitiveStepOutput(cmd, True, "max_steps", "step_budget_exhausted")
        return PrimitiveStepOutput(cmd, False, "running")


class CompliantSeatedPlacePrimitive:
    """Gentle vertical descent until seated support contact (`touch_force_n`) or target Z reached."""

    def __init__(
        self,
        start_pose: Sequence[float],
        target_z_m: float,
        *,
        step_z_m: float = 0.0025,
        touch_force_n: float = 4.5,
        lateral_limit_n: float = DEFAULT_LATERAL_COLLISION_LIMIT_N,
        max_steps: int = 50,
    ) -> None:
        self.start_pose = np.asarray(start_pose, dtype=np.float64).reshape(6).copy()
        self.target_z_m = float(target_z_m)
        self.step_z_m = max(0.0005, float(step_z_m))
        self.touch_force_n = float(touch_force_n)
        self.lateral_limit_n = float(lateral_limit_n)
        self.max_steps = max(1, int(max_steps))
        self._cur_z = float(self.start_pose[2])
        self._steps = 0

    def step(self, meas_tcp_pose: Sequence[float], ext_force: Sequence[float]) -> PrimitiveStepOutput:
        self._steps += 1
        fd = classify_contact_force_decoupled(
            ext_force,
            (0.0, 0.0, -1.0),
            is_contact_phase=True,
            lateral_limit_n=self.lateral_limit_n,
            axial_touch_n=self.touch_force_n,
        )
        cmd = self.start_pose.copy()
        if fd.status == "lateral_collision":
            cmd[:3] = np.asarray(meas_tcp_pose[:3], dtype=np.float64)
            return PrimitiveStepOutput(cmd, True, "aborted_lateral", f"lateral={fd.lateral_force_n:.1f}N")
        if fd.axial_force_n >= self.touch_force_n:
            cmd[2] = float(meas_tcp_pose[2])
            return PrimitiveStepOutput(cmd, True, "succeeded", f"seated_contact:{fd.axial_force_n:.1f}N")
        self._cur_z = max(self.target_z_m, self._cur_z - self.step_z_m)
        cmd[2] = self._cur_z
        if self._cur_z <= self.target_z_m + 1e-5:
            return PrimitiveStepOutput(cmd, True, "succeeded", "target_z_reached")
        if self._steps >= self.max_steps:
            return PrimitiveStepOutput(cmd, True, "max_steps", "step_budget_exhausted")
        return PrimitiveStepOutput(cmd, False, "running")


class MinResistancePullPushPrimitive:
    """Closed-loop object-agnostic articulated pull/push primitive with lateral unloading & anti-windup.

    Targets constrained linear/hinged trajectories (e.g. high-damping slides/doors):
    - Uses `classify_contact_force_decoupled` to deflect pull/push direction along minimum lateral
      resistance (clamped to `max_deflection_deg` from `initial_axis`);
    - Advances in bounded low-speed segments anchored to measured TCP (anti-windup);
    - Detects slip/handle release via `is_holding=False` or displacement-direction cosine `< 0.50`;
    - Early-exits cleanly on mechanical end-stops (`axial_endstop_force_n` + stalled progress) or
      returns a safe retreat-lift waypoint on blockage so step budgets are never exhausted.
    """

    def __init__(
        self,
        start_pose: Sequence[float],
        initial_axis: Sequence[float],
        *,
        target_travel_m: float = 0.14,
        segment_step_m: float = 0.035,
        lateral_gain_rad_per_n: float = 0.015,
        max_deflection_deg: float = 25.0,
        axial_endstop_force_n: float = 22.0,
        lateral_limit_n: float = DEFAULT_LATERAL_COLLISION_LIMIT_N,
        slip_cos_thresh: float = 0.50,
        min_progress_m: float = 0.002,
        anti_windup_ticks: int = 3,
        retreat_lift_m: float = 0.025,
        max_steps: int = 60,
    ) -> None:
        self.start_pose = np.asarray(start_pose, dtype=np.float64).reshape(6).copy()
        u0 = np.asarray(initial_axis, dtype=np.float64).reshape(3)
        self.initial_axis = u0 / max(1e-9, float(np.linalg.norm(u0)))
        self.cur_axis = self.initial_axis.copy()
        self.target_travel_m = max(0.01, float(target_travel_m))
        self.segment_step_m = max(0.005, float(segment_step_m))
        self.lateral_gain_rad_per_n = max(0.0, float(lateral_gain_rad_per_n))
        self.max_deflection_rad = math.radians(max(1.0, float(max_deflection_deg)))
        self.axial_endstop_force_n = float(axial_endstop_force_n)
        self.lateral_limit_n = float(lateral_limit_n)
        self.slip_cos_thresh = float(slip_cos_thresh)
        self.min_progress_m = float(min_progress_m)
        self.anti_windup_ticks = max(2, int(anti_windup_ticks))
        self.retreat_lift_m = float(retreat_lift_m)
        self.max_steps = max(1, int(max_steps))

        self._steps = 0
        self._prev_meas: Optional[np.ndarray] = None
        self._stall_streak = 0
        self._endstop_streak = 0
        self._slip_cos_streak = 0

    def _steer_axis_minimum_resistance(self, ext_force: np.ndarray) -> float:
        """Steer `self.cur_axis` gently in the direction of lateral force to unload rail binding."""
        u = self.cur_axis
        f_lat_vec = ext_force - float(np.dot(ext_force, u)) * u
        f_lat_norm = float(np.linalg.norm(f_lat_vec))
        if f_lat_norm < 1.5 or self.lateral_gain_rad_per_n <= 0.0:
            return 0.0
        step_ang = min(math.radians(6.0), self.lateral_gain_rad_per_n * f_lat_norm)
        u_cand = u + step_ang * (f_lat_vec / f_lat_norm)
        u_cand = u_cand / max(1e-9, float(np.linalg.norm(u_cand)))
        cos_tot = float(np.clip(np.dot(u_cand, self.initial_axis), -1.0, 1.0))
        tot_ang = math.acos(cos_tot)
        if tot_ang > self.max_deflection_rad:
            perp = u_cand - cos_tot * self.initial_axis
            perp_n = float(np.linalg.norm(perp))
            if perp_n > 1e-9:
                u_cand = (
                    math.cos(self.max_deflection_rad) * self.initial_axis
                    + math.sin(self.max_deflection_rad) * (perp / perp_n)
                )
        self.cur_axis = u_cand / max(1e-9, float(np.linalg.norm(u_cand)))
        return math.degrees(math.acos(float(np.clip(np.dot(self.cur_axis, self.initial_axis), -1.0, 1.0))))

    def step(
        self,
        meas_tcp_pose: Sequence[float],
        ext_force: Optional[Sequence[float]] = None,
        *,
        is_holding: bool = True,
    ) -> PrimitiveStepOutput:
        self._steps += 1
        meas = np.asarray(meas_tcp_pose, dtype=np.float64).reshape(6)
        has_force = ext_force is not None
        f_vec = np.asarray(ext_force, dtype=np.float64).reshape(3) if has_force else np.zeros(3, dtype=np.float64)
        cmd = meas.copy()
        cmd[3:6] = self.start_pose[3:6]

        if not is_holding:
            cmd[:3] = meas[:3] - 0.04 * self.cur_axis + np.array([0.0, 0.0, self.retreat_lift_m])
            return PrimitiveStepOutput(cmd, True, "aborted_slip", "grip_lost_during_pull_push")

        traveled = float(np.dot(meas[:3] - self.start_pose[:3], self.initial_axis))
        if traveled >= self.target_travel_m - 1e-3:
            return PrimitiveStepOutput(cmd, True, "succeeded", f"travel_complete:{traveled*100:.1f}cm")

        dp_m = 0.0
        dp_vec: Optional[np.ndarray] = None
        if self._prev_meas is not None:
            dp = meas[:3] - self._prev_meas[:3]
            dp_vec = dp
            dp_m = float(np.linalg.norm(dp))
            if dp_m >= 0.003:
                cos_dir = float(np.dot(dp / dp_m, self.cur_axis))
                if cos_dir < self.slip_cos_thresh:
                    self._slip_cos_streak += 1
                    if self._slip_cos_streak >= 2:
                        cmd[:3] = meas[:3] - 0.04 * self.cur_axis + np.array([0.0, 0.0, self.retreat_lift_m])
                        return PrimitiveStepOutput(
                            cmd,
                            True,
                            "aborted_slip",
                            f"direction_slip_cos={cos_dir:.2f}<{self.slip_cos_thresh:.2f}",
                        )
                else:
                    self._slip_cos_streak = 0
        self._prev_meas = meas.copy()

        defl_deg = 0.0
        if has_force:
            fd = classify_contact_force_decoupled(
                f_vec,
                self.cur_axis,
                is_contact_phase=True,
                axial_limit_n=max(DEFAULT_AXIAL_CONTACT_LIMIT_N, self.axial_endstop_force_n * 1.4),
                lateral_limit_n=self.lateral_limit_n,
            )
            defl_deg = self._steer_axis_minimum_resistance(f_vec)
            if fd.status == "lateral_collision" and fd.lateral_force_n >= self.lateral_limit_n * 1.35:
                cmd[:3] = meas[:3] - 0.02 * self.cur_axis + np.array([0.0, 0.0, self.retreat_lift_m])
                return PrimitiveStepOutput(cmd, True, "aborted_lateral", f"lateral_overload={fd.lateral_force_n:.1f}N")
        else:
            fd = None
            # Force-free pure-proprioception steering: gently align pull axis toward observed
            # motion direction when constrained kinematics guide TCP laterally (clamped <= max_deflection_deg).
            if dp_vec is not None and dp_m >= 0.003:
                u_obs = dp_vec / dp_m
                if float(np.dot(u_obs, self.cur_axis)) >= self.slip_cos_thresh:
                    u_blend = 0.75 * self.cur_axis + 0.25 * u_obs
                    u_blend = u_blend / max(1e-9, float(np.linalg.norm(u_blend)))
                    cos_tot = float(np.clip(np.dot(u_blend, self.initial_axis), -1.0, 1.0))
                    if math.acos(cos_tot) > self.max_deflection_rad:
                        perp = u_blend - cos_tot * self.initial_axis
                        perp_n = float(np.linalg.norm(perp))
                        if perp_n > 1e-9:
                            u_blend = (
                                math.cos(self.max_deflection_rad) * self.initial_axis
                                + math.sin(self.max_deflection_rad) * (perp / perp_n)
                            )
                    self.cur_axis = u_blend / max(1e-9, float(np.linalg.norm(u_blend)))
                    defl_deg = math.degrees(
                        math.acos(float(np.clip(np.dot(self.cur_axis, self.initial_axis), -1.0, 1.0)))
                    )

        if self._steps >= 2 and dp_m < self.min_progress_m:
            is_endstop = (
                (fd is not None and fd.axial_force_n >= self.axial_endstop_force_n and traveled >= 0.02)
                or (fd is None and traveled >= 0.06)
            )
            if is_endstop:
                self._endstop_streak += 1
                if self._endstop_streak >= 2:
                    tag = f"axial={fd.axial_force_n:.1f}N," if fd is not None else "proprio,"
                    return PrimitiveStepOutput(
                        cmd,
                        True,
                        "end_stop_reached",
                        f"end_stop({tag}travel={traveled*100:.1f}cm)",
                    )
            else:
                self._endstop_streak = 0
            self._stall_streak += 1
            if self._stall_streak >= self.anti_windup_ticks:
                cmd[:3] = meas[:3] - 0.02 * self.cur_axis + np.array([0.0, 0.0, self.retreat_lift_m])
                return PrimitiveStepOutput(
                    cmd,
                    True,
                    "aborted_stalled",
                    f"anti_windup_stall(ticks={self._stall_streak},defl={defl_deg:.1f}deg)",
                )
        else:
            self._stall_streak = 0
            self._endstop_streak = 0

        if self._steps >= self.max_steps:
            return PrimitiveStepOutput(cmd, True, "max_steps", f"travel={traveled*100:.1f}cm")

        remaining = max(0.0, self.target_travel_m - traveled)
        step_dist = min(self.segment_step_m, remaining)
        cmd[:3] = meas[:3] + step_dist * self.cur_axis
        return PrimitiveStepOutput(
            cmd,
            False,
            "running",
            f"travel={traveled*100:.1f}cm,defl={defl_deg:.1f}deg",
        )


# ---------------------------------------------------------------------------
# S6: Auto-Insert Alternating-Twist + Micro-Spiral Compliance (Pure Proprioception)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AutoInsertConfig:
    """Bounded, 100% object-agnostic compliance parameters for `SpiralSearchInsertPrimitive`."""

    max_travel_m: float = 0.035
    axial_step_m: float = 0.0025
    twist_step_rad: float = 0.04  # Auto-Insert alternating micro-twist (+/- 0.04 rad/step)
    search_radius_m: float = 0.010  # Hard-clamped <= 0.012m per compliance `#9`
    spiral_turns: float = 2.0
    jam_lag_thresh_m: float = 0.004  # Pure proprioception: ||p_cmd - p_actual|| along axis >= 4mm
    yield_drop_ratio: float = 0.50  # Axial lag drops <= 50% of peak rim-jam lag -> hole found!
    yield_drop_min_m: float = 0.0025  # Minimum absolute lag drop (2.5mm) confirming axial yield
    max_joint_torque_nm: float = 18.0
    max_steps: int = 20  # Bounded per `#9` (<= 20 ticks)
    exit_on_yield: bool = True
    enable_check_lift: bool = True
    check_lift_m: float = 0.020  # Optional 20mm proof-lift check before release

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_travel_m", max(0.003, min(0.080, float(self.max_travel_m))))
        object.__setattr__(self, "axial_step_m", max(0.0005, min(0.006, float(self.axial_step_m))))
        object.__setattr__(self, "twist_step_rad", max(0.005, min(0.06, float(self.twist_step_rad))))
        object.__setattr__(self, "search_radius_m", max(0.001, min(0.012, float(self.search_radius_m))))
        object.__setattr__(self, "jam_lag_thresh_m", max(0.0015, float(self.jam_lag_thresh_m)))
        object.__setattr__(self, "yield_drop_ratio", max(0.10, min(0.85, float(self.yield_drop_ratio))))
        object.__setattr__(self, "yield_drop_min_m", max(0.001, float(self.yield_drop_min_m)))
        object.__setattr__(self, "max_joint_torque_nm", max(2.0, float(self.max_joint_torque_nm)))
        object.__setattr__(self, "max_steps", max(1, min(20, int(self.max_steps))))
        object.__setattr__(self, "check_lift_m", max(0.005, min(0.025, float(self.check_lift_m))))


class SpiralSearchInsertPrimitive:
    """Pure-proprioception alternating-twist + micro-spiral insertion compliance primitive (S6).

    100% object- and task-agnostic (zero F/T sensor, zero sim contact-force oracle):
    - Uses ONLY real-robot observable proprioception: FK TCP pose `p_actual`, commanded TCP
      pose `p_cmd` (tracking residual `p_cmd - p_actual`), and optional joint torque vector.
    - When axial tracking lag (`dot(p_cmd - p_actual, insert_axis)`) indicates a chamfer/rim
      jam (`>= jam_lag_thresh_m`), executes bounded alternating wrist micro-twist
      (`yaw = origin_yaw +/- 0.04 rad/step`, adapted from Auto-Insert `arXiv:2612.22108`)
      combined with an Archimedean micro-spiral orthogonal to `insert_axis` (`r <= 12mm`).
    - Exits immediately upon detecting an axial yield drop (sharp drop in axial tracking lag
      after rim jam), neutralizing wrist twist back to `origin_yaw`.
    - Provides bounded `20mm` proof check-lift helper to verify seated engagement prior to release.
    """

    def __init__(
        self,
        start_pose: Sequence[float],
        insert_axis: Sequence[float] = (0.0, 0.0, -1.0),
        *,
        config: Optional[AutoInsertConfig] = None,
        max_travel_m: Optional[float] = None,
        axial_step_m: Optional[float] = None,
        twist_step_rad: Optional[float] = None,
        search_radius_m: Optional[float] = None,
        max_steps: Optional[int] = None,
        exit_on_yield: Optional[bool] = None,
        enable_check_lift: Optional[bool] = None,
    ) -> None:
        base_cfg = config or AutoInsertConfig()
        self.cfg = AutoInsertConfig(
            max_travel_m=base_cfg.max_travel_m if max_travel_m is None else max_travel_m,
            axial_step_m=base_cfg.axial_step_m if axial_step_m is None else axial_step_m,
            twist_step_rad=base_cfg.twist_step_rad if twist_step_rad is None else twist_step_rad,
            search_radius_m=base_cfg.search_radius_m if search_radius_m is None else search_radius_m,
            spiral_turns=base_cfg.spiral_turns,
            jam_lag_thresh_m=base_cfg.jam_lag_thresh_m,
            yield_drop_ratio=base_cfg.yield_drop_ratio,
            yield_drop_min_m=base_cfg.yield_drop_min_m,
            max_joint_torque_nm=base_cfg.max_joint_torque_nm,
            max_steps=base_cfg.max_steps if max_steps is None else max_steps,
            exit_on_yield=base_cfg.exit_on_yield if exit_on_yield is None else exit_on_yield,
            enable_check_lift=base_cfg.enable_check_lift if enable_check_lift is None else enable_check_lift,
            check_lift_m=base_cfg.check_lift_m,
        )
        self.start_pose = np.asarray(start_pose, dtype=np.float64).reshape(6).copy()
        u = np.asarray(insert_axis, dtype=np.float64).reshape(3)
        self.insert_axis = u / max(1e-9, float(np.linalg.norm(u)))
        self._tangent_a, self._tangent_b = self._orthonormal_basis(self.insert_axis)

        self._steps: int = 0
        self._spiral_idx: int = 0
        self._cmd_depth_m: float = 0.0
        self._last_cmd_pose: np.ndarray = self.start_pose.copy()
        self._locked_lateral_offset: np.ndarray = np.zeros(3, dtype=np.float64)

        self.jam_detected: bool = False
        self.yield_detected: bool = False
        self._jam_start_travel_m: float = 0.0
        self.peak_axial_lag_m: float = 0.0
        self.last_axial_lag_m: float = 0.0
        self.last_lateral_lag_m: float = 0.0
        self.twist_history_rad: list[float] = []
        self.spiral_radii_m: list[float] = []

    @staticmethod
    def _orthonormal_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(axis, ref))) > 0.90:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        t1 = np.cross(axis, ref)
        t1 = t1 / max(1e-9, float(np.linalg.norm(t1)))
        t2 = np.cross(axis, t1)
        t2 = t2 / max(1e-9, float(np.linalg.norm(t2)))
        return t1, t2

    def _spiral_offset(self, idx: int) -> Tuple[np.ndarray, float]:
        """Compute bounded Archimedean micro-spiral lateral offset orthogonal to `insert_axis`."""
        denom = max(1, self.cfg.max_steps - 1)
        frac = min(1.0, float(idx + 1) / float(denom))
        radius = min(self.cfg.search_radius_m, self.cfg.search_radius_m * frac)
        theta = 2.0 * math.pi * self.cfg.spiral_turns * frac
        offset = radius * (math.cos(theta) * self._tangent_a + math.sin(theta) * self._tangent_b)
        return offset, radius

    def step(
        self,
        meas_tcp_pose: Sequence[float],
        cmd_tcp_pose: Optional[Sequence[float]] = None,
        *,
        joint_torques: Optional[Sequence[float]] = None,
    ) -> PrimitiveStepOutput:
        """Advance one compliance tick using pure proprioception (`p_cmd - p_actual` + optional torque)."""
        self._steps += 1
        meas = np.asarray(meas_tcp_pose, dtype=np.float64).reshape(6)
        ref_cmd = self._last_cmd_pose if cmd_tcp_pose is None else np.asarray(cmd_tcp_pose, dtype=np.float64).reshape(6)

        # Optional pure-proprioception joint torque overload guard
        if joint_torques is not None:
            tau = np.asarray(joint_torques, dtype=np.float64).reshape(-1)
            if tau.size > 0 and float(np.max(np.abs(tau))) > self.cfg.max_joint_torque_nm:
                safe_cmd = meas.copy()
                safe_cmd[5] = float(self.start_pose[5])
                self._last_cmd_pose = safe_cmd.copy()
                return PrimitiveStepOutput(
                    safe_cmd,
                    True,
                    "aborted_overload",
                    f"joint_torque_overload={float(np.max(np.abs(tau))):.1f}Nm",
                )

        # Proprioceptive tracking residual: e = p_cmd - p_actual
        residual = ref_cmd[:3] - meas[:3]
        axial_lag_m = float(np.dot(residual, self.insert_axis))
        lateral_vec = residual - axial_lag_m * self.insert_axis
        lateral_lag_m = float(np.linalg.norm(lateral_vec))
        self.last_axial_lag_m = axial_lag_m
        self.last_lateral_lag_m = lateral_lag_m

        axial_travel_m = float(np.dot(meas[:3] - self.start_pose[:3], self.insert_axis))

        # 1) Detect axial rim jam
        if axial_lag_m >= self.cfg.jam_lag_thresh_m:
            if not self.jam_detected:
                self._jam_start_travel_m = axial_travel_m
            self.jam_detected = True
            if axial_lag_m > self.peak_axial_lag_m:
                self.peak_axial_lag_m = axial_lag_m

        # 2) Detect axial yield drop (requires BOTH lag drop AND real physical downward advancement!)
        yield_advance_m = axial_travel_m - self._jam_start_travel_m
        if (
            self.jam_detected
            and not self.yield_detected
            and self.peak_axial_lag_m >= self.cfg.jam_lag_thresh_m
            and yield_advance_m >= 0.0015
            and axial_lag_m <= self.peak_axial_lag_m * self.cfg.yield_drop_ratio
            and (self.peak_axial_lag_m - axial_lag_m) >= self.cfg.yield_drop_min_m
        ):
            self.yield_detected = True
            # Lock the lateral alignment where insertion yielded
            lat_now = (meas[:3] - self.start_pose[:3]) - axial_travel_m * self.insert_axis
            lat_norm = float(np.linalg.norm(lat_now))
            if lat_norm > self.cfg.search_radius_m and lat_norm > 1e-9:
                lat_now = lat_now * (self.cfg.search_radius_m / lat_norm)
            self._locked_lateral_offset = lat_now
            if self.cfg.exit_on_yield:
                out_cmd = meas.copy()
                out_cmd[3:6] = self.start_pose[3:6]  # Restore neutral origin orientation/yaw
                self._last_cmd_pose = out_cmd.copy()
                return PrimitiveStepOutput(
                    out_cmd,
                    True,
                    "succeeded",
                    f"axial_yield_drop(peak={self.peak_axial_lag_m*1000:.1f}mm->now={axial_lag_m*1000:.1f}mm,steps={self._steps})",
                )

        # 3) Check target depth reached
        if axial_travel_m >= self.cfg.max_travel_m - 1e-4:
            out_cmd = meas.copy()
            out_cmd[3:6] = self.start_pose[3:6]
            self._last_cmd_pose = out_cmd.copy()
            return PrimitiveStepOutput(
                out_cmd,
                True,
                "succeeded",
                f"target_depth_reached(travel={axial_travel_m*1000:.1f}mm,steps={self._steps})",
            )

        # 4) Step budget exhausted
        if self._steps >= self.cfg.max_steps:
            out_cmd = meas.copy()
            out_cmd[3:6] = self.start_pose[3:6]
            self._last_cmd_pose = out_cmd.copy()
            return PrimitiveStepOutput(
                out_cmd,
                True,
                "max_steps",
                f"max_steps_reached(travel={axial_travel_m*1000:.1f}mm,peak_lag={self.peak_axial_lag_m*1000:.1f}mm)",
            )

        # 5) Compute next command:
        #    - Before jam or after yield: smooth straight axial press at neutral orientation
        #    - During rim jam: bounded alternating micro-twist (+/- 0.04 rad) + micro-spiral (<= 12mm)
        jam_floor = (axial_travel_m + self.cfg.jam_lag_thresh_m + 0.001) if self.jam_detected else 0.0
        self._cmd_depth_m = min(
            self.cfg.max_travel_m,
            max(self._cmd_depth_m + self.cfg.axial_step_m, axial_travel_m + self.cfg.axial_step_m, jam_floor),
        )
        cmd = self.start_pose.copy()
        if self.jam_detected and not self.yield_detected:
            lat_off, rad = self._spiral_offset(self._spiral_idx)
            sign = 1.0 if (self._spiral_idx % 2 == 0) else -1.0
            twist = sign * self.cfg.twist_step_rad
            self._spiral_idx += 1
            self.twist_history_rad.append(twist)
            self.spiral_radii_m.append(rad)
            cmd[:3] = self.start_pose[:3] + lat_off + self._cmd_depth_m * self.insert_axis
            cmd[5] = float(self.start_pose[5]) + twist
            note = f"rim_jam_twist_spiral(lag={axial_lag_m*1000:.1f}mm,r={rad*1000:.1f}mm,dyaw={twist:+.3f}rad)"
        else:
            cmd[:3] = self.start_pose[:3] + self._locked_lateral_offset + self._cmd_depth_m * self.insert_axis
            cmd[5] = float(self.start_pose[5])
            note = f"axial_press(depth={self._cmd_depth_m*1000:.1f}mm,lag={axial_lag_m*1000:.1f}mm)"

        self._last_cmd_pose = cmd.copy()
        return PrimitiveStepOutput(cmd, False, "running", note)

    def check_lift_target(self, seated_pose: Sequence[float]) -> np.ndarray:
        """Compute optional bounded 20mm check-lift pose opposite `insert_axis` (Auto-Insert)."""
        p = np.asarray(seated_pose, dtype=np.float64).reshape(6).copy()
        p[:3] = p[:3] - self.cfg.check_lift_m * self.insert_axis
        p[3:6] = self.start_pose[3:6]
        return p

    def verify_check_lift(
        self,
        seated_pose: Sequence[float],
        after_lift_pose: Sequence[float],
        *,
        is_holding: bool = True,
    ) -> Tuple[bool, str]:
        """Verify seated engagement from pure proprioception during a bounded check-lift."""
        if not self.cfg.enable_check_lift:
            return True, "check_lift_disabled"
        p0 = np.asarray(seated_pose, dtype=np.float64).reshape(6)
        p1 = np.asarray(after_lift_pose, dtype=np.float64).reshape(6)
        lifted_m = float(np.dot(p1[:3] - p0[:3], -self.insert_axis))
        if not is_holding:
            return False, f"lost_grasp_during_check_lift(lifted={lifted_m*1000:.1f}mm)"
        if lifted_m < -0.005:
            return False, f"unexpected_drop_during_check_lift(lifted={lifted_m*1000:.1f}mm)"
        return True, f"check_lift_ok(lifted={lifted_m*1000:.1f}mm)"


#: Alias exposing `AutoInsertPrimitive` alongside the docstring-declared `SpiralSearchInsertPrimitive`.
AutoInsertPrimitive = SpiralSearchInsertPrimitive
