"""Live HexaShell Pure-RGB Hook wiring `EpisodeThingCache`, `FrameValidityGate`, and `PureRGBMotionMonitor`.

Zero simulator depth, zero simulator GT, zero modifications to upstream `hexashell/`:
- Reads ONLY calibrated pure-RGB frames (`image`), `Camera`, and FK-predicted `RobotPixels`
  (`robot`/`parts`) from HexaShell `session.host`.
- Automatically populates `EpisodeThingCache` whenever `robot.measure(...)` returns a `Thing`.
- Automatically arms `PureRGBMotionMonitor` before non-contact `goto(...)` (`async_cruise`)
  and validates live pure-RGB frames through the 4-item `FrameValidityGate` (D07–D11):
  - Rejects D08 blackout/low-variance, D09 global exposure jump, D10/D11 frozen frames, and
    D07 viewpoint shifts (invalidating stale caches on frozen/viewpoint frames).
  - Emits pure-RGB `PreemptSignal` (`obstacle_provenance="pure_rgb_triangulation"`) when a
    tracked target moves beyond threshold during non-`commit_lock` motion.
- Exports transparent telemetry counters for `result.json` audit verification.
"""

from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
import hashlib
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid

import cv2
import numpy as np

from .checkpoint_tracker import CheckpointTrackerBackend, MaskTrackObservation
from .client import TransportFn
from .config import (
    DEFAULT_GATEWAY_BASE_URL,
    DEFAULT_GATEWAY_VISION_MODEL,
    Sys1Config,
    is_async_sys1_enabled,
)
from .crops import build_target_detail_composite, encode_rgb_jpeg_safe, render_contact_zoom_rgb
from .motion_monitor import FrameValidityReport, PureRGBMotionMonitor, _ray_plane_world
from .stall_guard import FailureDedupeResult, FailureDeduplicator, compute_rgb_delta_l1
from .types import (
    ActionCandidate,
    ArmName,
    BatchCorroborateRequest,
    FrameEnvelope,
    JevVerdict,
    PreemptSignal,
    SubgoalVerifyRequest,
    TargetPlanItem,
)
from .verifier import AsyncSys1Verifier


@dataclass(frozen=True)
class Sys1AdvisoryReceipt:
    """Read-only non-blocking advisory receipt emitted by `AsyncSys1Verifier` (ZERO hard veto!).

    Invariants:
    - `hard_veto` is permanently `False`: System-1 NEVER blocks, aborts, or overrides ongoing motion.
    - On high-confidence pass, `silent_finish=True` allows skipping an extra System-2 check turn.
    - On timeout, abstention, invalid output, or visual anomaly/divergence, only attaches an
      advisory receipt or sets `wake_system2=True` for the next System-2 turn boundary.
    """

    req_id: str
    status: str
    directive: str
    silent_finish: bool
    wake_system2: bool
    generation: int
    turn_id: int
    cell_id: str
    frame_id: int
    mono_ts: float
    confidence: float
    latency_s: float
    backend_used: str
    advisory_note: str
    coord_frame: str = "original_image"
    hard_veto: bool = False
    verdict: Optional[JevVerdict] = None

    def __post_init__(self) -> None:
        if self.hard_veto:
            raise ValueError("Asymmetric System-1 invariant violated: hard_veto MUST ALWAYS be False.")


def build_gateway_async_sys1_verifier(
    *,
    env: Optional[Mapping[str, str]] = None,
    force_enable: bool = False,
    gateway_model: Optional[str] = None,
    gateway_base_url: Optional[str] = None,
    backend: Optional[str] = None,
    transport_fn: Optional[TransportFn] = None,
    text_budget_s: float = 1.4,
    image_budget_s: float = 2.5,
) -> Optional[AsyncSys1Verifier]:
    """Construct a gateway-backed `AsyncSys1Verifier` honoring `ROBODIVE_ENABLE_ASYNC_SYS1=0` default-OFF.

    Defaults to gateway fast vision model (`claude-haiku-5-5` or `qwen3.8-omni-flash`) when no
    JEV key is configured, while keeping pluggable `backend='jev'` support if explicitly configured.
    """
    src = os.environ if env is None else env
    if not force_enable and not is_async_sys1_enabled(src):
        return None

    chosen_backend = str(backend or src.get("ROBODIVE_SYS1_BACKEND") or "").strip().lower()
    if not chosen_backend:
        if (src.get("TYPESAFE_API_KEY") or src.get("TYPESAFE_API_KEY_FILE") or "").strip():
            chosen_backend = "jev"
        else:
            chosen_backend = "gateway"

    gw_model = str(
        gateway_model or src.get("ROBODIVE_SYS1_GATEWAY_MODEL") or DEFAULT_GATEWAY_VISION_MODEL
    ).strip()
    gw_url = str(
        gateway_base_url or src.get("ROBODIVE_SYS1_GATEWAY_BASE_URL") or DEFAULT_GATEWAY_BASE_URL
    ).strip()

    cfg = Sys1Config(
        backend=chosen_backend,
        gateway_base_url=gw_url,
        gateway_model=gw_model,
        fallback_backend="gateway" if chosen_backend == "jev" else "disabled",
        enable_silent_finish=True,
        enable_pre_action_corroboration=True,
        enable_constrained_recheck=True,
        text_budget_s=float(text_budget_s),
        image_budget_s=float(image_budget_s),
    )
    return AsyncSys1Verifier(cfg, transport_fn=transport_fn)


def _extract_host_pure_rgb(
    host: Any, preferred_cams: Sequence[str] = ("agentview", "head")
) -> Tuple[Optional[str], Optional[np.ndarray], Optional[Any], Optional[np.ndarray], Optional[Tuple[float, float, float]]]:
    """Safely extract `(cam_name, rgb_uint8, camera_model, robot_mask, tcp_xyz)` from a HexaShell host.

    Strictly pure RGB + FK only; never accesses any depth buffer.
    """
    if host is None:
        return None, None, None, None, None

    cam_name: Optional[str] = None
    rgb: Optional[np.ndarray] = None
    camera: Any = None
    robot_mask: Optional[np.ndarray] = None
    tcp_xyz: Optional[Tuple[float, float, float]] = None

    # 1. LIBERO-Pro 2.0 / ArmHost style (`host.views()` -> dict[cam, Shot(image, camera, robot/parts)])
    views_fn = getattr(host, "views", None)
    if callable(views_fn):
        try:
            vmap = views_fn()
            if isinstance(vmap, Mapping) and vmap:
                for c in preferred_cams:
                    if c in vmap:
                        cam_name = c
                        break
                if cam_name is None:
                    cam_name = next(iter(vmap.keys()))
                shot = vmap[cam_name]
                img = getattr(shot, "image", None)
                if img is not None:
                    rgb = np.asarray(img, dtype=np.uint8)[:, :, :3]
                camera = getattr(shot, "camera", None)
                rm = getattr(shot, "robot", None)
                if rm is None and getattr(shot, "parts", None) is not None:
                    rm = np.asarray(shot.parts) > 0
                if rm is not None:
                    robot_mask = np.asarray(rm, dtype=bool)
        except Exception:
            pass

    # 2. RoboDojo `RobotHost` style (`host.pictures_now()` + `host.cameras_now()`)
    if rgb is None:
        pics_fn = getattr(host, "pictures_now", None)
        cams_fn = getattr(host, "cameras_now", None)
        if callable(pics_fn):
            try:
                pmap = pics_fn()
                if isinstance(pmap, Mapping) and pmap:
                    for c in preferred_cams:
                        if c in pmap and pmap[c] is not None:
                            cam_name = c
                            break
                    if cam_name is None:
                        cam_name = next((k for k, v in pmap.items() if v is not None), None)
                    if cam_name is not None:
                        rgb = np.asarray(pmap[cam_name], dtype=np.uint8)[:, :, :3]
                        if callable(cams_fn):
                            cmap = cams_fn([cam_name])
                            if isinstance(cmap, Mapping):
                                camera = cmap.get(cam_name)
            except Exception:
                pass
        # Optional FK robot mask from Scene.views()
        scene = getattr(host, "scene", None)
        if scene is not None and cam_name is not None and robot_mask is None:
            try:
                sv = scene.views().get(cam_name)
                if sv is not None and getattr(sv, "robot", None) is not None:
                    robot_mask = np.asarray(sv.robot, dtype=bool)
            except Exception:
                pass

    # 3. Extract frame-aligned FK TCP position — prefer upstream `snap.pictured_arms` /
    # `host._seen_tcp()` / `proprio["seen_tcp"]` when observation lag (`pictures_behind > 0`
    # or `lag_steps > 0`, hexashell liberopro2/host.py:85-123) is active!
    try:
        snap = getattr(host, "snap", None)
        p_behind = int(getattr(snap, "pictures_behind", 0) or 0) if snap is not None else 0
        p_arms = getattr(snap, "pictured_arms", None) if snap is not None else None
        if p_behind > 0 and isinstance(p_arms, Mapping) and p_arms:
            arm_r = next(iter(p_arms.values()))
            fl = np.asarray(arm_r.flange, dtype=np.float64)
            if fl.shape == (4, 4):
                tcp_xyz = (float(fl[0, 3]), float(fl[1, 3]), float(fl[2, 3]))
        if tcp_xyz is None and hasattr(host, "_seen_tcp") and callable(host._seen_tcp):
            st = np.asarray(host._seen_tcp(), dtype=np.float64)
            if st.shape == (4, 4):
                tcp_xyz = (float(st[0, 3]), float(st[1, 3]), float(st[2, 3]))
        if tcp_xyz is None:
            prop_obj = getattr(host, "proprio", None)
            if isinstance(prop_obj, Mapping):
                prop = prop_obj
            elif callable(prop_obj):
                prop = prop_obj()
            else:
                sim_obj = getattr(host, "sim", None)
                sim_prop = getattr(sim_obj, "proprio", None) if sim_obj is not None else None
                prop = sim_prop() if callable(sim_prop) else (sim_prop if isinstance(sim_prop, Mapping) else None)
            if isinstance(prop, Mapping) and int(prop.get("lag_steps") or 0) > 0 and prop.get("seen_tcp") is not None:
                st = np.asarray(prop["seen_tcp"], dtype=np.float64)
                if st.shape == (4, 4):
                    tcp_xyz = (float(st[0, 3]), float(st[1, 3]), float(st[2, 3]))
        if tcp_xyz is None and hasattr(host, "_tcp") and callable(host._tcp):
            t = np.asarray(host._tcp(), dtype=np.float64)
            if t.shape == (4, 4):
                tcp_xyz = (float(t[0, 3]), float(t[1, 3]), float(t[2, 3]))
        elif tcp_xyz is None and snap is not None and getattr(snap, "arms", None):
            arm_r = next(iter(snap.arms.values()))
            fl = np.asarray(arm_r.flange, dtype=np.float64)
            if fl.shape == (4, 4):
                tcp_xyz = (float(fl[0, 3]), float(fl[1, 3]), float(fl[2, 3]))
    except Exception:
        pass

    return cam_name, rgb, camera, robot_mask, tcp_xyz


def _extract_host_sim_step(host: Any, explicit_sim_step: Optional[int] = None) -> int:
    """Safely read capture-time simulator step (strictly integer, -1 if unavailable)."""
    if explicit_sim_step is not None and not isinstance(explicit_sim_step, bool):
        try:
            v = int(explicit_sim_step)
            if v >= 0:
                return v
        except Exception:
            pass
    if host is None:
        return -1
    for obj in (host, getattr(host, "session", None), getattr(host, "snap", None)):
        if obj is None:
            continue
        raw = getattr(obj, "step", None)
        if raw is not None and not isinstance(raw, bool):
            try:
                v = int(raw)
                if v >= 0:
                    return v
            except Exception:
                pass
    return -1


def _is_pre_commit_refused_or_stripped(result: Any) -> bool:
    """Detect refused `gripper()` or stripped embedded `goto(..., grip=...)` even on LIBERO
    `BenchGrip` which lacks a `.refused` attribute (Codex #5 P0-C)."""
    if result is None:
        return False
    if bool(getattr(result, "refused", False)):
        return True
    notes = getattr(result, "notes", None)
    if isinstance(notes, (list, tuple)):
        for n in notes:
            s = str(n or "").lower()
            if "[sys0_pre_commit_gate]" in s or "[sys0_release_floor]" in s:
                return True
    return False


def _classify_embedded_grip(grip_val: Any) -> Optional[str]:
    """Normalize host-supported grip specifiers (including bool True=open / False=close)."""
    if grip_val is None:
        return None
    if isinstance(grip_val, bool):
        return "open" if grip_val else "close"
    if isinstance(grip_val, str):
        s = grip_val.strip().lower()
        if s in ("open", "release", "drop"):
            return "open"
        if s in ("close", "grasp", "grab"):
            return "close"
        try:
            return "open" if float(s) > 0.5 else "close"
        except Exception:
            return None
    if isinstance(grip_val, (int, float)):
        return "open" if float(grip_val) > 0.5 else "close"
    return None


def _extract_clean_rgb_patch(
    rgb: np.ndarray,
    uv: Tuple[float, float],
    robot_mask: Optional[np.ndarray],
    *,
    half_size: int = 20,
    max_robot_frac: float = 0.05,
) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """Extract a clean pre-occlusion `(y0, y1, x0, x1)` RGB patch around `uv` if robot overlap < 5%."""
    if rgb is None or rgb.ndim != 3 or rgb.size == 0:
        return None
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
    x0, x1 = max(0, u - half_size), min(w, u + half_size)
    y0, y1 = max(0, v - half_size), min(h, v + half_size)
    if (x1 - x0) < 16 or (y1 - y0) < 16:
        return None
    if robot_mask is not None:
        rm = np.asarray(robot_mask, dtype=bool)
        if rm.ndim != 2 or rm.shape != (h, w):
            return None
        rob_frac = float(np.count_nonzero(rm[y0:y1, x0:x1])) / float(max(1, (y1 - y0) * (x1 - x0)))
        if rob_frac > float(max_robot_frac):
            return None
    crop = np.asarray(rgb[y0:y1, x0:x1, :3], dtype=np.float32)
    return crop.copy(), (y0, y1, x0, x1)


def _extract_host_lag_steps(host: Any) -> int:
    """Read upstream Smith-predictor `pictures_behind` / `lag_steps` (hexashell host.py:85-123)."""
    if host is None:
        return 0
    try:
        snap = getattr(host, "snap", None)
        if snap is not None:
            pb = int(getattr(snap, "pictures_behind", 0) or 0)
            if pb > 0:
                return pb
        prop_obj = getattr(host, "proprio", None)
        if isinstance(prop_obj, Mapping):
            return max(0, int(prop_obj.get("lag_steps") or 0))
        if callable(prop_obj):
            p = prop_obj()
            if isinstance(p, Mapping):
                return max(0, int(p.get("lag_steps") or 0))
        sim_obj = getattr(host, "sim", None)
        sim_prop = getattr(sim_obj, "proprio", None) if sim_obj is not None else None
        if isinstance(sim_prop, Mapping):
            return max(0, int(sim_prop.get("lag_steps") or 0))
        if callable(sim_prop):
            p = sim_prop()
            if isinstance(p, Mapping):
                return max(0, int(p.get("lag_steps") or 0))
    except Exception:
        pass
    return 0


def _extract_host_all_arms_fk(host: Any) -> Dict[str, Dict[str, Any]]:
    """Extract per-arm `(pos_xyz, rot_3x3, gripper)` FK snapshot for BOTH single-arm and bimanual hosts."""
    out: Dict[str, Dict[str, Any]] = {}
    if host is None:
        return out
    try:
        snap = getattr(host, "snap", None)
        arms = getattr(snap, "arms", None) if snap is not None else None
        if isinstance(arms, Mapping) and arms:
            for name, arm_r in arms.items():
                rec: Dict[str, Any] = {}
                fl = getattr(arm_r, "flange", None)
                if fl is not None:
                    arr = np.asarray(fl, dtype=np.float64)
                    if arr.shape == (4, 4):
                        rec["pos"] = (float(arr[0, 3]), float(arr[1, 3]), float(arr[2, 3]))
                        rec["rot"] = arr[:3, :3].copy()
                for g_attr in ("gripper", "grip", "width", "opening"):
                    gv = getattr(arm_r, g_attr, None)
                    if gv is not None and math.isfinite(float(gv)):
                        rec["grip"] = float(gv)
                        break
                if rec:
                    out[str(name)] = rec
            if out:
                return out
        # Single-arm LIBERO / ArmHost fallback
        rec_s: Dict[str, Any] = {}
        if hasattr(host, "_tcp") and callable(host._tcp):
            arr = np.asarray(host._tcp(), dtype=np.float64)
            if arr.shape == (4, 4):
                rec_s["pos"] = (float(arr[0, 3]), float(arr[1, 3]), float(arr[2, 3]))
                rec_s["rot"] = arr[:3, :3].copy()
        sim_obj = getattr(host, "sim", None)
        prop_fn = getattr(sim_obj, "proprio", None) if sim_obj is not None else getattr(host, "proprio", None)
        if callable(prop_fn):
            prop = prop_fn()
            if isinstance(prop, Mapping) and prop.get("width") is not None:
                rec_s["grip"] = float(prop["width"])
        elif hasattr(host, "gripper_width") and callable(host.gripper_width):
            rec_s["grip"] = float(host.gripper_width())
        if rec_s:
            out["single"] = rec_s
    except Exception:
        pass
    return out


def _rot_geodesic_deg(r_a: Any, r_b: Any) -> float:
    if r_a is None or r_b is None:
        return 0.0
    try:
        ra = np.asarray(r_a, dtype=np.float64).reshape(3, 3)
        rb = np.asarray(r_b, dtype=np.float64).reshape(3, 3)
        tr = float(np.trace(ra.T @ rb))
        cos_a = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
        return math.degrees(math.acos(cos_a))
    except Exception:
        return 0.0


def _extract_goto_xyz_and_arm(args: tuple, kwargs: dict, default_arm: ArmName) -> Tuple[Optional[Tuple[float, float, float]], ArmName]:
    arm: ArmName = default_arm
    xyz = kwargs.get("xyz")
    if len(args) >= 2 and isinstance(args[0], str):
        a_str = args[0].strip().lower()
        if a_str in ("left", "right"):
            arm = a_str  # type: ignore[assignment]
        if xyz is None:
            xyz = args[1]
    elif len(args) >= 1 and not isinstance(args[0], str) and xyz is None:
        xyz = args[0]
    if isinstance(xyz, (list, tuple, np.ndarray)) and len(xyz) >= 3:
        try:
            return (float(xyz[0]), float(xyz[1]), float(xyz[2])), arm
        except Exception:
            return None, arm
    return None, arm


class LiveSimSys1Hook:
    """Zero-intrusion pure-RGB runtime hook connecting HexaShell dispatch to System-1 & Perception."""

    def __init__(
        self,
        motion_monitor: PureRGBMotionMonitor,
        perception_facade: Any = None,
        *,
        sys1_verifier: Any = None,
        on_preempt: Optional[Callable[[PreemptSignal], Any]] = None,
        sam3_confirm_fn: Optional[Callable[[str, Tuple[float, float], Optional[np.ndarray]], Optional[np.ndarray]]] = None,
        benchmark: str = "liberopro2",
        enable_motion_monitor: bool = True,
        enable_sam3_preempt_confirm: bool = True,
        checkpoint_tracker: Optional[CheckpointTrackerBackend] = None,
        enable_checkpoint_mask_tracker: bool = False,
        enable_carry_receptacle_tracking: bool = False,
        enable_receptacle_occupancy_check: bool = False,
        binding_provider: Optional[Callable[[str, int], Tuple[str, str, int, str, int, int]]] = None,
        max_contact_zooms_per_episode: int = 3,
        contact_zoom_min_move_m: float = 0.015,
    ) -> None:
        self.motion_monitor = motion_monitor
        self.perception_facade = perception_facade
        self._async_sys1_enabled: bool = is_async_sys1_enabled()
        self.sys1_verifier = (
            sys1_verifier
            if sys1_verifier is not None
            else build_gateway_async_sys1_verifier()
        )
        self.on_preempt = on_preempt
        self.sam3_confirm_fn = sam3_confirm_fn
        self.checkpoint_tracker = checkpoint_tracker
        self.binding_provider = binding_provider
        self.benchmark = str(benchmark or "liberopro2").strip().lower()
        if hasattr(self.motion_monitor, "sim_dt_s"):
            self.motion_monitor.sim_dt_s = 0.05 if self.benchmark == "liberopro2" else 0.04
        self.enable_motion_monitor = bool(enable_motion_monitor)
        self.enable_sam3_preempt_confirm = bool(enable_sam3_preempt_confirm)
        self.enable_checkpoint_mask_tracker = bool(enable_checkpoint_mask_tracker)
        self.enable_carry_receptacle_tracking = bool(enable_carry_receptacle_tracking)
        self.enable_receptacle_occupancy_check = bool(enable_receptacle_occupancy_check)
        self.max_contact_zooms_per_episode = max(0, int(max_contact_zooms_per_episode))
        self.contact_zoom_min_move_m = max(0.0, float(contact_zoom_min_move_m))
        self._preferred_cams = ("agentview", "head") if self.benchmark == "liberopro2" else ("head", "agentview")
        self._default_arm: ArmName = "single" if self.benchmark == "liberopro2" else "left"
        self._lock = threading.Lock()
        self._measured_targets: Dict[str, Dict[str, Any]] = {}
        self._frame_seq: int = 0
        self._pending_preempt: Optional[PreemptSignal] = None
        self._cell_before_frame: Optional[FrameEnvelope] = None
        self._cell_exclude_uv: Optional[Tuple[float, float]] = None
        self._is_holding: bool = False
        self._grasp_rev: int = 0
        self._goal_rev: int = 0
        self._aim_future: Any = None
        self._aim_generation: int = 0
        self._subgoal_future: Any = None
        self._subgoal_meta: Optional[Dict[str, Any]] = None
        self._active_cell_id: str = ""
        self._sys1_advisory_receipts: List[Sys1AdvisoryReceipt] = []
        self._ckpt_track_meta: Optional[Dict[str, Any]] = None
        self._episode_uid: str = uuid.uuid4().hex[:10]
        self._active_ckpt_track_ids: set[str] = set()
        self._last_grasp_xy: Optional[Tuple[float, float]] = None
        self._grasped_anchor_id: Optional[str] = None
        self._last_contact_zoom_tcp: Optional[Tuple[float, float, float]] = None
        self._turn_visual_anomaly_reason: str = ""
        self._miscalibrated_cams: set[str] = set()
        self._last_sensor_outage: bool = False
        self._last_lag_steps: int = 0
        self._measure_drift_detected: bool = False
        self.failure_deduplicator = FailureDeduplicator()
        self._telemetry: Dict[str, int] = {
            "thing_cache_recorded": 0,
            "tracks_armed": 0,
            "validity_checks": 0,
            "d08_blackout": 0,
            "d09_exposure": 0,
            "d10_frozen": 0,
            "d07_viewpoint": 0,
            "preempt_emitted": 0,
            "sam3_confirm_accepted": 0,
            "sam3_confirm_rejected": 0,
            "scene_change_k2_blocks": 0,
            "jev_aim_checks": 0,
            "jev_aim_diverged": 0,
            "jev_k2_checks": 0,
            "jev_k2_swaps_approved": 0,
            "jev_k2_fallbacks": 0,
            "async_subgoal_launched": 0,
            "async_subgoal_approved": 0,
            "async_sys1_advisory_emitted": 0,
            "async_sys1_stale_dropped": 0,
            "async_sys1_wake_s2": 0,
            "ckpt_tracker_inits": 0,
            "ckpt_tracker_steps": 0,
            "ckpt_tracker_occluded": 0,
            "ckpt_tracker_preempts": 0,
            "ckpt_tracker_fallbacks": 0,
            "ckpt_tracker_stale_skipped": 0,
            "ckpt_tracker_reset_unacked": 0,
            "carry_receptacle_tracks": 0,
            "carry_receptacle_preempts": 0,
            "target_drift_notes": 0,
            "receptacle_occupancy_notes": 0,
            "measure_miscal_notes": 0,
            "pre_descend_shots": 0,
            "pre_descend_applied": 0,
            "contact_zoom_rendered": 0,
            "no_effect_notes": 0,
            "hook_errors": 0,
        }

    def set_binding_provider(
        self, provider: Optional[Callable[[str, int], Tuple[str, str, int, str, int, int]]]
    ) -> None:
        """Attach capture-time provenance provider `(arm, obs_step) -> (ep_uid, arm, grasp_rev, anchor, goal_rev, obs_step)`."""
        with self._lock:
            self.binding_provider = provider

    def _capture_provenance(
        self,
        *,
        arm: ArmName,
        anchor_id: Optional[str],
        sim_step: int,
    ) -> Tuple[str, int, int, int]:
        """Resolve immutable capture-time `(episode_uid, grasp_rev, goal_rev, obs_step)` at frame capture."""
        with self._lock:
            provider = self.binding_provider
            ep_uid = self._episode_uid
            g_rev = int(self._grasp_rev)
            goal_rev = int(self._goal_rev)
        obs_step = int(sim_step)
        if provider is not None:
            try:
                p_ep, _p_arm, p_grasp, _p_anchor, p_goal, p_step = provider(str(arm), obs_step)
                if p_ep:
                    ep_uid = str(p_ep)
                g_rev = int(p_grasp)
                goal_rev = int(p_goal)
                if int(p_step) >= 0:
                    obs_step = int(p_step)
            except Exception:
                pass
        _ = anchor_id
        return ep_uid, g_rev, goal_rev, obs_step

    def reset_episode(self) -> None:
        with self._lock:
            self._measured_targets.clear()
            self._frame_seq = 0
            self._pending_preempt = None
            self._cell_before_frame = None
            self._cell_exclude_uv = None
            self._is_holding = False
            self._grasp_rev = 0
            self._goal_rev = 0
            if self._aim_future is not None:
                try:
                    self._aim_future.cancel()
                except Exception:
                    pass
                self._aim_future = None
            if self._subgoal_future is not None:
                try:
                    self._subgoal_future.cancel()
                except Exception:
                    pass
                self._subgoal_future = None
            self._subgoal_meta = None
            self._active_cell_id = ""
            self._sys1_advisory_receipts.clear()
            self._ckpt_track_meta = None
            old_track_ids = list(self._active_ckpt_track_ids)
            self._active_ckpt_track_ids.clear()
            self._episode_uid = uuid.uuid4().hex[:10]
            self._last_grasp_xy = None
            self._grasped_anchor_id = None
            self._aim_generation = 0
            self._last_contact_zoom_tcp = None
            self._turn_visual_anomaly_reason = ""
            self._miscalibrated_cams.clear()
            self._last_sensor_outage = False
            self._last_lag_steps = 0
            self._measure_drift_detected = False
            for k in self._telemetry:
                self._telemetry[k] = 0
        if self.checkpoint_tracker is not None and old_track_ids:
            # Clear ONLY this episode's UUID-namespaced track IDs so concurrent workers
            # sharing one GPU sidecar NEVER wipe each other's active memory banks, and
            # verify reset acknowledgment (Codex P1-3).
            for tid in old_track_ids:
                acked = False
                try:
                    res_ack = self.checkpoint_tracker.reset_track(tid)
                    acked = True if res_ack is None else bool(res_ack)
                except Exception:
                    acked = False
                if not acked:
                    with self._lock:
                        self._telemetry["ckpt_tracker_reset_unacked"] += 1
        self.failure_deduplicator.reset()
        self.motion_monitor.reset()

    def on_generation_change(
        self,
        generation: int,
        *,
        turn_id: Optional[int] = None,
        cell_id: str = "",
    ) -> None:
        """Propagate monotonic generation/turn/cell epoch to `AsyncSys1Verifier` and drop stale futures."""
        with self._lock:
            self._aim_generation = int(generation)
            if cell_id:
                self._active_cell_id = str(cell_id)
            if self._aim_future is not None:
                try:
                    self._aim_future.cancel()
                except Exception:
                    pass
                self._aim_future = None
            if self._subgoal_future is not None:
                try:
                    self._subgoal_future.cancel()
                except Exception:
                    pass
                self._subgoal_future = None
            self._subgoal_meta = None
        if self.sys1_verifier is not None and hasattr(self.sys1_verifier, "advance_generation"):
            try:
                self.sys1_verifier.advance_generation(
                    int(generation),
                    turn_id=0 if turn_id is None else int(turn_id),
                    cell_id=str(cell_id or ""),
                )
            except TypeError:
                try:
                    self.sys1_verifier.advance_generation(int(generation), turn_id=turn_id)
                except Exception:
                    pass
            except Exception:
                pass

    def on_cell_change(
        self,
        cell_id: str,
        *,
        generation: Optional[int] = None,
        turn_id: Optional[int] = None,
    ) -> None:
        """Bind active execution cell so any late System-1 verdicts from older cells are dropped."""
        with self._lock:
            self._active_cell_id = str(cell_id or "")
            eff_gen = self._aim_generation if generation is None else int(generation)
        if self.sys1_verifier is not None and hasattr(self.sys1_verifier, "advance_generation"):
            try:
                self.sys1_verifier.advance_generation(
                    int(eff_gen),
                    turn_id=0 if turn_id is None else int(turn_id),
                    cell_id=str(cell_id or ""),
                )
            except Exception:
                pass

    @property
    def episode_uid(self) -> str:
        with self._lock:
            return str(self._episode_uid)

    def default_head_cam(self) -> str:
        return self._preferred_cams[0]

    @property
    def monitor(self) -> PureRGBMotionMonitor:
        """Alias for `motion_monitor`."""
        return self.motion_monitor

    def has_active_track(self) -> bool:
        """Whether `PureRGBMotionMonitor` or optional `CheckpointTracker` currently has an armed track."""
        with self._lock:
            has_ckpt = self._ckpt_track_meta is not None
        return bool(self.motion_monitor._target is not None or has_ckpt)

    def measured_thing_count(self) -> int:
        """Number of distinct Things measured in the current episode (for Wave-3 K=2 Scheme A gate)."""
        with self._lock:
            return len(self._measured_targets)

    def get_nearest_cached_top_z(self, xy: Sequence[float], *, max_xy_dist_m: float = 0.12) -> Optional[float]:
        """Return nearest single-episode measured Thing `top_z` within `max_xy_dist_m` (pure RGB)."""
        if xy is None or len(xy) < 2:
            return None
        best_d = float(max_xy_dist_m)
        best_z: Optional[float] = None
        with self._lock:
            for rec in self._measured_targets.values():
                c3 = rec["center_xyz"]
                d = math.hypot(c3[0] - float(xy[0]), c3[1] - float(xy[1]))
                if d <= best_d:
                    best_d = d
                    best_z = float(rec.get("top_z", c3[2]))
        return best_z

    def record_physical_failure(self, msg: str) -> FailureDedupeResult:
        """Record a normalized physical failure within the current episode (zero cross-episode state)."""
        with self._lock:
            return self.failure_deduplicator.record(msg)

    def consume_turn_visual_anomaly(self) -> str:
        """Return and clear any visual/dynamic anomaly reason recorded since the last turn (for EffortRouter)."""
        with self._lock:
            reason = self._turn_visual_anomaly_reason
            self._turn_visual_anomaly_reason = ""
            return reason

    def is_cam_miscalibrated(self, cam: Optional[str] = None) -> bool:
        """Whether a camera experienced permanent mid-episode viewpoint shift (D07) in this episode."""
        with self._lock:
            if cam is None:
                return bool(self._miscalibrated_cams)
            return str(cam) in self._miscalibrated_cams

    def is_scene_nonstationary(self) -> bool:
        """Event-triggered dynamic-scene flag for zero-static-tax Sys0 midpoint hot-swap (single episode)."""
        with self._lock:
            return bool(
                self.motion_monitor.scene_nonstationary
                or self.motion_monitor.is_preempt_suspect
                or self._measure_drift_detected
                or self._last_lag_steps > 0
                or self._telemetry["preempt_emitted"] > 0
                or self._telemetry["scene_change_k2_blocks"] > 0
            )

    @property
    def last_lag_steps(self) -> int:
        with self._lock:
            return int(self._last_lag_steps)

    def render_contact_zoom_for_host(
        self,
        host: Any,
        *,
        tcp_xyz: Optional[Sequence[float]] = None,
        zoom_factor: float = 2.5,
        out_size: int = 320,
        as_jpeg: bool = False,
    ) -> Tuple[Optional[str], Optional[Any]]:
        """On-demand 2.5x pure-RGB contact macro crop around own FK TCP (ZERO overlays, <1ms CPU).

        Intended ONLY for recovery turns after empty-grasp / stall / blocked / `NotExecuted`
        (0ms latency tax on healthy turns). Capped at `max_contact_zooms_per_episode` (default 3)
        with `contact_zoom_min_move_m` pose-dedup cooldown to avoid bloating visual tokens on
        struggling turns. Automatically avoids D07-miscalibrated cameras and falls back to wrist.
        Returns `(cam_name, rgb_uint8_or_jpeg_bytes)`.
        """
        try:
            with self._lock:
                if (
                    self.max_contact_zooms_per_episode > 0
                    and self._telemetry["contact_zoom_rendered"] >= self.max_contact_zooms_per_episode
                ):
                    return None, None
                prev_zoom_tcp = self._last_contact_zoom_tcp
                miscal = set(self._miscalibrated_cams)
            wrist_fb = ("wrist", "left_wrist", "right_wrist") if self.benchmark == "liberopro2" else ("left_wrist", "right_wrist", "wrist")
            zoom_cams = tuple(c for c in self._preferred_cams if c not in miscal) + tuple(c for c in wrist_fb if c not in miscal)
            cam, rgb, camera, _robot_mask, host_tcp = _extract_host_pure_rgb(host, zoom_cams)
            if cam is None or rgb is None or camera is None or not hasattr(camera, "pixel"):
                return None, None
            pt = tcp_xyz if (tcp_xyz is not None and len(tcp_xyz) >= 3) else host_tcp
            if pt is None:
                return None, None
            pt3 = (float(pt[0]), float(pt[1]), float(pt[2]))
            if (
                prev_zoom_tcp is not None
                and self.contact_zoom_min_move_m > 0.0
                and math.dist(prev_zoom_tcp, pt3) < self.contact_zoom_min_move_m
            ):
                return None, None
            px = camera.pixel(pt3)
            if px is None or len(px) < 2:
                return None, None
            crop = render_contact_zoom_rgb(
                rgb,
                (float(px[0]), float(px[1])),
                zoom_factor=zoom_factor,
                out_size=out_size,
            )
            if crop is None:
                return None, None
            with self._lock:
                self._telemetry["contact_zoom_rendered"] += 1
                self._last_contact_zoom_tcp = pt3
            if as_jpeg:
                return cam, encode_rgb_jpeg_safe(crop, min_side=out_size, max_side=max(out_size, 320))
            return cam, crop
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1
            return None, None

    def check_single_step_no_effect(
        self,
        host: Any,
        *,
        visual_l1_eps: float = 0.004,
        tcp_delta_eps_m: float = 0.004,
        rot_delta_eps_deg: float = 2.0,
        grip_delta_eps: float = 0.03,
    ) -> Tuple[bool, str]:
        """<0.5ms off-robot pure-RGB + full-arm FK check for single-step `NO EFFECT` feedback (0 bytes on progress).

        Checks ALL arms (left + right on bimanual hosts) for translation (`>4mm`), SO(3) wrist
        rotation (`>2 deg`), or gripper opening/width change (`>0.03`) so pure gripper open/close,
        in-place wrist turns, and right-arm motions NEVER false-trigger `[obs] NO EFFECT`.
        """
        with self._lock:
            before_env = self._cell_before_frame
            outage = self._last_sensor_outage
        if outage or before_env is None or not before_env.rgb_by_cam:
            return False, ""
        try:
            cam, rgb, _camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
            if cam is None or rgb is None or cam not in before_env.rgb_by_cam:
                return False, ""
            before_rgb = before_env.rgb_by_cam[cam]
            if before_rgb.shape != rgb.shape:
                return False, ""
            m_prev = before_env.robot_masks_by_cam.get(cam)
            excl = None
            if m_prev is not None and robot_mask is not None and np.asarray(m_prev).shape == np.asarray(robot_mask).shape:
                excl = np.asarray(m_prev, dtype=bool) | np.asarray(robot_mask, dtype=bool)
            elif robot_mask is not None:
                excl = np.asarray(robot_mask, dtype=bool)
            vis_l1 = compute_rgb_delta_l1(before_rgb, rgb, exclude_mask=excl)

            # Check max physical motion across ALL arms (translation, SO(3) rotation, gripper width)
            max_tcp_delta = 0.0
            max_rot_deg = 0.0
            max_grip_delta = 0.0
            prev_arms = before_env.fk_state.get("arms_fk")
            curr_arms = _extract_host_all_arms_fk(host)
            if isinstance(prev_arms, Mapping) and curr_arms:
                for aname, c_rec in curr_arms.items():
                    p_rec = prev_arms.get(aname)
                    if not isinstance(p_rec, Mapping):
                        continue
                    if p_rec.get("pos") is not None and c_rec.get("pos") is not None:
                        max_tcp_delta = max(max_tcp_delta, math.dist(p_rec["pos"], c_rec["pos"]))
                    if p_rec.get("rot") is not None and c_rec.get("rot") is not None:
                        max_rot_deg = max(max_rot_deg, _rot_geodesic_deg(p_rec["rot"], c_rec["rot"]))
                    if p_rec.get("grip") is not None and c_rec.get("grip") is not None:
                        max_grip_delta = max(max_grip_delta, abs(float(c_rec["grip"]) - float(p_rec["grip"])))
            else:
                tcp_prev = before_env.fk_state.get("tcp_xyz")
                if tcp_prev is not None and tcp_xyz is not None and len(tcp_prev) >= 3 and len(tcp_xyz) >= 3:
                    max_tcp_delta = math.dist(
                        (float(tcp_prev[0]), float(tcp_prev[1]), float(tcp_prev[2])),
                        (float(tcp_xyz[0]), float(tcp_xyz[1]), float(tcp_xyz[2])),
                    )

            if (
                vis_l1 <= float(visual_l1_eps)
                and max_tcp_delta <= float(tcp_delta_eps_m)
                and max_rot_deg <= float(rot_delta_eps_deg)
                and max_grip_delta <= float(grip_delta_eps)
            ):
                with self._lock:
                    self._telemetry["no_effect_notes"] += 1
                    self._turn_visual_anomaly_reason = "no_effect"
                return True, "[obs] NO EFFECT: scene unchanged after action."
            return False, ""
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1
            return False, ""

    def peek_pending_preempt(self) -> Optional[PreemptSignal]:
        """Inspect latest unconsumed pure-RGB `PreemptSignal` (e.g. tail of `goto` before `gripper`)."""
        with self._lock:
            return self._pending_preempt

    def consume_pending_preempt(self) -> Optional[PreemptSignal]:
        """Consume and clear latest pending pure-RGB `PreemptSignal`."""
        with self._lock:
            sig = self._pending_preempt
            self._pending_preempt = None
            return sig

    def on_before_dispatch(
        self,
        op_name: str,
        args: tuple,
        kwargs: dict,
        *,
        host: Any,
        commit_locked: bool = False,
        sim_step: Optional[int] = None,
    ) -> None:
        """Arm `PureRGBMotionMonitor` before non-contact `goto` when a measured target matches."""
        if not self.enable_motion_monitor or commit_locked:
            return
        if str(op_name or "").strip().lower() != "goto":
            return
        if kwargs.get("dry_run") or kwargs.get("contact") or kwargs.get("gentle"):
            return
        cur_step = _extract_host_sim_step(host, sim_step)
        emb_grip_cmd = _classify_embedded_grip(kwargs.get("grip"))
        with self._lock:
            is_holding = self._is_holding
            # Codex #5 P0-C (#764-4): preserve pending preempt signal on loaded embedded
            # `goto(..., grip='open'|True)` so Pre-Open Gate inspects it before release!
            if not (is_holding and emb_grip_cmd == "open"):
                self._pending_preempt = None
            self._goal_rev += 1
            self._frame_seq = max(self._frame_seq + 1, cur_step if cur_step > 0 else 0)
            init_fid = self._frame_seq
        goal_xyz, arm = _extract_goto_xyz_and_arm(args, kwargs, self._default_arm)
        if goal_xyz is None:
            return
        try:
            cam, rgb, camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
            if cam is None or rgb is None or camera is None:
                return
            with self._lock:
                if cam in self._miscalibrated_cams:
                    # Do NOT arm monocular ray_plane tracking on a D07-shifted camera!
                    self.motion_monitor._target = None
                    return
            # Preserve pre-action non-heartbeat frame (+ robot_mask) for Wave-3/4 K=2 stability & JEV checks
            with self._lock:
                if self._cell_before_frame is None:
                    self._frame_seq += 1
                    arms_fk = _extract_host_all_arms_fk(host)
                    fk_d: Dict[str, Any] = {"tcp_xyz": tcp_xyz} if tcp_xyz is not None else {}
                    if arms_fk:
                        fk_d["arms_fk"] = arms_fk
                    self._cell_before_frame = FrameEnvelope(
                        frame_id=self._frame_seq,
                        mono_ts=time.monotonic(),
                        rgb_by_cam={cam: rgb.copy()},
                        fk_state=fk_d,
                        robot_masks_by_cam={cam: robot_mask.copy()} if robot_mask is not None else {},
                        is_heartbeat=False,
                    )
                    if goal_xyz is not None and hasattr(camera, "pixel"):
                        gpx = camera.pixel(goal_xyz)
                        if gpx is not None:
                            self._cell_exclude_uv = (float(gpx[0]), float(gpx[1]))
            # Never arm CPU patch tracking while carrying an object in the gripper:
            # the held object is not in RobotPixels and overlaps the placement receptacle.
            # When the Phase-2 stateful checkpoint mask tracker is explicitly enabled for
            # carry-phase receptacle tracking, arm ONLY on genuine horizontal carries
            # (horiz >= 8cm from current TCP) and explicitly exclude the grasped object itself!
            if is_holding:
                self.motion_monitor._target = None
                horiz_carry = (
                    math.hypot(goal_xyz[0] - tcp_xyz[0], goal_xyz[1] - tcp_xyz[1])
                    if tcp_xyz is not None
                    else 0.0
                )
                if (
                    self.enable_checkpoint_mask_tracker
                    and self.enable_carry_receptacle_tracking
                    and self.checkpoint_tracker is not None
                    and horiz_carry >= 0.08
                ):
                    with self._lock:
                        grasped_id = self._grasped_anchor_id
                        grasp_xy = self._last_grasp_xy
                        rec_matched = None
                        best_rec_d = 0.12
                        for rec in self._measured_targets.values():
                            aid = str(rec["anchor_id"])
                            if grasped_id is not None and aid == grasped_id:
                                continue
                            c3 = rec["center_xyz"]
                            if grasp_xy is not None and math.hypot(c3[0] - grasp_xy[0], c3[1] - grasp_xy[1]) < 0.08:
                                continue
                            if tcp_xyz is not None and math.hypot(c3[0] - tcp_xyz[0], c3[1] - tcp_xyz[1]) < 0.08:
                                continue
                            dxy = math.hypot(c3[0] - goal_xyz[0], c3[1] - goal_xyz[1])
                            if dxy < best_rec_d:
                                best_rec_d = dxy
                                rec_matched = rec
                        ep_uid = self._episode_uid
                    if rec_matched is not None:
                        target_xyz = rec_matched["center_xyz"]
                        px = camera.pixel(target_xyz) if hasattr(camera, "pixel") else None
                        if px is not None:
                            self._init_checkpoint_track(
                                track_id=f"{ep_uid}:carry_{rec_matched['anchor_id']}",
                                anchor_id=str(rec_matched["anchor_id"]),
                                cam=cam,
                                rgb=rgb,
                                camera=camera,
                                target_xyz=target_xyz,
                                plane_z=float(target_xyz[2]),
                                init_uv=(float(px[0]), float(px[1])),
                                arm=arm,
                                robot_mask=robot_mask,
                                tcp_xyz=tcp_xyz,
                                phase="carry_receptacle",
                                init_frame_id=init_fid,
                                init_sim_step=cur_step,
                            )
                        else:
                            with self._lock:
                                self._ckpt_track_meta = None
                    else:
                        with self._lock:
                            self._ckpt_track_meta = None
                else:
                    # Codex #5 P0-C (#764-4): on a short (<8cm) loaded final placement move or
                    # loaded embedded `goto(..., grip='open'|True)`, preserve an existing active
                    # `carry_receptacle` track for the same receptacle so `has_active_track()` does
                    # NOT drop pending Pre-Open receipts right before release!
                    with self._lock:
                        keep_carry = False
                        if self._ckpt_track_meta is not None and self._ckpt_track_meta.get("phase") == "carry_receptacle":
                            if emb_grip_cmd == "open":
                                keep_carry = True
                            else:
                                tx, ty = self._ckpt_track_meta["target_xyz"][:2]
                                if math.hypot(goal_xyz[0] - float(tx), goal_xyz[1] - float(ty)) <= 0.15:
                                    keep_carry = True
                        if not keep_carry:
                            self._ckpt_track_meta = None
                return

            # Match nearest measured target within 12cm XY of goto target (object-agnostic!)
            matched = None
            best_d = 0.12
            with self._lock:
                for rec in self._measured_targets.values():
                    c3 = rec["center_xyz"]
                    dxy = math.hypot(c3[0] - goal_xyz[0], c3[1] - goal_xyz[1])
                    if dxy < best_d:
                        best_d = dxy
                        matched = rec
            if matched is None:
                with self._lock:
                    self._ckpt_track_meta = None
                return
            target_xyz = matched["center_xyz"]
            # Align ray-plane intersection plane_z with projected target_xyz[2] so static tall
            # objects (top_z != center_z) have zero monocular parallax / Z-offset bias.
            plane_z = float(target_xyz[2])
            px = camera.pixel(target_xyz) if hasattr(camera, "pixel") else None
            if px is None:
                return
            armed = self.motion_monitor.start_tracking(
                anchor_id=str(matched["anchor_id"]),
                cam=cam,
                rgb=rgb,
                target_xyz=target_xyz,
                ref_uv=(float(px[0]), float(px[1])),
                plane_z=plane_z,
                arm=arm,
                tcp_xyz=tcp_xyz,
                robot_mask=robot_mask,
            )
            if armed:
                with self._lock:
                    self._telemetry["tracks_armed"] += 1
            if self.enable_checkpoint_mask_tracker and self.checkpoint_tracker is not None:
                with self._lock:
                    ep_uid = self._episode_uid
                self._init_checkpoint_track(
                    track_id=f"{ep_uid}:approach_{matched['anchor_id']}",
                    anchor_id=str(matched["anchor_id"]),
                    cam=cam,
                    rgb=rgb,
                    camera=camera,
                    target_xyz=target_xyz,
                    plane_z=plane_z,
                    init_uv=(float(px[0]), float(px[1])),
                    arm=arm,
                    robot_mask=robot_mask,
                    tcp_xyz=tcp_xyz,
                    phase="approach",
                    init_frame_id=init_fid,
                    init_sim_step=cur_step,
                )
            # Wave-5 Doppio-aligned zero-blocking async pre-action target_detail aim corroboration
            # (AUROC=0.9855, P50=0.365s, 0% FPR at <=0.10; 100% hidden behind goto motion, ZERO hard veto!)
            v = self.sys1_verifier
            if (
                v is not None
                and getattr(v.config, "enable_pre_action_corroboration", False)
                and v.config.normalized_backend() != "disabled"
            ):
                # Project planned XY onto the target object's measured Z plane so pre-grasp hovers
                # (z = top + 8..12cm) project onto the object itself rather than empty air above it.
                aim_plane_xyz = (float(goal_xyz[0]), float(goal_xyz[1]), float(target_xyz[2]))
                gpx = camera.pixel(aim_plane_xyz) if hasattr(camera, "pixel") else None
                uv_pt = (float(gpx[0]), float(gpx[1])) if gpx is not None else (float(px[0]), float(px[1]))
                with self._lock:
                    self._frame_seq += 1
                    afid = self._frame_seq
                    agen = self._aim_generation
                aenv = FrameEnvelope(
                    frame_id=afid,
                    mono_ts=time.monotonic(),
                    generation=agen,
                    rgb_by_cam={cam: rgb.copy()},
                    is_heartbeat=False,
                )
                breq = BatchCorroborateRequest(
                    req_id=f"aim_{agen}_{afid}",
                    turn_id=0,
                    generation=agen,
                    frame=aenv,
                    targets=(
                        TargetPlanItem(
                            target_id=str(matched["anchor_id"]),
                            label=str(matched.get("label") or "target object"),
                            cam=cam,
                            pixel_uv=uv_pt,
                            world_xyz=goal_xyz,
                        ),
                    ),
                    task_instruction=f"Verify planned grasp approach targets {matched.get('label') or 'the target object'}",
                )
                fut = v.corroborate_plan_batch_async(breq)
                with self._lock:
                    self._aim_future = fut
                    self._telemetry["jev_aim_checks"] += 1
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1

    def on_after_dispatch(
        self,
        op_name: str,
        args: tuple,
        kwargs: dict,
        result: Any,
        *,
        host: Any,
        sim_step: int = 0,
        turn_id: int = 0,
        generation: int = 0,
        commit_locked: bool = False,
    ) -> Tuple[Optional[FrameValidityReport], Optional[PreemptSignal]]:
        """Record measured `Thing` into `EpisodeThingCache` and run pure-RGB `FrameValidityGate` + `MotionMonitor`."""
        op = str(op_name or "").strip().lower()
        try:
            if op == "measure" and result is not None:
                # Dynamic #680-3: read-only D07 miscalibrated-camera reminder on measure()
                with self._lock:
                    miscal_cams = set(self._miscalibrated_cams)
                if miscal_cams:
                    notes_m = getattr(result, "notes", None)
                    if isinstance(notes_m, list):
                        views_m = set(str(v) for v in (getattr(result, "views", None) or ()))
                        hit_cams = sorted(views_m & miscal_cams) if views_m else sorted(miscal_cams)
                        if hit_cams:
                            note_txt = (
                                f"[sys1_sensor_gate] camera(s) {', '.join(hit_cams)} shifted mid-episode; "
                                f"3D projection from those views may be miscalibrated—verify with wrist camera."
                            )
                            if note_txt not in notes_m:
                                notes_m.append(note_txt)
                                with self._lock:
                                    self._telemetry["measure_miscal_notes"] += 1
                if not bool(getattr(result, "found", False)):
                    return None, None
                if self.perception_facade is not None:
                    rec = self.perception_facade.record_measured_thing(result, frame_id=int(sim_step))
                    if rec is not None:
                        with self._lock:
                            self._telemetry["thing_cache_recorded"] += 1
                c_xyz = getattr(result, "center_xyz", None)
                if c_xyz is not None and len(c_xyz) >= 3:
                    tid = f"thing_{getattr(result, 'id', 0)}_{getattr(result, 'label', 'obj')}"
                    pt3 = (float(c_xyz[0]), float(c_xyz[1]), float(c_xyz[2]))
                    n_views = len(getattr(result, "views", ()) or ())
                    with self._lock:
                        prev_rec = self._measured_targets.get(tid)
                        if prev_rec is not None:
                            prev_c = prev_rec["center_xyz"]
                            dxy = math.hypot(pt3[0] - prev_c[0], pt3[1] - prev_c[1])
                            prev_nv = int(prev_rec.get("n_views", 2))
                            # Flag genuine nonstationary drift (>=2.5cm XY on calibrated views, or >=5cm
                            # on monocular->multiview upgrade) to break the segmented-goto chicken-egg loop!
                            min_dxy = 0.05 if (prev_nv < 2 and n_views >= 2) else 0.025
                            if min_dxy <= dxy <= 0.45:
                                self._measure_drift_detected = True
                        self._measured_targets[tid] = {
                            "anchor_id": tid,
                            "label": str(getattr(result, "label", "")),
                            "center_xyz": pt3,
                            "center": pt3,
                            "top_z": float(result.top) if getattr(result, "top", None) is not None else float(c_xyz[2]),
                            "n_views": n_views,
                            "sim_step": int(sim_step),
                            "mono_ts": time.monotonic(),
                        }
                return None, None

            if op == "gripper":
                # Codex #4/#5 P0-C: a refused grip (pre-commit gate / release-floor guard — including
                # LIBERO `BenchGrip` which lacks `.refused` and marks `[sys0_pre_commit_gate]` /
                # `[sys0_release_floor]` in `notes`) MUST NOT clear or rebind System-1 holding/tracker state!
                if _is_pre_commit_refused_or_stripped(result):
                    return None, None
                # Track holding state accurately: while carrying an object, disarm target
                # tracking so carry/placement motions never mistake the held object overlapping
                # the receptacle for receptacle movement (keeping FrameValidityGate 100% active).
                held = bool(result is not None and getattr(result, "holding", False))
                grasp_xy_now: Optional[Tuple[float, float]] = None
                if held:
                    _, _, _, _, tcp_g = _extract_host_pure_rgb(host, self._preferred_cams)
                    if tcp_g is not None:
                        grasp_xy_now = (float(tcp_g[0]), float(tcp_g[1]))
                with self._lock:
                    if held != self._is_holding:
                        self._grasp_rev += 1
                    self._is_holding = held
                    self._pending_preempt = None
                    self._ckpt_track_meta = None
                    if held:
                        self._last_grasp_xy = grasp_xy_now
                        best_gid = None
                        best_gd = 0.10
                        if grasp_xy_now is not None:
                            for rec in self._measured_targets.values():
                                c3 = rec["center_xyz"]
                                dxy = math.hypot(c3[0] - grasp_xy_now[0], c3[1] - grasp_xy_now[1])
                                if dxy < best_gd:
                                    best_gd = dxy
                                    best_gid = str(rec["anchor_id"])
                        self._grasped_anchor_id = best_gid
                    else:
                        self._last_grasp_xy = None
                        self._grasped_anchor_id = None
                if held:
                    self.motion_monitor._target = None
                return None, None

            if not self.enable_motion_monitor:
                return None, None
            if op not in ("goto", "wait", "both") or kwargs.get("dry_run"):
                return None, None

            val_rep, sig = self.poll_host_frame(
                host,
                sim_step=sim_step,
                turn_id=turn_id,
                generation=generation,
                commit_locked=commit_locked,
                action_dispatched=(op in ("goto", "both")),
            )
            # Reconcile System-1 holding phase after embedded `goto(..., grip=...)` or physical slip
            # (Codex #4/#5 P0-C / Root Cause #3), NEVER clearing carry/holding when Sys0 refused
            # or stripped the embedded grip (`[sys0_pre_commit_gate]` / `[sys0_release_floor]`)!
            if op in ("goto", "both") and result is not None and not _is_pre_commit_refused_or_stripped(result):
                emb_grip = _classify_embedded_grip(kwargs.get("grip"))
                res_holding = getattr(result, "holding", None)
                if emb_grip == "open" or res_holding is False:
                    with self._lock:
                        if self._is_holding:
                            self._grasp_rev += 1
                            self._is_holding = False
                            self._last_grasp_xy = None
                            self._grasped_anchor_id = None
                            self._ckpt_track_meta = None
                elif emb_grip == "close" and res_holding is True:
                    with self._lock:
                        if not self._is_holding:
                            self._grasp_rev += 1
                            self._is_holding = True
            # Attach pure-RGB sensor-gate advisory note on Move/Wait results when D07/D08/D10 fires
            # (100% object-agnostic, pure RGB, helps System-2 switch to wrist cam without wasting turns).
            if val_rep is not None and not val_rep.valid and result is not None:
                notes = getattr(result, "notes", None)
                if isinstance(notes, list):
                    cam_lbl = self.default_head_cam()
                    if val_rep.viewpoint_shift:
                        notes.append(
                            f"[sys1_sensor_gate] {cam_lbl} viewpoint shifted mid-episode (background structure break): "
                            f"{cam_lbl} calibration/to_world may be stale; verify with wrist camera."
                        )
                    elif val_rep.blackout_or_low_var:
                        notes.append(
                            f"[sys1_sensor_gate] {cam_lbl} frame blacked out/saturated; rely on alternate camera."
                        )
                    elif val_rep.frozen_frame:
                        notes.append(
                            f"[sys1_sensor_gate] {cam_lbl} frame appears frozen despite robot motion; treat pixels as stale."
                        )
            # Dynamic #680-1: 1-line factual [sys1_target_drift] note on Move.notes whenever pure-RGB
            # tracking verified target displacement during goto/both (gives System-2 cross-turn
            # visibility even when the next op is not a same-cell gripper; 0% static FPR).
            if op in ("goto", "both") and sig is not None and sig.kind == "target_moved" and result is not None:
                notes = getattr(result, "notes", None)
                if isinstance(notes, list):
                    dx = float(sig.delta_xyz_m[0]) if sig.delta_xyz_m and len(sig.delta_xyz_m) >= 2 else 0.0
                    dy = float(sig.delta_xyz_m[1]) if sig.delta_xyz_m and len(sig.delta_xyz_m) >= 2 else 0.0
                    disp_cm = float(sig.displacement_m) * 100.0
                    notes.append(
                        f"[sys1_target_drift] pure-RGB tracker detected target shift {disp_cm:.1f}cm "
                        f"(dx={dx:+.3f}, dy={dy:+.3f}m) during motion; re-localize with look()/measure() before grasping or releasing."
                    )
                    with self._lock:
                        self._telemetry["target_drift_notes"] += 1
            # Opt-in pre-occlusion RGB occupancy advisory for carry_receptacle (default OFF, zero hard veto).
            if (
                self.enable_receptacle_occupancy_check
                and op in ("goto", "both")
                and result is not None
                and val_rep is not None
                and val_rep.valid
                and not val_rep.exposure_jump
            ):
                occ_note = self._check_receptacle_pre_occlusion_occupancy(host)
                if occ_note:
                    notes = getattr(result, "notes", None)
                    if isinstance(notes, list):
                        notes.append(occ_note)
                        with self._lock:
                            self._telemetry["receptacle_occupancy_notes"] += 1
            # Collect finished zero-blocking async JEV aim corroboration (read-only advisory, ZERO hard veto)
            if op == "goto":
                aim_div, aim_verd = self.poll_async_aim_advisory(timeout_s=0.0)
                if aim_div and result is not None:
                    notes = getattr(result, "notes", None)
                    if isinstance(notes, list):
                        p_b = (aim_verd.raw_signals or {}).get("p_batch", 0.0) if aim_verd is not None else 0.0
                        notes.append(
                            f"[sys1_aim_advisory] pre-action visual corroboration flagged possible target misalignment "
                            f"(p={float(p_b):.2f}); verify target alignment in look() before grasping."
                        )
            return val_rep, sig
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1
            return None, None

    def poll_host_frame(
        self,
        host: Any,
        *,
        sim_step: int = 0,
        turn_id: int = 0,
        generation: int = 0,
        commit_locked: bool = False,
        is_heartbeat: bool = False,
        action_dispatched: bool = False,
    ) -> Tuple[Optional[FrameValidityReport], Optional[PreemptSignal]]:
        """Run 4-item `FrameValidityGate` + `PureRGBMotionMonitor` on current pure-RGB host frame."""
        if not self.enable_motion_monitor:
            return None, None
        cam, rgb, camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
        if cam is None or rgb is None:
            return None, None
        lag_steps = _extract_host_lag_steps(host)

        with self._lock:
            # Strictly monotonic frame_id even when multiple polls occur within the same sim_step
            # (e.g. tail of goto followed immediately by Pre-Close gripper check).
            self._frame_seq = max(self._frame_seq + 1, int(sim_step))
            fid = self._frame_seq
            self._last_lag_steps = lag_steps
            cam_is_miscal = cam in self._miscalibrated_cams
            ckpt_arm_hint = (
                self._ckpt_track_meta.get("arm")
                if isinstance(self._ckpt_track_meta, Mapping)
                else None
            )
            ckpt_anchor_hint = (
                str(self._ckpt_track_meta.get("anchor_id") or "")
                if isinstance(self._ckpt_track_meta, Mapping)
                else None
            )

        # Codex #5 P0-C: freeze capture-time provenance BEFORE running motion_monitor or
        # tracker inference so mid-inference goal_rev/grasp_rev mutations NEVER cause late binding!
        cap_arm: ArmName = (
            ckpt_arm_hint
            if ckpt_arm_hint is not None
            else (self.motion_monitor._target.arm if self.motion_monitor._target is not None else self._default_arm)
        )
        cap_anchor = (
            ckpt_anchor_hint
            if ckpt_anchor_hint
            else (self.motion_monitor._target.anchor_id if self.motion_monitor._target is not None else None)
        )
        captured_prov = self._capture_provenance(
            arm=cap_arm,
            anchor_id=cap_anchor,
            sim_step=int(sim_step),
        )

        now_ts = time.monotonic()
        env = FrameEnvelope(
            frame_id=fid,
            mono_ts=now_ts,
            sim_step=int(sim_step),
            turn_id=int(turn_id),
            generation=int(generation),
            rgb_by_cam={cam: rgb},
            camera_calib={cam: camera} if camera is not None else {},
            fk_state={"tcp_xyz": tcp_xyz} if tcp_xyz is not None else {},
            robot_masks_by_cam={cam: robot_mask} if robot_mask is not None else {},
            is_heartbeat=bool(is_heartbeat),
        )
        val_rep, sig = self.motion_monitor.process_frame(
            env,
            commit_locked=commit_locked,
            action_dispatched=action_dispatched,
            now_mono_ts=now_ts,
        )
        with self._lock:
            self._telemetry["validity_checks"] += 1
            self._last_sensor_outage = bool(val_rep.blackout_or_low_var or val_rep.frozen_frame)
            if val_rep.blackout_or_low_var:
                self._telemetry["d08_blackout"] += 1
                self._turn_visual_anomaly_reason = "d08_blackout"
            if val_rep.exposure_jump:
                self._telemetry["d09_exposure"] += 1
            if val_rep.frozen_frame:
                self._telemetry["d10_frozen"] += 1
                self._turn_visual_anomaly_reason = "d10_frozen"
            if val_rep.viewpoint_shift:
                self._telemetry["d07_viewpoint"] += 1
                self._turn_visual_anomaly_reason = "d07_viewpoint"
                self._miscalibrated_cams.add(cam)
                cam_is_miscal = True

        if not val_rep.valid and (val_rep.frozen_frame or val_rep.viewpoint_shift):
            if val_rep.viewpoint_shift:
                # Permanent D07 extrinsics shift: disarm monocular ray_plane on shifted cam & clear dynamic cache
                self.motion_monitor._target = None
                with self._lock:
                    self._ckpt_track_meta = None
            if self.perception_facade is not None:
                # Preserve valid pre-freeze 3D cache on D10/D11 temporary sensor freeze;
                # only wipe dynamic 3D cache on permanent D07 viewpoint extrinsics shift.
                self.perception_facade.on_motion_or_disturbance(
                    fid + 1,
                    frozen_frame=bool(val_rep.viewpoint_shift),
                )
            return val_rep, None

        if cam_is_miscal:
            # Never emit monocular ray_plane target_moved preempts from a D07-shifted camera
            return val_rep, None

        # Phase-2 optional stateful checkpoint mask tracker (`Sam3TrackerBase.track_step()`):
        # runs ONLY when `enable_checkpoint_mask_tracker=True` on (a) carry-phase receptacle
        # tracking, or (b) Stage-2 upgrade whenever CPU ZNCC flags suspect/moved.
        # Strict fail-open: if sidecar is unavailable (`obs.ok=False`), falls through to CPU+SAM3.
        ckpt_handled = False
        if (
            self.enable_checkpoint_mask_tracker
            and self.checkpoint_tracker is not None
            and val_rep.valid
            and not commit_locked
            and not is_heartbeat
        ):
            with self._lock:
                meta = dict(self._ckpt_track_meta) if self._ckpt_track_meta is not None else None
            should_step = False
            if meta is not None and meta.get("cam") == cam:
                if meta.get("phase") == "carry_receptacle":
                    should_step = True
                elif (
                    action_dispatched
                    or (sig is not None and sig.kind == "target_moved")
                    or self.motion_monitor.is_preempt_suspect
                ):
                    should_step = True
            if should_step and meta is not None and camera is not None:
                obs, ckpt_sig = self._evaluate_checkpoint_track_frame(
                    meta,
                    rgb=rgb,
                    camera=camera,
                    robot_mask=robot_mask,
                    tcp_xyz=tcp_xyz,
                    action_dispatched=bool(action_dispatched),
                    frame_id=fid,
                    sim_step=int(sim_step),
                    mono_ts=now_ts,
                    generation=int(generation),
                    captured_provenance=captured_prov,
                )
                if obs is not None and obs.ok:
                    ckpt_handled = True
                    sig = ckpt_sig

        if not ckpt_handled and sig is not None and sig.kind == "target_moved" and self.enable_sam3_preempt_confirm:
            sig = self._confirm_target_moved_with_sam3(
                sig, host=host, cam=cam, rgb=rgb, camera=camera, robot_mask=robot_mask
            )

        if sig is not None:
            # Stamp pre-inference capture-time 7-tuple provenance on every emitted signal (Codex #5 P0-C).
            if not sig.episode_uid or sig.obs_step < 0:
                ep_uid, g_rev, goal_rev, obs_st = captured_prov
                sig = dc_replace(
                    sig,
                    episode_uid=ep_uid,
                    grasp_rev=g_rev,
                    goal_rev=goal_rev,
                    obs_step=obs_st,
                )
            with self._lock:
                self._telemetry["preempt_emitted"] += 1
                self._pending_preempt = sig
                self._turn_visual_anomaly_reason = str(sig.kind or "target_moved")
            if self.on_preempt is not None:
                self.on_preempt(sig)
        return val_rep, sig

    def _confirm_target_moved_with_sam3(
        self,
        sig: PreemptSignal,
        *,
        host: Any,
        cam: str,
        rgb: np.ndarray,
        camera: Any,
        robot_mask: Optional[np.ndarray],
    ) -> Optional[PreemptSignal]:
        """Stage-2 (~40ms) local SAM 3 non-robot mask confirmation & 3D refinement for `target_moved`."""
        target_spec = self.motion_monitor._target
        if target_spec is None or camera is None or sig.new_target_xyz is None:
            return sig
        scene = getattr(host, "scene", None) or getattr(self.perception_facade, "scene", None)
        has_live_sam3 = scene is not None and hasattr(scene, "view") and hasattr(scene, "segment")
        if self.sam3_confirm_fn is None and not has_live_sam3:
            return sig

        px = camera.pixel(sig.new_target_xyz) if hasattr(camera, "pixel") else None
        if px is None:
            return sig
        u_c, v_c = float(px[0]), float(px[1])
        h, w = rgb.shape[:2]
        mask: Optional[np.ndarray] = None
        try:
            if self.sam3_confirm_fn is not None:
                mask = self.sam3_confirm_fn(cam, (u_c, v_c), robot_mask)
            elif has_live_sam3:
                view = scene.view(cam)
                segs = scene.segment(view, points=[(int(round(u_c)), int(round(v_c)))], labels=[1])
                if segs:
                    best_seg = max(segs, key=lambda s: float(getattr(s, "score", 0.0)))
                    mask = np.asarray(best_seg.mask, dtype=bool)
        except Exception:
            # Never crash on SAM3 hiccup; fail-safe to rejecting uncertain candidate
            with self._lock:
                self._telemetry["sam3_confirm_rejected"] += 1
            return None

        if mask is None or mask.shape != (h, w):
            with self._lock:
                self._telemetry["sam3_confirm_rejected"] += 1
            return None

        raw_area = int(np.count_nonzero(mask))
        if raw_area < 40 or raw_area > int(0.35 * h * w):
            with self._lock:
                self._telemetry["sam3_confirm_rejected"] += 1
            return None

        clean_mask = mask
        if robot_mask is not None and robot_mask.shape == (h, w):
            rm = np.asarray(robot_mask, dtype=bool)
            rob_overlap = float(np.count_nonzero(mask & rm)) / float(max(1, raw_area))
            if rob_overlap > 0.25:
                with self._lock:
                    self._telemetry["sam3_confirm_rejected"] += 1
                return None
            clean_mask = mask & ~rm

        ys, xs = np.nonzero(clean_mask)
        if xs.size < 25:
            with self._lock:
                self._telemetry["sam3_confirm_rejected"] += 1
            return None

        cu, cv = float(np.median(xs)), float(np.median(ys))
        refined_pt = _ray_plane_world(camera, cu, cv, target_spec.plane_z)
        if refined_pt is None or not np.all(np.isfinite(refined_pt)):
            with self._lock:
                self._telemetry["sam3_confirm_rejected"] += 1
            return None

        old_pt = np.asarray(target_spec.target_xyz, dtype=np.float64)
        delta = refined_pt - old_pt
        horiz_disp = math.hypot(float(delta[0]), float(delta[1]))
        if horiz_disp < self.motion_monitor.move_thresh_m:
            with self._lock:
                self._telemetry["sam3_confirm_rejected"] += 1
            return None

        with self._lock:
            self._telemetry["sam3_confirm_accepted"] += 1
        return PreemptSignal(
            event_id=sig.event_id,
            kind=sig.kind,
            arm=sig.arm,
            frame_id=sig.frame_id,
            mono_ts=sig.mono_ts,
            generation=sig.generation,
            anchor_id=sig.anchor_id,
            new_target_xyz=(round(float(refined_pt[0]), 4), round(float(refined_pt[1]), 4), round(float(refined_pt[2]), 4)),
            delta_xyz_m=(round(float(delta[0]), 4), round(float(delta[1]), 4), round(float(delta[2]), 4)),
            displacement_m=round(horiz_disp, 4),
            occluded=False,
            obstacle_provenance="pure_rgb_triangulation",
            confidence=round(min(0.99, max(sig.confidence, 0.85)), 4),
            episode_uid=sig.episode_uid,
            grasp_rev=sig.grasp_rev,
            goal_rev=sig.goal_rev,
            obs_step=sig.obs_step,
        )

    def capture_cell_before_frame(
        self,
        host: Any,
        *,
        sim_step: int = 0,
        turn_id: int = 0,
        generation: int = 0,
    ) -> Optional[FrameEnvelope]:
        """Capture a clean non-heartbeat pre-action pure-RGB frame (+ robot_mask) at cell start."""
        cam, rgb, _camera, rm, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
        if cam is None or rgb is None:
            return None
        self.motion_monitor.validity_gate.check(cam, rgb, robot_mask=rm, tcp_xyz=tcp_xyz, is_heartbeat=False)
        arms_fk = _extract_host_all_arms_fk(host)
        fk_d: Dict[str, Any] = {"tcp_xyz": tcp_xyz} if tcp_xyz is not None else {}
        if arms_fk:
            fk_d["arms_fk"] = arms_fk
        with self._lock:
            self._frame_seq = max(self._frame_seq + 1, int(sim_step))
            env = FrameEnvelope(
                frame_id=self._frame_seq,
                mono_ts=time.monotonic(),
                sim_step=int(sim_step),
                turn_id=int(turn_id),
                generation=int(generation),
                rgb_by_cam={cam: rgb.copy()},
                fk_state=fk_d,
                robot_masks_by_cam={cam: rm.copy()} if rm is not None else {},
                is_heartbeat=False,
            )
            self._cell_before_frame = env
            self._cell_exclude_uv = None
            return env

    def check_scene_changed_outside_robot(
        self,
        host: Any,
        *,
        diff_thresh: float = 32.0,
        min_changed_frac: float = 0.02,
        max_changed_frac: float = 0.25,
        min_blob_px: int = 200,
        exclude_radius_px: int = 36,
        consume_before: bool = True,
    ) -> Tuple[bool, str]:
        """Wave-4 (<1ms CPU) pure-RGB non-robot tabletop abrupt-change guard for `k2_proprio_gate`.

        Detects D02/D03/D05 receptacle teleports or sudden non-robot intrusions outside
        dilated `RobotPixels` + grasp/TCP zone, while excluding D09 global illumination jumps
        via `FrameValidityGate`. Returns `(scene_changed_outside_robot, reason)`.
        """
        cam, rgb, camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
        if cam is None or rgb is None:
            return False, "no_rgb_frame"

        with self._lock:
            before_env = self._cell_before_frame
            excl_uv = self._cell_exclude_uv
            if consume_before:
                self._cell_before_frame = None
                self._cell_exclude_uv = None

        if before_env is None or cam not in before_env.rgb_by_cam:
            return False, "no_before_frame"

        before_rgb = np.asarray(before_env.rgb_by_cam[cam], dtype=np.uint8)[:, :, :3]
        if before_rgb.shape != rgb.shape:
            return False, "shape_mismatch"

        # Exclude global exposure jumps (D09) via FrameValidityGate; flag true D07/D08/D10 sensor faults
        val_rep = self.motion_monitor.validity_gate.check(
            cam, rgb, robot_mask=robot_mask, tcp_xyz=tcp_xyz, is_heartbeat=False
        )
        if not val_rep.valid:
            if val_rep.exposure_jump:
                return False, "d09_exposure_ignored"
            with self._lock:
                self._telemetry["scene_change_k2_blocks"] += 1
            return True, f"frame_invalid:{val_rep.reason}"

        # RoboDojo is a static bimanual environment (zero D01-D20 teleports) with deformable/large
        # manipulated objects outside RobotPixels; keep FrameValidityGate active above but skip
        # non-robot tabletop blob rejection to prevent false K=2 blocks (per ER-1 #213).
        if self.benchmark == "robodojo":
            return False, "robodojo_static_env"

        h, w = rgb.shape[:2]
        valid_bg = np.ones((h, w), dtype=bool)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        for rm in (before_env.robot_masks_by_cam.get(cam), robot_mask):
            if rm is not None and np.asarray(rm).shape == (h, w):
                valid_bg &= ~(cv2.dilate(np.asarray(rm, dtype=np.uint8), k_dil) > 0)

        # Exclude small circular zones around the manipulated object / TCP start & end projections
        excl_pts: list[Tuple[float, float]] = []
        if excl_uv is not None:
            excl_pts.append(excl_uv)
        if self.motion_monitor._target is not None:
            excl_pts.append(self.motion_monitor._target.ref_uv)
        if camera is not None and hasattr(camera, "pixel"):
            for xyz in (before_env.fk_state.get("tcp_xyz"), tcp_xyz):
                if xyz is not None and len(xyz) >= 3:
                    try:
                        px = camera.pixel(xyz)
                        if px is not None:
                            excl_pts.append((float(px[0]), float(px[1])))
                    except Exception:
                        pass
        if excl_pts and exclude_radius_px > 0:
            excl_mask = np.zeros((h, w), dtype=np.uint8)
            for ux, vy in excl_pts:
                cv2.circle(excl_mask, (int(round(ux)), int(round(vy))), int(exclude_radius_px), 1, -1)
            valid_bg &= excl_mask == 0

        bg_count = int(np.count_nonzero(valid_bg))
        if bg_count < 256:
            return False, "insufficient_bg_area"

        diff = np.abs(rgb.astype(np.float32) - before_rgb.astype(np.float32)).mean(axis=2)
        changed = (diff >= float(diff_thresh)) & valid_bg
        changed_px = int(np.count_nonzero(changed))
        changed_frac = float(changed_px) / float(bg_count)

        if float(min_changed_frac) <= changed_frac <= float(max_changed_frac):
            n_cc, _labels, stats, _centroids = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
            max_blob = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)), default=0)
            if max_blob >= int(min_blob_px):
                with self._lock:
                    self._telemetry["scene_change_k2_blocks"] += 1
                return True, f"scene_changed_outside_robot(frac={changed_frac:.3f},max_blob={max_blob}px)"

        return False, "ok"

    def poll_async_aim_advisory(self, *, timeout_s: float = 0.0) -> Tuple[bool, Optional[JevVerdict]]:
        """Non-blocking poll of background pre-action `target_detail` corroboration (ZERO hard veto).

        Returns `(diverged, verdict)`. Only returns `diverged=True` when JEV completes cleanly with
        calibrated `status == "diverge"` (`p_batch <= 0.10`, `0% FPR`) and matching generation;
        still-running, timeout, abstained, or stale responses return `(False, None/verdict)`.
        """
        with self._lock:
            fut = self._aim_future
            cur_gen = self._aim_generation
        if fut is None:
            return False, None
        if timeout_s <= 0.0 and not fut.done():
            return False, None
        try:
            verdict: JevVerdict = fut.result(timeout=max(0.0, float(timeout_s)))
        except Exception:
            return False, None
        with self._lock:
            if self._aim_future is fut:
                self._aim_future = None
        if verdict.stale_discarded or int(verdict.generation) != cur_gen:
            return False, verdict
        if verdict.status == "diverge":
            with self._lock:
                self._telemetry["jev_aim_diverged"] += 1
            return True, verdict
        return False, verdict

    def verify_k2_standby_with_jev(
        self,
        host: Any,
        *,
        subgoal_desc: str,
        holding_now: Optional[bool] = None,
        verify_mode: str = "subgoal_verify",
        sim_step: int = 0,
        turn_id: int = 0,
        generation: int = 0,
        candidates: Sequence[ActionCandidate] = (),
        budget_s: Optional[float] = None,
    ) -> Tuple[bool, Optional[JevVerdict]]:
        """Wave-2b modular A/B gate: verify K=2 optimistic continuation with 0% FPR JEV `silent_finish`.

        Strictly OFF unless `--enable-jev` is enabled (`sys1_verifier.config.enable_silent_finish=True`).
        Enforces asymmetric authority (ZERO hard veto): returns `(True, verdict)` ONLY on high-conf
        `silent_finish`; on timeout/abstain/diverge/invalid/corrupted frame returns `(False, verdict)`
        so Duplex discards K=2 standby cleanly and falls back to normal System-2 `look()`.
        """
        v = self.sys1_verifier
        if v is None or not getattr(v.config, "enable_silent_finish", False):
            return False, None
        if v.config.normalized_backend() == "disabled":
            return False, None
        try:
            cam, rgb, _camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
            if cam is None or rgb is None:
                return False, None
            # Reject corrupted frames (D07–D11) before calling JEV
            val_rep = self.motion_monitor.validity_gate.check(
                cam, rgb, robot_mask=robot_mask, tcp_xyz=tcp_xyz, is_heartbeat=False
            )
            if not val_rep.valid:
                with self._lock:
                    self._telemetry["jev_k2_fallbacks"] += 1
                return False, None

            with self._lock:
                self._frame_seq = max(self._frame_seq + 1, int(sim_step))
                fid = self._frame_seq
                before_env = self._cell_before_frame
                self._cell_before_frame = None

            rgb_by_cam = {cam: rgb}
            # Attach wrist camera if available (pure RGB only) for close-up grasp/place confirmation
            wrist_cams = ("wrist",) if self.benchmark == "liberopro2" else ("left_wrist", "right_wrist")
            w_cam, w_rgb, _, _, _ = _extract_host_pure_rgb(host, wrist_cams)
            if w_cam is not None and w_rgb is not None and w_cam not in rgb_by_cam:
                rgb_by_cam[w_cam] = w_rgb

            after_env = FrameEnvelope(
                frame_id=fid,
                mono_ts=time.monotonic(),
                sim_step=int(sim_step),
                turn_id=int(turn_id),
                cell_id=str(self._active_cell_id or f"turn_{int(turn_id)}"),
                generation=int(generation),
                rgb_by_cam=rgb_by_cam,
                fk_state={"tcp_xyz": tcp_xyz} if tcp_xyz is not None else {},
                is_heartbeat=False,
            )
            eff_holding = self._is_holding if holding_now is None else bool(holding_now)
            eff_mode = str(verify_mode or "motion_verify").strip().lower()
            # Ensure JEV evaluates the INTERMEDIATE step completion (waypoint / grasp / release),
            # NOT whether the entire multi-step episode instruction is already complete!
            if eff_mode == "placement_verify":
                eff_subgoal = (
                    "The robot arm cleanly placed and released the object onto the target surface "
                    "with no drop or unexpected scene disturbance"
                )
            elif eff_mode == "grasp_verify":
                eff_subgoal = (
                    "The robot arm cleanly grasped and lifted the target object "
                    "with no drop, collision, or unexpected scene disturbance"
                )
            else:
                eff_subgoal = (
                    "The robot arm moved smoothly to its intermediate waypoint "
                    "with no collision, jam, or unexpected scene disturbance"
                )
            metrics: Dict[str, Any] = {"verify_mode": eff_mode, "holding_now": eff_holding}
            if subgoal_desc:
                metrics["episode_context"] = str(subgoal_desc)[:160]
            # Physical grasp guard: grasp_verify cannot silently approve if gripper is empty
            if eff_mode == "grasp_verify" and not eff_holding:
                with self._lock:
                    self._telemetry["jev_k2_fallbacks"] += 1
                return False, None
            req = SubgoalVerifyRequest(
                req_id=f"k2_jev_{turn_id}_{fid}",
                turn_id=int(turn_id),
                step_id=str(sim_step),
                generation=int(generation),
                frame_id=fid,
                mono_ts=after_env.mono_ts,
                subgoal=eff_subgoal,
                kind=eff_mode,
                before_frame=before_env,
                after_frame=after_env,
                metrics=metrics,
                candidates=tuple(candidates),
                budget_s=budget_s,
            )
            with self._lock:
                self._telemetry["jev_k2_checks"] += 1
            verdict = v.verify_subgoal_sync(req)
            # Asymmetric Authority Gate for K=2 standby swap:
            # - `placement_verify` (open gripper: proprioception cannot prove object landed on target)
            #   requires strict visual high-confidence `silent_finish` (`>= 0.80`) AND `!holding_now`.
            # - `grasp_verify` (already physically confirmed `holding_now=True` by gripper sensor) and
            #   `motion_verify` (already confirmed by FK reach + FrameValidityGate + 0 disturbance)
            #   use JEV as a Visual Anomaly Shield: approve swap whenever JEV completes cleanly with
            #   no occlusion (`p_occ < 0.60`) and no high-confidence visual failure (`FAIL >= 0.85`
            #   or `p_subgoal <= 0.15`), while failing safe to normal System-2 `look()` on timeout/error.
            if verdict.stale_discarded or verdict.status in ("timeout", "invalid", "loop_blocked"):
                approved = False
            elif eff_mode == "placement_verify":
                approved = bool(verdict.silent_finish and verdict.status == "pass")
            else:
                raw_sig = verdict.raw_signals or {}
                p_occ = float(raw_sig.get("p_occluded", 0.0) or 0.0)
                p_sg = float(raw_sig.get("p_subgoal_achieved", 0.5) or 0.0)
                ch = str(raw_sig.get("choice", "") or "").upper()
                ch_conf = float(raw_sig.get("choice_conf", 0.0) or 0.0)
                hard_visual_fail = (p_sg <= 0.15) or (ch == "FAIL" and ch_conf >= 0.85)
                approved = bool((not hard_visual_fail) and p_occ < 0.60)
            with self._lock:
                if approved:
                    self._telemetry["jev_k2_swaps_approved"] += 1
                else:
                    self._telemetry["jev_k2_fallbacks"] += 1
            return approved, verdict
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1
                self._telemetry["jev_k2_fallbacks"] += 1
            return False, None

    def maybe_run_pre_descend(
        self,
        host: Any,
        *,
        grasp_id: str,
        planned_xyz: Sequence[float],
        target_z_top: float,
        arm: Optional[str] = None,
        ref_lab_color: Optional[Sequence[float]] = None,
        commit_locked: bool = False,
    ) -> Optional[Any]:
        """Wave-2b modular A/B hook: strictly 1-shot pre-descend wrist top-down XY refinement (~20ms CPU).

        OFF by default unless `--enable-pre-descend` (`enable_pre_descend_refinement=True`).
        Pure wrist RGB + FK Camera + `RobotPixels` only; zero sim depth, zero continuous IBVS.
        """
        pf = self.perception_facade
        if pf is None or commit_locked:
            return None
        if not getattr(getattr(pf, "config", None), "enable_pre_descend_refinement", False):
            return None
        try:
            arm_l = str(arm or self._default_arm).strip().lower()
            if self.benchmark == "liberopro2":
                wrist_cams: Tuple[str, ...] = ("wrist",)
            elif arm_l == "right":
                wrist_cams = ("right_wrist", "wrist")
            else:
                wrist_cams = ("left_wrist", "wrist")
            w_cam, w_rgb, w_camera, w_rmask, _ = _extract_host_pure_rgb(host, wrist_cams)
            if w_cam is None or w_rgb is None or w_camera is None:
                return None
            with self._lock:
                self._telemetry["pre_descend_shots"] += 1
            res = pf.run_pre_descend_refinement(
                grasp_id=str(grasp_id),
                wrist_rgb=w_rgb,
                wrist_camera=w_camera,
                planned_xyz=planned_xyz,
                target_z_top=float(target_z_top),
                robot_mask=w_rmask,
                ref_lab_color=ref_lab_color,
                commit_locked=commit_locked,
            )
            if res is not None and bool(getattr(res, "applied", False)):
                with self._lock:
                    self._telemetry["pre_descend_applied"] += 1
            return res
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1
            return None

    def _check_receptacle_pre_occlusion_occupancy(self, host: Any) -> str:
        """Pure-RGB pre-occlusion comparison detecting newly occupied placement zone while TCP is >75px away."""
        with self._lock:
            meta = dict(self._ckpt_track_meta) if self._ckpt_track_meta is not None else None
        if meta is None or meta.get("phase") != "carry_receptacle":
            return ""
        ref_patch = meta.get("ref_occ_patch")
        ref_bbox = meta.get("ref_occ_bbox")
        if ref_patch is None or ref_bbox is None:
            return ""
        cam_req = str(meta["cam"])
        cam, rgb, camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, (cam_req,))
        if cam != cam_req or rgb is None or camera is None or tcp_xyz is None:
            return ""
        if not hasattr(camera, "pixel"):
            return ""
        tcp_px = camera.pixel(tcp_xyz)
        if tcp_px is None or len(tcp_px) < 2:
            return ""
        init_uv = meta["init_uv"]
        if math.hypot(float(tcp_px[0]) - float(init_uv[0]), float(tcp_px[1]) - float(init_uv[1])) <= 75.0:
            return ""
        y0, y1, x0, x1 = ref_bbox
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if y1 > h or x1 > w:
            return ""
        if robot_mask is None:
            return ""
        rm = np.asarray(robot_mask, dtype=bool)
        if rm.ndim != 2 or rm.shape != (h, w):
            return ""
        rob_frac = float(np.count_nonzero(rm[y0:y1, x0:x1])) / float(max(1, (y1 - y0) * (x1 - x0)))
        if rob_frac > 0.05:
            return ""
        cur_patch = np.asarray(rgb[y0:y1, x0:x1, :3], dtype=np.float32)
        if cur_patch.shape != ref_patch.shape:
            return ""
        diff = np.abs(cur_patch - ref_patch).mean(axis=2)
        mean_l1 = float(diff.mean())
        changed_frac = float(np.mean(diff >= 35.0))
        if changed_frac >= 0.35 and mean_l1 >= 30.0:
            return (
                f"[sys1_target_occupied] pure-RGB pre-occlusion comparison detected new visual occupancy at "
                f"placement zone before arm arrival (changed={changed_frac:.0%}, l1={mean_l1:.1f}); "
                f"verify clearance in look() before releasing."
            )
        return ""

    def _init_checkpoint_track(
        self,
        *,
        track_id: str,
        anchor_id: str,
        cam: str,
        rgb: np.ndarray,
        camera: Any = None,
        target_xyz: Tuple[float, float, float],
        plane_z: float,
        init_uv: Tuple[float, float],
        arm: ArmName,
        robot_mask: Optional[np.ndarray],
        tcp_xyz: Optional[Tuple[float, float, float]] = None,
        phase: str = "approach",
        init_mask: Optional[np.ndarray] = None,
        init_frame_id: int = -1,
        init_sim_step: int = -1,
    ) -> Optional[MaskTrackObservation]:
        """Initialize a single-episode stateful checkpoint mask track (strictly fail-open)."""
        if not self.enable_checkpoint_mask_tracker or self.checkpoint_tracker is None:
            return None
        # Stateless pure-RGB blackout/low-variance guard + fail-closed robot_mask shape check
        # BEFORE initializing tracker memory (Codex #4 P0-E).
        arr_chk = np.asarray(rgb, dtype=np.uint8)
        if arr_chk.ndim != 3 or arr_chk.size == 0:
            with self._lock:
                self._ckpt_track_meta = None
            return None
        h_in, w_in = int(arr_chk.shape[0]), int(arr_chk.shape[1])
        if robot_mask is None:
            with self._lock:
                self._ckpt_track_meta = None
            return None
        rm_chk = np.asarray(robot_mask, dtype=bool)
        if rm_chk.ndim != 2 or rm_chk.shape != (h_in, w_in):
            with self._lock:
                self._ckpt_track_meta = None
            return None
        sub_chk = arr_chk[::4, ::4, :3]
        mean_chk = float(sub_chk.mean())
        std_chk = float(sub_chk.std())
        if std_chk < 4.0 or mean_chk < 5.0 or mean_chk > 250.0:
            with self._lock:
                self._ckpt_track_meta = None
            return None
        try:
            obs = self.checkpoint_tracker.init_track(
                track_id=str(track_id),
                rgb=rgb,
                init_uv=init_uv,
                init_mask=init_mask,
                robot_mask=rm_chk,
                frame_id=max(0, int(init_frame_id)),
                sim_step=max(0, int(init_sim_step)),
            )
            if not obs.ok or obs.occluded or obs.mask_area_px <= 0:
                with self._lock:
                    self._ckpt_track_meta = None
                    self._telemetry["ckpt_tracker_fallbacks"] += 1
                return obs
            ref_uv = obs.centroid_uv if obs.centroid_uv is not None else init_uv
            init_world = (float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2]))
            if camera is not None:
                proj0 = _ray_plane_world(camera, float(ref_uv[0]), float(ref_uv[1]), float(plane_z))
                if proj0 is not None and np.all(np.isfinite(proj0)):
                    init_world = (float(proj0[0]), float(proj0[1]), float(proj0[2]))
            move_thresh = (
                max(0.045, float(self.motion_monitor.move_thresh_m))
                if phase == "carry_receptacle"
                else float(self.motion_monitor.move_thresh_m)
            )
            ref_occ_patch = None
            ref_occ_bbox = None
            if phase == "carry_receptacle" and self.enable_receptacle_occupancy_check:
                tcp_far = True
                if tcp_xyz is not None and camera is not None and hasattr(camera, "pixel"):
                    tpx = camera.pixel(tcp_xyz)
                    if tpx is not None and len(tpx) >= 2:
                        tcp_far = math.hypot(float(tpx[0]) - float(ref_uv[0]), float(tpx[1]) - float(ref_uv[1])) > 75.0
                if tcp_far:
                    extracted = _extract_clean_rgb_patch(rgb, (float(ref_uv[0]), float(ref_uv[1])), rm_chk)
                    if extracted is not None:
                        ref_occ_patch, ref_occ_bbox = extracted
            with self._lock:
                prev_tid = self._ckpt_track_meta["track_id"] if self._ckpt_track_meta is not None else None
                self._active_ckpt_track_ids.add(str(track_id))
                self._ckpt_track_meta = {
                    "track_id": str(track_id),
                    "anchor_id": str(anchor_id),
                    "cam": str(cam),
                    "target_xyz": (float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])),
                    "init_world_xyz": init_world,
                    "init_mask_area": int(obs.mask_area_px),
                    "plane_z": float(plane_z),
                    "init_uv": (float(ref_uv[0]), float(ref_uv[1])),
                    "arm": arm,
                    "phase": str(phase),
                    "move_thresh_m": move_thresh,
                    "init_frame_id": int(init_frame_id),
                    "init_sim_step": int(init_sim_step),
                    "last_step_frame_id": int(init_frame_id),
                    "last_step_sim_step": int(init_sim_step),
                    "ref_occ_patch": ref_occ_patch,
                    "ref_occ_bbox": ref_occ_bbox,
                    "pending_confirm_xy": None,
                    "pending_confirm_frame_id": -1,
                    "pending_confirm_sim_step": -1,
                    "pending_confirm_digest": "",
                }
                self._telemetry["ckpt_tracker_inits"] += 1
                if phase == "carry_receptacle":
                    self._telemetry["carry_receptacle_tracks"] += 1
            if prev_tid is not None and prev_tid != str(track_id):
                acked = False
                try:
                    res_ack = self.checkpoint_tracker.reset_track(prev_tid)
                    acked = True if res_ack is None else bool(res_ack)
                except Exception:
                    acked = False
                with self._lock:
                    if acked:
                        self._active_ckpt_track_ids.discard(prev_tid)
                    else:
                        self._telemetry["ckpt_tracker_reset_unacked"] += 1
            return obs
        except Exception:
            with self._lock:
                self._ckpt_track_meta = None
                self._telemetry["ckpt_tracker_fallbacks"] += 1
            return None

    def _clear_ckpt_pending_confirm(self, track_id: str) -> None:
        with self._lock:
            if self._ckpt_track_meta is not None and self._ckpt_track_meta.get("track_id") == track_id:
                self._ckpt_track_meta["pending_confirm_xy"] = None
                self._ckpt_track_meta["pending_confirm_frame_id"] = -1
                self._ckpt_track_meta["pending_confirm_sim_step"] = -1
                self._ckpt_track_meta["pending_confirm_digest"] = ""

    def _evaluate_checkpoint_track_frame(
        self,
        meta: Mapping[str, Any],
        *,
        rgb: np.ndarray,
        camera: Any,
        robot_mask: Optional[np.ndarray],
        tcp_xyz: Optional[Tuple[float, float, float]] = None,
        action_dispatched: bool = False,
        frame_id: int,
        sim_step: int = 0,
        mono_ts: float,
        generation: int,
        image_id: Optional[str] = None,
        min_pixel_disp: float = 8.0,
        captured_provenance: Optional[Tuple[str, int, int, int]] = None,
    ) -> Tuple[Optional[MaskTrackObservation], Optional[PreemptSignal]]:
        """Run one `track_step()` checkpoint query using same-mask differential 3D projection.

        Enforces zero-static-FPR guards for both `approach` (1-shot at `goto` tail even when CPU
        ZNCC misses low-texture targets) and `carry_receptacle`:
        1. Same-mask differential (`_ray_plane_world(cu, cv) - _ray_plane_world(init_uv)`)
           eliminating monocular centroid-vs-3D-center bias;
        2. Mask area integrity (`[0.55, 1.55]` approach / `[0.60, 1.40]` carry) to reject arm or
           held-object partial occlusion;
        3. Held-object/TCP projection clearance (`> 60px` carry / `> 75px` 1-shot unambiguous D02);
        4. Dual physical + pixel gate (`>=3.0cm & >=8px` approach; `>=4.5cm` 2-frame or
           `>=5.5cm & >=12px & area [0.70, 1.30] & TCP >75px` 1-shot at `action_dispatched=True`).
        """
        if self.checkpoint_tracker is None:
            return None, None
        tid = str(meta["track_id"])
        phase = str(meta.get("phase") or "approach")
        # Codex #4/#5 P0-E: strictly enforce positive, monotonically increasing (frame_id, sim_step)
        # AND valid robot_mask shape BEFORE advancing tracker memory (`step_track()`).
        cur_fid = int(frame_id)
        cur_step = int(sim_step)
        last_fid = int(meta.get("last_step_frame_id", -1))
        last_step = int(meta.get("last_step_sim_step", -1))
        if cur_step <= 0 or cur_fid <= last_fid or cur_step <= last_step:
            with self._lock:
                self._telemetry["ckpt_tracker_stale_skipped"] += 1
            return None, None
        h_in, w_in = int(rgb.shape[0]), int(rgb.shape[1])
        if robot_mask is None:
            with self._lock:
                self._telemetry["ckpt_tracker_fallbacks"] += 1
            return None, None
        rm_chk = np.asarray(robot_mask, dtype=bool)
        if rm_chk.ndim != 2 or rm_chk.shape != (h_in, w_in):
            with self._lock:
                self._telemetry["ckpt_tracker_fallbacks"] += 1
            return None, None
        # Codex #5 P0-C: freeze capture-time provenance BEFORE calling `step_track()` so
        # any goal_rev/grasp_rev change during inference NEVER leaks into the emitted signal!
        ep_uid, g_rev, goal_rev, obs_st = (
            captured_provenance
            if captured_provenance is not None
            else self._capture_provenance(
                arm=meta["arm"],
                anchor_id=str(meta["anchor_id"]),
                sim_step=cur_step,
            )
        )
        obs = self.checkpoint_tracker.step_track(
            tid,
            rgb,
            robot_mask=rm_chk,
            image_id=image_id,
            frame_id=cur_fid,
            sim_step=cur_step,
        )
        with self._lock:
            self._telemetry["ckpt_tracker_steps"] += 1
            self._frame_seq = max(self._frame_seq, cur_fid)
            if self._ckpt_track_meta is not None and self._ckpt_track_meta.get("track_id") == tid:
                self._ckpt_track_meta["last_step_frame_id"] = cur_fid
                self._ckpt_track_meta["last_step_sim_step"] = cur_step
        if not obs.ok:
            with self._lock:
                self._telemetry["ckpt_tracker_fallbacks"] += 1
            return obs, None
        if obs.occluded or obs.centroid_uv is None:
            with self._lock:
                self._telemetry["ckpt_tracker_occluded"] += 1
            self._clear_ckpt_pending_confirm(tid)
            return obs, None

        cu, cv = float(obs.centroid_uv[0]), float(obs.centroid_uv[1])
        init_uv = meta["init_uv"]
        init_area = int(meta.get("init_mask_area") or 0)
        area_ratio = (float(obs.mask_area_px) / float(init_area)) if init_area > 0 else 1.0
        tcp_cur_dist_px: Optional[float] = None
        tcp_bbox_dist_px: Optional[float] = None

        if phase == "carry_receptacle":
            # Guard A: Rigid translated receptacle preserves pixel area (< 40% change);
            # a held object covering half the receptacle shrinks/warps area -> hold course!
            if init_area > 0 and (area_ratio < 0.60 or area_ratio > 1.40):
                with self._lock:
                    self._telemetry["ckpt_tracker_occluded"] += 1
                self._clear_ckpt_pending_confirm(tid)
                return obs, None
            # Guard B (Wave-12 D02 recall fix, zero static FPR): Held object is outside RobotPixels.
            # Check TCP clearance to the CURRENT detected receptacle mask `(cu, cv)` and its bbox
            # (NOT `init_uv`, because at the end of carry `goto(old_receptacle)` the TCP is by
            # definition hovering over `init_uv`!). Reject whenever TCP is within 60px of `(cu, cv)`
            # OR overlaps/touches the detected mask bbox (within 25px), which guarantees 0% static FPR
            # even on large baskets/caddies while cleanly detecting real D02 receptacle moves!
            if tcp_xyz is not None and hasattr(camera, "pixel"):
                try:
                    tcp_px = camera.pixel(tcp_xyz)
                    if tcp_px is not None and len(tcp_px) >= 2:
                        tu, tv = float(tcp_px[0]), float(tcp_px[1])
                        tcp_cur_dist_px = math.hypot(tu - cu, tv - cv)
                        if obs.bbox_xyxy is not None and len(obs.bbox_xyxy) >= 4:
                            bx0, by0, bx1, by1 = [float(v) for v in obs.bbox_xyxy[:4]]
                            tcp_bbox_dist_px = math.hypot(
                                max(bx0 - tu, 0.0, tu - bx1),
                                max(by0 - tv, 0.0, tv - by1),
                            )
                        if tcp_cur_dist_px <= 60.0 or (tcp_bbox_dist_px is not None and tcp_bbox_dist_px <= 25.0):
                            with self._lock:
                                self._telemetry["ckpt_tracker_occluded"] += 1
                            self._clear_ckpt_pending_confirm(tid)
                            return obs, None
                except Exception:
                    pass
        else:
            # Approach-phase area integrity guard: reject arm partial occlusion / bleed on static scenes
            if init_area > 0 and (area_ratio < 0.55 or area_ratio > 1.55):
                with self._lock:
                    self._telemetry["ckpt_tracker_occluded"] += 1
                return obs, None

        eff_min_px = max(float(min_pixel_disp), 8.0)
        px_disp = math.hypot(cu - float(init_uv[0]), cv - float(init_uv[1]))
        if px_disp < eff_min_px:
            self._clear_ckpt_pending_confirm(tid)
            return obs, None

        refined_pt = _ray_plane_world(camera, cu, cv, float(meta["plane_z"]))
        if refined_pt is None or not np.all(np.isfinite(refined_pt)):
            return obs, None

        # Same-mask differential projection: eliminates static monocular mask-vs-3D bias!
        init_w = np.asarray(meta.get("init_world_xyz") or meta["target_xyz"], dtype=np.float64)
        delta = refined_pt - init_w
        horiz_disp = math.hypot(float(delta[0]), float(delta[1]))
        eff_min_m = float(meta["move_thresh_m"]) if phase == "carry_receptacle" else max(0.030, float(meta["move_thresh_m"]))
        if horiz_disp < eff_min_m:
            self._clear_ckpt_pending_confirm(tid)
            return obs, None

        old_target = np.asarray(meta["target_xyz"], dtype=np.float64)
        new_world = old_target + delta

        # Guard C: Consecutive 2-frame consistency for `carry_receptacle`, with an ultra-strict
        # FAIL-CLOSED 1-shot unlock at `action_dispatched=True` (end of non-segmented goto) ONLY
        # when init_area > 0, TCP is strictly clear of the CURRENT mask (`tcp_cur_dist_px > 75px`
        # AND `tcp_bbox_dist_px > 25px`), area ratio in [0.72, 1.28], shift >=5.5cm & >=18px,
        # and object_score >= 0.70 (Codex #2 P0-4 + Wave-12 D02 arrival recall).
        if phase == "carry_receptacle":
            unambiguous_one_shot = (
                bool(action_dispatched)
                and horiz_disp >= 0.055
                and px_disp >= 18.0
                and float(obs.object_score) >= 0.70
                and init_area > 0
                and (0.72 <= area_ratio <= 1.28)
                and tcp_cur_dist_px is not None
                and tcp_cur_dist_px > 75.0
                and tcp_bbox_dist_px is not None
                and tcp_bbox_dist_px > 25.0
            )
            if not unambiguous_one_shot:
                prev_xy = meta.get("pending_confirm_xy")
                prev_fid = int(meta.get("pending_confirm_frame_id", -1))
                prev_sim_step = int(meta.get("pending_confirm_sim_step", -1))
                prev_digest = str(meta.get("pending_confirm_digest") or "")
                cur_digest = hashlib.blake2b(np.ascontiguousarray(rgb[::4, ::4, :3]).tobytes(), digest_size=8).hexdigest()
                cur_xy = (float(new_world[0]), float(new_world[1]))
                is_fresh_frame = (
                    cur_fid > prev_fid
                    and cur_step > prev_sim_step
                    and cur_step > 0
                    and prev_sim_step > 0
                    and cur_digest != prev_digest
                )
                if prev_xy is not None and not is_fresh_frame:
                    # Stale/duplicate poll of unchanged frame or non-advancing sim_step:
                    # keep original pending anchor intact and refuse confirmation.
                    return obs, None
                if (
                    prev_xy is None
                    or math.hypot(cur_xy[0] - float(prev_xy[0]), cur_xy[1] - float(prev_xy[1])) > 0.035
                ):
                    with self._lock:
                        if self._ckpt_track_meta is not None and self._ckpt_track_meta.get("track_id") == tid:
                            self._ckpt_track_meta["pending_confirm_xy"] = cur_xy
                            self._ckpt_track_meta["pending_confirm_frame_id"] = cur_fid
                            self._ckpt_track_meta["pending_confirm_sim_step"] = cur_step
                            self._ckpt_track_meta["pending_confirm_digest"] = cur_digest
                        self._measure_drift_detected = True
                    return obs, None
            self._clear_ckpt_pending_confirm(tid)

        with self._lock:
            self._telemetry["ckpt_tracker_preempts"] += 1
            if phase == "carry_receptacle":
                self._telemetry["carry_receptacle_preempts"] += 1
            self._measure_drift_detected = True
        sig = PreemptSignal(
            event_id=f"ckpt_{phase}_{cur_fid}",
            kind="target_moved",
            arm=meta["arm"],
            frame_id=cur_fid,
            mono_ts=float(mono_ts),
            generation=int(generation),
            anchor_id=str(meta["anchor_id"]),
            new_target_xyz=(round(float(new_world[0]), 4), round(float(new_world[1]), 4), round(float(new_world[2]), 4)),
            delta_xyz_m=(round(float(delta[0]), 4), round(float(delta[1]), 4), round(float(delta[2]), 4)),
            displacement_m=round(horiz_disp, 4),
            occluded=False,
            obstacle_provenance="pure_rgb_triangulation",
            confidence=round(min(0.99, max(0.0, float(obs.object_score))), 4),
            episode_uid=ep_uid,
            grasp_rev=g_rev,
            goal_rev=goal_rev,
            obs_step=obs_st,
        )
        return obs, sig

    def step_checkpoint_tracker_for_host(
        self,
        host: Any,
        *,
        sim_step: int = 0,
        generation: int = 0,
        commit_locked: bool = False,
        image_id: Optional[str] = None,
    ) -> Tuple[Optional[MaskTrackObservation], Optional[PreemptSignal]]:
        """Explicit on-demand checkpoint query (`Sam3TrackerBase.track_step()`) for segmented midpoints / pre-commit.

        Runs pure-RGB `FrameValidityGate` first, excludes FK `RobotPixels`, holds course on
        `obs.occluded=True`, and emits `PreemptSignal` only on verified physical+pixel target motion.
        """
        if not self.enable_checkpoint_mask_tracker or self.checkpoint_tracker is None or commit_locked:
            return None, None
        with self._lock:
            meta = dict(self._ckpt_track_meta) if self._ckpt_track_meta is not None else None
        if meta is None:
            return None, None
        cam_req = str(meta["cam"])
        with self._lock:
            if cam_req in self._miscalibrated_cams:
                return None, None
        cam, rgb, camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, (cam_req,))
        if cam != cam_req or rgb is None or camera is None:
            return None, None
        val_rep = self.motion_monitor.validity_gate.check(
            cam, rgb, robot_mask=robot_mask, tcp_xyz=tcp_xyz, is_heartbeat=False
        )
        if not val_rep.valid:
            return None, None
        with self._lock:
            self._frame_seq = max(self._frame_seq + 1, int(sim_step))
            fid = self._frame_seq
        captured_prov = self._capture_provenance(
            arm=meta["arm"],
            anchor_id=str(meta["anchor_id"]),
            sim_step=int(sim_step),
        )
        now_ts = time.monotonic()
        obs, sig = self._evaluate_checkpoint_track_frame(
            meta,
            rgb=rgb,
            camera=camera,
            robot_mask=robot_mask,
            tcp_xyz=tcp_xyz,
            frame_id=fid,
            sim_step=int(sim_step),
            mono_ts=now_ts,
            generation=int(generation),
            image_id=image_id,
            captured_provenance=captured_prov,
        )
        if sig is not None:
            with self._lock:
                self._telemetry["preempt_emitted"] += 1
                self._pending_preempt = sig
                self._turn_visual_anomaly_reason = str(sig.kind or "target_moved")
            if self.on_preempt is not None:
                self.on_preempt(sig)
        return obs, sig

    def launch_async_subgoal_verify(
        self,
        host: Any,
        *,
        subgoal_desc: str,
        holding_now: Optional[bool] = None,
        verify_mode: str = "placement_verify",
        sim_step: int = 0,
        turn_id: int = 0,
        generation: int = 0,
        cell_id: str = "",
        target_pixel_uv: Optional[Tuple[float, float]] = None,
        target_label: str = "target",
        candidates: Sequence[ActionCandidate] = (),
        budget_s: Optional[float] = None,
    ) -> bool:
        """Non-blocking (<1ms caller) async JEV `silent_finish` submission hidden behind motion/thinking.

        Strictly OFF unless `sys1_verifier.config.enable_silent_finish=True`. Enforces generation
        fencing and strict asymmetric authority (ZERO hard veto).
        """
        v = self.sys1_verifier
        if v is None or not getattr(v.config, "enable_silent_finish", False):
            return False
        if v.config.normalized_backend() == "disabled":
            return False
        try:
            cam, rgb, _camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
            if cam is None or rgb is None:
                return False
            val_rep = self.motion_monitor.validity_gate.check(
                cam, rgb, robot_mask=robot_mask, tcp_xyz=tcp_xyz, is_heartbeat=False
            )
            if not val_rep.valid:
                return False
            eff_holding = self._is_holding if holding_now is None else bool(holding_now)
            eff_mode = str(verify_mode or "motion_verify").strip().lower()
            if eff_mode == "grasp_verify" and not eff_holding:
                return False

            with self._lock:
                self._frame_seq = max(self._frame_seq + 1, int(sim_step))
                fid = self._frame_seq
                before_env = self._cell_before_frame
                if self._subgoal_future is not None:
                    try:
                        self._subgoal_future.cancel()
                    except Exception:
                        pass
                    self._subgoal_future = None
                    self._subgoal_meta = None

            rgb_by_cam = {cam: rgb.copy()}
            wrist_cams = ("wrist",) if self.benchmark == "liberopro2" else ("left_wrist", "right_wrist")
            w_cam, w_rgb, _, _, _ = _extract_host_pure_rgb(host, wrist_cams)
            if w_cam is not None and w_rgb is not None and w_cam not in rgb_by_cam:
                rgb_by_cam[w_cam] = w_rgb.copy()

            eff_cell_id = str(cell_id or self._active_cell_id or f"turn_{int(turn_id)}")
            after_env = FrameEnvelope(
                frame_id=fid,
                mono_ts=time.monotonic(),
                sim_step=int(sim_step),
                turn_id=int(turn_id),
                cell_id=eff_cell_id,
                generation=int(generation),
                rgb_by_cam=rgb_by_cam,
                fk_state={"tcp_xyz": tcp_xyz} if tcp_xyz is not None else {},
                is_heartbeat=False,
            )
            if eff_mode == "placement_verify":
                eff_subgoal = (
                    "The robot arm cleanly placed and released the object onto the target surface "
                    "with no drop or unexpected scene disturbance"
                )
            elif eff_mode == "grasp_verify":
                eff_subgoal = (
                    "The robot arm cleanly grasped and lifted the target object "
                    "with no drop, collision, or unexpected scene disturbance"
                )
            else:
                eff_subgoal = (
                    "The robot arm moved smoothly to its intermediate waypoint "
                    "with no collision, jam, or unexpected scene disturbance"
                )
            metrics: Dict[str, Any] = {
                "verify_mode": eff_mode,
                "holding_now": eff_holding,
                "coord_frame": "original_image",
            }
            if subgoal_desc:
                metrics["episode_context"] = str(subgoal_desc)[:160]
            target_detail_bytes: Optional[bytes] = None
            if target_pixel_uv is not None and rgb is not None:
                comp = build_target_detail_composite(
                    rgb,
                    [(str(target_label or "target"), (float(target_pixel_uv[0]), float(target_pixel_uv[1])))],
                )
                if comp is not None:
                    target_detail_bytes = comp.target_detail_jpeg
                    metrics["target_pixel_uv"] = [round(float(target_pixel_uv[0]), 1), round(float(target_pixel_uv[1]), 1)]
                    metrics["orig_size_wh"] = list(comp.orig_size_wh)
            cfg = getattr(v, "config", None)
            has_vision = bool(rgb_by_cam or target_detail_bytes)
            default_cap = float(getattr(cfg, "image_budget_s", 2.5)) if has_vision else float(getattr(cfg, "text_budget_s", 1.4))
            eff_budget = min(default_cap, float(budget_s)) if budget_s is not None else default_cap
            req = SubgoalVerifyRequest(
                req_id=f"async_sg_{generation}_{fid}",
                turn_id=int(turn_id),
                step_id=str(sim_step),
                generation=int(generation),
                frame_id=fid,
                mono_ts=after_env.mono_ts,
                subgoal=eff_subgoal,
                kind=eff_mode,
                before_frame=before_env,
                after_frame=after_env,
                metrics=metrics,
                candidates=tuple(candidates),
                target_detail_crop=target_detail_bytes,
                budget_s=eff_budget,
            )
            fut = v.verify_subgoal_async(req)
            with self._lock:
                self._subgoal_future = fut
                self._subgoal_meta = {
                    "generation": int(generation),
                    "turn_id": int(turn_id),
                    "cell_id": eff_cell_id,
                    "frame_id": fid,
                    "mono_ts": after_env.mono_ts,
                    "verify_mode": eff_mode,
                    "req_id": req.req_id,
                }
                self._telemetry["async_subgoal_launched"] += 1
            return True
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1
            return False

    def poll_async_subgoal_verify(self, *, timeout_s: float = 0.0) -> Tuple[bool, Optional[JevVerdict]]:
        """Non-blocking poll of background `launch_async_subgoal_verify` (ZERO hard veto).

        Returns `(approved_silent_finish, verdict)`. Still-running, stale, timed-out, or
        low-confidence responses safely return `(False, None/verdict)`.
        """
        with self._lock:
            fut = self._subgoal_future
            meta = dict(self._subgoal_meta) if self._subgoal_meta is not None else None
            cur_gen = self._aim_generation
        if fut is None or meta is None:
            return False, None
        if timeout_s <= 0.0 and not fut.done():
            return False, None
        try:
            verdict: JevVerdict = fut.result(timeout=max(0.0, float(timeout_s)))
        except Exception:
            return False, None
        with self._lock:
            if self._subgoal_future is fut:
                self._subgoal_future = None
                self._subgoal_meta = None
        if verdict.stale_discarded or int(verdict.generation) != int(meta["generation"]):
            return False, verdict
        if cur_gen > 0 and int(verdict.generation) != cur_gen:
            return False, verdict
        if verdict.status in ("timeout", "invalid", "loop_blocked"):
            return False, verdict
        eff_mode = str(meta["verify_mode"])
        if eff_mode == "placement_verify":
            approved = bool(verdict.silent_finish and verdict.status == "pass")
        else:
            raw_sig = verdict.raw_signals or {}
            p_occ = float(raw_sig.get("p_occluded", 0.0) or 0.0)
            p_sg = float(raw_sig.get("p_subgoal_achieved", 0.5) or 0.0)
            ch = str(raw_sig.get("choice", "") or "").upper()
            ch_conf = float(raw_sig.get("choice_conf", 0.0) or 0.0)
            hard_visual_fail = (p_sg <= 0.15) or (ch == "FAIL" and ch_conf >= 0.85)
            approved = bool((not hard_visual_fail) and p_occ < 0.60)
        if approved:
            with self._lock:
                self._telemetry["async_subgoal_approved"] += 1
        return approved, verdict

    def launch_async_target_corroboration(
        self,
        host: Any,
        *,
        targets: Sequence[TargetPlanItem],
        generation: int = 0,
        turn_id: int = 0,
        cell_id: str = "",
        task_instruction: str = "",
        candidates: Sequence[ActionCandidate] = (),
        budget_s: Optional[float] = None,
    ) -> bool:
        """Non-blocking Doppio `target_detail` batch corroboration (full frame + crop, original coords, ZERO hard veto)."""
        v = self.sys1_verifier
        if v is None or not targets:
            return False
        cfg = getattr(v, "config", None)
        if cfg is None or cfg.normalized_backend() == "disabled" or not cfg.enable_pre_action_corroboration:
            return False
        try:
            cam, rgb, _cam_model, _rmask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
            if rgb is None or cam is None:
                return False
            sim_step = _extract_host_sim_step(host)
            with self._lock:
                self._frame_seq += 1
                fid = self._frame_seq
                eff_cell_id = str(cell_id or self._active_cell_id or f"turn_{int(turn_id)}")
            env = FrameEnvelope(
                frame_id=fid,
                mono_ts=time.monotonic(),
                sim_step=sim_step,
                turn_id=int(turn_id),
                cell_id=eff_cell_id,
                generation=int(generation),
                rgb_by_cam={cam: rgb},
                fk_state={"tcp_xyz": tcp_xyz} if tcp_xyz is not None else {},
            )
            eff_budget = min(float(cfg.image_budget_s), float(budget_s)) if budget_s is not None else float(cfg.image_budget_s)
            req = BatchCorroborateRequest(
                req_id=f"async_corr_{generation}_{fid}",
                turn_id=int(turn_id),
                generation=int(generation),
                frame=env,
                targets=tuple(targets),
                task_instruction=str(task_instruction or ""),
                candidates=tuple(candidates),
                budget_s=eff_budget,
            )
            fut = v.corroborate_plan_batch_async(req)
            with self._lock:
                self._subgoal_future = fut
                self._subgoal_meta = {
                    "generation": int(generation),
                    "turn_id": int(turn_id),
                    "cell_id": eff_cell_id,
                    "frame_id": fid,
                    "mono_ts": env.mono_ts,
                    "verify_mode": "target_corroboration",
                    "req_id": req.req_id,
                }
                self._telemetry["async_subgoal_launched"] += 1
            return True
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1
            return False

    def poll_async_sys1_receipt(self, *, timeout_s: float = 0.0) -> Optional[Sys1AdvisoryReceipt]:
        """Non-blocking poll returning a strict-bound, ZERO-hard-veto `Sys1AdvisoryReceipt` (drops stale results)."""
        with self._lock:
            fut = self._subgoal_future
            meta = dict(self._subgoal_meta) if self._subgoal_meta is not None else None
            cur_gen = self._aim_generation
            cur_cell = self._active_cell_id
        if fut is None or meta is None:
            return None
        if timeout_s <= 0.0 and not fut.done():
            return None
        try:
            verdict: JevVerdict = fut.result(timeout=max(0.0, float(timeout_s)))
        except Exception:
            return None
        with self._lock:
            if self._subgoal_future is fut:
                self._subgoal_future = None
                self._subgoal_meta = None

        meta_gen = int(meta.get("generation", 0))
        meta_cell = str(meta.get("cell_id", ""))
        stale = bool(
            verdict.stale_discarded
            or int(verdict.generation) != meta_gen
            or (cur_gen > 0 and meta_gen != cur_gen)
            or (cur_cell and meta_cell and meta_cell != cur_cell)
        )
        if stale:
            with self._lock:
                self._telemetry["async_sys1_stale_dropped"] += 1
            return None

        silent_ok = bool(verdict.silent_finish and verdict.status == "pass")
        wake_s2 = bool(verdict.status == "diverge" or verdict.directive == "constrained_recheck")
        receipt = Sys1AdvisoryReceipt(
            req_id=str(verdict.req_id),
            status=str(verdict.status),
            directive=str(verdict.directive),
            silent_finish=silent_ok,
            wake_system2=wake_s2,
            generation=meta_gen,
            turn_id=int(meta.get("turn_id", 0)),
            cell_id=meta_cell,
            frame_id=int(meta.get("frame_id", verdict.frame_id)),
            mono_ts=float(meta.get("mono_ts", time.monotonic())),
            confidence=float(verdict.confidence),
            latency_s=float(verdict.latency_s),
            backend_used=str(verdict.backend_used or ""),
            advisory_note=str(verdict.reason or verdict.status),
            coord_frame="original_image",
            hard_veto=False,
            verdict=verdict,
        )
        with self._lock:
            self._sys1_advisory_receipts.append(receipt)
            self._telemetry["async_sys1_advisory_emitted"] += 1
            if silent_ok:
                self._telemetry["async_subgoal_approved"] += 1
            if wake_s2:
                self._telemetry["async_sys1_wake_s2"] += 1
        return receipt

    def consume_sys1_advisory_receipts(self) -> List[Sys1AdvisoryReceipt]:
        """Drain queued non-blocking System-1 advisory receipts for System-2's next turn."""
        with self._lock:
            out = list(self._sys1_advisory_receipts)
            self._sys1_advisory_receipts.clear()
            return out

    def telemetry_snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._telemetry)
