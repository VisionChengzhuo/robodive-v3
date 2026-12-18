"""S6 System-0 1-Shot Pre-Descend Wrist Visual Refinement Adapter (`<20ms` CPU, Pure RGB).

Wraps `robodive_v2.perception.pre_descend.PreDescendRefiner` cleanly inside `robodive_v2/sys0/`
without modifying `robodive_v2/perception/*`. Toggled via `ROBODIVE_ENABLE_PRE_DESCEND=1`
(or `ROBODIVE_ENABLE_PRE_DESCEND_REFINE=1`).

Safety & Compliance Guarantees:
- Pure RGB wrist snapshot + calibrated camera extrinsics/intrinsics ONLY (zero depth, zero oracle).
- Strictly 1-shot per grasp attempt (`grasp_id`); NEVER runs a continuous IBVS loop.
- Triggered ONLY on empty-hand, non-contact, vertical pre-grasp descents (`dz <= -min_descent_dz_m`,
  `horiz <= max_horiz_m`).
- Bounded XY correction (`<= 35mm`) & CPU latency budget (`<= 20ms`); any failure, occlusion,
  non-topdown angle, or out-of-bound jump cleanly falls back to a safe no-op.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np

from robodive_v2.perception.pre_descend import PreDescendRefiner, PreDescendResult


def _env_or_cfg(cfg: Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    env_val = os.environ.get("ROBODIVE_" + key.upper())
    if env_val is not None and env_val != "":
        return env_val
    if cfg is None:
        return default
    return cfg.get(f"robodive_{key}", cfg.get(key, default))


def _as_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Sys0PreDescendConfig:
    """Configuration for S6 1-shot wrist pre-descend refinement inside System-0."""

    enabled: bool = False
    # Forensic fix (#66/#67): cap XY correction strictly <= 10mm (prior 35mm shifted grasps by
    # 10.8-34.3mm onto 30mm object edges / adjacent distractors!).
    max_correction_m: float = 0.010
    min_correction_m: float = 0.003
    # Forensic fix (#66/#67): require real SAM3 mask (`mask_override`/`mask_provider_fn`); disable
    # blind 7x7 LAB color flood-fill fallback by default so distractors/shadows never hijack XY!
    allow_uncalibrated_lab_fallback: bool = False
    max_latency_ms: float = 20.0
    min_descent_dz_m: float = 0.030
    max_horiz_m: float = 0.060
    min_start_height_above_target_m: float = 0.030
    max_start_height_above_target_m: float = 0.220
    min_topdown_cos: float = 0.55

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_correction_m", max(0.005, min(0.012, float(self.max_correction_m))))
        object.__setattr__(self, "min_correction_m", max(0.001, min(0.008, float(self.min_correction_m))))
        object.__setattr__(self, "max_latency_ms", max(5.0, float(self.max_latency_ms)))

    @classmethod
    def from_env(
        cls,
        cfg: Mapping[str, Any] | None = None,
        *,
        mode: str = "robodive_v2",
    ) -> "Sys0PreDescendConfig":
        if str(mode or "").strip().lower() == "sync_baseline":
            return cls(enabled=False)
        raw = _env_or_cfg(cfg, "enable_pre_descend", None)
        if raw is None:
            raw = _env_or_cfg(cfg, "enable_pre_descend_refine", False)
        enabled = _as_bool(raw, False)
        return cls(enabled=enabled)


def wrist_cam_for_arm(arm: str) -> str:
    a = str(arm or "").strip().lower()
    if a == "left":
        return "left_wrist"
    if a == "right":
        return "right_wrist"
    return "wrist"


class Sys0PreDescendAdapter:
    """Safe, bounded 1-shot wrist pre-descend refiner wired into `Sys0LiveMotionHook`."""

    def __init__(
        self,
        config: Optional[Sys0PreDescendConfig] = None,
        *,
        refiner: Optional[PreDescendRefiner] = None,
    ) -> None:
        self.cfg = config or Sys0PreDescendConfig()
        self.refiner = refiner or PreDescendRefiner(
            max_correction_m=self.cfg.max_correction_m,
            min_correction_m=self.cfg.min_correction_m,
            min_topdown_cos=self.cfg.min_topdown_cos,
        )
        self.attempts: int = 0
        self.applied: int = 0
        self.noops: int = 0
        self.budget_exceeded: int = 0
        self.total_latency_ms: float = 0.0
        self.last_result: Optional[PreDescendResult] = None

    def reset_episode(self) -> None:
        self.refiner.reset_episode()
        self.attempts = 0
        self.applied = 0
        self.noops = 0
        self.budget_exceeded = 0
        self.total_latency_ms = 0.0
        self.last_result = None

    def is_eligible_descent(
        self,
        cur_xyz: Sequence[float],
        target_xyz: Sequence[float],
        *,
        carrying: bool = False,
        contact: bool = False,
        dry_run: bool = False,
    ) -> Tuple[bool, str]:
        if not self.cfg.enabled:
            return False, "disabled"
        if dry_run:
            return False, "dry_run"
        if carrying:
            return False, "carrying"
        if contact:
            return False, "contact"
        dz = float(target_xyz[2]) - float(cur_xyz[2])
        horiz = math.hypot(float(target_xyz[0]) - float(cur_xyz[0]), float(target_xyz[1]) - float(cur_xyz[1]))
        drop = -dz
        if drop < self.cfg.min_descent_dz_m:
            return False, f"drop_too_small({drop*1000:.1f}mm)"
        if drop > self.cfg.max_start_height_above_target_m:
            return False, f"drop_too_large({drop*1000:.1f}mm)"
        if horiz > self.cfg.max_horiz_m:
            return False, f"horiz_too_large({horiz*1000:.1f}mm)"
        return True, "eligible"

    def maybe_refine_target(
        self,
        arm: str,
        cur_xyz: Sequence[float],
        target_xyz: Sequence[float],
        *,
        grasp_id: str,
        carrying: bool = False,
        contact: bool = False,
        dry_run: bool = False,
        wrist_rgb: Optional[np.ndarray] = None,
        wrist_camera: Any = None,
        robot_mask: Optional[np.ndarray] = None,
        mask_override: Optional[np.ndarray] = None,
        mask_provider_fn: Optional[Callable[[np.ndarray, Tuple[float, float]], Optional[np.ndarray]]] = None,
        host: Any = None,
    ) -> Tuple[Tuple[float, float, float], Optional[PreDescendResult]]:
        """Run 1-shot pre-descend refinement if eligible; returns `(refined_xyz, result_or_None)`."""
        orig = (float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2]))
        ok, _ = self.is_eligible_descent(
            cur_xyz,
            orig,
            carrying=carrying,
            contact=contact,
            dry_run=dry_run,
        )
        if not ok:
            return orig, None

        # Fetch pure-RGB wrist snapshot & camera from live RobotHost if not explicitly supplied
        if (wrist_rgb is None or wrist_camera is None) and host is not None:
            cam_name = wrist_cam_for_arm(arm)
            try:
                pics = host.pictures_now([cam_name]) if hasattr(host, "pictures_now") else {}
                cams = host.cameras_now([cam_name]) if hasattr(host, "cameras_now") else {}
                if wrist_rgb is None and isinstance(pics, Mapping):
                    wrist_rgb = pics.get(cam_name)
                if wrist_camera is None and isinstance(cams, Mapping):
                    wrist_camera = cams.get(cam_name)
            except Exception:
                return orig, None

        if wrist_rgb is None or wrist_camera is None:
            self.noops += 1
            return orig, None

        # Forensic guard (#66/#67): refuse blind LAB color-seed flood-fill unless explicitly opted in
        if (mask_override is None and mask_provider_fn is None) and not self.cfg.allow_uncalibrated_lab_fallback:
            self.noops += 1
            return orig, None

        self.attempts += 1
        t0 = time.perf_counter()
        try:
            res = self.refiner.refine_once(
                grasp_id=str(grasp_id),
                planned_xyz=orig,
                target_z_top=orig[2],
                wrist_rgb=wrist_rgb,
                wrist_camera=wrist_camera,
                robot_mask=robot_mask,
                mask_override=mask_override,
                mask_provider_fn=mask_provider_fn,
            )
        except Exception:
            self.noops += 1
            return orig, None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_latency_ms += dt_ms
        self.last_result = res

        if not res.applied:
            self.noops += 1
            return orig, res

        # Enforce hard safety bound <= max_correction_m and finite coordinates
        rx, ry = float(res.refined_xy[0]), float(res.refined_xy[1])
        corr_m = math.hypot(rx - orig[0], ry - orig[1])
        if not (math.isfinite(rx) and math.isfinite(ry)) or corr_m > self.cfg.max_correction_m + 1e-6:
            self.noops += 1
            return orig, res
        if dt_ms > self.cfg.max_latency_ms:
            self.budget_exceeded += 1

        self.applied += 1
        return (rx, ry, orig[2]), res

    def telemetry_dict(self) -> dict[str, Any]:
        mean_ms = (self.total_latency_ms / float(self.attempts)) if self.attempts > 0 else 0.0
        return {
            "pre_descend_enabled": bool(self.cfg.enabled),
            "pre_descend_attempts": int(self.attempts),
            "pre_descend_applied": int(self.applied),
            "pre_descend_noops": int(self.noops),
            "pre_descend_budget_exceeded": int(self.budget_exceeded),
            "pre_descend_mean_ms": round(mean_ms, 2),
        }
