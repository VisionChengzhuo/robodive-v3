"""Configuration for RoboDive v2 Pure-RGB 3D Perception.

Core principles:
- Zero simulator depth red line (`enforce_zero_sim_depth=True` ALWAYS).
- Analytic multi-view geometry (HexaShell Visual Hull + T3j mask triangulation) is primary;
  neural depth is strictly a weak fallback (OFF by default).
- Continuous 20 Hz far-field IBVS is permanently disallowed (`allow_continuous_farfield_ibvs=False`);
  only 1-Shot Pre-Descend Wrist Refinement (~20ms) is supported.
- All enhancements are modularly toggleable and default to OFF for clean paired A/B ablation.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Mapping


@dataclass(frozen=True)
class PerceptionConfig:
    """Modular A/B configuration for RoboDive v2 pure-RGB 3D perception."""

    # Hard red line: zero simulator depth leak (cannot be disabled in RoboDive v2)
    enforce_zero_sim_depth: bool = True

    # Modular A/B enhancements layered cleanly onto HexaShell Scene/Visual Hull
    enable_t3j_mask_triangulation: bool = False
    enable_episode_thing_cache: bool = False
    enable_speculative_prefetch: bool = False
    enable_active_look_from: bool = False
    enable_pre_descend_refinement: bool = False
    enable_swan_prewarmer: bool = False
    enable_sam3_single_flight: bool = False
    enable_concurrent_measure_batch: bool = False

    # Neural depth is strictly a weak fallback (analytic multi-view geometry is primary)
    neural_depth_fallback_enabled: bool = False

    # Permanently disproven continuous 20Hz far-field IBVS is forbidden
    allow_continuous_farfield_ibvs: bool = False

    # T3j geometric thresholds (100% object-agnostic)
    t3j_max_ray_gap_mm: float = 12.0
    t3j_min_parallax_deg: float = 8.0
    t3j_max_reproj_px: float = 8.0
    t3j_max_sampson_px: float = 24.0
    t3j_uncertainty_trigger_m: float = 0.015

    # Single-episode Thing cache parameters (strictly cleared on reset())
    cache_invalidation_move_m: float = 0.06
    prefetch_max_age_s: float = 2.0
    prefetch_max_workers: int = 3
    swan_max_workers: int = 4
    swan_max_queries_turn1: int = 6
    swan_max_queries_interturn: int = 4

    # Active unobstructed look_from parameters
    look_min_clearance: float = 0.70
    look_standoff_m: float = 0.22
    look_max_per_episode: int = 4

    # 1-Shot Pre-Descend wrist refinement parameters (~20ms CPU, strictly 1 shot per grasp!)
    pre_descend_max_correction_m: float = 0.035
    pre_descend_min_correction_m: float = 0.003
    pre_descend_min_mask_px: int = 24
    pre_descend_max_robot_overlap: float = 0.35

    def __post_init__(self) -> None:
        if not self.enforce_zero_sim_depth:
            raise ValueError("Zero-Sim-Depth red line cannot be disabled in RoboDive v2.")
        if self.allow_continuous_farfield_ibvs:
            raise ValueError("Continuous far-field IBVS is permanently forbidden; use 1-shot pre-descend refinement.")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None = None) -> "PerceptionConfig":
        raw = raw or {}
        base = cls()
        kwargs: dict[str, Any] = {}
        for f_name in cls.__dataclass_fields__:
            val = raw.get(f_name, getattr(base, f_name))
            env = os.getenv(f"ROBODIVE_PERC_{f_name.upper()}")
            if env is None and f_name in (
                "enable_swan_prewarmer",
                "enable_sam3_single_flight",
                "enable_concurrent_measure_batch",
            ):
                env = os.getenv(f"ROBODIVE_{f_name.upper()}")
            if env is not None:
                val = env
            cur = getattr(base, f_name)
            if isinstance(cur, bool):
                if isinstance(val, str):
                    val = val.strip().lower() in ("1", "true", "yes", "on")
                else:
                    val = bool(val)
            elif isinstance(cur, int):
                val = int(val)
            elif isinstance(cur, float):
                val = float(val)
            else:
                val = str(val)
            kwargs[f_name] = val
        return cls(**kwargs)
