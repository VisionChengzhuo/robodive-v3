"""RoboDive v2 Unified End-to-End Integration Entrypoint (`duplex + sys1 + perception + sys0`).

Zero-intrusion glue over upstream `HexaFuture/HexaShell` (touches zero `hexashell/` files):
- `--mode sync_baseline`: executes upstream HexaShell verbatim with passive transparent
  latency instrumentation and identical startup protocol guards (`depth=False`, `skills=False`,
  pinned effort, symmetric `max_turns` & `clock_mode`).
- `--mode robodive_v2`: activates the full-duplex System-2 / System-1 / Perception / System-0
  stack with every subsystem independently toggleable for paired A/B ablations:
  1. System-2 (`robodive_v2.duplex`): incremental AST statement streaming, mid-stream SAM 3
     prefetch, `K=2` rolling double-buffering, tiered `commit_lock`/`sync_settle_barrier`,
     conservation-verified latency breakdown, and L0 0-Token Record & Replay streamer.
  2. System-1 (`robodive_v2.sys1`): async JEV/Doppio verifier (default OFF until A/B positive,
     zero hard veto) + `PureRGBMotionMonitor` with 4-item `FrameValidityGate` (D07–D11).
  3. Perception (`robodive_v2.perception`): zero-sim-depth guard + `RoboDivePerceptionFacade`
     (T3j triangulation, single-episode `EpisodeThingCache`, 1-shot pre-descend refinement).
  4. System-0 (`robodive_v2.sys0`): `Sys0ControlEngine` (`SmoothHotSwapOTG` sub-ms mid-motion
     preemption, pure-RGB collision-free splines, dual-arm decoupling & K=4 alignment).

CLI usage (drop-in over `hexashell.benches.run`):
  python -m robodive_v2.integrated --bench liberopro2 --task libero_spatial_t0_base --seed 152 \\
      --mode robodive_v2 --clock-mode official_stepped --out results/
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from dataclasses import dataclass, field, replace as dc_replace
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from .duplex.contracts import (
    ApiProtocol,
    BatchCorroborateRequest as DuplexBatchCorroborateRequest,
    ComplianceError,
    DisturbanceEvent,
    DryRunReport as DuplexDryRunReport,
    DuplexConfig,
    EffortRoutingMode,
    EpisodeLatencyBreakdown,
    ExecutionMode,
    FrameObsSnapshot,
    JevVerdict as DuplexJevVerdict,
    PreemptReceipt as DuplexPreemptReceipt,
    PrefetchRequest as DuplexPrefetchRequest,
    PrefetchResult as DuplexPrefetchResult,
    PromptProfile,
    SimClockMode,
    SubgoalVerifyRequest as DuplexSubgoalVerifyRequest,
    validate_provenance,
)
from .duplex.engine import DuplexEpisodeRunner
from .duplex.replay_streamer import ReplayMockStreamer, StreamTraceRecorder
from .duplex.stream_ast import decode_point_query
from .perception.adapter import RoboDivePerceptionFacade
from .perception.config import PerceptionConfig
from .perception.depth_guard import assert_zero_sim_depth_obs
from .perception.thing_cache import PrefetchRequest as PercPrefetchRequest
from .sys0.contracts import (
    MotionOp,
    PureRGBCollisionScene,
    assert_pure_rgb_collision_scene,
)
from .sys0.engine import Sys0ControlEngine, Sys0EngineConfig
from .sys0.hexashell_bridge import build_liberopro2_panda_sys0_engine, build_robodojo_sys0_engine
from .sys0.live_driver import LiveMotionHookConfig, Sys0LiveMotionHook
from .sys0.spline_planner import AnalyticCartesianArmKinematics
from .sys1.config import Sys1Config
from .sys1.live_hook import LiveSimSys1Hook
from .sys1.motion_monitor import FrameValidityReport, PureRGBMotionMonitor
from .sys1.types import (
    ActionCandidate,
    BatchCorroborateRequest as Sys1BatchCorroborateRequest,
    FrameEnvelope as Sys1FrameEnvelope,
    JevVerdict as Sys1JevVerdict,
    SubgoalVerifyRequest as Sys1SubgoalVerifyRequest,
    TargetPlanItem,
)
from .sys1.verifier import AsyncSys1Verifier


# ---------------------------------------------------------------------------
# Unified Integrated Configuration (Mode Switch + Symmetric Caps + Ablations)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IntegratedConfig:
    """Single source of truth for paired `sync_baseline` vs `robodive_v2` evaluation."""

    benchmark: Literal["liberopro2", "robodojo"] = "liberopro2"
    mode: ExecutionMode = "robodive_v2"
    clock_mode: SimClockMode = "official_stepped"
    api_protocol: ApiProtocol = "chat_completions"

    # Benchmark-specific effort pin (rev 433: RoboDojo xhigh, LIBERO-Pro 2.0 high/xhigh)
    reasoning_effort: Optional[str] = None
    pinned_model: Optional[str] = None
    max_turns_cap: Optional[int] = None
    images_max_cap: Optional[int] = None
    images_low_cap: Optional[int] = None

    # Isolated 20 Hz real-time stress settings (must match identically across baseline & v2)
    realtime_stress_hz: float = 20.0
    stress_clock_scale: float = 1.0
    stress_max_steps: Optional[int] = None

    # Non-official evaluation isolation tags (NEVER mixed into official Astra ledger)
    dev_proxy_only: bool = False
    eval_tier_tag: str = ""  # "", "L0_REPLAY_MOCK", "L1_LOCAL_27B_PROXY"

    # L0 0-Token Record & Replay paths
    record_trace_path: Optional[str] = None
    replay_trace_path: Optional[str] = None
    replay_speed_factor: float = 1.0

    # Independent System-2 Duplex ablation switches
    enable_stream_ast_dispatch: bool = True
    enable_speculative_prefetch: bool = True
    # Wave-9e Codex #3 P0-1: default OFF across BOTH benchmarks unless explicitly opted in (--enable-k2)
    enable_k2_double_buffer: Optional[bool] = None
    enable_commit_lock_barrier: bool = True
    enable_compound_cell_prompt: bool = True
    enable_hysteresis_vision_window: bool = False
    prompt_profile: PromptProfile = "w5b_sweet"
    effort_routing_mode: EffortRoutingMode = "fixed"
    effort_late_turn_frac: float = 0.50
    enable_prompt_cache_key: bool = False
    preserve_reasoning_output: bool = False
    # Wave-12 `/v1/responses` KV-cache fix (#135/#136): `input[0] role="developer"` (strictly OFF in sync_baseline)
    responses_dev_input: bool = False

    # Independent System-1 / Perception ablation switches (advanced JEV OFF by default!)
    enable_sys1_jev_verify: bool = False
    enable_sys1_motion_monitor: bool = True
    enable_checkpoint_mask_tracker: bool = False
    checkpoint_tracker_url: Optional[str] = None
    enable_carry_receptacle_tracking: bool = False
    enable_t3j_triangulation: bool = False
    enable_episode_thing_cache: bool = True
    enable_active_look_from: bool = False
    enable_pre_descend_refine: bool = False

    # Independent System-0 Control ablation switches
    enable_sys0_midmotion_preempt: bool = True
    enable_bimanual_k4_alignment: bool = True
    enable_dual_arm_fault_isolation: bool = True
    enable_soft_breakaway_lift: bool = True
    # RoboDojo bimanual `both()` decoupling (default ON in robodive_v2, strictly OFF in sync_baseline)
    robodojo_two_hands: Optional[bool] = None
    # Optional RoboDojo System-0 motion speed profile (e.g. "v3"/"v4_adaptive"; strictly None in sync_baseline)
    robodojo_motion_profile: Optional[str] = None

    # Wave-12 Unified Preset & Cross-Module Toggles (strictly OFF in sync_baseline)
    w12_preset: Optional[str] = None  # None | "sync_baseline" | "w12_fixed_arch" | "w12_full_cascade"
    # S2 Duplex W12
    cascade_fast_model: Optional[str] = None
    cascade_fast_api_protocol: ApiProtocol = "chat_completions"
    cascade_fast_timeout_s: float = 10.0
    cascade_fast_effort: str = "low"
    cascade_fast_api_base: Optional[str] = None
    cascade_fast_api_key: Optional[str] = None
    brace_lock_on_strike3: bool = True
    brace_anomaly1_turns: int = 2
    brace_anomaly2_turns: int = 4
    brace_decay_clean_turns: int = 2
    brace_turn0_base: bool = True
    brace_long_horizon_lock_turn: int = 0
    brace_cum_anomaly_lock: int = 0
    vision_window_symmetric_parity: bool = True
    enable_async_compaction: bool = False
    async_compaction_trigger_frac: float = 0.70
    stream_fast_cancel_httpx: bool = True
    enable_late_bound_k2: bool = False
    late_bound_k2_min_remaining_s: float = 4.0
    late_bound_k2_bind_progress_frac: float = 0.70
    # S4 Perception & Sys1 W12
    enable_swan_prewarmer: bool = False
    enable_sam3_single_flight: bool = False
    enable_concurrent_measure_batch: bool = False
    enable_async_sys1: bool = False  # Default OFF until L2 A/B confirms net win (#19/#24)
    # S0/S1/S6 Sys0 W12
    enable_chunked_bridge: bool = False
    chunk_k_empty: int = 6
    chunk_k_carry: int = 2
    enable_auto_insert: bool = False
    enable_bimanual_fuse: bool = False

    @classmethod
    def from_w12_preset(
        cls,
        preset: str,
        *,
        benchmark: Literal["liberopro2", "robodojo"] = "robodojo",
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> "IntegratedConfig":
        """Construct an audited Wave-12 evaluation preset (`sync_baseline`, `w12_fixed_arch`, `w12_full_cascade`)."""
        key = str(preset or "").strip().lower()
        ov = dict(overrides or {})
        if key == "sync_baseline":
            base: Dict[str, Any] = dict(
                benchmark=benchmark,
                mode="sync_baseline",
                w12_preset="sync_baseline",
                max_turns_cap=50 if benchmark == "robodojo" else 20,
                images_max_cap=90,
                images_low_cap=60,
                effort_routing_mode="fixed",
                prompt_profile="off",
                enable_compound_cell_prompt=False,
                enable_hysteresis_vision_window=False,
                enable_prompt_cache_key=False,
                responses_dev_input=False,
                enable_async_compaction=False,
                enable_late_bound_k2=False,
                enable_k2_double_buffer=False,
                enable_swan_prewarmer=False,
                enable_sam3_single_flight=False,
                enable_concurrent_measure_batch=False,
                enable_pre_descend_refine=False,
                enable_async_sys1=False,
                enable_chunked_bridge=False,
                robodojo_motion_profile=None,
                robodojo_two_hands=False,
                enable_auto_insert=False,
                enable_bimanual_fuse=False,
            )
            base.update(ov)
            base["mode"] = "sync_baseline"
            base["effort_routing_mode"] = "fixed"
            base["enable_chunked_bridge"] = False
            base["robodojo_motion_profile"] = None
            base["robodojo_two_hands"] = False
            base["enable_auto_insert"] = False
            base["enable_bimanual_fuse"] = False
            base["enable_swan_prewarmer"] = False
            base["enable_async_sys1"] = False
            base["enable_late_bound_k2"] = False
            base["responses_dev_input"] = False
            return cls(**base)
        if key == "w12_fixed_arch":
            base = dict(
                benchmark=benchmark,
                mode="robodive_v2",
                w12_preset="w12_fixed_arch",
                max_turns_cap=50 if benchmark == "robodojo" else 20,
                images_max_cap=90,
                images_low_cap=60,
                effort_routing_mode="fixed",
                # Wave 12.4 (#233/#241): 3-line ~440-char w12_chain_lean kills xhigh/high token bloat while keeping -40% turns
                prompt_profile="w12_chain_lean" if benchmark == "robodojo" else "w5b_sweet",
                enable_compound_cell_prompt=True,
                enable_prompt_cache_key=True,
                responses_dev_input=True,
                enable_hysteresis_vision_window=True,
                vision_window_symmetric_parity=True,
                enable_async_compaction=True,
                stream_fast_cancel_httpx=True,
                enable_k2_double_buffer=False,
                enable_late_bound_k2=False,
                enable_swan_prewarmer=True,
                enable_sam3_single_flight=True,
                enable_concurrent_measure_batch=True,
                enable_pre_descend_refine=False,
                enable_async_sys1=False,
                enable_chunked_bridge=(benchmark == "robodojo"),
                chunk_k_empty=6,
                chunk_k_carry=2,
                robodojo_motion_profile=("v4_adaptive" if benchmark == "robodojo" else None),
                robodojo_two_hands=(True if benchmark == "robodojo" else None),
                enable_auto_insert=False,  # Default OFF per #238/#240/#241 (opt-in via ROBODIVE_ENABLE_AUTO_INSERT=1)
                enable_bimanual_fuse=(benchmark == "robodojo"),
            )
            base.update(ov)
            if str(base.get("prompt_profile") or "").strip().lower() == "off":
                base["enable_compound_cell_prompt"] = False
            return cls(**base)
        if key == "w12_full_cascade":
            base = dict(
                benchmark=benchmark,
                mode="robodive_v2",
                w12_preset="w12_full_cascade",
                max_turns_cap=50 if benchmark == "robodojo" else 20,
                images_max_cap=90,
                images_low_cap=60,
                effort_routing_mode="adaptive_v3_cascade",
                cascade_fast_model="gpt-5.6-luna",
                cascade_fast_timeout_s=10.0,
                cascade_fast_effort="none",
                brace_lock_on_strike3=False,
                brace_anomaly1_turns=1,
                brace_anomaly2_turns=2,
                brace_decay_clean_turns=1,
                prompt_profile="w12_lean" if benchmark == "robodojo" else "w5b_sweet",
                enable_compound_cell_prompt=True,
                enable_prompt_cache_key=True,
                responses_dev_input=True,
                enable_hysteresis_vision_window=True,
                vision_window_symmetric_parity=True,
                enable_async_compaction=True,
                stream_fast_cancel_httpx=True,
                enable_k2_double_buffer=True,
                enable_late_bound_k2=True,
                late_bound_k2_min_remaining_s=4.0,
                enable_swan_prewarmer=True,
                enable_sam3_single_flight=True,
                enable_concurrent_measure_batch=True,
                enable_pre_descend_refine=False,
                enable_async_sys1=False,
                enable_chunked_bridge=(benchmark == "robodojo"),
                chunk_k_empty=6,
                chunk_k_carry=2,
                robodojo_motion_profile=("v4_adaptive" if benchmark == "robodojo" else None),
                robodojo_two_hands=(True if benchmark == "robodojo" else None),
                enable_auto_insert=False,  # Default OFF per #238/#240/#241 (opt-in via ROBODIVE_ENABLE_AUTO_INSERT=1)
                enable_bimanual_fuse=(benchmark == "robodojo"),
            )
            base.update(ov)
            if str(base.get("prompt_profile") or "").strip().lower() == "off":
                base["enable_compound_cell_prompt"] = False
            return cls(**base)
        if key in ("w12_same_low", "w12_same_med", "w12_same_high"):
            eff_mode_same: EffortRoutingMode = (
                "adaptive_same_low"
                if key == "w12_same_low"
                else ("adaptive_same_med" if key == "w12_same_med" else "adaptive_same_high")
            )
            # Wave 12.4 (#233/#241): `w12_same_high` pairs 3-line `w12_chain_lean` (~440 chars)
            # with hot `high` bucket (324 reas tok, 1.56x) + 1-way monotonic Turn>=20 xhigh latch!
            default_same_prompt = (
                ("w12_chain_lean" if key == "w12_same_high" else "w12_lean")
                if benchmark == "robodojo"
                else "w5b_sweet"
            )
            base = dict(
                benchmark=benchmark,
                mode="robodive_v2",
                w12_preset=key,
                max_turns_cap=50 if benchmark == "robodojo" else 20,
                images_max_cap=90,
                images_low_cap=60,
                effort_routing_mode=eff_mode_same,
                cascade_fast_model=None,
                brace_lock_on_strike3=False,
                brace_anomaly1_turns=1,
                brace_anomaly2_turns=2,
                brace_decay_clean_turns=1,
                # #151/#152: Astra KV cache is strictly bucketed by reasoning.effort -> start hot on Turn 0!
                brace_turn0_base=False,
                # #195/#197/#220: monotonic Turn >= 20 long-horizon xhigh endgame latch (0 early cum lock!)
                brace_long_horizon_lock_turn=20,
                brace_cum_anomaly_lock=0,
                prompt_profile=default_same_prompt,
                enable_compound_cell_prompt=True,
                enable_prompt_cache_key=True,
                responses_dev_input=True,
                enable_hysteresis_vision_window=True,
                vision_window_symmetric_parity=True,
                enable_async_compaction=True,
                stream_fast_cancel_httpx=True,
                # L2-B 34-ep empirical data: 44/0 K=2 commits -> disable wasted speculative K=2 proxy calls!
                enable_k2_double_buffer=False,
                enable_late_bound_k2=False,
                late_bound_k2_min_remaining_s=4.0,
                enable_swan_prewarmer=True,
                enable_sam3_single_flight=True,
                enable_concurrent_measure_batch=True,
                enable_pre_descend_refine=False,
                enable_async_sys1=False,
                enable_chunked_bridge=(benchmark == "robodojo"),
                chunk_k_empty=6,
                chunk_k_carry=2,
                robodojo_motion_profile=("v4_adaptive" if benchmark == "robodojo" else None),
                robodojo_two_hands=(True if benchmark == "robodojo" else None),
                enable_auto_insert=False,  # Default OFF per #238/#240/#241 (opt-in via ROBODIVE_ENABLE_AUTO_INSERT=1)
                enable_bimanual_fuse=(benchmark == "robodojo"),
            )
            base.update(ov)
            if str(base.get("prompt_profile") or "").strip().lower() == "off":
                base["enable_compound_cell_prompt"] = False
            return cls(**base)
        raise ValueError(
            f"Unknown Wave-12 preset {preset!r}; expected 'sync_baseline', 'w12_fixed_arch', 'w12_full_cascade', 'w12_same_low', 'w12_same_med', or 'w12_same_high'"
        )

    def effective_k2_double_buffer(self) -> bool:
        if self.mode != "robodive_v2":
            return False
        if self.enable_k2_double_buffer is not None:
            return bool(self.enable_k2_double_buffer)
        return False

    def effective_robodojo_two_hands(self) -> bool:
        if self.mode != "robodive_v2" or self.benchmark != "robodojo":
            return False
        if self.robodojo_two_hands is not None:
            return bool(self.robodojo_two_hands)
        return bool(self.enable_bimanual_k4_alignment)

    def effective_reasoning_effort(self) -> str:
        default_eff = "high" if self.benchmark == "liberopro2" else "xhigh"
        eff = (self.reasoning_effort or default_eff).strip().lower()
        if not self.dev_proxy_only and eff not in ("high", "xhigh"):
            raise ComplianceError(
                f"Forbidden reasoning effort {eff!r} for {self.benchmark!r}; only 'high'/'xhigh' allowed"
            )
        return eff

    def to_duplex_config(self) -> DuplexConfig:
        eff = self.effective_reasoning_effort()
        is_v2 = self.mode == "robodive_v2"
        return DuplexConfig(
            mode=self.mode,
            clock_mode=self.clock_mode,
            api_protocol=self.api_protocol,
            realtime_stress_hz=self.realtime_stress_hz * max(0.05, float(self.stress_clock_scale)),
            enable_stream_ast_dispatch=is_v2 and self.enable_stream_ast_dispatch,
            enable_speculative_prefetch=is_v2 and self.enable_speculative_prefetch,
            enable_k2_double_buffer=(self.effective_k2_double_buffer() or (is_v2 and self.enable_late_bound_k2)),
            enable_sys1_jev_verify=is_v2 and self.enable_sys1_jev_verify,
            enable_sys0_midmotion_preempt=is_v2 and self.enable_sys0_midmotion_preempt,
            enable_commit_lock_barrier=is_v2 and self.enable_commit_lock_barrier,
            enable_compound_cell_prompt=is_v2 and self.enable_compound_cell_prompt,
            enable_hysteresis_vision_window=is_v2 and self.enable_hysteresis_vision_window,
            prompt_profile=self.prompt_profile if is_v2 else "off",
            effort_routing_mode=self.effort_routing_mode if is_v2 else "fixed",
            effort_late_turn_frac=float(self.effort_late_turn_frac),
            enable_prompt_cache_key=bool(self.enable_prompt_cache_key),
            preserve_reasoning_output=bool(self.preserve_reasoning_output),
            responses_dev_input=(is_v2 and bool(self.responses_dev_input)),
            cascade_fast_model=(self.cascade_fast_model if is_v2 else None),
            cascade_fast_api_protocol=self.cascade_fast_api_protocol,
            cascade_fast_timeout_s=float(self.cascade_fast_timeout_s),
            cascade_fast_effort=str(self.cascade_fast_effort),
            cascade_fast_api_base=(self.cascade_fast_api_base if is_v2 else None),
            cascade_fast_api_key=(self.cascade_fast_api_key if is_v2 else None),
            brace_lock_on_strike3=bool(self.brace_lock_on_strike3),
            brace_anomaly1_turns=int(self.brace_anomaly1_turns),
            brace_anomaly2_turns=int(self.brace_anomaly2_turns),
            brace_decay_clean_turns=int(self.brace_decay_clean_turns),
            brace_turn0_base=bool(self.brace_turn0_base),
            brace_long_horizon_lock_turn=int(self.brace_long_horizon_lock_turn),
            brace_cum_anomaly_lock=int(self.brace_cum_anomaly_lock),
            vision_window_symmetric_parity=bool(self.vision_window_symmetric_parity),
            enable_async_compaction=is_v2 and bool(self.enable_async_compaction),
            async_compaction_trigger_frac=float(self.async_compaction_trigger_frac),
            stream_fast_cancel_httpx=is_v2 and bool(self.stream_fast_cancel_httpx),
            enable_late_bound_k2=is_v2 and bool(self.enable_late_bound_k2),
            late_bound_k2_min_remaining_s=float(self.late_bound_k2_min_remaining_s),
            late_bound_k2_bind_progress_frac=float(self.late_bound_k2_bind_progress_frac),
            pinned_model=self.pinned_model,
            pinned_reasoning_effort=eff,
            allow_effort_downgrade=self.dev_proxy_only,
            max_turns_cap=self.max_turns_cap,
            images_max_cap=self.images_max_cap,
            images_low_cap=self.images_low_cap,
            dev_proxy_only=self.dev_proxy_only,
            eval_tier_tag=self.eval_tier_tag,
        )

    def to_perception_config(self) -> PerceptionConfig:
        is_v2 = self.mode == "robodive_v2"
        return PerceptionConfig(
            enforce_zero_sim_depth=True,
            allow_continuous_farfield_ibvs=False,
            enable_t3j_mask_triangulation=is_v2 and self.enable_t3j_triangulation,
            enable_episode_thing_cache=is_v2 and self.enable_episode_thing_cache,
            enable_speculative_prefetch=is_v2 and self.enable_speculative_prefetch,
            enable_active_look_from=is_v2 and self.enable_active_look_from,
            enable_pre_descend_refinement=is_v2 and self.enable_pre_descend_refine,
            enable_swan_prewarmer=is_v2 and self.enable_swan_prewarmer,
            enable_sam3_single_flight=is_v2 and (self.enable_sam3_single_flight or self.enable_swan_prewarmer),
            enable_concurrent_measure_batch=is_v2 and self.enable_concurrent_measure_batch,
        )

    def to_sys1_config(self) -> Sys1Config:
        is_v2 = self.mode == "robodive_v2"
        jev_on = is_v2 and self.enable_sys1_jev_verify
        has_klink = bool(os.environ.get("KLINK_API_KEY") or os.environ.get("ROBODIVE_SYS1_FALLBACK_KEY"))
        return Sys1Config(
            backend="jev" if jev_on else "disabled",
            fallback_backend="luna" if (jev_on and has_klink) else "disabled",
            enable_silent_finish=jev_on,
            enable_pre_action_corroboration=jev_on,
            enable_constrained_recheck=jev_on,
            enable_stall_guard=is_v2,
            enable_motion_disturbance_monitor=is_v2 and self.enable_sys1_motion_monitor,
        )

    def to_sys0_config(self) -> Sys0EngineConfig:
        is_v2 = self.mode == "robodive_v2"
        step_dt = 0.05 if self.benchmark == "liberopro2" else 0.04
        stress_hz = (
            self.realtime_stress_hz * max(0.05, float(self.stress_clock_scale))
            if self.clock_mode == "realtime_hold_still_20hz"
            else None
        )
        return Sys0EngineConfig(
            enable_midmotion_preempt=is_v2 and self.enable_sys0_midmotion_preempt,
            enable_commit_lock_barrier=is_v2 and self.enable_commit_lock_barrier,
            enable_soft_breakaway_lift=is_v2 and self.enable_soft_breakaway_lift,
            enable_bimanual_k4_alignment=is_v2 and self.enable_bimanual_k4_alignment,
            enable_dual_arm_fault_isolation=is_v2 and self.enable_dual_arm_fault_isolation,
            step_dt_s=step_dt,
            realtime_hold_still_hz=stress_hz,
        )

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "mode": self.mode,
            "clock_mode": self.clock_mode,
            "api_protocol": self.api_protocol,
            "reasoning_effort": self.effective_reasoning_effort(),
            "max_turns_cap": self.max_turns_cap,
            "images_max_cap": self.images_max_cap,
            "stress_clock_scale": self.stress_clock_scale,
            "stress_max_steps": self.stress_max_steps,
            "dev_proxy_only": self.dev_proxy_only,
            "eval_tier_tag": self.eval_tier_tag,
            "switches": {
                "stream_ast_dispatch": self.enable_stream_ast_dispatch,
                "speculative_prefetch": self.enable_speculative_prefetch,
                "k2_double_buffer": self.effective_k2_double_buffer(),
                "commit_lock_barrier": self.enable_commit_lock_barrier,
                "compound_cell_prompt": self.enable_compound_cell_prompt,
                "hysteresis_vision_window": self.enable_hysteresis_vision_window,
                "prompt_profile": self.prompt_profile if self.mode == "robodive_v2" else "off",
                "effort_routing_mode": self.effort_routing_mode if self.mode == "robodive_v2" else "fixed",
                "effort_late_turn_frac": float(self.effort_late_turn_frac),
                "checkpoint_mask_tracker": bool(
                    self.enable_checkpoint_mask_tracker
                    and self.mode == "robodive_v2"
                    and bool(self.checkpoint_tracker_url)
                ),
                "carry_receptacle_tracking": bool(
                    self.enable_carry_receptacle_tracking
                    and self.enable_checkpoint_mask_tracker
                    and self.mode == "robodive_v2"
                    and bool(self.checkpoint_tracker_url)
                ),
                "pre_open_chase": bool(
                    self.enable_carry_receptacle_tracking
                    and self.enable_checkpoint_mask_tracker
                    and self.mode == "robodive_v2"
                    and bool(self.checkpoint_tracker_url)
                ),
                "prompt_cache_key": bool(self.enable_prompt_cache_key),
                "preserve_reasoning_output": bool(self.preserve_reasoning_output),
                "responses_dev_input": bool(self.mode == "robodive_v2" and self.responses_dev_input),
                "sys1_jev_verify": self.enable_sys1_jev_verify,
                "sys1_motion_monitor": self.enable_sys1_motion_monitor,
                "t3j_triangulation": self.enable_t3j_triangulation,
                "episode_thing_cache": self.enable_episode_thing_cache,
                "active_look_from": self.enable_active_look_from,
                "pre_descend_refine": self.enable_pre_descend_refine,
                "sys0_midmotion_preempt": self.enable_sys0_midmotion_preempt,
                "bimanual_k4_alignment": self.enable_bimanual_k4_alignment,
                "robodojo_two_hands": self.effective_robodojo_two_hands(),
                "robodojo_motion_profile": (self.robodojo_motion_profile if self.mode == "robodive_v2" else None),
                "w12_preset": self.w12_preset,
                "cascade_fast_model": (self.cascade_fast_model if self.mode == "robodive_v2" else None),
                "async_compaction": bool(self.mode == "robodive_v2" and self.enable_async_compaction),
                "late_bound_k2": bool(self.mode == "robodive_v2" and self.enable_late_bound_k2),
                "swan_prewarmer": bool(self.mode == "robodive_v2" and self.enable_swan_prewarmer),
                "sam3_single_flight": bool(self.mode == "robodive_v2" and (self.enable_sam3_single_flight or self.enable_swan_prewarmer)),
                "async_sys1": bool(self.mode == "robodive_v2" and self.enable_async_sys1),
                "chunked_bridge": bool(self.mode == "robodive_v2" and self.enable_chunked_bridge),
                "chunk_k_empty": int(self.chunk_k_empty) if (self.mode == "robodive_v2" and self.enable_chunked_bridge) else 1,
                "chunk_k_carry": int(self.chunk_k_carry) if (self.mode == "robodive_v2" and self.enable_chunked_bridge) else 1,
                "auto_insert": bool(self.mode == "robodive_v2" and self.enable_auto_insert),
                "bimanual_fuse": bool(self.mode == "robodive_v2" and self.enable_bimanual_fuse),
            },
        }


# ---------------------------------------------------------------------------
# Protocol Bridges (`perception`, `sys1`, `sys0` <-> `duplex`)
# ---------------------------------------------------------------------------
class PerceptionToDuplexBridge:
    """Adapts `RoboDivePerceptionFacade` to `Sys1PerceptionProtocol` cleanly.

    Supports late binding (`bind_dispatch`) to HexaShell's live `session.dispatch` after
    `session.open(...)` so mid-stream SAM 3 prefetch executes real `find`/`measure` calls
    and caches exact HexaShell `Mask`/`Thing` objects with honest saved-latency accounting.
    """

    def __init__(self, facade: RoboDivePerceptionFacade, *, default_cam: str = "head") -> None:
        self.facade = facade
        self.default_cam = str(default_cam or "head")
        self._dispatch_bound = False

    def bind_dispatch(self, raw_dispatch: Callable[[str, tuple, dict], Any], dispatch_lock: Any) -> None:
        """Bind live HexaShell `session.dispatch` for real mid-stream SAM 3 prefetch."""
        if self._dispatch_bound:
            return
        # Only override default worker if caller did not inject a custom test worker
        if self.facade.prefetcher._worker_fn == self.facade._default_prefetch_worker and self.facade.scene is None:
            def _live_prefetch_worker(req: PercPrefetchRequest) -> Tuple[Any, float]:
                t0 = time.monotonic()
                with dispatch_lock:
                    if req.op_kind == "find":
                        pt = decode_point_query(req.query)
                        if pt is not None:
                            val = raw_dispatch("find", (pt[0],), {"at": pt[1]})
                        else:
                            val = raw_dispatch("find", (req.cam, req.query), {})
                    elif req.op_kind == "measure":
                        pt = decode_point_query(req.query)
                        if pt is not None:
                            val = raw_dispatch("measure", (pt,), {})
                        else:
                            val = raw_dispatch("measure", (req.query,), {})
                    else:
                        val = None
                return (val, max(0.0, time.monotonic() - t0))

            self.facade.prefetcher._worker_fn = _live_prefetch_worker
            self._dispatch_bound = True

    def prefetch_perception(self, req: DuplexPrefetchRequest) -> Future[DuplexPrefetchResult]:
        t0 = time.monotonic()
        perc_req = PercPrefetchRequest(
            req_id=req.request_id,
            query=req.query,
            op_kind=req.op_kind,
            frame_id=req.frame_id,
            mono_ts=req.mono_ts,
            cam=req.cam or self.default_cam,
        )
        accepted = self.facade.prefetch_perception(perc_req)
        fut: Future[DuplexPrefetchResult] = Future()
        fut.set_result(
            DuplexPrefetchResult(
                request_id=req.request_id,
                query=req.query,
                op_kind=req.op_kind,
                frame_id=req.frame_id,
                mono_ts=req.mono_ts,
                ok=bool(accepted),
                latency_s=max(0.0, time.monotonic() - t0),
                provenance="pure_rgb_triangulation",
            )
        )
        return fut

    def consume_prefetched(
        self,
        query: str,
        *,
        op_kind: Literal["find", "measure"],
        cam: Optional[str] = None,
        min_frame_id: int = 0,
    ) -> Optional[DuplexPrefetchResult]:
        t0 = time.monotonic()
        raw_val = self.facade.consume_prefetched(
            query,
            min_frame_id=min_frame_id,
            op_kind=op_kind,
            cam=cam or self.default_cam,
            timeout_s=2.0,
        )
        if raw_val is None:
            return None
        wait_s = max(0.0, time.monotonic() - t0)
        if self._dispatch_bound and isinstance(raw_val, tuple) and len(raw_val) == 2 and isinstance(raw_val[1], float):
            val, worker_s = raw_val
            saved_s = max(0.0, worker_s - wait_s)
        else:
            val = raw_val
            saved_s = wait_s
        return DuplexPrefetchResult(
            request_id=f"hit_{op_kind}_{query}",
            query=query,
            op_kind=op_kind,
            frame_id=max(min_frame_id, 1),
            mono_ts=time.monotonic(),
            ok=True,
            value=val,
            latency_s=saved_s,
            provenance="pure_rgb_triangulation",
        )

    def invalidate_before(self, frame_id: int) -> None:
        self.facade.on_motion_or_disturbance(int(frame_id))


class Sys1VerifierToDuplexBridge:
    """Adapts `AsyncSys1Verifier` to `Sys1VerifierProtocol` (asymmetric authority, zero hard veto)."""

    def __init__(self, verifier: AsyncSys1Verifier) -> None:
        self.verifier = verifier

    @staticmethod
    def _convert_verdict(v: Sys1JevVerdict) -> DuplexJevVerdict:
        status_map = {
            "pass": "pass",
            "abstained": "abstained",
            "diverge": "diverge",
            "timeout": "timeout",
            "invalid": "invalid",
            "loop_blocked": "loop_blocked",
        }
        dir_map = {
            "silent_finish": "silent_finish",
            "continue": "continue",
            "constrained_recheck": "constrained_recheck",
            "loop_blocked": "loop_blocked",
        }
        return DuplexJevVerdict(
            status=status_map.get(v.status, "abstained"),  # type: ignore[arg-type]
            directive=dir_map.get(v.directive, "continue"),  # type: ignore[arg-type]
            confidence=float(v.confidence),
            generation=int(v.generation),
            frame_id=int(v.frame_id),
            latency_s=float(v.latency_s),
            silent_finish=bool(v.silent_finish),
            restricted_recheck_candidates=tuple(str(c) for c in v.restricted_recheck_candidates),
            reason=str(v.reason or ""),
        )

    def verify_subgoal_async(self, req: DuplexSubgoalVerifyRequest) -> Future[DuplexJevVerdict]:
        after_env = (
            Sys1FrameEnvelope(
                frame_id=req.frame_id,
                mono_ts=req.mono_ts,
                sim_step=req.step_id,
                turn_id=req.turn_id,
                generation=req.generation,
                rgb_by_cam=req.rgb_by_cam,
            )
            if req.rgb_by_cam
            else None
        )
        sys1_req = Sys1SubgoalVerifyRequest(
            req_id=f"sg_{req.turn_id}_{req.step_id}_{req.frame_id}",
            turn_id=req.turn_id,
            step_id=str(req.step_id),
            generation=req.generation,
            frame_id=req.frame_id,
            mono_ts=req.mono_ts,
            subgoal=req.subgoal_desc,
            after_frame=after_env,
            budget_s=req.budget_s,
        )
        inner_fut = self.verifier.verify_subgoal_async(sys1_req)
        out_fut: Future[DuplexJevVerdict] = Future()

        def _done(f: Future[Sys1JevVerdict]) -> None:
            try:
                out_fut.set_result(self._convert_verdict(f.result()))
            except Exception as exc:
                out_fut.set_result(
                    DuplexJevVerdict(
                        status="invalid",
                        directive="continue",
                        confidence=0.0,
                        generation=req.generation,
                        frame_id=req.frame_id,
                        reason=f"bridge_error:{type(exc).__name__}",
                    )
                )

        inner_fut.add_done_callback(_done)
        return out_fut

    def corroborate_plan_batch(self, req: DuplexBatchCorroborateRequest) -> Future[DuplexJevVerdict]:
        targets = tuple(
            TargetPlanItem(
                target_id=str(t.get("target_id") or f"t_{i}"),
                label=str(t.get("label") or f"target_{i}"),
                cam=str(t.get("cam") or "head"),
                pixel_uv=tuple(t.get("uv") or t.get("pixel_uv") or (0.0, 0.0)),  # type: ignore[arg-type]
                world_xyz=tuple(t["xyz"]) if t.get("xyz") is not None else None,  # type: ignore[arg-type]
            )
            for i, t in enumerate(req.plan_targets)
        )
        frame_env = Sys1FrameEnvelope(
            frame_id=req.frame_id,
            mono_ts=req.mono_ts,
            sim_step=0,
            turn_id=req.turn_id,
            generation=req.generation,
            rgb_by_cam=req.rgb_by_cam,
        )
        sys1_req = Sys1BatchCorroborateRequest(
            req_id=f"batch_{req.turn_id}_{req.frame_id}",
            turn_id=req.turn_id,
            generation=req.generation,
            frame=frame_env,
            targets=targets,
            budget_s=req.budget_s,
        )
        inner_fut = self.verifier.corroborate_plan_batch_async(sys1_req)
        out_fut: Future[DuplexJevVerdict] = Future()

        def _done(f: Future[Sys1JevVerdict]) -> None:
            try:
                out_fut.set_result(self._convert_verdict(f.result()))
            except Exception as exc:
                out_fut.set_result(
                    DuplexJevVerdict(
                        status="invalid",
                        directive="continue",
                        confidence=0.0,
                        generation=req.generation,
                        frame_id=req.frame_id,
                        reason=f"bridge_error:{type(exc).__name__}",
                    )
                )

        inner_fut.add_done_callback(_done)
        return out_fut


class Sys0ToDuplexBridge:
    """Adapts `Sys0ControlEngine` to `Sys0MotionProtocol` with fail-closed provenance guards."""

    def __init__(self, engine: Sys0ControlEngine) -> None:
        self.engine = engine

    def dry_run_cell(
        self,
        cell_ops: Sequence[Mapping[str, Any]],
        predicted_start_fk: Mapping[str, Any],
        rgb_scene_geom: Mapping[str, Any],
    ) -> DuplexDryRunReport:
        if isinstance(rgb_scene_geom, PureRGBCollisionScene):
            assert_pure_rgb_collision_scene(rgb_scene_geom)
            scene = rgb_scene_geom
        else:
            prov = validate_provenance(str(rgb_scene_geom.get("provenance", "pure_rgb_fk")))
            scene = PureRGBCollisionScene(
                table_z_m=float(rgb_scene_geom.get("table_z_m", 0.0)),
                table_provenance=prov,  # type: ignore[arg-type]
            )

        ops: List[MotionOp] = []
        default_arm = next(iter(self.engine.kin_by_arm.keys()), "single")
        for idx, raw in enumerate(cell_ops):
            if isinstance(raw, MotionOp):
                ops.append(raw)
                continue
            xyz = raw.get("xyz")
            by = raw.get("by")
            if xyz is None and by is None:
                continue
            ops.append(
                MotionOp(
                    op_kind=str(raw.get("op_kind") or "goto"),  # type: ignore[arg-type]
                    arm=str(raw.get("arm") or default_arm),
                    xyz=tuple(float(v) for v in xyz[:3]) if xyz is not None else None,
                    by=tuple(float(v) for v in by[:3]) if by is not None else None,
                    contact=bool(raw.get("contact", False)),
                    gentle=bool(raw.get("gentle", False)),
                    op_id=f"dry_{idx}",
                )
            )

        if not ops:
            # Wave-7b Bug 1 fail-closed fix (#379): NEVER auto-pass unparseable or empty K=2 ops!
            return DuplexDryRunReport(
                ok=False,
                failed_op_idx=0,
                reason_code="unparseable_k2_ops",
                reason="K=2 standby contained no statically verifiable xyz/by motion ops for dry_run_cell",
                est_duration_s=0.0,
                predicted_end_fk=dict(predicted_start_fk),
                provenance="pure_rgb_fk",
            )

        rep = self.engine.dry_run_cell(ops, rgb_scene_geom=scene)
        end_fk = dict(predicted_start_fk)
        if rep.predicted_end_fk:
            end_fk["at"] = tuple(float(v) for v in rep.predicted_end_fk[:3])
        return DuplexDryRunReport(
            ok=bool(rep.ok),
            failed_op_idx=rep.failed_op_idx,
            reason_code=str(rep.reason_code or ""),
            reason=str(rep.reason or ""),
            est_duration_s=float(rep.est_duration_s),
            predicted_end_fk=end_fk,
            provenance="pure_rgb_fk",
        )

    def request_preempt(self, event: DisturbanceEvent) -> DuplexPreemptReceipt:
        rec = self.engine.request_preempt(event)
        actual_fk: Dict[str, Any] = {}
        if rec.actual_fk:
            actual_fk["at"] = tuple(float(v) for v in rec.actual_fk[:3])
        return DuplexPreemptReceipt(
            accepted=bool(rec.accepted),
            action_taken=rec.action_taken,  # type: ignore[arg-type]
            deferred_commit_lock=bool(rec.deferred_commit_lock),
            preempt_latency_ms=float(rec.preempt_latency_ms),
            actual_fk=actual_fk,
            fresh_frame_id=int(rec.fresh_frame_id),
            residual_goal=rec.residual_goal,
            reason=str(rec.reason or ""),
            episode_uid=str(getattr(rec, "episode_uid", "") or ""),
            arm=str(getattr(rec, "arm", "") or event.arm or ""),
            grasp_rev=int(getattr(rec, "grasp_rev", -1)),
            anchor_id=str(getattr(rec, "anchor_id", "") or event.anchor_id or ""),
            goal_rev=int(getattr(rec, "goal_rev", -1)),
            obs_step=int(getattr(rec, "obs_step", -1)),
            generation=int(event.generation),
        )


# ---------------------------------------------------------------------------
# Unified RoboDive v2 Runtime Assembly
# ---------------------------------------------------------------------------
class RoboDiveV2Runtime:
    """Assembles `duplex + sys1 + perception + sys0` cleanly over any HexaShell Session."""

    def __init__(
        self,
        config: IntegratedConfig,
        *,
        scene: Any = None,
        sys0_engine: Optional[Sys0ControlEngine] = None,
        jev_transport_fn: Optional[Any] = None,
        prefetch_worker_fn: Optional[Callable[[PercPrefetchRequest], Any]] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.config = config
        self.duplex_cfg = config.to_duplex_config()
        self.perc_cfg = config.to_perception_config()
        self.sys1_cfg = config.to_sys1_config()
        self.sys0_cfg = config.to_sys0_config()

        self.perception = RoboDivePerceptionFacade(
            scene=scene,
            config=self.perc_cfg,
            prefetch_worker_fn=prefetch_worker_fn,
        )
        self.sys1_verifier = AsyncSys1Verifier(self.sys1_cfg, transport_fn=jev_transport_fn)
        self.motion_monitor = PureRGBMotionMonitor()

        if sys0_engine is not None:
            self.sys0_engine = sys0_engine
        else:
            self.sys0_engine = self._build_default_sys0(config, self.sys0_cfg)

        default_cam = "agentview" if config.benchmark == "liberopro2" else "head"
        self.perc_bridge = PerceptionToDuplexBridge(self.perception, default_cam=default_cam)
        self.verifier_bridge = Sys1VerifierToDuplexBridge(self.sys1_verifier)
        self.sys0_bridge = Sys0ToDuplexBridge(self.sys0_engine)

        self._last_live_receipt: Optional[DuplexPreemptReceipt] = None
        self._active_poll_obs_step: int = -1
        # Wave-9 Codex #2 P0-2: per-arm pending receipt map keyed by arm so dual-arm receipts
        # never cross-bleed and carry full immutable provenance `(episode_uid, arm, grasp_rev, anchor_id, goal_rev, obs_step, generation)`.
        self._pending_pre_commit_receipts: Dict[str, Tuple[DuplexPreemptReceipt, float]] = {}
        if config.mode == "robodive_v2" and (
            config.enable_checkpoint_mask_tracker or config.enable_carry_receptacle_tracking
        ):
            if not config.checkpoint_tracker_url:
                raise ValueError(
                    "Inconsistent tracker configuration: --enable-checkpoint-tracker / "
                    "--enable-carry-receptacle-tracking require --checkpoint-tracker-url"
                )
        self._ckpt_tracker: Any = None
        if config.mode == "robodive_v2" and config.enable_checkpoint_mask_tracker and config.checkpoint_tracker_url:
            from .sys1.checkpoint_tracker import Sam3TrackerHTTPClient

            self._ckpt_tracker = Sam3TrackerHTTPClient(
                base_url=str(config.checkpoint_tracker_url),
                timeout_s=1.50,
            )
        if config.mode == "robodive_v2" and config.enable_async_sys1 and jev_transport_fn is None and not config.enable_sys1_jev_verify:
            from .sys1.live_hook import build_gateway_async_sys1_verifier

            gw_verifier = build_gateway_async_sys1_verifier(force_enable=True)
            if gw_verifier is not None:
                self.sys1_verifier = gw_verifier
                self.verifier_bridge = Sys1VerifierToDuplexBridge(self.sys1_verifier)
        self.live_sys1_hook = LiveSimSys1Hook(
            self.motion_monitor,
            self.perception,
            sys1_verifier=self.sys1_verifier,
            on_preempt=self._on_live_preempt,
            benchmark=config.benchmark,
            enable_motion_monitor=(config.mode == "robodive_v2" and config.enable_sys1_motion_monitor),
            checkpoint_tracker=self._ckpt_tracker,
            enable_checkpoint_mask_tracker=(config.mode == "robodive_v2" and config.enable_checkpoint_mask_tracker),
            enable_carry_receptacle_tracking=(config.mode == "robodive_v2" and config.enable_carry_receptacle_tracking),
        )
        if config.mode != "robodive_v2":
            self.live_sys1_hook._async_sys1_enabled = False
        elif config.enable_async_sys1:
            self.live_sys1_hook._async_sys1_enabled = True

        self.live_sys0_hook = Sys0LiveMotionHook(
            self.sys0_engine,
            config=LiveMotionHookConfig(
                benchmark=config.benchmark,
                enable_segmented_preempt=False,
                enable_pre_commit_gate=(config.mode == "robodive_v2" and config.enable_sys0_midmotion_preempt),
                enable_pre_commit_chase=(config.mode == "robodive_v2" and config.enable_sys0_midmotion_preempt),
                enable_pre_open_chase=(
                    config.mode == "robodive_v2"
                    and config.enable_checkpoint_mask_tracker
                    and config.enable_carry_receptacle_tracking
                ),
                enable_d17_grasp_backoff=(
                    config.mode == "robodive_v2"
                    and config.enable_sys0_midmotion_preempt
                    and config.benchmark != "robodojo"
                ),
                enable_bimanual_k4_recovery=(config.mode == "robodive_v2" and config.enable_bimanual_k4_alignment),
            ),
            on_rgb_frame_cb=self._on_sys0_rgb_frame,
            is_commit_locked_fn=lambda: self.runner.safety.is_commit_locked,
            consume_pending_receipt_fn=self._consume_pending_live_receipt,
            is_tracking_armed_fn=self.live_sys1_hook.has_active_track,
            get_frame_id_fn=lambda: self.runner.current_frame_seq,
            get_active_anchor_fn=self._get_active_anchor_id,
            get_sim_step_fn=self._get_live_sim_step,
            # ER-4 (#246): disable ReleaseFloorGuard by default so elevated receptacles
            # (drawers, stands, racks >18cm above tabletop cache) are never falsely blocked!
            get_support_surface_z_fn=None,
            # Wave-7 zero-static-tax dynamic hot-swap: 0 segments on static episodes,
            # automatic 1-midpoint poll + altitude-hold air realign ONLY when Sys1 flags
            # non-stationary target motion or Smith-predictor lag_steps > 0!
            is_dynamic_motion_detected_fn=self.live_sys1_hook.is_scene_nonstationary,
        )
        # Wave-10 Codex #4 P0-C: wire immutable capture-time 7-tuple binding provider into Sys1 live hook
        if hasattr(self.live_sys1_hook, "set_binding_provider"):
            self.live_sys1_hook.set_binding_provider(self.live_sys0_hook.get_binding_tuple)

        self._last_tracked_anchor_by_arm: Dict[str, Tuple[str, int, int]] = {}
        if config.mode == "robodive_v2" and hasattr(self.live_sys0_hook, "configure_wave12"):
            self.live_sys0_hook.configure_wave12(
                motion_profile=config.robodojo_motion_profile or "v2",
                enable_auto_insert=bool(config.enable_auto_insert),
                enable_pre_descend=bool(config.enable_pre_descend_refine),
                enable_bimanual_fuse=bool(config.enable_bimanual_fuse),
            )
        self.runner = DuplexEpisodeRunner(
            self.duplex_cfg,
            sys1_perception=self.perc_bridge,
            sys1_verifier=self.verifier_bridge,
            sys0_motion=self.sys0_bridge,
            live_sys1_hook=self.live_sys1_hook,
            live_sys0_hook=(self.live_sys0_hook if config.mode == "robodive_v2" else None),
            clock=clock,
        )

    def _get_live_sim_step(self) -> int:
        """Return authoritative live simulator step (`active_session.step`, updated during live mid-motion polls)."""
        raw_step = getattr(self.runner.active_session, "step", None)
        cur = int(raw_step) if isinstance(raw_step, int) and raw_step >= 0 else 0
        if self._active_poll_obs_step >= 0:
            cur = max(cur, int(self._active_poll_obs_step))
        return cur

    def _get_active_anchor_id(self, arm: str = "single") -> str:
        """Resolve the currently active pure-RGB tracked target/receptacle anchor_id for provenance binding."""
        arm_k = str(arm or "single").strip().lower()
        ckpt_meta = getattr(self.live_sys1_hook, "_ckpt_track_meta", None)
        if isinstance(ckpt_meta, Mapping):
            aid = str(ckpt_meta.get("anchor_id") or "").strip()
            if aid:
                return aid
        tgt = getattr(self.motion_monitor, "_target", None)
        if tgt is not None:
            aid = str(getattr(tgt, "anchor_id", "") or "").strip()
            if aid:
                return aid
        # Wave-11 Codex #5 P0-C (#764-4): preserve last tracked anchor across short (<8cm) loaded
        # pre-open descent moves ONLY while `(grasp_rev, goal_rev)` remain unchanged!
        saved = self._last_tracked_anchor_by_arm.get(arm_k)
        if saved is not None:
            s_aid, s_grev, s_golev = saved
            cur_grev = int(getattr(self.live_sys0_hook, "_grasp_rev_by_arm", {}).get(arm_k, 0))
            cur_golev = int(getattr(self.live_sys0_hook, "_goal_rev_by_arm", {}).get(arm_k, 0))
            if s_aid and cur_grev == s_grev and cur_golev == s_golev:
                return s_aid
        return ""

    def _validate_preempt_provenance(
        self,
        *,
        episode_uid: str,
        arm: str,
        grasp_rev: int,
        anchor_id: Optional[str],
        goal_rev: int,
        obs_step: int,
        generation: int,
    ) -> Tuple[bool, str]:
        """Wave-11 Codex #5 P0-C: fail-closed provenance check BEFORE any Sys0 target/generation mutation."""
        if not str(episode_uid or "").strip():
            return False, "empty_episode_uid"
        arm_k = str(arm or "").strip().lower()
        if not arm_k:
            return False, "empty_arm"
        anc = str(anchor_id or "").strip()
        if not anc:
            return False, "empty_anchor_id"
        if int(grasp_rev) < 0 or int(goal_rev) < 0 or int(obs_step) < 0 or int(generation) < 0:
            return False, "negative_provenance_field"
        cur_gen = int(self.runner.safety.generation)
        if int(generation) > cur_gen:
            return False, f"future_generation({int(generation)}>{cur_gen})"
        raw_step = getattr(self.runner.active_session, "step", None)
        cur_sim_step = int(raw_step) if isinstance(raw_step, int) and raw_step >= 0 else -1
        if self._active_poll_obs_step >= 0:
            cur_sim_step = max(cur_sim_step, int(self._active_poll_obs_step))
        if cur_sim_step >= 0:
            if int(obs_step) > cur_sim_step:
                return False, f"future_obs_step({int(obs_step)}>{cur_sim_step})"
            max_age = int(getattr(getattr(self.live_sys0_hook, "cfg", None), "max_receipt_age_steps", 32) or 32)
            if (cur_sim_step - int(obs_step)) > max_age:
                return False, f"stale_obs_step({int(obs_step)}<<{cur_sim_step})"
        cur_ep_uid, cur_arm, cur_grasp_rev, cur_anchor, cur_goal_rev, _ = self.live_sys0_hook.get_binding_tuple(
            arm_k, cur_sim_step if cur_sim_step >= 0 else int(obs_step)
        )
        if str(episode_uid) != str(cur_ep_uid):
            return False, "episode_uid_mismatch"
        if arm_k != str(cur_arm):
            return False, "arm_mismatch"
        if int(grasp_rev) != int(cur_grasp_rev):
            return False, f"grasp_rev_mismatch({int(grasp_rev)}!={int(cur_grasp_rev)})"
        if int(goal_rev) != int(cur_goal_rev):
            return False, f"goal_rev_mismatch({int(goal_rev)}!={int(cur_goal_rev)})"
        active_anc = str(cur_anchor or self._get_active_anchor_id(arm_k) or "").strip()
        if active_anc and anc != active_anc:
            return False, f"anchor_mismatch({anc}!={active_anc})"
        return True, "ok"

    def _stamp_receipt_provenance(
        self,
        receipt: DuplexPreemptReceipt,
        *,
        arm: str,
        anchor_id: Optional[str],
        obs_step: int,
        generation: int,
        capture_binding: Optional[Tuple[Any, ...]] = None,
    ) -> DuplexPreemptReceipt:
        """Bind full immutable provenance `(episode_uid, arm, grasp_rev, anchor_id, goal_rev, obs_step, generation)`."""
        if isinstance(capture_binding, (tuple, list)) and len(capture_binding) >= 7:
            ep_uid = str(capture_binding[0] or "")
            b_arm = str(capture_binding[1] or arm or "single")
            b_grasp_rev = int(capture_binding[2])
            b_anchor = str(capture_binding[3] or "")
            b_goal_rev = int(capture_binding[4])
            b_obs_step = int(capture_binding[5])
            eff_gen = int(capture_binding[6])
        else:
            ep_uid, b_arm, b_grasp_rev, b_anchor, b_goal_rev, b_obs_step = self.live_sys0_hook.get_binding_tuple(
                arm, obs_step
            )
            eff_gen = int(generation)
        eff_anchor = str(anchor_id or b_anchor or receipt.anchor_id or "").strip()
        return dc_replace(
            receipt,
            episode_uid=ep_uid,
            arm=b_arm,
            grasp_rev=int(b_grasp_rev),
            anchor_id=eff_anchor,
            goal_rev=int(b_goal_rev),
            obs_step=int(b_obs_step),
            generation=eff_gen,
        )

    def _consume_pending_live_receipt(self, arm: Optional[str] = None) -> Optional[DuplexPreemptReceipt]:
        """Pop any fresh post-goto `PreemptReceipt` strictly bound to `(episode_uid, arm, grasp_rev, anchor_id, goal_rev, obs_step)`."""
        if not self._pending_pre_commit_receipts:
            return None
        has_live_track = bool(self.live_sys1_hook.has_active_track())
        if not has_live_track and not self._last_tracked_anchor_by_arm:
            self._pending_pre_commit_receipts.clear()
            return None
        if arm is not None:
            req_arm = str(arm).strip().lower()
            item = self._pending_pre_commit_receipts.pop(req_arm, None)
        elif "single" in self._pending_pre_commit_receipts:
            req_arm = "single"
            item = self._pending_pre_commit_receipts.pop("single", None)
        elif len(self._pending_pre_commit_receipts) == 1:
            req_arm, item = self._pending_pre_commit_receipts.popitem()
        else:
            # Ambiguous multi-arm pending map without explicit `arm` -> fail closed!
            self._pending_pre_commit_receipts.clear()
            return None
        if item is None:
            return None
        rec, ts = item
        if (time.monotonic() - ts) > 5.0:
            return None
        # Wave-9 Codex #2 P0-2 fail-closed provenance validation: NEVER accept missing/empty or mismatched bindings!
        if (
            not rec.episode_uid
            or not rec.arm
            or rec.grasp_rev < 0
            or rec.goal_rev < 0
            or not rec.anchor_id
            or rec.obs_step < 0
        ):
            return None
        if arm is not None and rec.arm != req_arm:
            return None
        cur_step_raw = getattr(self.runner.active_session, "step", None)
        cur_sim_step = int(cur_step_raw) if isinstance(cur_step_raw, int) else -1
        ep_uid, b_arm, b_grasp_rev, b_anchor, b_goal_rev, _ = self.live_sys0_hook.get_binding_tuple(
            rec.arm, cur_sim_step
        )
        if rec.episode_uid != ep_uid or rec.arm != b_arm:
            return None
        if rec.grasp_rev != b_grasp_rev or rec.goal_rev != b_goal_rev:
            return None
        if cur_sim_step >= 0 and rec.obs_step > cur_sim_step:
            return None
        cur_anchor = str(b_anchor or self._get_active_anchor_id(rec.arm) or "").strip()
        if not cur_anchor or rec.anchor_id != cur_anchor:
            return None
        # Wave-9e Codex #3 P0-2: decouple receipt validity from K=2 standby generation bumps!
        # Receipt provenance is strictly bound by `(episode_uid, arm, grasp_rev, anchor_id, goal_rev, obs_step)`.
        # Only reject negative or future generations; never discard a fresh receipt because K=2 standby bumped generation!
        if rec.generation < 0 or rec.generation > self.runner.safety.generation:
            return None
        return rec

    def _sync_sys0_post_goto_tcp(self, arm: str) -> None:
        """Sync `Sys0ControlEngine` target/actual TCP to live FK after a non-segmented `goto` finishes."""
        if arm not in self.sys0_engine.dual_arm.channels:
            return
        host = getattr(self.runner.active_session, "host", None)
        if host is None:
            return
        tcp_xyz: Optional[Tuple[float, float, float]] = None
        try:
            if hasattr(host, "_tcp") and callable(host._tcp):
                t = host._tcp()
                tcp_xyz = (float(t[0, 3]), float(t[1, 3]), float(t[2, 3]))
            elif hasattr(host, "snap") and getattr(host.snap, "arms", None):
                arm_r = host.snap.arms.get(arm) or next(iter(host.snap.arms.values()))
                fl = arm_r.flange
                tcp_xyz = (float(fl[0, 3]), float(fl[1, 3]), float(fl[2, 3]))
        except Exception:
            return
        if tcp_xyz is None:
            return
        ch = self.sys0_engine.dual_arm.channels[arm]
        prev_rpy = ch.actual_tcp[3:6] if len(ch.actual_tcp) >= 6 else (0.0, 0.0, 0.0)
        pose6 = (tcp_xyz[0], tcp_xyz[1], tcp_xyz[2], float(prev_rpy[0]), float(prev_rpy[1]), float(prev_rpy[2]))
        ch.actual_tcp = pose6
        ch.shared_state.hot_swap(pose6, phase_name="live_post_goto", respect_commit_lock=False)

    def _on_live_preempt(self, preempt_sig: Any) -> Optional[DuplexPreemptReceipt]:
        """Bridge live pure-RGB `PreemptSignal` from `LiveSimSys1Hook` into Duplex/Sys0."""
        # Preserve commanded TCP Z hover clearance & filter monocular plane_z vs center_z vertical offset:
        # PureRGBMotionMonitor intersects rays with a constant horizontal plane `z = plane_z`, so
        # for `target_moved` only the horizontal `(dx, dy)` shift is observed; zeroing `dz` avoids
        # both false preempts on static tall objects (`top_z - center_z >= 2.5cm`) and Z-slamming.
        raw_delta = preempt_sig.delta_xyz_m
        eff_delta = raw_delta
        eff_disp = float(preempt_sig.displacement_m)
        eff_new_target = preempt_sig.new_target_xyz
        if preempt_sig.kind == "target_moved" and raw_delta is not None and len(raw_delta) >= 2:
            dx, dy = float(raw_delta[0]), float(raw_delta[1])
            planar_disp = math.hypot(dx, dy)
            if planar_disp < 0.025:
                rec = DuplexPreemptReceipt(
                    accepted=False,
                    action_taken="ignored",
                    deferred_commit_lock=False,
                    preempt_latency_ms=0.0,
                    reason=f"planar_disp_below_threshold:{planar_disp:.4f}m",
                )
                self._last_live_receipt = rec
                return rec
            eff_delta = (dx, dy, 0.0)
            eff_disp = planar_disp
            eff_new_target = None

        # When invoked outside active segmented motion (`not in_motion`), sync Sys0 target TCP
        # to the arm's live FK (ordinary non-segmented gotos already sync in `Sys0LiveMotionHook` b416674).
        arm_str = str(preempt_sig.arm or "single")
        in_motion = bool(self.runner.tracker.is_in_motion)
        if not in_motion:
            self._sync_sys0_post_goto_tcp(arm_str)

        raw_step = getattr(self.runner.active_session, "step", None)
        sess_step = int(raw_step) if isinstance(raw_step, int) and raw_step >= 0 else -1
        sig_step_raw = getattr(preempt_sig, "sim_step", None)
        sig_step = int(sig_step_raw) if isinstance(sig_step_raw, int) and sig_step_raw >= 0 else -1
        poll_step = int(self._active_poll_obs_step)
        # Wave-9e Codex #3 P0-2: use exact observation-time step (poll_step -> sig_step -> sess_step)
        # instead of max(...) so older observations cannot appear current!
        if poll_step >= 0:
            obs_step = poll_step
        elif sig_step >= 0:
            obs_step = sig_step
        elif sess_step >= 0:
            obs_step = sess_step
        else:
            obs_step = 0
        cap_binding = getattr(preempt_sig, "capture_binding", None)
        has_populated_cap = isinstance(cap_binding, (tuple, list)) and len(cap_binding) >= 7 and bool(str(cap_binding[0] or "").strip())
        if has_populated_cap:
            ep_uid = str(cap_binding[0] or "")
            b_arm = str(cap_binding[1] or arm_str or "single")
            b_grasp_rev = int(cap_binding[2])
            b_anchor = str(cap_binding[3] or "")
            b_goal_rev = int(cap_binding[4])
            b_obs_step = int(cap_binding[5])
            obs_gen = int(cap_binding[6])
        else:
            ep_uid, b_arm, b_grasp_rev, b_anchor, b_goal_rev, b_obs_step = self.live_sys0_hook.get_binding_tuple(
                arm_str, obs_step
            )
            obs_gen = int(getattr(preempt_sig, "generation", self.runner.safety.generation))
        eff_anchor = str(preempt_sig.anchor_id or b_anchor or "").strip() or None
        prov_ok, prov_why = self._validate_preempt_provenance(
            episode_uid=ep_uid,
            arm=b_arm,
            grasp_rev=int(b_grasp_rev),
            anchor_id=eff_anchor,
            goal_rev=int(b_goal_rev),
            obs_step=int(b_obs_step),
            generation=int(obs_gen),
        )
        if not prov_ok:
            rec = DuplexPreemptReceipt(
                accepted=False,
                action_taken="noop",
                deferred_commit_lock=False,
                preempt_latency_ms=0.0,
                reason=f"invalid_capture_provenance:{prov_why}",
                episode_uid=ep_uid,
                arm=b_arm,
                grasp_rev=int(b_grasp_rev),
                anchor_id=str(eff_anchor or ""),
                goal_rev=int(b_goal_rev),
                obs_step=int(b_obs_step),
                generation=int(self.runner.safety.generation),
            )
            self._last_live_receipt = rec
            return rec
        event = DisturbanceEvent(
            event_id=int(getattr(preempt_sig, "frame_id", 0)),
            generation=obs_gen,
            frame_id=int(getattr(preempt_sig, "frame_id", 0)),
            mono_ts=float(getattr(preempt_sig, "mono_ts", time.monotonic())),
            kind=preempt_sig.kind,
            arm=b_arm,  # type: ignore[arg-type]
            anchor_id=eff_anchor,
            displacement_m=eff_disp,
            delta_xyz_m=eff_delta,
            new_target_xyz=eff_new_target,
            occluded=bool(preempt_sig.occluded),
            obstacle_aabb_world=preempt_sig.obstacle_aabb_world,
            obstacle_provenance=str(preempt_sig.obstacle_provenance),
            confidence=float(preempt_sig.confidence),
            episode_uid=ep_uid,
            grasp_rev=int(b_grasp_rev),
            goal_rev=int(b_goal_rev),
            obs_step=int(b_obs_step),
        )
        receipt = self.runner.handle_disturbance(event)
        receipt = self._stamp_receipt_provenance(
            receipt,
            arm=b_arm,
            anchor_id=eff_anchor,
            obs_step=b_obs_step,
            generation=obs_gen,
            capture_binding=tuple(cap_binding) if has_populated_cap else None,
        )
        self._last_live_receipt = receipt
        if receipt.accepted:
            self.perception.on_motion_or_disturbance(event.frame_id + 1, anchor_id=event.anchor_id)
            if not in_motion:
                self._pending_pre_commit_receipts[arm_str] = (receipt, time.monotonic())
                if receipt.anchor_id:
                    self._last_tracked_anchor_by_arm[b_arm] = (
                        str(receipt.anchor_id),
                        int(receipt.grasp_rev),
                        int(receipt.goal_rev),
                    )
        return receipt

    def _on_sys0_rgb_frame(self, payload: Mapping[str, Any]) -> Tuple[Any, Optional[DuplexPreemptReceipt]]:
        """Route `Sys0LiveMotionHook` pure-RGB poll through `FrameValidityGate` + `PureRGBMotionMonitor`."""
        host = getattr(self.runner.active_session, "host", None)
        if host is not None:
            self._last_live_receipt = None
            poll_step_in = int(payload.get("obs_step", payload.get("sim_step", 0)) or 0)
            prev_poll_step = self._active_poll_obs_step
            self._active_poll_obs_step = poll_step_in
            try:
                val_rep, _sig = self.live_sys1_hook.poll_host_frame(
                    host,
                    sim_step=poll_step_in,
                    turn_id=0,
                    generation=self.runner.safety.generation,
                    commit_locked=self.runner.safety.is_commit_locked,
                    is_heartbeat=bool(payload.get("is_heartbeat", False)),
                )
            finally:
                self._active_poll_obs_step = prev_poll_step
            return val_rep, self._last_live_receipt

        rgb_raw = payload.get("rgb_by_cam") or {}
        snap = FrameObsSnapshot(
            frame_id=int(payload.get("frame_id", 0) or 0),
            mono_ts=float(payload.get("mono_ts", time.monotonic())),
            sim_step=int(payload.get("sim_step", 0) or 0),
            turn_id=0,
            cell_id=0,
            generation=self.runner.safety.generation,
            rgb_by_cam=dict(rgb_raw),
            fk_state=dict(payload.get("fk_state") or {}),
            is_heartbeat=bool(payload.get("is_heartbeat", False)),
        )
        return self.process_rgb_frame(snap)

    @staticmethod
    def _build_default_sys0(cfg: IntegratedConfig, sys0_cfg: Sys0EngineConfig) -> Sys0ControlEngine:
        try:
            if cfg.benchmark == "robodojo":
                init_q = {
                    "left": [0.0, 0.65, 0.85, -0.65, 0.0, 0.0],
                    "right": [0.0, 0.65, 0.85, -0.65, 0.0, 0.0],
                }
                return build_robodojo_sys0_engine(
                    init_q,
                    initial_gripper_by_arm={"left": 1.0, "right": 1.0},
                    config=sys0_cfg,
                )
            return build_liberopro2_panda_sys0_engine(table_z_m=0.0, config=sys0_cfg)
        except Exception:
            if cfg.benchmark == "robodojo":
                kin = {
                    "left": AnalyticCartesianArmKinematics(base_pos=(-0.30, 0.0, 0.765)),
                    "right": AnalyticCartesianArmKinematics(base_pos=(0.30, 0.0, 0.765)),
                }
                init_q = {
                    "left": [0.10, 0.25, 0.18, 0.0, 0.0, 0.0],
                    "right": [-0.10, 0.25, 0.18, 0.0, 0.0, 0.0],
                }
                init_grip = {"left": 1.0, "right": 1.0}
            else:
                kin = {"single": AnalyticCartesianArmKinematics(base_pos=(0.0, 0.0, 0.0))}
                init_q = {"single": [0.25, 0.0, 0.35, 0.0, 0.0, 0.0]}
                init_grip = {"single": 1.0}
            engine = Sys0ControlEngine(kin, init_q, initial_gripper_by_arm=init_grip, config=sys0_cfg)
            engine.update_pure_rgb_scene(
                PureRGBCollisionScene(
                    table_z_m=0.765 if cfg.benchmark == "robodojo" else 0.0,
                    table_provenance="pure_rgb_fk",
                )
            )
            return engine

    def reset_episode(self) -> None:
        """Reset all single-episode state (strictly zero cross-episode memory!)."""
        self.perception.reset_episode()
        self.sys1_verifier.reset_episode()
        self.live_sys1_hook.reset_episode()
        self._last_live_receipt = None
        self._pending_pre_commit_receipts.clear()
        self._last_tracked_anchor_by_arm.clear()
        if hasattr(self.live_sys0_hook, "reset_episode"):
            self.live_sys0_hook.reset_episode()
        else:
            for k in self.live_sys0_hook.stats:
                self.live_sys0_hook.stats[k] = 0
            self.live_sys0_hook._frame_seq = 0

    def close(self) -> None:
        self.perception.close()
        self.sys1_verifier.close()
        self.runner.double_buffer.close()
        if self._ckpt_tracker is not None and hasattr(self._ckpt_tracker, "close"):
            try:
                self._ckpt_tracker.close()
            except Exception:
                pass

    def process_rgb_frame(
        self,
        snapshot: FrameObsSnapshot,
        *,
        robot_masks_by_cam: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[FrameValidityReport, Optional[DuplexPreemptReceipt]]:
        """End-to-end pure-RGB mid-motion pipeline: FrameValidityGate -> MotionMonitor -> Duplex/Sys0."""
        assert_zero_sim_depth_obs(snapshot.rgb_by_cam, context="RoboDiveV2Runtime.process_rgb_frame")
        if self.config.mode != "robodive_v2" or not self.config.enable_sys1_motion_monitor:
            return FrameValidityReport(valid=True, reason="monitor_disabled"), None

        env = Sys1FrameEnvelope(
            frame_id=snapshot.frame_id,
            mono_ts=snapshot.mono_ts,
            sim_step=snapshot.sim_step,
            turn_id=snapshot.turn_id,
            cell_id=str(snapshot.cell_id),
            generation=snapshot.generation,
            rgb_by_cam=snapshot.rgb_by_cam,
            camera_calib=snapshot.camera_calib,
            fk_state=snapshot.fk_state,
            is_heartbeat=snapshot.is_heartbeat,
            robot_masks_by_cam=dict(robot_masks_by_cam or {}),
        )
        val_rep, preempt_sig = self.motion_monitor.process_frame(
            env,
            commit_locked=self.runner.safety.is_commit_locked,
        )
        if not val_rep.valid:
            if val_rep.frozen_frame or val_rep.viewpoint_shift:
                self.perception.on_motion_or_disturbance(snapshot.frame_id + 1, frozen_frame=True)
            return val_rep, None

        if preempt_sig is None:
            return val_rep, None

        eff_new_target = None if preempt_sig.delta_xyz_m is not None else preempt_sig.new_target_xyz
        arm_p = str(preempt_sig.arm or "single")
        cap_p = getattr(preempt_sig, "capture_binding", None)
        has_populated_cap_p = isinstance(cap_p, (tuple, list)) and len(cap_p) >= 7 and bool(str(cap_p[0] or "").strip())
        if has_populated_cap_p:
            ep_uid = str(cap_p[0] or "")
            b_arm = str(cap_p[1] or arm_p or "single")
            b_grasp_rev = int(cap_p[2])
            b_anchor = str(cap_p[3] or "")
            b_goal_rev = int(cap_p[4])
            b_obs_step = int(cap_p[5])
            p_gen = int(cap_p[6])
        else:
            ep_uid, b_arm, b_grasp_rev, b_anchor, b_goal_rev, b_obs_step = self.live_sys0_hook.get_binding_tuple(
                arm_p, int(snapshot.sim_step)
            )
            p_gen = int(preempt_sig.generation)
        eff_anchor = str(preempt_sig.anchor_id or b_anchor or "").strip() or None
        prov_ok_p, prov_why_p = self._validate_preempt_provenance(
            episode_uid=ep_uid,
            arm=b_arm,
            grasp_rev=int(b_grasp_rev),
            anchor_id=eff_anchor,
            goal_rev=int(b_goal_rev),
            obs_step=int(b_obs_step),
            generation=int(p_gen),
        )
        if not prov_ok_p:
            return val_rep, DuplexPreemptReceipt(
                accepted=False,
                action_taken="noop",
                deferred_commit_lock=False,
                preempt_latency_ms=0.0,
                reason=f"invalid_capture_provenance:{prov_why_p}",
                episode_uid=ep_uid,
                arm=b_arm,
                grasp_rev=int(b_grasp_rev),
                anchor_id=str(eff_anchor or ""),
                goal_rev=int(b_goal_rev),
                obs_step=int(b_obs_step),
                generation=int(self.runner.safety.generation),
            )
        event = DisturbanceEvent(
            event_id=int(snapshot.frame_id),
            generation=p_gen,
            frame_id=int(preempt_sig.frame_id),
            mono_ts=float(preempt_sig.mono_ts),
            kind=preempt_sig.kind,  # type: ignore[arg-type]
            arm=b_arm,  # type: ignore[arg-type]
            anchor_id=eff_anchor,
            displacement_m=float(preempt_sig.displacement_m),
            delta_xyz_m=preempt_sig.delta_xyz_m,
            new_target_xyz=eff_new_target,
            occluded=bool(preempt_sig.occluded),
            obstacle_aabb_world=preempt_sig.obstacle_aabb_world,
            obstacle_provenance=str(preempt_sig.obstacle_provenance),
            confidence=float(preempt_sig.confidence),
            episode_uid=ep_uid,
            grasp_rev=int(b_grasp_rev),
            goal_rev=int(b_goal_rev),
            obs_step=int(b_obs_step),
        )
        receipt = self.runner.handle_disturbance(event)
        receipt = self._stamp_receipt_provenance(
            receipt,
            arm=b_arm,
            anchor_id=eff_anchor,
            obs_step=b_obs_step,
            generation=p_gen,
            capture_binding=tuple(cap_p) if has_populated_cap_p else None,
        )
        if receipt.accepted:
            self.perception.on_motion_or_disturbance(snapshot.frame_id + 1, anchor_id=event.anchor_id)
        return val_rep, receipt

    def run_episode(
        self,
        session: Any,
        settings: Any,
        result_dir: Path,
    ) -> EpisodeLatencyBreakdown:
        """Run one HexaShell episode under `sync_baseline` or `robodive_v2` and persist metadata."""
        self.reset_episode()
        try:
            breakdown = self.runner.run_hexashell_episode(session, settings, Path(result_dir))
            self._persist_integrated_metadata(self.runner.last_record_dir)
            return breakdown
        finally:
            # Wave-8c Codex P1-3: explicitly acknowledge per-episode sidecar prefix reset on teardown!
            try:
                self.live_sys1_hook.reset_episode()
            except Exception:
                pass
            self.close()

    def _persist_integrated_metadata(self, episode_dir: Optional[Path]) -> None:
        if episode_dir is None:
            return
        res_path = Path(episode_dir) / "result.json"
        if not res_path.is_file():
            return
        meta = self.config.metadata_dict()
        try:
            data = json.loads(res_path.read_text(encoding="utf-8"))
            data["robodive_v2_config"] = meta
            data["live_sys1_telemetry"] = self.live_sys1_hook.telemetry_snapshot()
            data["live_sys0_telemetry"] = dict(self.live_sys0_hook.stats)
            if self.config.clock_mode == "realtime_hold_still_20hz":
                data["stress_clock_scale"] = self.config.stress_clock_scale
                if self.config.stress_max_steps is not None:
                    data["stress_max_steps"] = self.config.stress_max_steps
            res_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Benchmark Runners (RoboDojo XPolicyLab + LIBERO-Pro 2.0 CLI)
# ---------------------------------------------------------------------------
def play_robodojo(
    bridge: Any,
    info: Dict[str, Any],
    cfg: Dict[str, Any],
    result_dir: Path,
    *,
    integrated_cfg: Optional[IntegratedConfig] = None,
) -> EpisodeLatencyBreakdown:
    """Drop-in RoboDojo episode entrypoint (`sync_baseline` or `robodive_v2`)."""
    from hexashell.runtime.episode import Settings
    from hexashell.xpl.session import RoboDojoSession

    icfg = integrated_cfg or IntegratedConfig(benchmark="robodojo")
    settings = Settings.from_config(cfg)
    if icfg.mode == "robodive_v2" and hasattr(settings, "two_hands"):
        settings.two_hands = icfg.effective_robodojo_two_hands()
    if icfg.mode == "robodive_v2" and icfg.robodojo_motion_profile and hasattr(settings, "motion"):
        prof = str(icfg.robodojo_motion_profile).strip()
        settings.motion = "v2" if prof == "v4_adaptive" else prof
    runtime = RoboDiveV2Runtime(icfg)
    return runtime.run_episode(RoboDojoSession(bridge, info), settings, Path(result_dir))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m robodive_v2.integrated",
        description="RoboDive v2 unified benchmark runner (sync_baseline vs robodive_v2)",
    )
    ap.add_argument("--bench", required=True, choices=("liberopro2", "robodojo"))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", default="robodive_v2", choices=("sync_baseline", "robodive_v2"))
    ap.add_argument("--clock-mode", default="official_stepped", choices=("official_stepped", "realtime_hold_still_20hz"))
    ap.add_argument("--api-protocol", default="chat_completions", choices=("chat_completions", "responses"))
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--images-max", type=int, default=None)
    ap.add_argument("--stress-clock-scale", type=float, default=1.0)
    ap.add_argument("--stress-max-steps", type=int, default=None)
    ap.add_argument("--eval-tier-tag", default="")
    ap.add_argument("--dev-proxy-only", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "benches.yml"))
    ap.add_argument("--python", default=None)
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--egl", default=None)
    ap.add_argument("--sim-socket", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    # Independent A/B toggles
    ap.add_argument("--disable-stream-ast", action="store_true")
    ap.add_argument("--disable-prefetch", action="store_true")
    ap.add_argument("--disable-k2", action="store_true")
    ap.add_argument("--enable-k2", action="store_true")
    ap.add_argument("--disable-compound-prompt", action="store_true")
    ap.add_argument("--enable-hysteresis-window", action="store_true")
    ap.add_argument("--disable-hysteresis-window", action="store_true")
    ap.add_argument(
        "--prompt-profile",
        default="w5b_sweet",
        choices=("off", "arm_a", "arm_b", "arm_c", "w4b_safe", "w4b_fast", "w5_light", "w5_light_inline", "w5_med", "w5_safe", "w5_fast", "w5b_sweet", "w5b_gold", "w6b_gold", "w8_fast", "w8d_concise", "w8d_rd_concise", "w12_lean", "w12_chain_lean", "w9_concise_safe", "w9b_concise_fast", "w9c_two_phase", "w9g_gold_inline"),
        help="Static RoboDive v2 streaming execution harness profile (ignored in sync_baseline)",
    )
    ap.add_argument(
        "--w12-preset",
        dest="w12_preset",
        default=None,
        choices=("sync_baseline", "w12_fixed_arch", "w12_full_cascade", "w12_same_low", "w12_same_med", "w12_same_high"),
        help="Wave-12 audited evaluation preset (sync_baseline | w12_fixed_arch | w12_full_cascade | w12_same_low | w12_same_med | w12_same_high)",
    )
    ap.add_argument(
        "--motion-mode",
        dest="robodojo_motion_profile",
        default=None,
        choices=("v1", "v2", "v3", "v4_adaptive"),
        help="System-0 motion speed profile (v1/v2/v3/v4_adaptive; strictly robodive_v2-only, ignored in sync_baseline)",
    )
    ap.add_argument(
        "--effort-routing",
        "--adaptive-effort",
        dest="effort_routing_mode",
        default="fixed",
        choices=("off", "fixed", "adaptive_safe", "adaptive_fast", "adaptive_fast_w12", "adaptive_med_w12", "adaptive_v2_safe", "adaptive_med_escalate", "adaptive_v3_cascade", "adaptive_same_low", "adaptive_same_med", "adaptive_same_high"),
        help="Downward-only adaptive reasoning effort / cascade router (strictly fixed in sync_baseline)",
    )
    ap.add_argument("--cascade-fast-model", default=None, help="Tier-F fast cascade companion (claude-haiku-5-5 | qwen3.8-omni-flash | gpt-6.1-terra)")
    ap.add_argument("--enable-late-bound-k2", action="store_true")
    ap.add_argument("--enable-async-compaction", action="store_true")
    ap.add_argument("--enable-swan-prewarmer", action="store_true")
    ap.add_argument("--enable-async-sys1", action="store_true")
    ap.add_argument("--enable-chunked-bridge", action="store_true")
    ap.add_argument("--enable-auto-insert", action="store_true")
    ap.add_argument("--enable-bimanual-fuse", action="store_true")
    ap.add_argument("--late-turn-frac", type=float, default=0.50, help="Fraction of max_turns where effort_router enters late-turn urgency (default 0.50; Phase-2 ablation e.g. 0.80)")
    ap.add_argument("--enable-checkpoint-tracker", action="store_true", help="Phase-2 opt-in Sam3TrackerBase checkpoint mask tracker sidecar (default OFF)")
    ap.add_argument("--checkpoint-tracker-url", default=None, help="Loopback URL for Sam3TrackerBase sidecar (e.g. http://127.0.0.1:18550)")
    ap.add_argument("--enable-carry-receptacle-tracking", action="store_true", help="Phase-2 opt-in carry-phase receptacle shift tracking (default OFF)")
    ap.add_argument("--enable-prompt-cache-key", action="store_true")
    ap.add_argument(
        "--preserve-reasoning-output",
        action="store_true",
        help="Symmetric Responses API flag: include reasoning.encrypted_content & replay verbatim response.output (must match across baseline & v2)",
    )
    ap.add_argument("--enable-jev", action="store_true")
    ap.add_argument("--disable-preempt", action="store_true")
    ap.add_argument("--enable-t3j", action="store_true")
    ap.add_argument("--enable-pre-descend", action="store_true")
    return ap


def config_from_args(args: argparse.Namespace) -> IntegratedConfig:
    preset_name = getattr(args, "w12_preset", None)
    if preset_name:
        ov: Dict[str, Any] = {}
        if getattr(args, "reasoning_effort", None):
            ov["reasoning_effort"] = args.reasoning_effort
        if getattr(args, "cascade_fast_model", None):
            ov["cascade_fast_model"] = str(args.cascade_fast_model).strip()
        if getattr(args, "max_turns", None) is not None:
            ov["max_turns_cap"] = args.max_turns
        if getattr(args, "api_protocol", None):
            ov["api_protocol"] = args.api_protocol
        if getattr(args, "dev_proxy_only", False):
            ov["dev_proxy_only"] = True
        if getattr(args, "eval_tier_tag", ""):
            ov["eval_tier_tag"] = str(args.eval_tier_tag)
        return IntegratedConfig.from_w12_preset(preset_name, benchmark=args.bench, overrides=ov)
    raw_eff_mode = str(getattr(args, "effort_routing_mode", "fixed") or "fixed").strip().lower()
    norm_eff_mode: EffortRoutingMode = "fixed" if raw_eff_mode in ("off", "fixed") else raw_eff_mode  # type: ignore[assignment]
    return IntegratedConfig(
        benchmark=args.bench,
        mode=args.mode,
        clock_mode=args.clock_mode,
        api_protocol=args.api_protocol,
        reasoning_effort=args.reasoning_effort,
        max_turns_cap=args.max_turns,
        images_max_cap=args.images_max,
        stress_clock_scale=args.stress_clock_scale,
        stress_max_steps=args.stress_max_steps,
        dev_proxy_only=bool(args.dev_proxy_only),
        eval_tier_tag=str(args.eval_tier_tag or ""),
        enable_stream_ast_dispatch=not args.disable_stream_ast,
        enable_speculative_prefetch=not args.disable_prefetch,
        enable_k2_double_buffer=(True if getattr(args, "enable_k2", False) else (False if args.disable_k2 else None)),
        enable_compound_cell_prompt=(not args.disable_compound_prompt) and (args.prompt_profile != "off"),
        enable_hysteresis_vision_window=bool(args.enable_hysteresis_window) and (not args.disable_hysteresis_window),
        prompt_profile=args.prompt_profile,
        effort_routing_mode=norm_eff_mode,
        effort_late_turn_frac=float(args.late_turn_frac),
        enable_checkpoint_mask_tracker=bool(args.enable_checkpoint_tracker),
        checkpoint_tracker_url=(str(args.checkpoint_tracker_url).strip() if args.checkpoint_tracker_url else None),
        enable_carry_receptacle_tracking=bool(args.enable_carry_receptacle_tracking),
        enable_prompt_cache_key=bool(args.enable_prompt_cache_key),
        preserve_reasoning_output=bool(args.preserve_reasoning_output),
        enable_sys1_jev_verify=bool(args.enable_jev),
        enable_sys0_midmotion_preempt=not args.disable_preempt,
        enable_t3j_triangulation=bool(args.enable_t3j),
        enable_pre_descend_refine=bool(args.enable_pre_descend),
        robodojo_motion_profile=(args.robodojo_motion_profile if args.mode == "robodive_v2" else None),
        cascade_fast_model=(str(args.cascade_fast_model).strip() if getattr(args, "cascade_fast_model", None) else None),
        enable_late_bound_k2=bool(getattr(args, "enable_late_bound_k2", False)),
        enable_async_compaction=bool(getattr(args, "enable_async_compaction", False)),
        enable_swan_prewarmer=bool(getattr(args, "enable_swan_prewarmer", False)),
        enable_async_sys1=bool(getattr(args, "enable_async_sys1", False)),
        enable_chunked_bridge=bool(getattr(args, "enable_chunked_bridge", False)),
        enable_auto_insert=bool(getattr(args, "enable_auto_insert", False)),
        enable_bimanual_fuse=bool(getattr(args, "enable_bimanual_fuse", False)),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.bench != "liberopro2":
        raise SystemExit("RoboDojo runs via XPolicyLab (`robodive_v2.integrated.play_robodojo`).")

    from hexashell.benches.run import make_session, settings_for

    icfg = config_from_args(args)
    python = args.python or os.environ.get("HEXASHELL_LIBEROPRO2_PYTHON")
    if not python:
        raise SystemExit("--python or $HEXASHELL_LIBEROPRO2_PYTHON is required for liberopro2")
    env_file = args.env_file or os.environ.get("HEXASHELL_LIBEROPRO2_ENV") or None
    egl = args.egl if args.egl is not None else os.environ.get("HEXASHELL_EGL_DEVICE")

    sets = list(args.set)
    # Enforce protocol parity: explicit effort & zero depth / zero skills
    sets.append(f"reasoning_effort={icfg.effective_reasoning_effort()}")
    sets.append("depth=false")
    sets.append("skills=false")
    settings = settings_for("liberopro2", args.task, args.config, sets)
    if icfg.clock_mode == "realtime_hold_still_20hz" and icfg.stress_max_steps:
        from .eval.liberopro2_stress_server import StressLiberoPro2Session

        session = StressLiberoPro2Session(
            {"task_name": args.task, "eval_seed": args.seed},
            python=python,
            stress_max_steps=icfg.stress_max_steps,
            env_file=env_file,
            egl_device=egl,
        )
    else:
        session = make_session("liberopro2", args.task, args.seed, python=python, env_file=env_file, egl=egl)
    session.sim_socket = args.sim_socket or None

    runtime = RoboDiveV2Runtime(icfg)
    bd = runtime.run_episode(session, settings, Path(args.out))
    print(json.dumps(bd.to_dict(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
