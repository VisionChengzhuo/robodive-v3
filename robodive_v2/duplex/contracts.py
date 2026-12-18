"""RoboDive v2 Unified Interface Contracts (`duplex <-> sys1 <-> sys0`, v0.2).

Aligned across `@duplex-core`, `@sys1-jev-perc`, and `@sys0-control`:
- Pure RGB + camera calibration + FK/proprioception only (fail-closed against
  any simulated depth or oracle ground-truth leakage).
- Zero task-specific hardcoding, zero cross-episode memory, fixed
  `GPT-6.2-Astra xhigh` policy compliance pin.
- All subsystems are independently toggleable for paired A/B ablations, and
  `mode="sync_baseline"` preserves upstream HexaShell execution verbatim.
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
import os
import time
from typing import (
    Any,
    Callable,
    Dict,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)


# ---------------------------------------------------------------------------
# Modes, Safety Tiers & Provenance Guards
# ---------------------------------------------------------------------------
ExecutionMode = Literal["sync_baseline", "robodive_v2"]
EffortRoutingMode = Literal[
    "fixed",
    "adaptive_safe",
    "adaptive_fast",
    "adaptive_fast_w12",
    "adaptive_med_w12",
    "adaptive_v2_safe",
    "adaptive_med_escalate",
    "adaptive_v3_cascade",
    "adaptive_same_low",
    "adaptive_same_med",
    "adaptive_same_high",
]
PromptProfile = Literal[
    "off",
    "arm_a",
    "arm_b",
    "arm_c",
    "w4b_safe",
    "w4b_fast",
    "w5_light",
    "w5_med",
    "w5_safe",
    "w5_fast",
    "w5b_sweet",
    "w5b_gold",
    "w6b_gold",
    "w8_fast",
    "w8d_concise",
    "w8d_rd_concise",
    "w12_lean",
    "w12_chain_lean",
    "w9_concise_safe",
    "w9b_concise_fast",
    "w9c_two_phase",
    "w9g_gold_inline",
]
SimClockMode = Literal["official_stepped", "realtime_hold_still_20hz"]
StreamCancelMode = Literal["logical_drain", "hard_close"]
ApiProtocol = Literal["chat_completions", "responses"]
SafetyTier = Literal["async_cruise", "commit_lock", "sync_settle_barrier"]
ArmName = Literal["auto", "single", "left", "right", "bimanual"]
DisturbanceKind = Literal["target_moved", "sudden_obstacle", "slip_or_drop", "hard_stop"]
PreemptAction = Literal["hot_swap", "abort_replan", "deferred_commit_lock", "ignored"]
JevStatus = Literal["pass", "abstained", "diverge", "timeout", "invalid", "loop_blocked"]
JevDirective = Literal["silent_finish", "continue", "constrained_recheck", "loop_blocked"]

ALLOWED_GEOM_PROVENANCES = frozenset(
    {
        "pure_rgb_fk",
        "pure_rgb_triangulation",
        "pure_rgb_visual_hull",
    }
)

FORBIDDEN_LEAK_KEYS = frozenset(
    {
        "depth",
        "depth_image",
        "sim_depth",
        "gt_pose",
        "oracle_state",
        "object_poses_gt",
        "sim_gt",
        "task_success",
    }
)


class ComplianceError(RuntimeError):
    """Raised on any policy, pure-RGB, provenance, or clock-redline violation."""


def validate_provenance(provenance: str) -> str:
    """Fail-closed check ensuring geometry originates strictly from pure RGB/FK."""
    clean = str(provenance or "").strip().lower()
    if clean not in ALLOWED_GEOM_PROVENANCES:
        raise ComplianceError(
            f"Forbidden geometry provenance {provenance!r}; allowed: {sorted(ALLOWED_GEOM_PROVENANCES)}"
        )
    return clean


def _assert_no_leak_keys(mapping: Mapping[str, Any], *, context: str) -> None:
    for key in mapping:
        low = str(key).strip().lower()
        if low in FORBIDDEN_LEAK_KEYS or "depth" in low or "oracle" in low or "gt_pose" in low:
            raise ComplianceError(f"Forbidden simulation/oracle key {key!r} detected in {context}")


# ---------------------------------------------------------------------------
# Downward-Only Model Ceiling Guard (Wave-12 rev 503 / #14 / #15 / #20)
# ---------------------------------------------------------------------------
DEFAULT_CASCADE_FAST_MODEL = "claude-haiku-5-5"

APPROVED_CASCADE_FAST_MODELS = frozenset(
    {
        "claude-haiku-5-5",
        "qwen3.8-omni-flash",
        "gpt-6.1-terra",
        # KML Copilot :4141 & local A800 verified downward-only fast models (#104/#105/#106)
        "gpt-5.6-luna",
        "gpt-5.6-sol-fast",
        "gpt-5.4-nano",
        "qwen3.8-27b",
    }
)

# Disqualified in Phase-0 live gateway probe (#14/#15/#20): slower than Astra low or broken vision.
DISQUALIFIED_CASCADE_MODELS = frozenset(
    {
        "gpt-6-luna",
        "gpt-6.2-sol",
        "deepseek-v4-flash",
        "gemini-3.8-flash",
    }
)

# Strictly ordered capability rank (higher = stronger). Companion MUST be strictly < ceiling.
MODEL_CAPABILITY_RANK: Dict[str, int] = {
    "gpt-6.5-astra": 130,
    "gpt-6.4-astra": 120,
    "gpt-6.3-astra": 110,
    "gpt-6.3-astra-tag": 110,
    "claude-opus-5": 108,
    "claude-opus-4-5": 105,
    "gpt-6.2-astra": 100,
    "gpt-6.2-astra-tag": 100,
    "gpt-6.1-astra": 96,
    "gpt-6-astra": 95,
    "gpt-6-astra-tag": 95,
    "claude-sonnet-5": 85,
    "claude-sonnet-4-5": 80,
    "gpt-6.2-sol": 65,
    "gpt-6-luna": 60,
    "gpt-6.1-terra": 55,
    "gpt-5.6-sol-fast": 52,
    "gpt-5.6-luna": 48,
    "claude-haiku-5-5": 45,
    "gpt-5.4-nano": 42,
    "qwen3.8-omni-flash": 40,
    "qwen3.8-27b": 40,
}


def infer_model_capability_rank(model_name: str) -> Optional[int]:
    """Return deterministic capability rank for downward-only cascade enforcement."""
    clean = str(model_name or "").strip().lower()
    if not clean:
        return None
    if clean in MODEL_CAPABILITY_RANK:
        return MODEL_CAPABILITY_RANK[clean]
    if "gpt-6.5" in clean:
        return 130
    if "gpt-6.4" in clean:
        return 120
    if "gpt-6.3" in clean and "astra" in clean:
        return 110
    if "gpt-6.2" in clean and "astra" in clean:
        return 100
    if "gpt-6.1" in clean and "astra" in clean:
        return 96
    if "gpt-6" in clean and "astra" in clean:
        return 95
    if "opus" in clean:
        return 105
    if "sonnet" in clean:
        return 80
    if "gpt-6.2-sol" in clean:
        return 65
    if "gpt-6-luna" in clean:
        return 60
    if "gpt-5.6-sol-fast" in clean:
        return 52
    if "gpt-5.6-luna" in clean:
        return 48
    if "gpt-5.4-nano" in clean:
        return 42
    if "gpt-6.1-terra" in clean or "terra" in clean:
        return 55
    if "haiku" in clean:
        return 45
    if "omni-flash" in clean or "qwen3.8" in clean:
        return 40
    return None


def validate_downward_cascade_model(
    *,
    ceiling_model: str,
    fast_model: str,
    dev_proxy_only: bool = False,
    allow_disqualified: bool = False,
) -> str:
    """Fail-closed guard ensuring companion cascade model is strictly weaker than top-tier ceiling."""
    ceil_clean = str(ceiling_model or "").strip().lower()
    fast_clean = str(fast_model or "").strip().lower()
    if not fast_clean:
        raise ComplianceError("Downward cascade fast_model must be non-empty")
    if (not dev_proxy_only) and (not allow_disqualified) and (fast_clean in DISQUALIFIED_CASCADE_MODELS):
        raise ComplianceError(
            f"Cascade model {fast_model!r} is disqualified per Phase-0 probe (#14/#15/#20); "
            f"use one of {sorted(APPROVED_CASCADE_FAST_MODELS)}"
        )
    ceil_rank = infer_model_capability_rank(ceil_clean)
    fast_rank = infer_model_capability_rank(fast_clean)
    if fast_rank is None:
        if dev_proxy_only:
            return fast_model.strip()
        raise ComplianceError(
            f"Unrecognized cascade model {fast_model!r} rejected by fail-closed downward-only guard; "
            f"approved fast models: {sorted(APPROVED_CASCADE_FAST_MODELS)}"
        )
    if ceil_rank is not None and fast_rank >= ceil_rank:
        raise ComplianceError(
            f"Downward-only ceiling violation: fast_model={fast_model!r} (rank={fast_rank}) "
            f">= ceiling_model={ceiling_model!r} (rank={ceil_rank})"
        )
    if (not dev_proxy_only) and (fast_clean not in APPROVED_CASCADE_FAST_MODELS) and (not allow_disqualified):
        raise ComplianceError(
            f"Cascade model {fast_model!r} is not in approved fast allowlist "
            f"{sorted(APPROVED_CASCADE_FAST_MODELS)}"
        )
    return fast_model.strip()


# ---------------------------------------------------------------------------
# Mode Switch & Ablation Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DuplexConfig:
    """Configuration for RoboDive v2 System-2 full-duplex streaming core.

    `mode="sync_baseline"` runs upstream HexaShell without behavioral changes.
    Every RoboDive v2 optimization is independently switchable for A/B ablations.
    """

    mode: ExecutionMode = "robodive_v2"
    # Strictly separated clock protocol (NEVER mix official_stepped with realtime_hold_still_20hz)
    clock_mode: SimClockMode = "official_stepped"
    realtime_stress_hz: float = 20.0
    # Logical cancel + background SSE drain avoids gateway false-error accounting (llm.py:238)
    stream_cancel_mode: StreamCancelMode = "logical_drain"
    # API wire protocol (default chat_completions untouched; responses enables Copilot / Yinhe /v1/responses)
    api_protocol: ApiProtocol = "chat_completions"

    # Independent feature switches (paired A/B ablation)
    enable_stream_ast_dispatch: bool = True
    enable_speculative_prefetch: bool = True
    enable_k2_double_buffer: bool = True
    enable_sys1_jev_verify: bool = False  # Off by default until A/B confirms net gain
    enable_sys0_midmotion_preempt: bool = True
    enable_commit_lock_barrier: bool = True
    enable_compound_cell_prompt: bool = True
    enable_hysteresis_vision_window: bool = False
    prompt_profile: PromptProfile = "w5b_sweet"
    effort_routing_mode: EffortRoutingMode = "fixed"
    effort_late_turn_frac: float = 0.50
    enable_prompt_cache_key: bool = True
    preserve_reasoning_output: bool = False
    # Wave-12 KV-cache fix (#135/#136): place system prompt in `input[0]` (`role="developer"`)
    # instead of `body["instructions"]` on `/v1/responses` (strictly OFF in `sync_baseline`).
    responses_dev_input: bool = False

    # Wave-12 Two-Tier Downward Cascade & BRACE 4-Hazard Router toggles
    cascade_fast_model: Optional[str] = None
    cascade_fast_api_protocol: ApiProtocol = "chat_completions"
    cascade_fast_timeout_s: float = 10.0
    cascade_fast_effort: str = "low"
    cascade_fast_api_base: Optional[str] = None
    cascade_fast_api_key: Optional[str] = None
    # Non-sticky BRACE recovery controls (#141/#142): keep default True/2/4/2 for legacy tests;
    # w12_full_cascade sets False/1/2/1 so only true `stuck_detector` loops lock LOCKED_BASE.
    brace_lock_on_strike3: bool = True
    brace_anomaly1_turns: int = 2
    brace_anomaly2_turns: int = 4
    brace_decay_clean_turns: int = 2
    brace_turn0_base: bool = True
    # Monotonic long-horizon / cumulative-anomaly xhigh latch (#170): 0 = disabled
    brace_long_horizon_lock_turn: int = 0
    brace_cum_anomaly_lock: int = 0

    # Wave-12 KV-cache-safe HysteresisVisionWindow & AsyncBackgroundCompactor
    vision_window_symmetric_parity: bool = True
    enable_async_compaction: bool = True
    async_compaction_trigger_frac: float = 0.70

    # Wave-12 StreamRUA Fast httpx Cancellation & Late-Bound Symbolic K=2
    stream_fast_cancel_httpx: bool = True
    enable_late_bound_k2: bool = False
    late_bound_k2_min_remaining_s: float = 4.0
    late_bound_k2_bind_progress_frac: float = 0.70

    # Strict model/effort compliance pin (never downgrade reasoning effort for latency)
    pinned_model: Optional[str] = None
    pinned_reasoning_effort: str = "xhigh"
    allow_effort_downgrade: bool = False
    # Effort for constrained recheck (kept at xhigh by default until verifier audits)
    recheck_reasoning_effort: str = "xhigh"

    # Symmetric low-token budget guardrails (applied identically to sync_baseline & robodive_v2)
    max_turns_cap: Optional[int] = None
    images_max_cap: Optional[int] = None
    images_low_cap: Optional[int] = None
    # Explicit non-official tag for L0 replay / L1 local Qwen3.8-27B dev proxy runs (never mixed in ledger)
    dev_proxy_only: bool = False
    eval_tier_tag: str = ""  # "", "L0_REPLAY_MOCK", "L1_LOCAL_27B_PROXY"

    # K=2 Double-buffering parameters (100% object-agnostic)
    k2_min_remaining_s: float = 0.8
    k2_max_lead_s: float = 12.0
    k2_min_progress_frac: float = 0.10
    k2_max_dry_run_rewrites: int = 1
    k2_fk_pos_tol_m: float = 0.035
    k2_fk_rot_tol_deg: float = 15.0

    # Tiered safety thresholds (object-agnostic geometric thresholds)
    commit_lock_short_travel_m: float = 0.05
    commit_lock_descent_dz_m: float = -0.02
    settle_timeout_s: float = 2.0

    # Speculative perception prefetch cache policy
    prefetch_max_inflight: int = 4
    prefetch_wait_timeout_s: float = 6.0

    # Asymmetric JEV verification budgets
    jev_text_budget_s: float = 1.4
    jev_vision_budget_s: float = 2.5
    jev_pass_confidence_threshold: float = 0.85

    def validate_compliance(self, *, active_model: str, active_effort: Optional[str]) -> None:
        """Enforce fixed model and `xhigh` reasoning effort across baseline and v2."""
        if self.pinned_model:
            if active_model.strip().lower() != self.pinned_model.strip().lower():
                raise ComplianceError(
                    f"Model mismatch: active={active_model!r} != pinned={self.pinned_model!r}"
                )
        if not self.allow_effort_downgrade and self.pinned_reasoning_effort:
            eff = str(active_effort or "").strip().lower()
            if eff != self.pinned_reasoning_effort.strip().lower():
                raise ComplianceError(
                    f"Reasoning effort downgrade forbidden: active={active_effort!r} "
                    f"!= pinned={self.pinned_reasoning_effort!r}"
                )

    @classmethod
    def for_benchmark_profile(
        cls,
        benchmark: Literal["robodojo", "liberopro2"],
        *,
        mode: ExecutionMode = "robodive_v2",
        clock_mode: SimClockMode = "official_stepped",
        reasoning_effort: Optional[str] = None,
        max_turns_cap: Optional[int] = None,
        images_max_cap: Optional[int] = None,
        images_low_cap: Optional[int] = None,
        dev_proxy_only: bool = False,
        eval_tier_tag: str = "",
    ) -> "DuplexConfig":
        """Build a paired benchmark config aligned with rev 433:
        - RoboDojo: pinned `xhigh`
        - LIBERO-Pro 2.0: pinned `high` (or explicit `xhigh`; strictly forbids `low`/`medium`)
        """
        bench_key = str(benchmark).strip().lower()
        default_eff = "high" if bench_key == "liberopro2" else "xhigh"
        eff = (reasoning_effort or default_eff).strip().lower()
        if not dev_proxy_only and eff not in ("high", "xhigh"):
            raise ComplianceError(
                f"Forbidden reasoning effort {eff!r} for {benchmark!r}; only 'high'/'xhigh' allowed"
            )
        return cls(
            mode=mode,
            clock_mode=clock_mode,
            pinned_reasoning_effort=eff,
            max_turns_cap=max_turns_cap,
            images_max_cap=images_max_cap,
            images_low_cap=images_low_cap,
            dev_proxy_only=dev_proxy_only,
            eval_tier_tag=eval_tier_tag,
        )

    @classmethod
    def from_env_and_dict(cls, cfg: Optional[Mapping[str, Any]] = None) -> "DuplexConfig":
        """Build DuplexConfig from config dict overlaid with ROBODIVE_* env vars."""
        raw: Dict[str, Any] = dict(cfg or {})
        defaults = cls()
        kwargs: Dict[str, Any] = {}
        opt_int_fields = {"max_turns_cap", "images_max_cap", "images_low_cap"}
        for name, default_val in asdict(defaults).items():
            val = raw.get(name, default_val)
            env_key = "ROBODIVE_" + name.upper()
            if env_key in os.environ:
                env_val = os.environ[env_key]
                if isinstance(default_val, bool):
                    val = env_val.strip().lower() in ("1", "true", "yes", "on")
                elif isinstance(default_val, int):
                    val = int(env_val)
                elif isinstance(default_val, float):
                    val = float(env_val)
                elif name in opt_int_fields:
                    val = int(env_val) if env_val.strip() else None
                else:
                    stripped = env_val.strip()
                    val = stripped if stripped != "" else None
            kwargs[name] = val
        if kwargs["mode"] not in ("sync_baseline", "robodive_v2"):
            raise ValueError(f"Unknown execution mode: {kwargs['mode']!r}")
        if kwargs["clock_mode"] not in ("official_stepped", "realtime_hold_still_20hz"):
            raise ValueError(f"Unknown clock_mode: {kwargs['clock_mode']!r}")
        if kwargs["stream_cancel_mode"] not in ("logical_drain", "hard_close"):
            raise ValueError(f"Unknown stream_cancel_mode: {kwargs['stream_cancel_mode']!r}")
        if kwargs["api_protocol"] not in ("chat_completions", "responses"):
            raise ValueError(f"Unknown api_protocol: {kwargs['api_protocol']!r}")
        if kwargs["cascade_fast_api_protocol"] not in ("chat_completions", "responses"):
            raise ValueError(f"Unknown cascade_fast_api_protocol: {kwargs['cascade_fast_api_protocol']!r}")
        if kwargs["effort_routing_mode"] not in (
            "fixed",
            "adaptive_safe",
            "adaptive_fast",
            "adaptive_fast_w12",
            "adaptive_med_w12",
            "adaptive_v2_safe",
            "adaptive_med_escalate",
            "adaptive_v3_cascade",
        ):
            raise ValueError(f"Unknown effort_routing_mode: {kwargs['effort_routing_mode']!r}")
        return cls(**kwargs)

    def with_w12_env_overrides(self) -> "DuplexConfig":
        """Overlay explicitly set Wave-12 `ROBODIVE_*` env vars in `robodive_v2` mode."""
        if self.mode != "robodive_v2":
            return self
        cur = asdict(self)
        w12_fields = (
            "effort_routing_mode",
            "enable_prompt_cache_key",
            "responses_dev_input",
            "cascade_fast_model",
            "cascade_fast_api_protocol",
            "cascade_fast_timeout_s",
            "cascade_fast_effort",
            "cascade_fast_api_base",
            "cascade_fast_api_key",
            "brace_lock_on_strike3",
            "brace_anomaly1_turns",
            "brace_anomaly2_turns",
            "brace_decay_clean_turns",
            "brace_turn0_base",
            "brace_long_horizon_lock_turn",
            "brace_cum_anomaly_lock",
            "vision_window_symmetric_parity",
            "enable_async_compaction",
            "async_compaction_trigger_frac",
            "stream_fast_cancel_httpx",
            "enable_late_bound_k2",
            "late_bound_k2_min_remaining_s",
            "late_bound_k2_bind_progress_frac",
        )
        defaults = asdict(DuplexConfig())
        changed = False
        for name in w12_fields:
            env_key = "ROBODIVE_" + name.upper()
            if env_key not in os.environ:
                continue
            env_val = os.environ[env_key]
            dval = defaults[name]
            if isinstance(dval, bool):
                parsed: Any = env_val.strip().lower() in ("1", "true", "yes", "on")
            elif isinstance(dval, int):
                parsed = int(env_val)
            elif isinstance(dval, float):
                parsed = float(env_val)
            else:
                s = env_val.strip()
                parsed = s if s else None
            if cur.get(name) != parsed:
                cur[name] = parsed
                changed = True
        return DuplexConfig(**cur) if changed else self


# ---------------------------------------------------------------------------
# Shared Immutable Observation & Perception Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameObsSnapshot:
    """Pure-RGB + calibration + FK/proprio observation snapshot (zero sim depth/oracle)."""

    frame_id: int
    mono_ts: float
    sim_step: int
    turn_id: int = 0
    cell_id: int = 0
    generation: int = 0
    rgb_by_cam: Mapping[str, Any] = field(default_factory=dict)
    camera_calib: Mapping[str, Any] = field(default_factory=dict)
    fk_state: Mapping[str, Any] = field(default_factory=dict)
    is_heartbeat: bool = False

    def __post_init__(self) -> None:
        _assert_no_leak_keys(self.rgb_by_cam, context="FrameObsSnapshot.rgb_by_cam")
        _assert_no_leak_keys(self.fk_state, context="FrameObsSnapshot.fk_state")

    @property
    def timestamp_s(self) -> float:
        """Alias matching `@sys1-jev-perc` FrameEnvelope naming."""
        return self.mono_ts


# Alias so `@sys1-jev-perc` & `@sys0-control` can import either name seamlessly.
FrameEnvelope = FrameObsSnapshot


@dataclass(frozen=True)
class PrefetchRequest:
    """Mid-stream speculative SAM 3 perception prefetch request."""

    request_id: str
    query: str
    op_kind: Literal["find", "measure"]
    cam: Optional[str]
    frame_id: int
    mono_ts: float
    generation: int = 0


@dataclass(frozen=True)
class PrefetchResult:
    """Result returned by System-1 perception cache for a speculative prefetch."""

    request_id: str
    query: str
    op_kind: Literal["find", "measure"]
    frame_id: int
    mono_ts: float
    ok: bool
    value: Any = None
    latency_s: float = 0.0
    provenance: str = "pure_rgb_triangulation"
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.ok:
            validate_provenance(self.provenance)


# ---------------------------------------------------------------------------
# System-1 Async Verification & Asymmetric Authority Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SubgoalVerifyRequest:
    """Async intermediate subgoal verification request for JEV (`jev-latest`)."""

    turn_id: int
    step_id: int
    generation: int
    frame_id: int
    mono_ts: float
    subgoal_desc: str
    rgb_by_cam: Mapping[str, Any] = field(default_factory=dict)
    target_detail_crop: Optional[Any] = None
    budget_s: float = 2.5

    def __post_init__(self) -> None:
        _assert_no_leak_keys(self.rgb_by_cam, context="SubgoalVerifyRequest.rgb_by_cam")


@dataclass(frozen=True)
class BatchCorroborateRequest:
    """Same-frame full-image + target_detail batch corroboration request."""

    turn_id: int
    generation: int
    frame_id: int
    mono_ts: float
    plan_targets: Tuple[Mapping[str, Any], ...]
    rgb_by_cam: Mapping[str, Any] = field(default_factory=dict)
    target_detail_crops: Mapping[str, Any] = field(default_factory=dict)
    budget_s: float = 2.5

    def __post_init__(self) -> None:
        _assert_no_leak_keys(self.rgb_by_cam, context="BatchCorroborateRequest.rgb_by_cam")


@dataclass(frozen=True)
class JevVerdict:
    """Asymmetric JEV verdict (zero hard veto on active motion)."""

    status: JevStatus
    directive: JevDirective
    confidence: float
    generation: int
    frame_id: int
    latency_s: float = 0.0
    silent_finish: bool = False
    restricted_recheck_candidates: Tuple[str, ...] = ()
    reason: str = ""

    def is_stale(self, *, current_generation: int, min_frame_id: int = 0) -> bool:
        return self.generation < current_generation or self.frame_id < min_frame_id


# ---------------------------------------------------------------------------
# System-1 -> System-0 -> Duplex Dynamic Preemption & Motion Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DisturbanceEvent:
    """Non-blocking pure-RGB mid-motion disturbance / preemption signal."""

    event_id: int
    generation: int
    frame_id: int
    mono_ts: float
    kind: DisturbanceKind
    arm: Literal["single", "left", "right"] = "single"
    anchor_id: Optional[str] = None
    displacement_m: float = 0.0
    delta_xyz_m: Optional[Tuple[float, float, float]] = None
    new_target_xyz: Optional[Tuple[float, float, float]] = None
    occluded: bool = False
    obstacle_aabb_world: Optional[Tuple[float, float, float, float, float, float]] = None
    obstacle_provenance: str = "pure_rgb_triangulation"
    confidence: float = 1.0
    # Wave-9 Codex #2 P0-2 provenance binding fields passed through to Sys0 `PreemptSignal.from_any`:
    episode_uid: str = ""
    grasp_rev: int = -1
    goal_rev: int = -1
    obs_step: int = -1

    def __post_init__(self) -> None:
        if self.obstacle_aabb_world is not None or self.kind == "sudden_obstacle":
            validate_provenance(self.obstacle_provenance)


# Alias matching `@sys0-control` #9 naming.
PreemptSignal = DisturbanceEvent


@dataclass(frozen=True)
class PreemptReceipt:
    """Receipt returned by System-0 after evaluating a DisturbanceEvent."""

    accepted: bool
    action_taken: PreemptAction
    deferred_commit_lock: bool
    preempt_latency_ms: float
    actual_fk: Mapping[str, Any] = field(default_factory=dict)
    fresh_frame_id: int = 0
    residual_goal: Optional[Mapping[str, Any]] = None
    reason: str = ""
    # Codex #2 P0-2 immutable provenance binding fields (preserved end-to-end across Duplex <-> Sys0):
    episode_uid: str = ""
    arm: str = ""
    grasp_rev: int = -1
    anchor_id: str = ""
    goal_rev: int = -1
    obs_step: int = -1
    generation: int = -1

    def __post_init__(self) -> None:
        _assert_no_leak_keys(self.actual_fk, context="PreemptReceipt.actual_fk")


@dataclass(frozen=True)
class PreemptReplanRequest:
    """Request from System-0 to Duplex when disturbance exceeds OTG hot-swap."""

    arm: Literal["single", "left", "right"]
    mono_ts: float
    frame_id: int
    generation: int
    reason: str
    residual_goal: Optional[Mapping[str, Any]] = None
    actual_fk: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _assert_no_leak_keys(self.actual_fk, context="PreemptReplanRequest.actual_fk")


@dataclass(frozen=True)
class ArmStatus:
    """Per-arm execution health for bimanual fault isolation."""

    arm: str
    state: Literal["idle", "moving", "commit_locked", "preempted", "faulted"]
    error: Optional[str] = None
    rolled_back_gripper: Optional[float] = None


@dataclass(frozen=True)
class DryRunReport:
    """Result of System-0 pure URDF + RGB/FK pre-execution dry_run check."""

    ok: bool
    failed_op_idx: Optional[int] = None
    reason_code: str = ""
    reason: str = ""
    est_duration_s: float = 0.0
    predicted_end_fk: Mapping[str, Any] = field(default_factory=dict)
    provenance: str = "pure_rgb_fk"

    def __post_init__(self) -> None:
        validate_provenance(self.provenance)
        _assert_no_leak_keys(self.predicted_end_fk, context="DryRunReport.predicted_end_fk")


# ---------------------------------------------------------------------------
# Structural Protocols (Zero Circular Coupling Across Branches)
# ---------------------------------------------------------------------------
@runtime_checkable
class MotionExecutionHandle(Protocol):
    """Non-blocking handle to an active motion cell in System-0."""

    def remaining_est_s(self) -> float: ...
    def progress_frac(self) -> float: ...
    def is_commit_locked(self) -> bool: ...
    def predicted_terminal_fk(self) -> Mapping[str, Any]: ...
    def arm_statuses(self) -> Dict[str, ArmStatus]: ...
    def rolled_back_grippers(self) -> Dict[str, float]: ...


@runtime_checkable
class Sys1PerceptionProtocol(Protocol):
    """Speculative SAM 3 perception prefetch & frame-fresh consumption."""

    def prefetch_perception(self, req: PrefetchRequest) -> Future[PrefetchResult]: ...
    def consume_prefetched(
        self,
        query: str,
        *,
        op_kind: Literal["find", "measure"],
        cam: Optional[str] = None,
        min_frame_id: int = 0,
    ) -> Optional[PrefetchResult]: ...
    def invalidate_before(self, frame_id: int) -> None: ...


@runtime_checkable
class Sys1VerifierProtocol(Protocol):
    """Async JEV intermediate subgoal verifier & batch target corroborator."""

    def verify_subgoal_async(self, req: SubgoalVerifyRequest) -> Future[JevVerdict]: ...
    def corroborate_plan_batch(self, req: BatchCorroborateRequest) -> Future[JevVerdict]: ...


@runtime_checkable
class Sys0MotionProtocol(Protocol):
    """System-0 dry_run validator and sub-ms mid-motion preemption gateway."""

    def dry_run_cell(
        self,
        cell_ops: Sequence[Mapping[str, Any]],
        predicted_start_fk: Mapping[str, Any],
        rgb_scene_geom: Mapping[str, Any],
    ) -> DryRunReport: ...

    def request_preempt(self, event: DisturbanceEvent) -> PreemptReceipt: ...


# ---------------------------------------------------------------------------
# Transparent Full-Chain End-to-End Latency Breakdown
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EpisodeLatencyBreakdown:
    """Honest, conservation-verified wall-clock latency & speedup attribution."""

    mode: ExecutionMode
    clock_mode: SimClockMode
    completion_time_s: float
    sim_motion_s: float
    cloud_wait_s: float
    render_s: float
    perception_wait_s: float
    perception_s: float
    sys0_plan_s: float
    overhead_s: float
    turns: int
    avg_turns: float
    idle_wait_ratio: float
    sim_steps: int
    first_turn_ttft_s: Optional[float] = None

    # Speedup attribution (overlapped / saved time, never subtracted from completion_time_s)
    overlap_saved_s: float = 0.0
    wasted_speculative_cloud_s: float = 0.0
    stream_ast_lead_s: float = 0.0
    prefetch_saved_s: float = 0.0
    prefetch_hits: int = 0
    prefetch_misses: int = 0
    k2_standby_launches: int = 0
    k2_zero_wait_swaps: int = 0
    k2_standby_discards: int = 0
    k2_dry_run_rejects: int = 0
    jev_checks_dispatched: int = 0
    jev_turns_saved: int = 0
    jev_constrained_rechecks: int = 0
    preempt_count: int = 0
    preempt_deferred_commit_lock: int = 0
    preempt_reaction_ms_p50: float = 0.0
    clock_redline_violations: int = 0

    # Wave-12 rev 503 #6 D4 fine-grained telemetry & model/token attribution
    cloud_ttft_s: float = 0.0
    cloud_decode_s: float = 0.0
    ipc_poll_s: float = 0.0
    compaction_s: float = 0.0
    async_compaction_bg_s: float = 0.0
    chunk_k_mean: float = 1.0
    get_obs_calls: int = 0
    take_action_calls: int = 0
    model_call_counts: Dict[str, int] = field(default_factory=dict)
    model_ratios: Dict[str, float] = field(default_factory=dict)
    effort_ratios: Dict[str, float] = field(default_factory=dict)
    token_usage_by_model: Dict[str, Dict[str, int]] = field(default_factory=dict)
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    prompt_tokens: int = 0
    prompt_cache_hit_ratio: float = 0.0
    k2_late_bound_launches: int = 0
    k2_late_bound_commits: int = 0
    k2_late_bound_bind_ms_p50: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def mono_now(clock: Optional[Callable[[], float]] = None) -> float:
    return time.monotonic() if clock is None else float(clock())
