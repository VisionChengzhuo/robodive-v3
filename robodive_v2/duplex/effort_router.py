"""General, State-Driven Adaptive Reasoning Effort Router v2 (`rev 439` compliant).

Wave-7 upgrades grounded in live Wave-6b telemetry (`#314/#318/#331/#332/#340`):
1. **Downward-only ceiling invariant**: NEVER routes above `base_effort` (`high` / `xhigh`).
   `sync_baseline` and `--adaptive-effort off/fixed` are strictly locked to `mode="fixed"`.
2. **Cache-Aware Monotonic 2-Tier Hysteresis + Real-Time `OnlineLatencyWindow`**:
   - Server-side prefix cache buckets by `(model, reasoning.effort)`; ping-ponging across
     3 tiers shatters cache and low-effort short code splits turns on `base=high`.
   - `OnlineLatencyWindow` tracks live rolling P50 per effort level; `adaptive_v2_safe`
     auto-locks foreground to `base_effort` when `p50(base) - p50(cruise) < min_latency_gain_s`
     (1.2s — preserving `high` on single-arm LIBERO while entering monotonic `medium` on
     dual-arm RoboDojo where `xhigh - medium ≈ 3.2-6.0s`!).
3. **Surgical `classify_stdout_unlocalized`**:
   - Eliminates benign `<20mm` / single-view `⚠` false escalations (~27% of RoboDojo `xhigh`
     calls!) while still escalating on genuine `not found`, `rough`, `partly hidden`,
     `NotExecuted`, `NO EFFECT`, `BLOCKED`, or `>=20mm` triangulation warnings.
4. **K=2 True-Overlap & Consecutive-Reject Circuit Breaker (`should_spawn_k2`)**:
   - Eliminates 98% of wasted short-hop K=2 proxy floods (`est_remaining_s < p50(k2_eff) + 0.5s`
     or `k2_consecutive_rejects >= 2` or half-stream while holding) while keeping 100% of
     high-ROI K=2 overlap on long physical motions.
5. **Short-Code Turn-Inflation Breaker + Exponential Backoff Cooldown (`2 -> 4 -> LOCKED_BASE`)**
   + `VERIFY_FINISH_HIGH_EFFORT` (0 ms tax on true successes).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import re
import threading
from typing import Any, Deque, Dict, Literal, Mapping, Optional, Tuple

from .contracts import (
    DEFAULT_CASCADE_FAST_MODEL,
    validate_downward_cascade_model,
)

EffortLevel = Literal["none", "low", "medium", "high", "xhigh"]
CascadeTier = Literal["tier_h", "tier_f"]
EffortRoutingMode = Literal[
    "fixed",
    "adaptive_safe",
    "adaptive_fast",
    "adaptive_fast_w12",
    "adaptive_med_w12",
    "adaptive_v2_safe",
    "adaptive_med_escalate",
    "adaptive_v3_cascade",
]

_EFFORT_RANK: Dict[str, int] = {
    "none": -1,
    "low": 0,
    "medium": 1,
    "high": 2,
    "xhigh": 3,
}


def is_qwen_flash_model(model_name: Optional[str]) -> bool:
    """Return True for Qwen flash cascade models requiring `reasoning_effort='none'` (#94)."""
    clean = str(model_name or "").strip().lower()
    return ("qwen" in clean) and ("flash" in clean)


def is_zero_thinking_fast_model(model_name: Optional[str]) -> bool:
    """Return True for verified fast cascade models whose optimal zero-thinking effort is `'none'` (#94/#104/#105)."""
    clean = str(model_name or "").strip().lower()
    if is_qwen_flash_model(clean):
        return True
    return clean in ("gpt-5.6-luna", "gpt-5.4-nano")
_RANK_TO_EFFORT: Dict[int, EffortLevel] = {v: k for k, v in _EFFORT_RANK.items()}  # type: ignore[misc]

_RAY_DEV_MM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*mm\b", re.IGNORECASE)
_RAY_DEV_CM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*cm\b", re.IGNORECASE)
_TRUE_RAY_DEV_MM_RE = re.compile(
    r"(?:rays?\s+(?:pass\s+)?(\d+(?:\.\d+)?)\s*mm\s+apart|±\s*(\d+(?:\.\d+)?)\s*mm\b)",
    re.IGNORECASE,
)
_TRUE_RAY_DEV_CM_RE = re.compile(
    r"(?:rays?\s+(?:pass\s+)?(\d+(?:\.\d+)?)\s*cm\s+apart|±\s*(\d+(?:\.\d+)?)\s*cm\b)",
    re.IGNORECASE,
)
_WORD_ROUGH_RE = re.compile(r"\brough\b", re.IGNORECASE)
_THING_HDR_RE = re.compile(r"Thing#(\d+)\b", re.IGNORECASE)
_NON_THING_HDR_RE = re.compile(r"(?:\bSpot\s*\(|^\s*(?:Move|Grip|Both)\b)", re.IGNORECASE)
_SPOT_RE = re.compile(r"\bSpot\s*\(", re.IGNORECASE)
_MULTI_VIEW_RE = re.compile(r"\b[2-9]\s+views?\b", re.IGNORECASE)
_SINGLE_VIEW_WARN_RE = re.compile(r"(?:1\s+view\s*\(|height\s+guessed|take\s+its\s+size\s+as\s+rough)", re.IGNORECASE)
_SELF_CORR_RE = re.compile(
    r"\b(wait|actually|mistake|wrong|re-check|recheck|let me check|failed|didn't work|did not work)\b",
    re.IGNORECASE,
)


class RouterPhase(str, Enum):
    BASE_WARM = "base_warm"
    CRUISE_DOWN = "cruise_down"
    LOCKED_BASE = "locked_base"


def normalize_effort(effort: Optional[str], *, default: EffortLevel = "high") -> EffortLevel:
    key = str(effort or default).strip().lower()
    if key in _EFFORT_RANK:
        return key  # type: ignore[return-value]
    return default


def clamp_effort_downward(requested: str, *, ceiling: str) -> EffortLevel:
    """Clamp `requested` strictly at or below `ceiling` (NEVER routes upward!)."""
    req_norm = normalize_effort(requested)
    ceil_norm = normalize_effort(ceiling)
    r_rank = min(_EFFORT_RANK[req_norm], _EFFORT_RANK[ceil_norm])
    return _RANK_TO_EFFORT[r_rank]


def classify_stdout_unlocalized(stdout: str, *, ray_mm_thresh: float = 20.0) -> bool:
    """Surgical check for genuine localization/execution risk (ignores benign `<20mm` `⚠`)."""
    txt = str(stdout or "")
    if not txt:
        return False
    low = txt.lower()
    if any(tok in low for tok in ("not found", "partly hidden", "rough", "notexecuted", "no effect", "blocked")):
        return True
    if "⚠" in txt:
        # Escalate on `⚠` ONLY if an explicit geometric disagreement >= ray_mm_thresh is reported
        # (suppresses benign single-view `⚠` notices that caused 85 false escalations in Wave-6b).
        for m in _RAY_DEV_MM_RE.finditer(txt):
            try:
                if float(m.group(1)) >= ray_mm_thresh:
                    return True
            except ValueError:
                pass
        for m in _RAY_DEV_CM_RE.finditer(txt):
            try:
                if float(m.group(1)) * 10.0 >= ray_mm_thresh:
                    return True
            except ValueError:
                pass
    return False


def classify_stdout_hard_unlocalized_v2(stdout: str, *, ray_mm_thresh: float = 20.0) -> bool:
    """Wave-12 surgical unlocalized classifier (`adaptive_fast_w12`, #885/#886).

    Fixes two false-escalation bugs in `classify_stdout_unlocalized`:
    1. Matches ONLY genuine ray/stereo disagreement (`rays ... mm apart`, `±...mm`) instead of
       unrelated height/size notes like `100 mm above the table`.
    2. Uses word-boundary `\\brough\\b` (never matching `"through"`), and separates primary vs
       secondary 1-view notices: always escalates on `NOT FOUND`, `partly hidden`,
       `cameras agree only roughly`, `on the robot`, hard execution failures, ray dev `>=20mm`,
       or when `Thing#1` (or all localized entities) has a 1-view/rough warning; exempts ONLY
       when a clean `>=2 views` primary entity is localized and only secondary `Thing#2+` has a
       benign `1 view (...): height guessed` notice.
    """
    txt = str(stdout or "")
    if not txt:
        return False
    low = txt.lower()
    if any(
        tok in low
        for tok in (
            "not found",
            "partly hidden",
            "cameras agree only roughly",
            "on the robot",
            "notexecuted",
            "no effect",
            "blocked",
        )
    ):
        return True
    def _has_large_ray_dev(s: str) -> bool:
        for m in _TRUE_RAY_DEV_MM_RE.finditer(s):
            raw_v = m.group(1) or m.group(2)
            if raw_v is not None:
                try:
                    if float(raw_v) >= ray_mm_thresh:
                        return True
                except ValueError:
                    pass
        for m in _TRUE_RAY_DEV_CM_RE.finditer(s):
            raw_v = m.group(1) or m.group(2)
            if raw_v is not None:
                try:
                    if float(raw_v) * 10.0 >= ray_mm_thresh:
                        return True
                except ValueError:
                    pass
        return False

    # Group lines by `Thing#<k>` header; reset `cur_idx = None` on any non-Thing entity (`Spot (`,
    # `Move`, `Grip`, `Both`) so manual triangulation `Spot (...) rays >=20mm apart` is NEVER
    # swallowed into a preceding secondary `Thing#2+ (1 view)` block (#948 ER-67).
    blocks: list[tuple[Optional[int], str]] = []
    cur_idx: Optional[int] = None
    cur_lines: list[str] = []
    for ln in txt.splitlines():
        hm = _THING_HDR_RE.search(ln)
        if hm is not None:
            if cur_lines:
                blocks.append((cur_idx, "\n".join(cur_lines)))
            cur_idx = int(hm.group(1))
            cur_lines = [ln]
        elif _NON_THING_HDR_RE.search(ln) is not None:
            if cur_lines:
                blocks.append((cur_idx, "\n".join(cur_lines)))
            cur_idx = None
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    if cur_lines:
        blocks.append((cur_idx, "\n".join(cur_lines)))

    # Wave-12b/c (#924/#930/#948): check >=20mm ray/uncertainty per block so secondary `Thing#2+ (1 view) ±37mm`
    # does not short-circuit before primary/secondary 1-view filtering, while Thing#1 / Spot / >=2 views
    # blocks still strictly escalate on >=20mm.
    for b_idx, b_txt in blocks:
        b_is_secondary_1view = (
            b_idx is not None
            and b_idx >= 2
            and bool(_SINGLE_VIEW_WARN_RE.search(b_txt))
            and (not bool(_MULTI_VIEW_RE.search(b_txt)))
        )
        if (not b_is_secondary_1view) and _has_large_ray_dev(b_txt):
            return True

    has_rough_or_1view = bool(_WORD_ROUGH_RE.search(txt) or _SINGLE_VIEW_WARN_RE.search(txt))
    if not has_rough_or_1view:
        return False

    # Wave-12c (#948 ER-67): if manual pixel triangulation (`Spot (`) co-occurs with a 1-view/rough
    # notice in the same turn, keep `high` precision (0% impact on clean multi-view `measure()` turns).
    if _SPOT_RE.search(txt) is not None:
        return True

    has_clean_primary_multi_view = False
    for b_idx, b_txt in blocks:
        b_has_warn = bool(_WORD_ROUGH_RE.search(b_txt) or _SINGLE_VIEW_WARN_RE.search(b_txt) or ("⚠" in b_txt))
        b_multi = bool(_MULTI_VIEW_RE.search(b_txt))
        if b_idx == 1:
            if b_has_warn:
                return True
            if b_multi:
                has_clean_primary_multi_view = True
        elif b_idx is None:
            # Non-Thing# line (e.g. Spot or raw diagnostic) with rough/1-view -> fail-closed high
            if b_has_warn:
                return True
            if b_multi:
                has_clean_primary_multi_view = True
        else:
            # Secondary Thing#2+: only benign `1 view (...): height guessed` / size-rough allowed
            # (other unknown `⚠` without `1 view` stays high)
            if ("⚠" in b_txt) and (not _SINGLE_VIEW_WARN_RE.search(b_txt)):
                return True

    return not has_clean_primary_multi_view


class OnlineLatencyWindow:
    """Process-shared rolling P50 latency window per effort tier."""

    def __init__(self, maxlen: int = 24) -> None:
        self._lock = threading.Lock()
        self._buf: Dict[str, Deque[float]] = {k: deque(maxlen=max(4, int(maxlen))) for k in _EFFORT_RANK}

    def observe(self, effort: str, latency_s: float) -> None:
        eff = normalize_effort(effort)
        if float(latency_s) >= 0.0:
            with self._lock:
                self._buf[eff].append(float(latency_s))

    def p50(self, effort: str, default: float) -> float:
        eff = normalize_effort(effort)
        with self._lock:
            xs = sorted(self._buf[eff])
        return xs[len(xs) // 2] if len(xs) >= 3 else float(default)

    def sample_count(self, effort: str) -> int:
        eff = normalize_effort(effort)
        with self._lock:
            return len(self._buf[eff])


_PROCESS_LATENCY_WINDOW = OnlineLatencyWindow(maxlen=32)


@dataclass(frozen=True)
class EffortRoutingContext:
    """100% task/object/benchmark-agnostic runtime state snapshot for per-turn effort selection."""

    turn_index: int  # 0-based (0 = Turn 1 initial scene exploration)
    is_k2_standby: bool = False
    prev_had_error: bool = False
    prev_motion_not_clean: bool = False
    prev_hard_anomaly: bool = False
    prev_grasp_empty: bool = False
    prev_disturbance: bool = False
    prev_instruction_changed: bool = False
    prev_had_contact_zoom: bool = False
    prev_had_unlocalized_or_rough: bool = False
    measured_thing_count: int = 0
    holding_now: bool = False
    is_bimanual: bool = False
    low_budget_urgency: bool = False
    verify_finish_escalation: bool = False
    # Optional Wave-7 signals (backward-compatible defaults)
    prev_code_len: int = 0
    prev_motion_calls: int = 0
    prev_reply_text: str = ""
    prev_stdout: str = ""
    # Optional Wave-12 BRACE 4-hazard signals (100% task/object-agnostic)
    prev_stuck: bool = False
    context_usage_frac: float = 0.0
    remaining_turns_frac: float = 1.0


@dataclass
class BraceHazardState:
    """Task-agnostic BRACE 4-hazard EMA state (churn, stall, context, slo)."""

    hazard_churn: float = 0.0
    hazard_stall: float = 0.0
    hazard_context: float = 0.0
    hazard_slo: float = 0.0
    ema_alpha: float = 0.45

    def reset(self) -> None:
        self.hazard_churn = 0.0
        self.hazard_stall = 0.0
        self.hazard_context = 0.0
        self.hazard_slo = 0.0

    def update(
        self,
        *,
        churn_obs: float,
        stall_obs: float,
        context_frac: float,
        remaining_turns_frac: float,
    ) -> Dict[str, float]:
        a = self.ema_alpha
        self.hazard_churn = max(0.0, min(1.0, (1.0 - a) * self.hazard_churn + a * max(0.0, min(1.0, churn_obs))))
        self.hazard_stall = max(0.0, min(1.0, (1.0 - a) * self.hazard_stall + a * max(0.0, min(1.0, stall_obs))))
        self.hazard_context = max(0.0, min(1.0, float(context_frac)))
        self.hazard_slo = max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, float(remaining_turns_frac)))))
        return self.snapshot()

    def snapshot(self) -> Dict[str, float]:
        return {
            "hazard_churn": round(self.hazard_churn, 4),
            "hazard_stall": round(self.hazard_stall, 4),
            "hazard_context": round(self.hazard_context, 4),
            "hazard_slo": round(self.hazard_slo, 4),
        }


@dataclass(frozen=True)
class EffortDecision:
    """Selected reasoning effort, cascade tier, target model, and routing reason."""

    effort: EffortLevel
    reason: str
    escalated: bool = False
    tier: CascadeTier = "tier_h"
    target_model: Optional[str] = None
    hazard_snapshot: Optional[Dict[str, float]] = None


class AdaptiveEffortRouter:
    """Thread-safe downward-only reasoning effort router v2 with full telemetry & K=2 gate."""

    def __init__(
        self,
        *,
        mode: EffortRoutingMode = "fixed",
        base_effort: str = "high",
        periodic_full_check_interval: int = 4,
        latency_window: Optional[OnlineLatencyWindow] = None,
        min_latency_gain_s: float = 2.0,
        k2_overlap_margin_s: float = 0.5,
        k2_max_consecutive_rejects: int = 2,
        ceiling_model: Optional[str] = None,
        cascade_fast_model: Optional[str] = None,
        cascade_fast_effort: str = "low",
        dev_proxy_only: bool = False,
        brace_lock_on_strike3: bool = True,
        brace_anomaly1_turns: int = 2,
        brace_anomaly2_turns: int = 4,
        brace_decay_clean_turns: int = 2,
        brace_turn0_base: bool = True,
        brace_long_horizon_lock_turn: int = 0,
        brace_cum_anomaly_lock: int = 0,
    ) -> None:
        clean_mode = str(mode or "fixed").strip().lower()
        if clean_mode not in (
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
        ):
            raise ValueError(f"Unknown effort_routing_mode={mode!r}")
        self.mode: EffortRoutingMode = clean_mode  # type: ignore[assignment]
        self.base_effort: EffortLevel = normalize_effort(base_effort)
        self.periodic_full_check_interval: int = max(2, int(periodic_full_check_interval))
        # Per-episode latency window in v3 cascade eliminates cross-episode state drift (#6 audit note)
        self._owns_lat_win: bool = latency_window is None and self.mode in (
            "adaptive_v3_cascade",
            "adaptive_same_low",
            "adaptive_same_med",
            "adaptive_same_high",
        )
        self.lat_win: OnlineLatencyWindow = (
            OnlineLatencyWindow(maxlen=24) if self._owns_lat_win else (latency_window or _PROCESS_LATENCY_WINDOW)
        )
        self.min_latency_gain_s: float = max(0.0, float(min_latency_gain_s))
        self.k2_overlap_margin_s: float = max(0.0, float(k2_overlap_margin_s))
        self.k2_max_consecutive_rejects: int = max(1, int(k2_max_consecutive_rejects))
        self.ceiling_model: Optional[str] = str(ceiling_model).strip() if ceiling_model else None
        self.dev_proxy_only: bool = bool(dev_proxy_only)
        self.brace_lock_on_strike3: bool = bool(brace_lock_on_strike3)
        self.brace_anomaly1_turns: int = max(1, int(brace_anomaly1_turns))
        self.brace_anomaly2_turns: int = max(1, int(brace_anomaly2_turns))
        self.brace_decay_clean_turns: int = max(1, int(brace_decay_clean_turns))
        self.brace_turn0_base: bool = bool(brace_turn0_base)
        self.brace_long_horizon_lock_turn: int = max(0, int(brace_long_horizon_lock_turn))
        self.brace_cum_anomaly_lock: int = max(0, int(brace_cum_anomaly_lock))
        self.cascade_fast_model: Optional[str] = None
        if self.mode == "adaptive_v3_cascade":
            chosen_fast = str(cascade_fast_model or DEFAULT_CASCADE_FAST_MODEL).strip()
            self.cascade_fast_model = validate_downward_cascade_model(
                ceiling_model=self.ceiling_model or "gpt-6.2-astra",
                fast_model=chosen_fast,
                dev_proxy_only=self.dev_proxy_only,
            )
        elif cascade_fast_model:
            self.cascade_fast_model = validate_downward_cascade_model(
                ceiling_model=self.ceiling_model or "gpt-6.2-astra",
                fast_model=str(cascade_fast_model).strip(),
                dev_proxy_only=self.dev_proxy_only,
            )
        if self.mode == "adaptive_same_low":
            eff_fast_raw = "low"
        elif self.mode == "adaptive_same_med":
            eff_fast_raw = "medium"
        elif self.mode == "adaptive_same_high":
            eff_fast_raw = "high"
        else:
            eff_fast_raw = str(cascade_fast_effort or "low").strip().lower()
            # #94/#104/#105 live probe: qwen*-flash / gpt-5.6-luna / gpt-5.4-nano use reasoning_effort="none" (reas=0)
            if self.cascade_fast_model and is_zero_thinking_fast_model(self.cascade_fast_model) and eff_fast_raw == "low":
                eff_fast_raw = "none"
        self.fast_effort: EffortLevel = clamp_effort_downward(eff_fast_raw, ceiling=self.base_effort)

        self.cruise_effort: EffortLevel = (
            clamp_effort_downward("medium", ceiling=self.base_effort)
            if self.mode in ("adaptive_safe", "adaptive_med_w12", "adaptive_v2_safe", "adaptive_med_escalate", "adaptive_same_med")
            else (
                self.fast_effort
                if self.mode in ("adaptive_v3_cascade", "adaptive_same_low", "adaptive_same_high")
                else clamp_effort_downward("low", ceiling=self.base_effort)
            )
        )
        self._enter_clean_streak: int = 1 if self.base_effort == "xhigh" else 2

        self._lock = threading.Lock()
        self._consecutive_downshifted: int = 0
        self._phase: RouterPhase = RouterPhase.BASE_WARM
        self._clean_streak: int = 0
        self._mild_short_streak: int = 0
        self._short_code_streak: int = 0
        self._cooldown_left: int = 0
        self._backoff_stage: int = 0
        self._brace_strike: int = 0
        self._cum_anomalies: int = 0
        self._brace_hazard = BraceHazardState()
        self._base_code_len_ema: float = 0.0
        self._last_fg_effort: Optional[EffortLevel] = None
        self._k2_consecutive_rejects: int = 0
        self._k2_gate_skips: int = 0
        self._effort_switches: int = 0
        self._call_counts: Dict[str, int] = {"none": 0, "low": 0, "medium": 0, "high": 0, "xhigh": 0}
        self._k2_call_counts: Dict[str, int] = {"none": 0, "low": 0, "medium": 0, "high": 0, "xhigh": 0}
        self._latency_sum_s: Dict[str, float] = {"none": 0.0, "low": 0.0, "medium": 0.0, "high": 0.0, "xhigh": 0.0}
        self._latency_counts: Dict[str, int] = {"none": 0, "low": 0, "medium": 0, "high": 0, "xhigh": 0}
        self._model_call_counts: Dict[str, int] = {}
        self._model_latency_sum_s: Dict[str, float] = {}
        self._model_latency_counts: Dict[str, int] = {}
        self._token_usage_by_model: Dict[str, Dict[str, int]] = {}
        self._cascade_fallback_counts: Dict[str, int] = {}
        self._escalations: int = 0
        self._verify_finish_intercepts: int = 0

    def reset_episode(self) -> None:
        with self._lock:
            self._consecutive_downshifted = 0
            self._phase = RouterPhase.BASE_WARM
            self._clean_streak = 0
            self._mild_short_streak = 0
            self._short_code_streak = 0
            self._cooldown_left = 0
            self._backoff_stage = 0
            self._brace_strike = 0
            self._cum_anomalies = 0
            self._brace_hazard.reset()
            if self._owns_lat_win:
                self.lat_win = OnlineLatencyWindow(maxlen=24)
            self._model_call_counts.clear()
            self._model_latency_sum_s.clear()
            self._model_latency_counts.clear()
            self._token_usage_by_model.clear()
            self._cascade_fallback_counts.clear()
            self._base_code_len_ema = 0.0
            self._last_fg_effort = None
            self._k2_consecutive_rejects = 0
            self._k2_gate_skips = 0
            self._effort_switches = 0
            for k in self._call_counts:
                self._call_counts[k] = 0
                self._k2_call_counts[k] = 0
                self._latency_sum_s[k] = 0.0
                self._latency_counts[k] = 0
            self._escalations = 0
            self._verify_finish_intercepts = 0

    def should_spawn_k2(
        self,
        est_remaining_motion_s: float,
        *,
        holding_now: bool = False,
        stream_done: bool = True,
        is_bimanual: bool = False,
    ) -> Tuple[bool, EffortLevel, str]:
        """True-overlap & consecutive-reject K=2 admission gate (active in ALL modes!).

        Prevents wasted K=2 proxy floods on short 1.5-2.5s single-arm motions while
        preserving full K=2 overlap on long 6-15s physical motions.
        """
        # Single-arm (`not is_bimanual`) skips mid-stream holding K=2 to avoid split-turn tax;
        # bimanual (`is_bimanual=True`) tool-use trajectories allow mid-stream K=2 (runtime
        # `k2_block_irreversible_release` + runtime release invalidation strictly guard safety).
        if holding_now and (not stream_done) and (not is_bimanual):
            with self._lock:
                self._k2_gate_skips += 1
            return False, self.base_effort, "k2_skip_holding_midstream"

        with self._lock:
            if self._k2_consecutive_rejects >= self.k2_max_consecutive_rejects:
                self._k2_gate_skips += 1
                return False, self.base_effort, "k2_skip_consecutive_rejects"

        if self.mode in ("adaptive_v3_cascade", "adaptive_same_low", "adaptive_same_med", "adaptive_same_high"):
            if self._phase == RouterPhase.LOCKED_BASE:
                with self._lock:
                    self._k2_gate_skips += 1
                return False, self.base_effort, "k2_skip_locked_base"
            k2_eff: EffortLevel = self.fast_effort
            default_p50 = (
                1.8
                if self.mode == "adaptive_v3_cascade"
                else (2.8 if self.mode == "adaptive_same_low" else (3.8 if self.mode == "adaptive_same_med" else 5.5))
            )
            est_cloud_p50 = self.lat_win.p50(k2_eff, default=default_p50)
        else:
            k2_eff = (
                self.base_effort
                if (self.mode == "fixed" or self._phase == RouterPhase.LOCKED_BASE)
                else (
                    # ER-10 (#364): never drop 3 tiers (`xhigh -> low`) on K=2; floor at `medium` so
                    # K=2 shares the exact same `medium` cache bucket as `CRUISE_DOWN` and avoids
                    # blind IK_HINT/BLK failures while still fitting inside 10-15s long motions!
                    clamp_effort_downward("medium", ceiling=self.base_effort)
                    if self.base_effort == "xhigh"
                    else clamp_effort_downward("low", ceiling=self.base_effort)
                )
            )
            default_p50 = (
                (4.5 if self.base_effort == "high" else 10.0)
                if self.mode == "fixed"
                else (2.8 if self.base_effort == "high" else 7.0)
            )
            est_cloud_p50 = self.lat_win.p50(k2_eff, default=default_p50)
        if float(est_remaining_motion_s) < est_cloud_p50 + self.k2_overlap_margin_s:
            with self._lock:
                self._k2_gate_skips += 1
            return (
                False,
                k2_eff,
                f"k2_skip_no_overlap({est_remaining_motion_s:.2f}s<{est_cloud_p50 + self.k2_overlap_margin_s:.2f}s)",
            )
        return True, k2_eff, ("k2_fixed_overlapped" if self.mode == "fixed" else "k2_speculative_low_overlapped")

    def record_k2_outcome(self, *, accepted: bool) -> None:
        with self._lock:
            if accepted:
                self._k2_consecutive_rejects = 0
            else:
                self._k2_consecutive_rejects += 1

    def _escalate_v2(self, reason: str, *, lock_episode: bool = False) -> EffortDecision:
        self._clean_streak = 0
        self._short_code_streak = 0
        if self._phase == RouterPhase.LOCKED_BASE:
            # Wave-9 Codex #2 fix: LOCKED_BASE is permanently sticky for the remainder of the episode;
            # a later hard anomaly must NEVER demote LOCKED_BASE back to BASE_WARM!
            return EffortDecision(effort=self.base_effort, reason=reason, escalated=True)
        if self._phase == RouterPhase.CRUISE_DOWN:
            self._backoff_stage += 1
        max_stage = 6 if self.base_effort == "xhigh" else 3
        if lock_episode or self._backoff_stage >= max_stage:
            self._phase = RouterPhase.LOCKED_BASE
        else:
            self._phase = RouterPhase.BASE_WARM
            self._cooldown_left = min(4, 2 * self._backoff_stage)  # bounded cooldown
        return EffortDecision(effort=self.base_effort, reason=reason, escalated=True)

    def select_effort(self, ctx: EffortRoutingContext) -> EffortDecision:
        """Choose reasoning effort strictly at or below `self.base_effort`."""
        if self.mode == "fixed":
            return EffortDecision(effort=self.base_effort, reason="fixed_mode", escalated=False)

        if ctx.is_k2_standby:
            if self.mode in ("adaptive_v3_cascade", "adaptive_same_low", "adaptive_same_med", "adaptive_same_high"):
                if self._phase == RouterPhase.LOCKED_BASE:
                    return EffortDecision(
                        effort=self.base_effort,
                        reason="k2_locked_base",
                        escalated=False,
                        tier="tier_h",
                        target_model=self.ceiling_model,
                    )
                return EffortDecision(
                    effort=self.fast_effort,
                    reason=(
                        "k2_fast_companion_cascade"
                        if self.mode == "adaptive_v3_cascade"
                        else f"k2_same_model_{self.fast_effort}"
                    ),
                    escalated=False,
                    tier="tier_f",
                    target_model=(
                        self.cascade_fast_model
                        if self.mode == "adaptive_v3_cascade"
                        else self.ceiling_model
                    ),
                )
            if self._phase == RouterPhase.LOCKED_BASE:
                return EffortDecision(effort=self.base_effort, reason="k2_locked_base", escalated=False)
            # ER-10 (#364): cap downward drop at `medium` when ceiling is `xhigh` (no 3-tier `xhigh->low` cliff;
            # shares the `medium` prefix-cache slot with foreground `CRUISE_DOWN`).
            if self.base_effort == "xhigh":
                eff = clamp_effort_downward("medium", ceiling=self.base_effort)
                return EffortDecision(effort=eff, reason="k2_speculative_medium", escalated=False)
            eff = clamp_effort_downward("low", ceiling=self.base_effort)
            return EffortDecision(effort=eff, reason="k2_speculative_low", escalated=False)

        if self.mode in ("adaptive_v3_cascade", "adaptive_same_low", "adaptive_same_med", "adaptive_same_high"):
            return self._select_v3_cascade(ctx)
        if self.mode == "adaptive_v2_safe":
            return self._select_v2_safe(ctx)
        if self.mode == "adaptive_med_escalate":
            return self._select_med_escalate(ctx)

        # Classic `adaptive_safe` / `adaptive_fast` (Wave-11d #843/#844: sticky LOCKED_BASE on first runtime anomaly)
        def _lock_base(reason: str) -> EffortDecision:
            with self._lock:
                self._phase = RouterPhase.LOCKED_BASE
            return EffortDecision(effort=self.base_effort, reason=reason, escalated=True)

        if ctx.verify_finish_escalation:
            return _lock_base("verify_finish_high_effort")
        if ctx.turn_index <= 0:
            return EffortDecision(effort=self.base_effort, reason="turn1_initial_explore", escalated=True)
        if ctx.prev_had_error:
            return _lock_base("recover_prev_error")
        if ctx.prev_disturbance:
            return _lock_base("recover_disturbance")
        if ctx.prev_instruction_changed:
            return _lock_base("recover_instruction_change")
        if ctx.prev_hard_anomaly:
            return _lock_base("recover_blocked_or_no_effect")
        if ctx.prev_grasp_empty:
            return _lock_base("recover_empty_grasp")
        if ctx.prev_motion_not_clean:
            if self.mode in ("adaptive_fast_w12", "adaptive_med_w12"):
                # Wave-12 (#885/#886): single mild `short of target` (<=25mm, no BLOCKED/dropped/slip)
                # gets 1-turn high/xhigh cooldown; 2 consecutive mild shorts permanently lock LOCKED_BASE.
                with self._lock:
                    self._mild_short_streak += 1
                    ms = self._mild_short_streak
                if ms >= 2:
                    return _lock_base("recover_repeated_short_of_target")
                return EffortDecision(effort=self.base_effort, reason="recover_single_short_cooldown", escalated=True)
            return _lock_base("recover_blocked_or_no_effect")
        if self.mode in ("adaptive_fast_w12", "adaptive_med_w12"):
            with self._lock:
                self._mild_short_streak = 0
        with self._lock:
            is_locked_base = self._phase == RouterPhase.LOCKED_BASE
        if is_locked_base:
            return EffortDecision(effort=self.base_effort, reason="locked_base_for_episode", escalated=False)
        if ctx.prev_had_contact_zoom:
            return EffortDecision(effort=self.base_effort, reason="recover_contact_zoom", escalated=True)
        if self.mode in ("adaptive_fast_w12", "adaptive_med_w12"):
            unloc = (
                classify_stdout_hard_unlocalized_v2(ctx.prev_stdout)
                if ctx.prev_stdout
                else ctx.prev_had_unlocalized_or_rough
            )
        else:
            unloc = ctx.prev_had_unlocalized_or_rough or (
                classify_stdout_unlocalized(ctx.prev_stdout) if ctx.prev_stdout else False
            )
        if unloc:
            return EffortDecision(effort=self.base_effort, reason="recover_unlocalized_or_rough", escalated=True)
        if ctx.measured_thing_count < 2:
            return EffortDecision(effort=self.base_effort, reason="explore_unmeasured_scene", escalated=True)
        if ctx.holding_now and (not ctx.is_bimanual):
            # Wave-8c P1-6: decoupled from effort level -> keyed purely on arm capability!
            # Single-arm precision carry/release locks base_effort; bimanual tool-use cruises cleanly.
            return EffortDecision(effort=self.base_effort, reason="holding_precision_base", escalated=True)
        if ctx.low_budget_urgency:
            return EffortDecision(effort=self.base_effort, reason="late_turn_or_step_urgency", escalated=True)

        with self._lock:
            consec = self._consecutive_downshifted
        if consec >= self.periodic_full_check_interval:
            return EffortDecision(effort=self.base_effort, reason="periodic_full_effort_check", escalated=True)

        if self.mode == "adaptive_safe":
            eff = clamp_effort_downward("medium", ceiling=self.base_effort)
            return EffortDecision(effort=eff, reason="clean_routine_medium", escalated=False)
        if self.mode == "adaptive_med_w12":
            eff = clamp_effort_downward("medium", ceiling=self.base_effort)
            return EffortDecision(effort=eff, reason="clean_localized_medium", escalated=False)

        eff = clamp_effort_downward("low", ceiling=self.base_effort)
        return EffortDecision(effort=eff, reason="clean_localized_low", escalated=False)

    def _select_v2_safe(self, ctx: EffortRoutingContext) -> EffortDecision:
        """Cache-aware monotonic 2-tier hysteresis router (`BASE_WARM -> CRUISE_DOWN -> LOCKED_BASE`)."""
        hard_unloc = ctx.prev_had_unlocalized_or_rough or classify_stdout_unlocalized(ctx.prev_stdout)
        with self._lock:
            # Update short-code turn-inflation telemetry
            if ctx.turn_index > 0 and ctx.prev_code_len > 0:
                clen = float(ctx.prev_code_len)
                if self._last_fg_effort == self.base_effort:
                    self._base_code_len_ema = (
                        clen if self._base_code_len_ema <= 0.0 else (0.7 * self._base_code_len_ema + 0.3 * clen)
                    )
                elif self._last_fg_effort == self.cruise_effort:
                    shrunk = self._base_code_len_ema > 0.0 and clen < 0.55 * self._base_code_len_ema
                    self._short_code_streak = (
                        (self._short_code_streak + 1) if (ctx.prev_motion_calls <= 1 and shrunk) else 0
                    )

            # Hard safety floor: immediately return to warmed base_effort bucket
            if ctx.turn_index <= 0:
                return EffortDecision(effort=self.base_effort, reason="turn1_initial_explore", escalated=True)
            if ctx.verify_finish_escalation:
                return self._escalate_v2("verify_finish_high_effort", lock_episode=True)
            if (
                ctx.prev_had_error
                or ctx.prev_hard_anomaly
                or ctx.prev_grasp_empty
                or ctx.prev_disturbance
                or ctx.prev_instruction_changed
                or ctx.prev_had_contact_zoom
            ):
                return self._escalate_v2("recover_hard_runtime_anomaly")
            if self._short_code_streak >= 2:
                return self._escalate_v2("turn_inflation_breaker", lock_episode=True)
            if self._phase == RouterPhase.LOCKED_BASE:
                return EffortDecision(effort=self.base_effort, reason="locked_base_for_episode", escalated=False)

            # Surgical unlocalized / unmeasured / uncertainty / budget urgency check
            if hard_unloc:
                return self._escalate_v2("recover_hard_unlocalized")
            if ctx.measured_thing_count < 2:
                return EffortDecision(effort=self.base_effort, reason="explore_unmeasured_scene", escalated=True)
            if ctx.holding_now and (not ctx.is_bimanual):
                # Wave-8c P1-6: decoupled from effort level -> keyed purely on arm capability!
                return EffortDecision(effort=self.base_effort, reason="holding_precision_base", escalated=True)
            if ctx.low_budget_urgency:
                return EffortDecision(effort=self.base_effort, reason="late_turn_or_step_urgency", escalated=True)
            if ctx.prev_reply_text and _SELF_CORR_RE.search(ctx.prev_reply_text):
                return self._escalate_v2("recover_self_correction")

            # Live latency-gain break-even check: do NOT downshift (and break cache!) when
            # real-time gateway gain < min_latency_gain_s (e.g. LIBERO high->medium = 0.64s < 1.2s).
            default_base_p50 = 10.7 if self.base_effort == "xhigh" else 4.6
            default_cruise_p50 = 7.2 if self.base_effort == "xhigh" else 3.9
            gain_s = self.lat_win.p50(self.base_effort, default_base_p50) - self.lat_win.p50(
                self.cruise_effort, default_cruise_p50
            )
            if gain_s < self.min_latency_gain_s:
                return EffortDecision(
                    effort=self.base_effort,
                    reason=f"insufficient_latency_gain({gain_s:.2f}s)",
                    escalated=False,
                )

            # Monotonic dwell in CRUISE_DOWN (zero periodic ping-pong!);
            # Wave-8b Fix-B (#482/#483): decay `_backoff_stage` after 2 consecutive clean cruise turns
            # so long 20-30 turn episodes recover cleanly from sporadic early bumps instead of locking!
            if self._phase == RouterPhase.CRUISE_DOWN:
                self._clean_streak += 1
                if self._clean_streak >= 2 and self._backoff_stage > 0:
                    self._backoff_stage = max(0, self._backoff_stage - 1)
                    self._clean_streak = 0
                return EffortDecision(effort=self.cruise_effort, reason="cruise_dwell_medium", escalated=False)

            if self._cooldown_left > 0:
                self._cooldown_left -= 1
                return EffortDecision(
                    effort=self.base_effort,
                    reason=f"backoff_cooldown({self._cooldown_left})",
                    escalated=False,
                )

            self._clean_streak += 1
            if self._clean_streak >= self._enter_clean_streak:
                self._phase = RouterPhase.CRUISE_DOWN
                return EffortDecision(effort=self.cruise_effort, reason="enter_cruise_medium", escalated=False)
            return EffortDecision(
                effort=self.base_effort,
                reason=f"wait_clean_streak({self._clean_streak}/{self._enter_clean_streak})",
                escalated=False,
            )

    def _select_med_escalate(self, ctx: EffortRoutingContext) -> EffortDecision:
        """rev 439 downward-only `medium`-default + anomaly-escalation router (NEVER drops to `low`).

        Clean episodes stay 100% in `medium` (zero mid-episode bucket flip / 100% prefix KV cache).
        Any runtime error, hard anomaly, rough/unlocalized `t.warning`, empty grasp, disturbance,
        instruction change, contact_zoom, verify_finish, or late-turn urgency immediately escalates
        to full `base_effort` for 2 consecutive recovery turns until clean execution resumes.
        """
        hard_unloc = ctx.prev_had_unlocalized_or_rough or classify_stdout_unlocalized(ctx.prev_stdout)
        need_base = (
            ctx.verify_finish_escalation
            or ctx.prev_had_error
            or ctx.prev_hard_anomaly
            or ctx.prev_grasp_empty
            or ctx.prev_disturbance
            or ctx.prev_instruction_changed
            or ctx.prev_had_contact_zoom
            or hard_unloc
            or ctx.low_budget_urgency
        )
        with self._lock:
            if need_base:
                self._cooldown_left = 2
                why = (
                    "verify_finish_high_effort"
                    if ctx.verify_finish_escalation
                    else ("late_turn_or_step_urgency" if ctx.low_budget_urgency else "med_escalate_anomaly")
                )
                return EffortDecision(effort=self.base_effort, reason=why, escalated=True)
            if self._cooldown_left > 0:
                self._cooldown_left -= 1
                return EffortDecision(
                    effort=self.base_effort,
                    reason=f"med_escalate_hold({self._cooldown_left})",
                    escalated=True,
                )
            return EffortDecision(effort=self.cruise_effort, reason="med_default_clean", escalated=False)

    def _select_v3_cascade(self, ctx: EffortRoutingContext) -> EffortDecision:
        """Wave-12 BRACE 4-Hazard Router + Two-Tier Downward Cascade (100% task/object-agnostic).

        Key invariants:
        - Tier-H (top-tier Astra) ALWAYS stays at fixed `self.base_effort` (zero effort ping-pong -> >80% KV cache).
        - Routine localized middle turns route to strictly weaker/faster Tier-F (`claude-haiku-5-5` /
          `qwen3.8-omni-flash` / `gpt-6.1-terra`) validated by `validate_downward_cascade_model`.
        - Bounded exponential recovery replaces permanent 1-strike LOCKED_BASE:
            Anomaly #1 -> 2 Tier-H turns
            Anomaly #2 -> 4 Tier-H turns
            Anomaly #3 / stuck -> LOCKED_BASE
            2 consecutive clean localized turns -> decay strike by 1 back toward Tier-F cruise.
        """
        raw_hard_unloc = (
            classify_stdout_hard_unlocalized_v2(ctx.prev_stdout)
            if ctx.prev_stdout
            else ctx.prev_had_unlocalized_or_rough
        )
        # Wave-12 (#135/#137): differentiate benign partial-occlusion note on a cleanly localized
        # `center (...)` entity from genuine localization failure (`NOT FOUND`, `BLOCKED`, `>=20mm` ray dev).
        benign_partly_hidden = False
        hard_unloc = raw_hard_unloc
        if raw_hard_unloc and ctx.prev_stdout:
            low_out = ctx.prev_stdout.lower()
            if ("partly hidden" in low_out) and ("center (" in low_out):
                stripped = re.sub(r"partly\s+hidden", "", ctx.prev_stdout, flags=re.IGNORECASE)
                if not classify_stdout_hard_unlocalized_v2(stripped):
                    hard_unloc = False
                    benign_partly_hidden = True
        self_corr = bool(ctx.prev_reply_text and _SELF_CORR_RE.search(ctx.prev_reply_text))
        churn_obs = 0.0
        if ctx.prev_motion_not_clean:
            churn_obs = max(churn_obs, 0.55)
        if ctx.prev_grasp_empty:
            churn_obs = max(churn_obs, 0.85)
        if self_corr:
            churn_obs = max(churn_obs, 0.65)
        stall_obs = 0.0
        if ctx.prev_stuck:
            stall_obs = 1.0
        elif ctx.prev_had_error or ctx.prev_hard_anomaly or ctx.prev_disturbance or ctx.prev_instruction_changed:
            stall_obs = 0.90
        elif hard_unloc:
            stall_obs = 0.80

        with self._lock:
            haz = self._brace_hazard.update(
                churn_obs=churn_obs,
                stall_obs=stall_obs,
                context_frac=ctx.context_usage_frac,
                remaining_turns_frac=ctx.remaining_turns_frac,
            )

            is_same_model = self.mode in ("adaptive_same_low", "adaptive_same_med", "adaptive_same_high")
            target_fast_model = (
                self.ceiling_model if is_same_model else self.cascade_fast_model
            )

            # Turn 0: initial scene exploration on Tier-H fixed effort by default; optional
            # `brace_turn0_base=False` starts straight in the same-model low/medium bucket.
            if ctx.turn_index <= 0:
                if (not self.brace_turn0_base) and is_same_model:
                    return EffortDecision(
                        effort=self.fast_effort,
                        reason=f"turn1_same_model_{self.fast_effort}",
                        escalated=False,
                        tier="tier_f",
                        target_model=self.ceiling_model,
                        hazard_snapshot=haz,
                    )
                return EffortDecision(
                    effort=self.base_effort,
                    reason="turn1_initial_explore",
                    escalated=True,
                    tier="tier_h",
                    target_model=self.ceiling_model,
                    hazard_snapshot=haz,
                )

            if self._phase == RouterPhase.LOCKED_BASE:
                return EffortDecision(
                    effort=self.base_effort,
                    reason="brace_locked_base",
                    escalated=False,
                    tier="tier_h",
                    target_model=self.ceiling_model,
                    hazard_snapshot=haz,
                )

            # Stuck or verify_finish immediately locks to Tier-H base effort for the remainder of the episode
            if ctx.prev_stuck:
                self._brace_strike = 3
                self._cooldown_left = 0
                self._clean_streak = 0
                self._phase = RouterPhase.LOCKED_BASE
                return EffortDecision(
                    effort=self.base_effort,
                    reason="brace_stuck_locked_base",
                    escalated=True,
                    tier="tier_h",
                    target_model=self.ceiling_model,
                    hazard_snapshot=haz,
                )
            if ctx.verify_finish_escalation:
                self._cooldown_left = 0
                self._clean_streak = 0
                self._phase = RouterPhase.LOCKED_BASE
                return EffortDecision(
                    effort=self.base_effort,
                    reason="verify_finish_high_effort",
                    escalated=True,
                    tier="tier_h",
                    target_model=self.ceiling_model,
                    hazard_snapshot=haz,
                )
            # Monotonic long-horizon / low-budget endgame latch (#170): fast tasks (<=18t) stay 100%
            # in hot medium/low bucket; long grinding tasks switch ONCE to hot xhigh with zero thrash!
            if is_same_model and (
                (self.brace_long_horizon_lock_turn > 0 and ctx.turn_index >= self.brace_long_horizon_lock_turn)
                or ctx.low_budget_urgency
            ):
                self._cooldown_left = 0
                self._clean_streak = 0
                self._phase = RouterPhase.LOCKED_BASE
                why_lh = (
                    "brace_long_horizon_locked_base"
                    if (self.brace_long_horizon_lock_turn > 0 and ctx.turn_index >= self.brace_long_horizon_lock_turn)
                    else "brace_low_budget_locked_base"
                )
                return EffortDecision(
                    effort=self.base_effort,
                    reason=why_lh,
                    escalated=True,
                    tier="tier_h",
                    target_model=self.ceiling_model,
                    hazard_snapshot=haz,
                )

            # Determine hard anomaly vs single mild short-of-target (preserving ef2e2cb fix!)
            # Wave-12 (#135/#137): voluntary `prev_had_contact_zoom` (`robot.look(crop/zoom)` or
            # clean `contact=True`) and benign localized `partly hidden` trigger a 1-turn Tier-H
            # precision check WITHOUT burning a BRACE strike or 2/4-turn lockout!
            if self.mode == "adaptive_same_high":
                # Wave 12.3 (#220/#221): `gpt-6.2-astra high` already emits ~324 reasoning tokens
                # (17x medium!). Keep 100% pure hot `high` KV-cache bucket on Turn 0..19 with ZERO
                # bucket ping-pong; monotonic 1-way `xhigh` latch handles Turn>=20 / low_budget /
                # verify_finish / hard_stuck_triggered above!
                direct_anomaly = False
            elif is_same_model:
                # #195/#197: in same-model Astra low/medium hot-bucket modes, escalate before
                # long-horizon lock ONLY on genuine physical/runtime failures.
                low_out_phys = (ctx.prev_stdout or "").lower()
                phys_stdout_fail = any(
                    tok in low_out_phys for tok in ("blocked", "notexecuted", "no effect")
                )
                direct_anomaly = (
                    ctx.verify_finish_escalation
                    or ctx.prev_had_error
                    or ctx.prev_hard_anomaly
                    or ctx.prev_grasp_empty
                    or ctx.prev_disturbance
                    or ctx.prev_instruction_changed
                    or phys_stdout_fail
                    or self_corr
                )
            else:
                direct_anomaly = (
                    ctx.verify_finish_escalation
                    or ctx.prev_had_error
                    or ctx.prev_hard_anomaly
                    or ctx.prev_grasp_empty
                    or ctx.prev_disturbance
                    or ctx.prev_instruction_changed
                    or hard_unloc
                    or self_corr
                )

            mild_short_only = bool(ctx.prev_motion_not_clean) and (not direct_anomaly)
            if mild_short_only:
                self._mild_short_streak += 1
                if self._mild_short_streak < 2:
                    # In same-model hot-bucket modes (#151/#152), stay in hot low/medium bucket on a
                    # single mild short (avoid flushing 99.6% KV cache twice!); escalate only on 2 in a row.
                    if not is_same_model:
                        self._clean_streak = 0
                        return EffortDecision(
                            effort=self.base_effort,
                            reason="brace_single_mild_short_check",
                            escalated=True,
                            tier="tier_h",
                            target_model=self.ceiling_model,
                            hazard_snapshot=haz,
                        )
                else:
                    # 2 consecutive mild shorts count as a full BRACE anomaly strike
                    direct_anomaly = True
                    self._mild_short_streak = 0
            else:
                self._mild_short_streak = 0
            if direct_anomaly:
                self._clean_streak = 0
                self._brace_strike += 1
                self._cum_anomalies += 1
                if (
                    is_same_model
                    and self.brace_cum_anomaly_lock > 0
                    and self._cum_anomalies >= self.brace_cum_anomaly_lock
                ):
                    self._phase = RouterPhase.LOCKED_BASE
                    self._cooldown_left = 0
                    return EffortDecision(
                        effort=self.base_effort,
                        reason="brace_cum_anomaly_locked_base",
                        escalated=True,
                        tier="tier_h",
                        target_model=self.ceiling_model,
                        hazard_snapshot=haz,
                    )
                if self._brace_strike == 1:
                    self._phase = RouterPhase.BASE_WARM
                    self._cooldown_left = max(0, self.brace_anomaly1_turns - 1)
                    return EffortDecision(
                        effort=self.base_effort,
                        reason=(
                            "brace_anomaly_1_recovery_2turns"
                            if self.brace_anomaly1_turns == 2
                            else f"brace_anomaly_1_recovery_{self.brace_anomaly1_turns}turns"
                        ),
                        escalated=True,
                        tier="tier_h",
                        target_model=self.ceiling_model,
                        hazard_snapshot=haz,
                    )
                if self._brace_strike == 2:
                    self._phase = RouterPhase.BASE_WARM
                    self._cooldown_left = max(0, self.brace_anomaly2_turns - 1)
                    return EffortDecision(
                        effort=self.base_effort,
                        reason=(
                            "brace_anomaly_2_recovery_4turns"
                            if self.brace_anomaly2_turns == 4
                            else f"brace_anomaly_2_recovery_{self.brace_anomaly2_turns}turns"
                        ),
                        escalated=True,
                        tier="tier_h",
                        target_model=self.ceiling_model,
                        hazard_snapshot=haz,
                    )
                if not self.brace_lock_on_strike3:
                    # Non-sticky bounded recovery (#141/#142): cap sporadic anomalies on long
                    # 25-50 turn episodes to bounded recovery; ONLY `prev_stuck` locks LOCKED_BASE.
                    self._phase = RouterPhase.BASE_WARM
                    self._cooldown_left = max(0, self.brace_anomaly2_turns - 1)
                    return EffortDecision(
                        effort=self.base_effort,
                        reason=f"brace_anomaly_3_bounded_{self.brace_anomaly2_turns}turns",
                        escalated=True,
                        tier="tier_h",
                        target_model=self.ceiling_model,
                        hazard_snapshot=haz,
                    )
                self._phase = RouterPhase.LOCKED_BASE
                self._cooldown_left = 0
                return EffortDecision(
                    effort=self.base_effort,
                    reason="brace_anomaly_3_locked_base",
                    escalated=True,
                    tier="tier_h",
                    target_model=self.ceiling_model,
                    hazard_snapshot=haz,
                )

            # Active bounded recovery hold (stay on fixed Tier-H effort until cooldown hits 0)
            if self._cooldown_left > 0:
                self._cooldown_left -= 1
                return EffortDecision(
                    effort=self.base_effort,
                    reason=f"brace_recovery_hold({self._cooldown_left})",
                    escalated=True,
                    tier="tier_h",
                    target_model=self.ceiling_model,
                    hazard_snapshot=haz,
                )

            # In cross-model cascade, voluntary zoom / benign partly_hidden / unmeasured / single-arm
            # carry stay on Tier-H. In same-model hot-bucket modes (#151/#152), Astra itself IS the
            # model so we keep the 99.6% hot low/medium KV-cache bucket intact with ZERO bucket thrash!
            if not is_same_model:
                if ctx.prev_had_contact_zoom or benign_partly_hidden:
                    return EffortDecision(
                        effort=self.base_effort,
                        reason=(
                            "brace_precision_zoom_1turn"
                            if ctx.prev_had_contact_zoom
                            else "brace_partly_hidden_1turn"
                        ),
                        escalated=True,
                        tier="tier_h",
                        target_model=self.ceiling_model,
                        hazard_snapshot=haz,
                    )

                # Non-strike Tier-H guards: unmeasured initial scene or single-arm precision carry
                if ctx.measured_thing_count < 2:
                    return EffortDecision(
                        effort=self.base_effort,
                        reason="explore_unmeasured_scene",
                        escalated=True,
                        tier="tier_h",
                        target_model=self.ceiling_model,
                        hazard_snapshot=haz,
                    )
                if ctx.holding_now and (not ctx.is_bimanual):
                    return EffortDecision(
                        effort=self.base_effort,
                        reason="holding_precision_base",
                        escalated=True,
                        tier="tier_h",
                        target_model=self.ceiling_model,
                        hazard_snapshot=haz,
                    )
            # SLO hazard guard only escalates if combined with non-zero churn/stall (no clean ping-pong!)
            if ctx.low_budget_urgency and (
                self._brace_hazard.hazard_churn >= 0.35 or self._brace_hazard.hazard_stall >= 0.35
            ):
                return EffortDecision(
                    effort=self.base_effort,
                    reason="brace_slo_hazard_guard",
                    escalated=True,
                    tier="tier_h",
                    target_model=self.ceiling_model,
                    hazard_snapshot=haz,
                )

            # Clean localized cruise on Tier-F; 2 consecutive clean turns decay BRACE strike by 1
            self._phase = RouterPhase.CRUISE_DOWN
            self._clean_streak += 1
            decayed = False
            if self._clean_streak >= self.brace_decay_clean_turns and self._brace_strike > 0:
                self._brace_strike = max(0, self._brace_strike - 1)
                self._clean_streak = 0
                decayed = True
            return EffortDecision(
                effort=self.fast_effort,
                reason=(
                    ("brace_tier_f_cruise_decayed" if decayed else "brace_tier_f_cruise")
                    if self.mode == "adaptive_v3_cascade"
                    else (
                        f"brace_same_{self.fast_effort}_decayed"
                        if decayed
                        else f"brace_same_{self.fast_effort}_cruise"
                    )
                ),
                escalated=False,
                tier="tier_f",
                target_model=target_fast_model,
                hazard_snapshot=haz,
            )

    def record_model_call(
        self,
        model_name: str,
        *,
        effort: str,
        latency_s: Optional[float] = None,
        usage: Optional[Mapping[str, int]] = None,
        is_k2_standby: bool = False,
        escalated: bool = False,
    ) -> None:
        """Record per-model call count, latency, and token usage alongside effort telemetry."""
        self.record_call(
            effort,
            is_k2_standby=is_k2_standby,
            escalated=escalated,
            latency_s=latency_s,
        )
        mkey = str(model_name or "unknown").strip() or "unknown"
        with self._lock:
            self._model_call_counts[mkey] = self._model_call_counts.get(mkey, 0) + 1
            if latency_s is not None and float(latency_s) >= 0.0:
                self._model_latency_sum_s[mkey] = self._model_latency_sum_s.get(mkey, 0.0) + float(latency_s)
                self._model_latency_counts[mkey] = self._model_latency_counts.get(mkey, 0) + 1
            if usage:
                bucket = self._token_usage_by_model.setdefault(
                    mkey,
                    {"prompt": 0, "completion": 0, "cached": 0, "cache_creation": 0, "reasoning": 0},
                )
                bucket["prompt"] += int(usage.get("prompt", 0) or 0)
                bucket["completion"] += int(usage.get("completion", 0) or 0)
                bucket["cached"] += int(
                    usage.get("cached")
                    or usage.get("cache_read_input_tokens")
                    or usage.get("cache_read")
                    or 0
                )
                bucket["cache_creation"] = bucket.get("cache_creation", 0) + int(
                    usage.get("cache_creation")
                    or usage.get("cache_creation_input_tokens")
                    or 0
                )
                bucket["reasoning"] += int(usage.get("reasoning", 0) or 0)

    def record_cascade_fallback(self, reason: str) -> None:
        rkey = str(reason or "unknown").strip() or "unknown"
        with self._lock:
            self._cascade_fallback_counts[rkey] = self._cascade_fallback_counts.get(rkey, 0) + 1

    def record_verify_finish_intercept(self) -> None:
        with self._lock:
            self._verify_finish_intercepts += 1

    def record_call(
        self,
        effort: str,
        *,
        is_k2_standby: bool = False,
        escalated: bool = False,
        latency_s: Optional[float] = None,
    ) -> None:
        """Record one completed or dispatched cloud call for transparent telemetry."""
        eff = clamp_effort_downward(effort, ceiling=self.base_effort)
        if latency_s is not None and float(latency_s) >= 0.0:
            self.lat_win.observe(eff, float(latency_s))
        with self._lock:
            self._call_counts[eff] = self._call_counts.get(eff, 0) + 1
            if latency_s is not None and float(latency_s) >= 0.0:
                self._latency_sum_s[eff] = self._latency_sum_s.get(eff, 0.0) + float(latency_s)
                self._latency_counts[eff] = self._latency_counts.get(eff, 0) + 1
            if is_k2_standby:
                self._k2_call_counts[eff] = self._k2_call_counts.get(eff, 0) + 1
            else:
                if self._last_fg_effort is not None and self._last_fg_effort != eff:
                    self._effort_switches += 1
                self._last_fg_effort = eff
                if _EFFORT_RANK[eff] < _EFFORT_RANK[self.base_effort]:
                    self._consecutive_downshifted += 1
                else:
                    self._consecutive_downshifted = 0
                if escalated:
                    self._escalations += 1

    def telemetry_dict(self) -> Dict[str, Any]:
        """Export transparent effort counts, ratios, and mean latencies for `result.json`."""
        with self._lock:
            counts = {k: int(v) for k, v in self._call_counts.items() if v > 0}
            k2_counts = {k: int(v) for k, v in self._k2_call_counts.items() if v > 0}
            total = sum(counts.values())
            ratios = {k: round(float(v) / float(total), 4) for k, v in counts.items()} if total > 0 else {}
            lat_means = {
                k: round(self._latency_sum_s[k] / float(self._latency_counts[k]), 3)
                for k in self._latency_counts
                if self._latency_counts[k] > 0
            }
            m_counts = {k: int(v) for k, v in self._model_call_counts.items() if v > 0}
            m_total = sum(m_counts.values())
            m_ratios = (
                {k: round(float(v) / float(m_total), 4) for k, v in m_counts.items()}
                if m_total > 0
                else {}
            )
            m_lat_means = {
                k: round(self._model_latency_sum_s[k] / float(self._model_latency_counts[k]), 3)
                for k in self._model_latency_counts
                if self._model_latency_counts[k] > 0
            }
            tok_by_model = {k: dict(v) for k, v in self._token_usage_by_model.items()}
            return {
                "effort_routing_mode": self.mode,
                "base_effort": self.base_effort,
                "ceiling_model": self.ceiling_model,
                "cascade_fast_model": self.cascade_fast_model,
                "effort_call_counts": counts,
                "effort_ratios": ratios,
                "effort_latency_mean_s": lat_means,
                "model_call_counts": m_counts,
                "model_ratios": m_ratios,
                "model_latency_mean_s": m_lat_means,
                "token_usage_by_model": tok_by_model,
                "cascade_fallback_counts": dict(self._cascade_fallback_counts),
                "brace_strike": int(self._brace_strike),
                "brace_hazard": self._brace_hazard.snapshot(),
                "k2_effort_call_counts": k2_counts,
                "total_cloud_calls": total,
                "full_effort_escalations": int(self._escalations),
                "verify_finish_intercepts": int(self._verify_finish_intercepts),
                "effort_switches": int(self._effort_switches),
                "k2_gate_skips": int(self._k2_gate_skips),
                "final_phase": self._phase.value,
            }
