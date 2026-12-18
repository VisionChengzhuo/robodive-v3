"""`K=2` Cell Rolling Double-Buffer Scheduler (Motion-Hidden Cloud Thinking + Commit-Time Validation).

Core speed engine of RoboDive v2 (aligned with `@scout` Wave-0 brief #15 & `#8/#11/#12/#13`):
- Launches `Cell[0]` immediately (zero cold-start fill penalty).
- While `Cell[t]` executes an `async_cruise` long-horizon motion segment, asynchronously
  runs next-turn System-2 planning (`GPT-6.2-Astra xhigh`) against an **immutable append-only
  snapshot** of the conversation + predicted terminal FK state (protecting prefix KV-cache and
  never polluting live conversation history if discarded!).
- Validates candidate `Cell[t+1]` via `sys0.dry_run_cell(...)` (pure URDF + RGB/FK geometry)
  BEFORE `Cell[t]` finishes, feeding structured rejection back for rewrite if needed.
- At `Cell[t]` end, performs Commit-Time Validation (generation match, cell success, no
  LIBERO-Pro 2.0 dynamic instruction change, FK pose match within tolerance, and pure-RGB 3D
  tracked object evidence match). Swaps in `0 ms` if valid; otherwise invalidates cleanly and
  triggers fresh-frame replanning.
- Integrates asymmetric System-1 JEV verdicts (silent_finish turn skipping + constrained recheck,
  strictly ZERO hard veto on active motion).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
import math
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .contracts import (
    DryRunReport,
    DuplexConfig,
    JevVerdict,
    Sys0MotionProtocol,
    mono_now,
    validate_provenance,
)
from .latency_tracker import LatencyBreakdownTracker
from .safety_boundary import SafetyBoundaryController
from .stream_ast import (
    code_has_irreversible_release,
    code_is_read_only_observation,
    validate_k2_draft_ast,
)
from .streaming_gateway import StreamingReply

# Background planner callable:
#   planner_fn(messages_snapshot, predicted_start_fk, dry_run_feedback, cancel_event) -> (code, reply, parsed_ops)
StandbyPlannerFn = Callable[
    [List[Dict[str, Any]], Mapping[str, Any], Optional[str], threading.Event],
    Tuple[str, StreamingReply, List[Dict[str, Any]]],
]


@dataclass(frozen=True)
class StandbyCandidate:
    """Pre-planned and dry-run verified `Cell[t+1]` awaiting zero-wait swap."""

    generation: int
    code: str
    reply: StreamingReply
    dry_run: DryRunReport
    plan_started_mono: float
    plan_ready_mono: float
    predicted_start_fk: Mapping[str, Any]
    tracked_3d_snapshot: Mapping[str, Tuple[float, float, float]] = field(default_factory=dict)
    rewrites_used: int = 0
    late_bound: bool = False
    model_name: Optional[str] = None
    tier: Optional[str] = None
    zero_tail_wait: bool = False
    bound_context: Optional["LateBoundContext"] = None


@dataclass(frozen=True)
class SwapDecision:
    """Result of validating and swapping `Cell[t+1]` at `Cell[t]` boundary."""

    accepted: bool
    reason: str
    candidate: Optional[StandbyCandidate] = None
    tail_wait_s: float = 0.0
    overlap_saved_s: float = 0.0


@dataclass(frozen=True)
class JevDecision:
    """Asymmetric System-1 verdict interpretation (NEVER hard-vetoes active motion)."""

    action: str  # "silent_finish" | "continue" | "constrained_recheck" | "loop_blocked" | "ignored_stale"
    reason: str
    candidates: Tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Wave-12 Late-Bound Symbolic K=2 (`_live_thing`, `_live_fk`, Commit-Time Guards)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LateBoundThing:
    """Read-only pure-RGB/FK object pose exposed via `_live_thing(label)` at motion tail."""

    label: str
    center: Tuple[float, float, float]
    size: Tuple[float, float, float] = (0.04, 0.04, 0.04)
    frame_id: int = 0
    confidence: float = 1.0
    found: bool = True
    warning: bool = False
    provenance: str = "pure_rgb_triangulation"

    def __post_init__(self) -> None:
        validate_provenance(self.provenance)

    @property
    def xyz(self) -> Tuple[float, float, float]:
        return self.center

    @property
    def at(self) -> Tuple[float, float, float]:
        return self.center


@dataclass(frozen=True)
class LateBoundCommitVerdict:
    """Result of `<30ms` tail coordinate re-binding & fail-closed commit-time guards."""

    ok: bool
    reason: str
    bind_latency_ms: float = 0.0
    rebound_deltas_m: Mapping[str, Tuple[float, float, float]] = field(default_factory=dict)
    max_drift_m: float = 0.0
    uncertain: bool = False
    frame_id: int = 0
    generation: int = 0


class LateBoundContext:
    """Read-only late-bound symbolic coordinate context for long-motion K=2 drafts.

    Exposes `_live_thing(label)` and `_live_fk(arm=None)` without touching robot hardware
    or mutating main REPL state prior to commit. Re-binds fresh pure-RGB/FK coordinates at
    ~70% motion tail (`<30ms`), silently re-binding small drifts (`<= 4.5cm`) and failing
    closed on large drifts (`> 5cm`), stale frames, or uncertainty before irreversible release.
    """

    def __init__(
        self,
        *,
        initial_things: Optional[Mapping[str, LateBoundThing]] = None,
        initial_fk: Optional[Mapping[str, Any]] = None,
        frame_id: int = 0,
        generation: int = 0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._initial_things: Dict[str, LateBoundThing] = {
            str(k).strip().lower(): v for k, v in (initial_things or {}).items()
        }
        self._live_things: Dict[str, LateBoundThing] = dict(self._initial_things)
        self._live_fk_state: Dict[str, Any] = copy.deepcopy(dict(initial_fk or {}))
        self.frame_id: int = int(frame_id)
        self.generation: int = int(generation)
        self.bound_count: int = 0
        self.last_bind_latency_ms: float = 0.0
        self.uncertain: bool = False
        self.uncertainty_reasons: List[str] = []
        self.accessed_labels: List[str] = []
        self.rebound_deltas_m: Dict[str, Tuple[float, float, float]] = {}

    def _live_thing(self, label: str) -> Optional[LateBoundThing]:
        """Read-only lookup of the freshest pure-RGB bound coordinates for `label`."""
        key = str(label or "").strip().lower()
        with self._lock:
            if key and key not in self.accessed_labels:
                self.accessed_labels.append(key)
            item = self._live_things.get(key)
            if item is None or (not item.found) or item.warning or item.confidence < 0.50:
                self.uncertain = True
                self.uncertainty_reasons.append(f"uncertain_thing:{key or 'empty'}")
                return None
            return item

    def _live_fk(self, arm: Optional[str] = None) -> Dict[str, Any]:
        """Read-only lookup of the freshest FK/proprioception state (optional arm slice)."""
        with self._lock:
            snap = copy.deepcopy(self._live_fk_state)
        if arm is None:
            return snap
        ak = str(arm).strip().lower()
        arms = snap.get("arms")
        if isinstance(arms, Mapping) and ak in arms and isinstance(arms[ak], Mapping):
            return dict(arms[ak])
        return snap

    def namespace(self) -> Dict[str, Any]:
        """Return read-only helper bindings (`_live_thing`, `_live_fk`) for late-bound cells."""
        return {
            "_live_thing": self._live_thing,
            "_live_fk": self._live_fk,
        }

    def bind_fresh_coordinates(
        self,
        *,
        fresh_things: Mapping[str, LateBoundThing],
        fresh_fk: Mapping[str, Any],
        frame_id: int,
        generation: int,
        min_frame_id: int = 0,
        expected_generation: Optional[int] = None,
        silent_rebind_max_m: float = 0.045,
        max_drift_m: float = 0.050,
    ) -> LateBoundCommitVerdict:
        """Bind fresh coordinates at ~70% motion tail (`<30ms`) with StreamRUA silent re-binding."""
        t0 = mono_now(self._clock)
        with self._lock:
            if expected_generation is not None and int(generation) != int(expected_generation):
                self.uncertain = True
                self.uncertainty_reasons.append("stale_generation")
                bind_ms = max(0.0, (mono_now(self._clock) - t0) * 1000.0)
                return LateBoundCommitVerdict(
                    ok=False,
                    reason="stale_generation",
                    bind_latency_ms=bind_ms,
                    uncertain=True,
                    frame_id=int(frame_id),
                    generation=int(generation),
                )
            if int(frame_id) < int(min_frame_id):
                self.uncertain = True
                self.uncertainty_reasons.append("stale_frame_id")
                bind_ms = max(0.0, (mono_now(self._clock) - t0) * 1000.0)
                return LateBoundCommitVerdict(
                    ok=False,
                    reason="stale_frame_id",
                    bind_latency_ms=bind_ms,
                    uncertain=True,
                    frame_id=int(frame_id),
                    generation=int(generation),
                )

            norm_fresh = {str(k).strip().lower(): v for k, v in fresh_things.items()}
            rebound: Dict[str, Tuple[float, float, float]] = {}
            max_seen_drift = 0.0
            uncertain_now = False
            fail_reason: Optional[str] = None

            check_keys = set(self._initial_things.keys()) | set(self.accessed_labels)
            for key in check_keys:
                old_t = self._initial_things.get(key)
                new_t = norm_fresh.get(key)
                if new_t is None or (not new_t.found) or new_t.warning or new_t.confidence < 0.50:
                    uncertain_now = True
                    self.uncertainty_reasons.append(f"missing_or_uncertain:{key}")
                    if fail_reason is None:
                        fail_reason = f"missing_or_uncertain_target:{key}"
                    continue
                if old_t is not None:
                    dx = new_t.center[0] - old_t.center[0]
                    dy = new_t.center[1] - old_t.center[1]
                    dz = new_t.center[2] - old_t.center[2]
                    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                    max_seen_drift = max(max_seen_drift, dist)
                    if dist > max_drift_m:
                        uncertain_now = True
                        self.uncertainty_reasons.append(f"large_drift:{key}:{dist:.4f}m")
                        fail_reason = f"target_drift_exceeds_limit:{key}:{dist:.4f}m"
                    elif dist <= silent_rebind_max_m:
                        rebound[key] = (round(dx, 5), round(dy, 5), round(dz, 5))
                    else:
                        uncertain_now = True
                        self.uncertainty_reasons.append(f"drift_in_uncertain_band:{key}:{dist:.4f}m")
                        if fail_reason is None:
                            fail_reason = f"target_drift_uncertain:{key}:{dist:.4f}m"

            self._live_things = norm_fresh
            self._live_fk_state = copy.deepcopy(dict(fresh_fk))
            self.frame_id = int(frame_id)
            self.generation = int(generation)
            self.bound_count += 1
            self.rebound_deltas_m = rebound
            if uncertain_now:
                self.uncertain = True
            bind_ms = max(0.0, (mono_now(self._clock) - t0) * 1000.0)
            self.last_bind_latency_ms = bind_ms

            if fail_reason is not None:
                return LateBoundCommitVerdict(
                    ok=False,
                    reason=fail_reason,
                    bind_latency_ms=bind_ms,
                    rebound_deltas_m=rebound,
                    max_drift_m=max_seen_drift,
                    uncertain=True,
                    frame_id=self.frame_id,
                    generation=self.generation,
                )
            return LateBoundCommitVerdict(
                ok=True,
                reason=("silent_rebound" if rebound else "bound_fresh"),
                bind_latency_ms=bind_ms,
                rebound_deltas_m=rebound,
                max_drift_m=max_seen_drift,
                uncertain=self.uncertain,
                frame_id=self.frame_id,
                generation=self.generation,
            )

    def validate_commit(
        self,
        *,
        code: str,
        min_frame_id: int = 0,
        expected_generation: Optional[int] = None,
    ) -> LateBoundCommitVerdict:
        """Fail-closed commit-time guard blocking irreversible release on any uncertainty."""
        has_release = bool((code or "").strip()) and code_has_irreversible_release(code)
        with self._lock:
            if expected_generation is not None and self.generation != int(expected_generation):
                return LateBoundCommitVerdict(
                    ok=False,
                    reason="commit_stale_generation",
                    bind_latency_ms=self.last_bind_latency_ms,
                    uncertain=True,
                    frame_id=self.frame_id,
                    generation=self.generation,
                )
            if self.frame_id < int(min_frame_id):
                return LateBoundCommitVerdict(
                    ok=False,
                    reason="commit_stale_frame",
                    bind_latency_ms=self.last_bind_latency_ms,
                    uncertain=True,
                    frame_id=self.frame_id,
                    generation=self.generation,
                )
            if has_release:
                if self.uncertain or self.bound_count <= 0:
                    return LateBoundCommitVerdict(
                        ok=False,
                        reason="irreversible_release_blocked_on_uncertainty",
                        bind_latency_ms=self.last_bind_latency_ms,
                        uncertain=True,
                        frame_id=self.frame_id,
                        generation=self.generation,
                    )
                return LateBoundCommitVerdict(
                    ok=False,
                    reason="k2_irreversible_release_blocked",
                    bind_latency_ms=self.last_bind_latency_ms,
                    uncertain=self.uncertain,
                    frame_id=self.frame_id,
                    generation=self.generation,
                )
            if self.uncertain:
                return LateBoundCommitVerdict(
                    ok=False,
                    reason="commit_blocked_uncertain_binding",
                    bind_latency_ms=self.last_bind_latency_ms,
                    uncertain=True,
                    frame_id=self.frame_id,
                    generation=self.generation,
                )
            return LateBoundCommitVerdict(
                ok=True,
                reason="late_bound_commit_ok",
                bind_latency_ms=self.last_bind_latency_ms,
                rebound_deltas_m=dict(self.rebound_deltas_m),
                uncertain=False,
                frame_id=self.frame_id,
                generation=self.generation,
            )


def _extract_pos_rot(fk: Mapping[str, Any]) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]]]:
    pos = None
    rot = None
    for k in ("tcp_xyz", "xyz", "pos", "at"):
        v = fk.get(k)
        if isinstance(v, (list, tuple)) and len(v) >= 3:
            pos = (float(v[0]), float(v[1]), float(v[2]))
            break
    for k in ("angles", "rpy_deg", "euler_deg"):
        v = fk.get(k)
        if isinstance(v, (list, tuple)) and len(v) >= 3:
            rot = (float(v[0]), float(v[1]), float(v[2]))
            break
    return pos, rot


def _holding_state_matches(predicted_fk: Mapping[str, Any], actual_fk: Mapping[str, Any]) -> Tuple[bool, str]:
    """Verify gripper holding state matches across ALL reported arms (fail-closed on missing arm)."""
    act_arms = actual_fk.get("arms") if isinstance(actual_fk.get("arms"), Mapping) else None
    pred_arms = predicted_fk.get("arms") if isinstance(predicted_fk.get("arms"), Mapping) else None
    if pred_arms:
        for arm_name, p_sub in pred_arms.items():
            if not isinstance(p_sub, Mapping):
                continue
            ph = p_sub.get("holding")
            if ph is None:
                continue
            if not act_arms or arm_name not in act_arms or not isinstance(act_arms[arm_name], Mapping):
                return False, f"missing_actual_holding_arm:{arm_name}"
            ah = act_arms[arm_name].get("holding")
            if ah is None:
                return False, f"missing_actual_holding_value:{arm_name}"
            if bool(ph) != bool(ah):
                return False, f"holding_state_changed:{arm_name}({bool(ph)}->{bool(ah)})"
    ph_top = predicted_fk.get("holding")
    ah_top = actual_fk.get("holding")
    if ph_top is not None and ah_top is not None and bool(ph_top) != bool(ah_top):
        return False, f"holding_state_changed({bool(ph_top)}->{bool(ah_top)})"
    return True, "ok"


def _fk_within_tolerance(
    predicted_fk: Mapping[str, Any],
    actual_fk: Mapping[str, Any],
    *,
    pos_tol_m: float,
    rot_tol_deg: float,
) -> Tuple[bool, str]:
    h_ok, h_why = _holding_state_matches(predicted_fk, actual_fk)
    if not h_ok:
        return False, h_why
    # Bimanual matching-arm validation (Wave-9 Codex #2 P0-1 fix: holding-only sub-arm maps like
    # `arms={"left": {"holding": True}}` must NEVER bypass top-level `at` position validation!).
    act_arms = actual_fk.get("arms") if isinstance(actual_fk.get("arms"), Mapping) else None
    pred_arms = predicted_fk.get("arms") if isinstance(predicted_fk.get("arms"), Mapping) else None
    checked_arm_poses = False
    if act_arms and pred_arms:
        for arm_name, p_sub in pred_arms.items():
            if not isinstance(p_sub, Mapping):
                continue
            sub_p, sub_r = _extract_pos_rot(p_sub)
            if sub_p is None and sub_r is None:
                # Holding-only arm snapshot; holding was already checked above, keep checking poses.
                continue
            if arm_name not in act_arms or not isinstance(act_arms[arm_name], Mapping):
                return False, f"{arm_name}:missing_actual_arm_fk"
            ok_a, why_a = _fk_within_tolerance(
                p_sub, act_arms[arm_name], pos_tol_m=pos_tol_m, rot_tol_deg=rot_tol_deg
            )
            if not ok_a:
                return False, f"{arm_name}:{why_a}"
            checked_arm_poses = True
        if checked_arm_poses:
            return True, "ok"
    if act_arms and isinstance(predicted_fk.get("arm"), str):
        arm_name = str(predicted_fk["arm"]).strip().lower()
        if arm_name in act_arms and isinstance(act_arms[arm_name], Mapping):
            sub_act_p, sub_act_r = _extract_pos_rot(act_arms[arm_name])
            if sub_act_p is not None or sub_act_r is not None:
                actual_fk = act_arms[arm_name]

    p_pred, r_pred = _extract_pos_rot(predicted_fk)
    p_act, r_act = _extract_pos_rot(actual_fk)
    if p_pred is not None:
        if p_act is None:
            return False, "missing_actual_fk_pos"
        if not (all(math.isfinite(v) for v in p_pred) and all(math.isfinite(v) for v in p_act)):
            return False, "nonfinite_fk_pos"
        dist = math.sqrt(
            (p_pred[0] - p_act[0]) ** 2
            + (p_pred[1] - p_act[1]) ** 2
            + (p_pred[2] - p_act[2]) ** 2
        )
        if dist > pos_tol_m:
            return False, f"fk_pos_drift_{dist:.4f}m_gt_{pos_tol_m:.3f}m"
    if r_pred is not None:
        if r_act is None:
            return False, "missing_actual_fk_rot"
        if not (all(math.isfinite(v) for v in r_pred) and all(math.isfinite(v) for v in r_act)):
            return False, "nonfinite_fk_rot"
        max_ang = max(abs(a - b) for a, b in zip(r_pred, r_act))
        if max_ang > rot_tol_deg:
            return False, f"fk_rot_drift_{max_ang:.1f}deg_gt_{rot_tol_deg:.1f}deg"
    return True, "ok"


def _evidence_3d_within_tolerance(
    before_3d: Mapping[str, Tuple[float, float, float]],
    after_3d: Mapping[str, Tuple[float, float, float]],
    *,
    drift_tol_m: float = 0.04,
) -> Tuple[bool, str]:
    """Commit-Time 3D Evidence check: ensure no tracked object moved significantly."""
    for name, p0 in before_3d.items():
        if name in after_3d:
            p1 = after_3d[name]
            dist = math.sqrt((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2 + (p0[2] - p1[2]) ** 2)
            if dist > drift_tol_m:
                return False, f"object_3d_drift:{name}:{dist:.4f}m"
    return True, "ok"


class DoubleBufferCoordinator:
    """`K=2` Cell Rolling Double-Buffer Coordinator with pure-RGB dry_run & honest clock billing."""

    def __init__(
        self,
        config: DuplexConfig,
        safety: SafetyBoundaryController,
        tracker: LatencyBreakdownTracker,
        *,
        sys0: Optional[Sys0MotionProtocol] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.cfg = config
        self.safety = safety
        self.tracker = tracker
        self.sys0 = sys0
        self._clock = clock

        self._lock = threading.Lock()
        # Doppio Jobs-style isolated worker pool (max_workers=6 prevents zombie SSE drains
        # during silent first_s thinking from starving newly launched K=2 standbys).
        self._executor = ThreadPoolExecutor(max_workers=6, thread_name_prefix="robodive-k2")
        self._inflight_future: Optional[Future[Optional[StandbyCandidate]]] = None
        self._inflight_cancel: Optional[threading.Event] = None
        self._inflight_started_mono: float = 0.0
        self._inflight_generation: int = -1
        self._active_job_id: int = 0
        self._active_predicted_fk: Optional[Mapping[str, Any]] = None
        self._inflight_zero_tail_wait: bool = False
        self._inflight_late_bound_ctx: Optional[LateBoundContext] = None
        self._retiring_futures: set[Future[Any]] = set()
        self._standby: Optional[StandbyCandidate] = None
        self._consumed_standby_keys: set[Tuple[int, float]] = set()

    def close(self) -> None:
        self.invalidate_standby("coordinator_closed")
        self._executor.shutdown(wait=False)

    @property
    def has_standby_or_inflight(self) -> bool:
        with self._lock:
            return self._standby is not None or (
                self._inflight_future is not None and not self._inflight_future.done()
            )

    def inflight_predicted_fk(self) -> Optional[Mapping[str, Any]]:
        """Return the predicted terminal FK of the currently active/ready K=2 slot, if any."""
        with self._lock:
            if self._standby is not None:
                return dict(self._standby.predicted_start_fk)
            if self._inflight_future is not None and not self._inflight_future.done() and self._active_predicted_fk:
                return dict(self._active_predicted_fk)
            return None

    def spawn_standby(
        self,
        *,
        planner_fn: StandbyPlannerFn,
        messages_snapshot: Sequence[Mapping[str, Any]],
        predicted_start_fk: Mapping[str, Any],
        rgb_scene_geom: Optional[Mapping[str, Any]] = None,
        tracked_3d_snapshot: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        remaining_est_s: float,
        progress_frac: float,
        has_pending_barrier: bool = False,
    ) -> Tuple[bool, str]:
        """Launch asynchronous `Cell[t+1]` planning + System-0 `dry_run` during `async_cruise`."""
        allowed, reason = self.safety.can_launch_k2_standby(
            remaining_est_s=remaining_est_s,
            progress_frac=progress_frac,
            has_pending_barrier=has_pending_barrier,
        )
        if not allowed:
            return False, reason

        scene_geom = dict(rgb_scene_geom or {"provenance": "pure_rgb_fk"})
        if "provenance" in scene_geom:
            validate_provenance(str(scene_geom["provenance"]))

        with self._lock:
            if self._standby is not None:
                return False, "standby_already_ready"
            if self._inflight_future is not None and not self._inflight_future.done():
                return False, "standby_already_inflight"
            target_gen = self.safety.generation
            cancel_ev = threading.Event()
            t_start = mono_now(self._clock)
            self._active_job_id += 1
            job_id = self._active_job_id
            self._inflight_cancel = cancel_ev
            self._inflight_started_mono = t_start
            self._inflight_generation = target_gen
            self._active_predicted_fk = copy.deepcopy(dict(predicted_start_fk))
            self.tracker.record_k2_launch()

        # Deep-copy snapshot so live Conversation remains 100% untouched & append-only!
        frozen_msgs = copy.deepcopy(list(messages_snapshot))
        frozen_fk = copy.deepcopy(dict(predicted_start_fk))
        frozen_3d = dict(tracked_3d_snapshot or {})

        def _worker_inner() -> Optional[StandbyCandidate]:
            feedback: Optional[str] = None
            max_tries = 1 + max(0, int(self.cfg.k2_max_dry_run_rewrites))
            for attempt in range(max_tries):
                if cancel_ev.is_set() or self.safety.generation != target_gen:
                    return None
                code, reply, parsed_ops = planner_fn(frozen_msgs, frozen_fk, feedback, cancel_ev)
                if cancel_ev.is_set() or reply.cancelled or self.safety.generation != target_gen:
                    return None
                if not reply.calls and not (code or "").strip():
                    return None
                if (code or "").strip() and code_is_read_only_observation(code):
                    # Reject pure read-only/look-only K=2 standby cells (zero physical motion!)
                    # so we never burn a turn on redundant `print(state); look()` instead of fresh Astra.
                    return None
                if (code or "").strip() and code_has_irreversible_release(code):
                    # Never commit a speculative K=2 standby containing an irreversible gripper release;
                    # System-2 must inspect a fresh visual frame before opening/releasing.
                    return None
                if (code or "").strip():
                    ast_ok, _ast_why = validate_k2_draft_ast(code)
                    if not ast_ok:
                        return None

                if self.sys0 is not None:
                    dry = self.sys0.dry_run_cell(parsed_ops, frozen_fk, scene_geom)
                else:
                    dry = DryRunReport(
                        ok=True,
                        est_duration_s=0.0,
                        predicted_end_fk=frozen_fk,
                        provenance="pure_rgb_fk",
                    )

                if dry.ok:
                    ready_mono = mono_now(self._clock)
                    cand = StandbyCandidate(
                        generation=target_gen,
                        code=code,
                        reply=reply,
                        dry_run=dry,
                        plan_started_mono=t_start,
                        plan_ready_mono=ready_mono,
                        predicted_start_fk=frozen_fk,
                        tracked_3d_snapshot=frozen_3d,
                        rewrites_used=attempt,
                    )
                    with self._lock:
                        if cancel_ev.is_set() or self.safety.generation != target_gen or job_id != self._active_job_id:
                            return None
                        # Only publish to `_standby` if `await_and_validate_swap` has NOT already
                        # claimed this future (prevents double-swap of the same candidate!).
                        if self._inflight_cancel is cancel_ev:
                            self._standby = cand
                    return cand

                # Dry-run rejected candidate BEFORE execution: feed back for rewrite while arm moves!
                with self._lock:
                    is_still_active = (
                        (not cancel_ev.is_set())
                        and self.safety.generation == target_gen
                        and job_id == self._active_job_id
                    )
                if not is_still_active:
                    return None
                self.tracker.record_k2_dry_run_reject()
                feedback = (
                    f"Pre-execution dry_run rejected op #{dry.failed_op_idx}: "
                    f"[{dry.reason_code}] {dry.reason}. Revise before execution."
                )
            return None

        def _worker() -> Optional[StandbyCandidate]:
            res_cand: Optional[StandbyCandidate] = None
            try:
                res_cand = _worker_inner()
            except Exception:
                res_cand = None
            if res_cand is None:
                should_account = False
                with self._lock:
                    if self._active_job_id == job_id and self._inflight_future is not None:
                        self._inflight_future = None
                        self._inflight_cancel = None
                        self._inflight_started_mono = 0.0
                        self._active_predicted_fk = None
                        should_account = True
                if should_account:
                    self.tracker.record_background_cloud_span(t_start, mono_now(self._clock), committed=False)
                    self.tracker.record_k2_discard()
            return res_cand

        fut = self._executor.submit(_worker)
        with self._lock:
            self._inflight_future = fut
        return True, "launched"

    def spawn_late_bound_standby(
        self,
        *,
        planner_fn: StandbyPlannerFn,
        messages_snapshot: Sequence[Mapping[str, Any]],
        predicted_start_fk: Mapping[str, Any],
        late_bound_ctx: LateBoundContext,
        remaining_est_s: float,
        progress_frac: float,
        is_fast_companion: bool,
        fast_model_name: Optional[str] = None,
        rgb_scene_geom: Optional[Mapping[str, Any]] = None,
        tracked_3d_snapshot: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        has_pending_barrier: bool = False,
    ) -> Tuple[bool, str]:
        """Launch Wave-12 Late-Bound Symbolic K=2 strictly on long motions (`>=4.0s`) + fast companion (0ms tail wait!)."""
        if not bool(getattr(self.cfg, "enable_late_bound_k2", False)):
            return False, "late_bound_k2_disabled"
        if not is_fast_companion:
            return False, "late_bound_k2_requires_fast_companion"
        min_rem = float(getattr(self.cfg, "late_bound_k2_min_remaining_s", 4.0))
        if float(remaining_est_s) < min_rem:
            return False, f"late_bound_k2_motion_too_short({remaining_est_s:.2f}s<{min_rem:.2f}s)"

        ok, why = self.spawn_standby(
            planner_fn=planner_fn,
            messages_snapshot=messages_snapshot,
            predicted_start_fk=predicted_start_fk,
            rgb_scene_geom=rgb_scene_geom,
            tracked_3d_snapshot=tracked_3d_snapshot,
            remaining_est_s=remaining_est_s,
            progress_frac=progress_frac,
            has_pending_barrier=has_pending_barrier,
        )
        if ok:
            with self._lock:
                self._inflight_zero_tail_wait = True
                self._inflight_late_bound_ctx = late_bound_ctx
                if self._standby is not None:
                    self._standby = StandbyCandidate(
                        generation=self._standby.generation,
                        code=self._standby.code,
                        reply=self._standby.reply,
                        dry_run=self._standby.dry_run,
                        plan_started_mono=self._standby.plan_started_mono,
                        plan_ready_mono=self._standby.plan_ready_mono,
                        predicted_start_fk=self._standby.predicted_start_fk,
                        tracked_3d_snapshot=self._standby.tracked_3d_snapshot,
                        rewrites_used=self._standby.rewrites_used,
                        late_bound=True,
                        model_name=fast_model_name,
                        tier="tier_f",
                        zero_tail_wait=True,
                        bound_context=late_bound_ctx,
                    )
            self.tracker.record_k2_late_bound_launch()
        return ok, why

    def bind_late_bound_at_tail(
        self,
        *,
        progress_frac: float,
        fresh_things: Mapping[str, LateBoundThing],
        fresh_fk: Mapping[str, Any],
        frame_id: int,
        min_frame_id: int = 0,
    ) -> Optional[LateBoundCommitVerdict]:
        """Re-bind fresh `_live_thing()` / `_live_fk()` coordinates once motion reaches ~70% tail."""
        thresh = float(getattr(self.cfg, "late_bound_k2_bind_progress_frac", 0.70))
        if float(progress_frac) < thresh:
            return None
        with self._lock:
            ctx = (
                self._standby.bound_context
                if (self._standby is not None and self._standby.bound_context is not None)
                else self._inflight_late_bound_ctx
            )
            exp_gen = self.safety.generation
        if ctx is None:
            return None
        return ctx.bind_fresh_coordinates(
            fresh_things=fresh_things,
            fresh_fk=fresh_fk,
            frame_id=frame_id,
            generation=exp_gen,
            min_frame_id=min_frame_id,
            expected_generation=exp_gen,
        )

    def invalidate_all(self, reason: str) -> None:
        """Cancel and discard any in-flight or ready K=2 standby immediately (alias for `invalidate_standby`)."""
        self.invalidate_standby(reason)

    def invalidate_standby(self, reason: str) -> None:
        """Immediately cancel in-flight standby stream (`<1 ms`), retire slot cleanly, bump generation."""
        self.safety.bump_generation()
        now = mono_now(self._clock)
        with self._lock:
            had_work = False
            started = self._inflight_started_mono
            self._active_job_id += 1
            if self._inflight_cancel is not None:
                self._inflight_cancel.set()
            if self._standby is not None:
                had_work = True
                self.tracker.record_background_cloud_span(
                    self._standby.plan_started_mono,
                    self._standby.plan_ready_mono,
                    committed=False,
                )
                self._standby = None
            elif self._inflight_future is not None:
                had_work = True
                if started > 0.0:
                    self.tracker.record_background_cloud_span(started, now, committed=False)
                if not self._inflight_future.done():
                    retiring = self._inflight_future
                    self._retiring_futures.add(retiring)
                    retiring.add_done_callback(lambda f: self._retiring_futures.discard(f))
            self._inflight_future = None
            self._inflight_cancel = None
            self._inflight_started_mono = 0.0
            self._active_predicted_fk = None
            self._inflight_zero_tail_wait = False
            self._inflight_late_bound_ctx = None
            if had_work:
                self.tracker.record_k2_discard()

    def await_and_validate_swap(
        self,
        actual_fk: Mapping[str, Any],
        *,
        cell_ok: bool,
        instruction_changed: bool = False,
        tracked_3d_now: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        has_disturbance: bool = False,
        has_settle_barrier: bool = False,
        arrival_consistency_ok: bool = False,
        timeout_s: float = 12.0,
        zero_tail_wait: bool = False,
        min_frame_id: int = 0,
    ) -> SwapDecision:
        """Validate standby `Cell[t+1]` at `Cell[t]` completion, billing any unhidden wait tail."""
        # Fast-fail invalidation before waiting on any in-flight future!
        if not cell_ok:
            self.invalidate_standby("active_cell_failed")
            return SwapDecision(accepted=False, reason="active_cell_failed")
        if instruction_changed:
            self.invalidate_standby("dynamic_instruction_changed")
            return SwapDecision(accepted=False, reason="dynamic_instruction_changed")
        if has_disturbance:
            self.invalidate_standby("disturbance_occurred")
            return SwapDecision(accepted=False, reason="disturbance_occurred")
        if has_settle_barrier:
            self.invalidate_standby("sync_settle_barrier_required")
            return SwapDecision(accepted=False, reason="sync_settle_barrier_required")

        with self._lock:
            cand = self._standby
            fut = self._inflight_future
            cancel_ev = self._inflight_cancel
            started_mono = self._inflight_started_mono
            eff_zero_tail = bool(zero_tail_wait or self._inflight_zero_tail_wait)
            lb_ctx = self._inflight_late_bound_ctx
            self._standby = None
            self._inflight_future = None
            self._inflight_cancel = None
            self._inflight_started_mono = 0.0
            self._active_predicted_fk = None
            self._inflight_zero_tail_wait = False
            self._inflight_late_bound_ctx = None

        tail_wait_s = 0.0
        if cand is None and fut is not None:
            if fut.done():
                try:
                    cand = fut.result()
                except Exception:
                    cand = None
            elif eff_zero_tail:
                # Wave-12 Zero-Tail-Wait rule: NEVER stall waiting for a late K=2 draft!
                if cancel_ev is not None:
                    cancel_ev.set()
                with self._lock:
                    self._retiring_futures.add(fut)
                    fut.add_done_callback(lambda f: self._retiring_futures.discard(f))
                if started_mono > 0.0:
                    self.tracker.record_background_cloud_span(
                        started_mono, mono_now(self._clock), committed=False
                    )
                self.tracker.record_k2_discard()
                return SwapDecision(
                    accepted=False,
                    reason="k2_zero_tail_wait_not_ready",
                    tail_wait_s=0.0,
                )
            else:
                # Motion has ended and action queue is empty -> 100% honest cloud_wait billing!
                t_w0 = mono_now(self._clock)
                try:
                    with self.tracker.span("cloud_wait"):
                        cand = fut.result(timeout=timeout_s)
                except Exception:
                    now_fail = mono_now(self._clock)
                    tail_wait_s = max(0.0, now_fail - t_w0)
                    # Wave-9 Codex #2 P1-2: retain & trigger cancel_ev + retire future + bill discard!
                    if cancel_ev is not None:
                        cancel_ev.set()
                    if not fut.done():
                        with self._lock:
                            self._retiring_futures.add(fut)
                            fut.add_done_callback(lambda f: self._retiring_futures.discard(f))
                    if started_mono > 0.0:
                        self.tracker.record_background_cloud_span(started_mono, now_fail, committed=False)
                    self.tracker.record_k2_discard()
                    self.safety.bump_generation()
                    return SwapDecision(
                        accepted=False,
                        reason="standby_wait_timeout_or_error",
                        tail_wait_s=tail_wait_s,
                    )
                tail_wait_s = max(0.0, mono_now(self._clock) - t_w0)
            if cand is not None:
                with self._lock:
                    if self._standby is cand:
                        self._standby = None

        if cand is None:
            if fut is not None:
                if cancel_ev is not None:
                    cancel_ev.set()
                if started_mono > 0.0:
                    self.tracker.record_background_cloud_span(
                        started_mono, mono_now(self._clock), committed=False
                    )
                self.tracker.record_k2_discard()
            return SwapDecision(accepted=False, reason="no_standby_candidate", tail_wait_s=tail_wait_s)

        cand_key = (int(cand.generation), float(cand.plan_started_mono))
        with self._lock:
            if cand_key in self._consumed_standby_keys:
                return SwapDecision(accepted=False, reason="standby_already_consumed", tail_wait_s=tail_wait_s)
            self._consumed_standby_keys.add(cand_key)

        if cand.generation != self.safety.generation:
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            return SwapDecision(accepted=False, reason="stale_generation", tail_wait_s=tail_wait_s)

        if not cand.dry_run.ok:
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            return SwapDecision(accepted=False, reason="dry_run_not_ok", tail_wait_s=tail_wait_s)

        if (cand.code or "").strip() and code_has_irreversible_release(cand.code):
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            return SwapDecision(
                accepted=False, reason="k2_irreversible_release_blocked", tail_wait_s=tail_wait_s
            )

        # Wave-8c P0-1: ALWAYS validate holding state across ALL arms even on approx_compound plans!
        h_ok, h_reason = _holding_state_matches(cand.predicted_start_fk, actual_fk)
        if not h_ok:
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            self.safety.bump_generation()
            return SwapDecision(accepted=False, reason=h_reason, tail_wait_s=tail_wait_s)

        # Wave-9e Codex #3 P0-1: NEVER bypass FK drift tolerance even for `approx_compound` plans!
        _ = arrival_consistency_ok
        fk_ok, fk_reason = _fk_within_tolerance(
            cand.predicted_start_fk,
            actual_fk,
            pos_tol_m=self.cfg.k2_fk_pos_tol_m,
            rot_tol_deg=self.cfg.k2_fk_rot_tol_deg,
        )
        if not fk_ok:
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            self.safety.bump_generation()
            return SwapDecision(accepted=False, reason=fk_reason, tail_wait_s=tail_wait_s)

        if tracked_3d_now and cand.tracked_3d_snapshot:
            ev_ok, ev_reason = _evidence_3d_within_tolerance(cand.tracked_3d_snapshot, tracked_3d_now)
            if not ev_ok:
                self.tracker.record_background_cloud_span(
                    cand.plan_started_mono, cand.plan_ready_mono, committed=False
                )
                self.tracker.record_k2_discard()
                self.safety.bump_generation()
                return SwapDecision(accepted=False, reason=ev_reason, tail_wait_s=tail_wait_s)

        active_lb_ctx = cand.bound_context or lb_ctx
        if (cand.late_bound or active_lb_ctx is not None) and active_lb_ctx is not None:
            lb_verdict = active_lb_ctx.validate_commit(
                code=cand.code,
                min_frame_id=min_frame_id,
                expected_generation=self.safety.generation,
            )
            if not lb_verdict.ok:
                self.tracker.record_background_cloud_span(
                    cand.plan_started_mono, cand.plan_ready_mono, committed=False
                )
                self.tracker.record_k2_discard()
                self.safety.bump_generation()
                return SwapDecision(
                    accepted=False,
                    reason=lb_verdict.reason,
                    tail_wait_s=tail_wait_s,
                )
            self.tracker.record_k2_late_bound_commit(bind_ms=lb_verdict.bind_latency_ms)

        # Accepted! Credit exact physical motion overlap transparently.
        overlap_s = self.tracker.record_background_cloud_span(
            cand.plan_started_mono, cand.plan_ready_mono, committed=True
        )
        if tail_wait_s <= 1e-4:
            self.tracker.record_k2_zero_wait_swap()
        return SwapDecision(
            accepted=True,
            reason="committed",
            candidate=cand,
            tail_wait_s=tail_wait_s,
            overlap_saved_s=overlap_s,
        )

    def evaluate_jev_verdict(
        self,
        verdict: JevVerdict,
        *,
        min_frame_id: int = 0,
    ) -> JevDecision:
        """Interpret System-1 JEV verdict under strict asymmetric authority (ZERO hard veto)."""
        if verdict.is_stale(current_generation=self.safety.generation, min_frame_id=min_frame_id):
            return JevDecision(action="ignored_stale", reason="stale_generation_or_frame")

        if verdict.status == "loop_blocked" or verdict.directive == "loop_blocked":
            return JevDecision(action="loop_blocked", reason=verdict.reason or "zero_progress_loop")

        if (
            verdict.status == "pass"
            and (verdict.silent_finish or verdict.directive == "silent_finish")
            and verdict.confidence >= self.cfg.jev_pass_confidence_threshold
        ):
            self.tracker.record_jev_turn_saved()
            return JevDecision(action="silent_finish", reason=verdict.reason or "high_conf_subgoal_pass")

        # Non-pass / abstained / timeout / diverge / invalid NEVER hard-vetoes motion!
        if verdict.directive == "constrained_recheck" and verdict.restricted_recheck_candidates:
            self.tracker.record_jev_constrained_recheck()
            return JevDecision(
                action="constrained_recheck",
                reason=f"asymmetric_recheck:{verdict.status}",
                candidates=verdict.restricted_recheck_candidates,
            )

        return JevDecision(action="continue", reason=f"non_veto_{verdict.status}")
