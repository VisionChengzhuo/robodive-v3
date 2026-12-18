"""Embodied 4-Mode Stuck & A-B Oscillation Detector (Clean-Room Apache-2.0).

Inspired by OpenHands SDK `StuckDetector` (two-stage Nudge-before-Abort + resume
watermark) and Agent-S3 factual-only reflection discipline:
- 0 ms / 0 token overhead on healthy, progressing turns.
- 100% task/object/benchmark-agnostic: hashes ONLY quantized EE pose (2 cm grid),
  holding state, normalized robot call sequence, and generic runtime outcome class
  (`ok`, `blocked`, `empty_grasp`, `no_effect`, `not_executed`, `error`, `no_motion`).
- Automatically resets its window (`mark_resumed()`) whenever a dynamic instruction
  change or mid-motion disturbance occurs so legitimate recovery is never flagged.
- Emits at most one concise, factual-only 1-line notice per streak (never prescribes
  a specific object or hard-coded maneuver) and leaves strategy changes to System-2.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, List, Mapping, Optional, Tuple


def quantize_fk_pose(fk: Optional[Mapping[str, Any]], *, grid_m: float = 0.02) -> Tuple[Any, ...]:
    """Quantize single-arm or bimanual FK position to a coarse grid (default 2 cm)."""
    if not isinstance(fk, Mapping) or not fk:
        return ()
    g = max(1e-3, float(grid_m))

    def _q3(pt: Any) -> Optional[Tuple[int, int, int]]:
        if not isinstance(pt, (list, tuple)) or len(pt) < 3:
            return None
        try:
            vals = (float(pt[0]), float(pt[1]), float(pt[2]))
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in vals):
            return None
        return (int(round(vals[0] / g)), int(round(vals[1] / g)), int(round(vals[2] / g)))

    arms = fk.get("arms")
    if isinstance(arms, Mapping) and arms:
        out: List[Tuple[str, Optional[Tuple[int, int, int]], Optional[bool]]] = []
        for ak in sorted(arms.keys()):
            st = arms.get(ak)
            if isinstance(st, Mapping):
                out.append((str(ak), _q3(st.get("at")), bool(st["holding"]) if "holding" in st else None))
        return tuple(out)
    at_q = _q3(fk.get("at"))
    hold = bool(fk["holding"]) if "holding" in fk else None
    return (at_q, hold)


@dataclass(frozen=True)
class TurnExecutionSignature:
    """Compact, task-agnostic summary of one executed turn for loop detection."""

    turn_idx: int
    op_sig: Tuple[str, ...]
    pose_bucket: Tuple[Any, ...]
    outcome_kind: str  # "ok" | "blocked" | "empty_grasp" | "no_effect" | "not_executed" | "error" | "no_motion"
    had_motion: bool


@dataclass(frozen=True)
class StuckVerdict:
    """Result of evaluating recent turns for embodied repetition or A-B oscillation."""

    is_stuck: bool
    stage: str  # "clear" | "nudge" | "repeat_abort"
    pattern: str  # "" | "repeated_failure_at_pose" | "ab_oscillation" | "zero_motion_stagnation"
    notice: str = ""


class EmbodiedStuckDetector:
    """Stateful single-episode loop & oscillation detector with resume watermark."""

    def __init__(
        self,
        *,
        repeat_failure_nudge: int = 2,
        zero_motion_nudge: int = 2,
        max_history: int = 16,
    ) -> None:
        self._repeat_failure_nudge = max(2, int(repeat_failure_nudge))
        self._zero_motion_nudge = max(2, int(zero_motion_nudge))
        self._max_history = max(6, int(max_history))
        self._history: List[TurnExecutionSignature] = []
        self._last_nudged_turn: int = -1
        self._nudges_emitted: int = 0
        self._hard_stuck_triggered: bool = False

    def reset_episode(self) -> None:
        self._history.clear()
        self._last_nudged_turn = -1
        self._nudges_emitted = 0
        self._hard_stuck_triggered = False

    def mark_resumed(self) -> None:
        """Reset detection window after dynamic instruction change or disturbance recovery."""
        self._history.clear()
        self._last_nudged_turn = -1
        self._hard_stuck_triggered = False

    @property
    def nudges_emitted(self) -> int:
        return self._nudges_emitted

    @property
    def hard_stuck_triggered(self) -> bool:
        """True ONLY on genuine embodied deadlock (`repeat_abort` or `ab_oscillation`), NEVER on mild `zero_motion_stagnation` nudges."""
        return self._hard_stuck_triggered

    def observe(
        self,
        *,
        turn_idx: int,
        call_names: Tuple[str, ...],
        fk_after: Optional[Mapping[str, Any]],
        had_motion: bool,
        had_error: bool,
        hard_anomaly: bool,
        grasp_empty: bool,
        no_effect: bool,
        not_executed: bool,
    ) -> StuckVerdict:
        """Record one completed turn and return a factual notice ONLY when a real loop is active."""
        if had_error:
            kind = "error"
        elif not_executed:
            kind = "not_executed"
        elif grasp_empty:
            kind = "empty_grasp"
        elif no_effect:
            kind = "no_effect"
        elif hard_anomaly:
            kind = "blocked"
        elif not had_motion:
            kind = "no_motion"
        else:
            kind = "ok"

        sig = TurnExecutionSignature(
            turn_idx=int(turn_idx),
            op_sig=tuple(str(c).strip().lower() for c in call_names[:6]),
            pose_bucket=quantize_fk_pose(fk_after),
            outcome_kind=kind,
            had_motion=bool(had_motion),
        )
        self._history.append(sig)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history :]

        # Pattern 2 (checked before `kind == "ok"` early-exit so `blocked -> ok(retract) -> blocked -> ok(retract)`
        # A-B-A-B cycles are caught immediately; normal healthy motions where both A and B are `ok` never trigger!)
        if len(self._history) >= 4:
            a1, b1, a2, b2 = self._history[-4:]
            if (
                a1.pose_bucket == a2.pose_bucket
                and b1.pose_bucket == b2.pose_bucket
                and a1.outcome_kind == a2.outcome_kind
                and b1.outcome_kind == b2.outcome_kind
                and (a2.outcome_kind != "ok" or b2.outcome_kind != "ok")
                and a1.pose_bucket != b1.pose_bucket
            ):
                if self._last_nudged_turn != turn_idx - 1:
                    self._last_nudged_turn = turn_idx
                    self._nudges_emitted += 1
                    self._hard_stuck_triggered = True
                    return StuckVerdict(
                        is_stuck=True,
                        stage="nudge",
                        pattern="ab_oscillation",
                        notice=(
                            "[loop_notice] Alternating A-B-A-B cycle detected across the last 4 turns "
                            f"({a2.outcome_kind} <-> {b2.outcome_kind}). Break the cycle with a distinct strategy."
                        ),
                    )

        # Healthy progressing motion turn -> zero overhead, zero notice
        if kind == "ok":
            return StuckVerdict(is_stuck=False, stage="clear", pattern="")

        # Pattern 1: Repeated identical failure/anomaly at same quantized EE pose (e.g. repeated BLOCKED / empty_grasp)
        if kind in ("blocked", "empty_grasp", "no_effect", "not_executed", "error"):
            streak = 0
            for prev in reversed(self._history):
                if prev.outcome_kind == kind and prev.pose_bucket == sig.pose_bucket:
                    streak += 1
                else:
                    break
            if streak >= self._repeat_failure_nudge:
                stage = "repeat_abort" if streak >= self._repeat_failure_nudge + 1 else "nudge"
                if self._last_nudged_turn == turn_idx - 1 and stage == "nudge":
                    return StuckVerdict(is_stuck=True, stage="clear", pattern="repeated_failure_at_pose")
                self._last_nudged_turn = turn_idx
                self._nudges_emitted += 1
                if stage == "repeat_abort":
                    self._hard_stuck_triggered = True
                return StuckVerdict(
                    is_stuck=True,
                    stage=stage,
                    pattern="repeated_failure_at_pose",
                    notice=(
                        f"[loop_notice] Identical outcome ({kind}) repeated {streak} consecutive turns "
                        "at nearly the same end-effector pose (~2cm). Change approach geometry, clearance, "
                        "or re-verify target localization rather than repeating the same segment."
                    ),
                )

        # Pattern 3: Consecutive post-Turn-1 zero-motion stagnation (skip Turn 1 initial perception!)
        if kind == "no_motion" and turn_idx >= 2:
            zm_streak = 0
            for prev in reversed(self._history):
                if prev.turn_idx >= 2 and not prev.had_motion:
                    zm_streak += 1
                else:
                    break
            if zm_streak >= self._zero_motion_nudge and self._last_nudged_turn != turn_idx - 1:
                self._last_nudged_turn = turn_idx
                self._nudges_emitted += 1
                return StuckVerdict(
                    is_stuck=True,
                    stage="nudge",
                    pattern="zero_motion_stagnation",
                    notice=(
                        f"[loop_notice] {zm_streak} consecutive turns executed zero physical motion. "
                        "Execute the next concrete motion step now."
                    ),
                )

        return StuckVerdict(is_stuck=False, stage="clear", pattern="")
