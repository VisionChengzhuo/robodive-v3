"""RoboDive v3.4 Speculative Contingency Multiple-Choice Engine (S2 Serves S1).

Core architecture:
- S2 (`ContingencyPreparer`) runs while physical motion executes, spawning `B` parallel
  speculative threads against the vLLM pool (all sharing the exact `conv_wire` KV prefix).
- Dynamic branch budget `B in [2, 6]` is chosen by `estimate_branch_budget` using strictly
  general, task-agnostic manipulation physics & pure-RGB visual signals (supports `adaptive`,
  `fixed`, and `off` ablation modes).
- Each branch executes strictly against an immutable `ReadOnlyReplSnapshot` (zero live REPL
  pollution, zero simulator calls from background threads) and prepares one distinct
  post-action contingency option (`A..F`).
- When physical motion finishes, S1 (`Decision2Client.select_contingency`) inspects the fresh
  post-action multi-view pure-RGB frames with projected trajectory overlays (`A..F`) plus an
  explicit `none_replan` escape hatch.
- High-confidence S1 hit -> zero-wait atomic commit (saving an entire S2 generation cycle).
- `none_replan` / low confidence / timeout / no valid options -> seamless fallback to live S2 BoK.

Strict invariants:
- 100% Pure RGB (`depth=False`), zero simulator ground truth, zero task/object-name rules.
- Zero modifications to upstream `hexashell/`, zero legacy v2 imports, zero secret logging.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import math
import os
import re
import ssl
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx
import numpy as np
from PIL import Image

from hexashell.runtime.llm import Reply, _whole, read_usage
from robodive_v3.admission import LEVEL_SATURATED, LoadAdmissionController
from robodive_v3.async_rtc import LatestObsSlot, _encode_rgb_data_url
from robodive_v3.decision2 import _collect_overlay_jpegs
from robodive_v3.gateway import (
    _ACTION_CALL_NAMES,
    _as_finite_float,
    _as_xyz_tuple,
    _call_func_name,
    _extract_arm_name,
    _extract_history_bindings,
    _normalize_chat_url,
    _safe_eval_ast,
    classify_reply,
)

# 8 maximally distinct RGB colors aligned across contingency.py, vision_ik.py, and decision2.py
CONTINGENCY_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (40, 220, 90),    # A: green
    (255, 165, 30),   # B: orange
    (220, 60, 220),   # C: magenta
    (250, 230, 50),   # D: yellow
    (40, 220, 255),   # E: cyan
    (255, 85, 85),    # F: red
    (160, 255, 60),   # G: lime
    (160, 110, 255),  # H: violet
)

CONTINGENCY_COLOR_NAMES: Tuple[str, ...] = (
    "green",
    "orange",
    "magenta",
    "yellow",
    "cyan",
    "red",
    "lime",
    "violet",
)


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, int(default))
    try:
        return max(minimum, int(raw))
    except ValueError:
        return max(minimum, int(default))


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, float(default))
    try:
        v = float(raw)
        return max(minimum, v) if math.isfinite(v) else max(minimum, float(default))
    except ValueError:
        return max(minimum, float(default))


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return bool(default)
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(default)


@dataclass(frozen=True)
class ContingencyScenario:
    """Task-agnostic general robotic manipulation post-action outcome hypothesis."""

    option_id: str        # "A" .. "F"
    scenario_label: str   # canonical telemetry key
    color_name: str
    title: str
    s2_hypothesis: str
    s1_match_hint: str


CONTINGENCY_SCENARIOS: Tuple[ContingencyScenario, ...] = (
    ContingencyScenario(
        option_id="A",
        scenario_label="nominal_success",
        color_name="green",
        title="Nominal Success -> Next Phase Transition",
        s2_hypothesis=(
            "OUTCOME A (Nominal Success -> Next Phase Transition): Assume the currently executing motion/gripper "
            "action completed cleanly and accurately (target reached, grasp secure, or placement stable). Commit "
            "immediately to the NEXT distinct manipulation phase (e.g., close/open gripper, lift clear, transport "
            "toward the goal pose, or advance to the next subgoal). Do NOT repeat the current pose or emit a tiny hover."
        ),
        s1_match_hint="Current action succeeded cleanly; advance immediately to the next manipulation phase.",
    ),
    ContingencyScenario(
        option_id="B",
        scenario_label="minor_misalignment",
        color_name="orange",
        title="Minor Misalignment -> Corrective Micro-Adjustment",
        s2_hypothesis=(
            "OUTCOME B (Minor Misalignment -> Distinct Corrective Micro-Adjustment): Assume the currently executing "
            "action landed slightly off-target (2-4 cm lateral/depth offset or minor orientation tilt relative to "
            "the intended contact/placement alignment). Emit a DISTINCT corrective micro-adjustment (`by=` offset "
            "or shifted target >= 2 cm away from the nominal next phase) to align cleanly before committing."
        ),
        s1_match_hint="End-effector or workpiece landed 2-4 cm off-target or slightly tilted; apply this fine corrective shift.",
    ),
    ContingencyScenario(
        option_id="C",
        scenario_label="contact_failure_retry",
        color_name="magenta",
        title="Contact / Grasp Failure -> Vertical Retract & Retry",
        s2_hypothesis=(
            "OUTCOME C (Contact / Grasp Failure -> Vertical Retract & Safe Re-Approach): Assume the contact, grasp, "
            "or insertion failed or slipped (empty closure, blocked contact, or missed engagement). Emit a safe "
            "vertical retract (+5 to +8 cm in +Z) and clean re-approach instead of advancing blindly — NEVER open "
            "or release the gripper if a workpiece is currently held!"
        ),
        s1_match_hint="Contact or grasp failed/slipped; vertically retract (+5..8 cm) and safely re-approach without dropping a held workpiece.",
    ),
    ContingencyScenario(
        option_id="D",
        scenario_label="disturbance_relocalize",
        color_name="yellow",
        title="Major Disturbance -> Safe Back-Off & Re-Localize",
        s2_hypothesis=(
            "OUTCOME D (Major Disturbance / Displacement -> Safe Back-Off & Re-Localize): Assume the workpiece "
            "shifted, tipped, rolled, or workspace layout changed significantly during execution. Emit a safe "
            "back-off to clear vantage height (+8 to +12 cm) and re-localize or re-stage cleanly — NEVER open "
            "or release a currently held workpiece!"
        ),
        s1_match_hint="Workpiece shifted, tipped, or disturbed significantly; back off safely to clear vantage height and re-localize.",
    ),
    ContingencyScenario(
        option_id="E",
        scenario_label="lateral_offset_neg",
        color_name="cyan",
        title="Lateral Shift (-Y) -> Negative-Lateral Correction",
        s2_hypothesis=(
            "OUTCOME E (Negative-Lateral Shift): Assume after the current action the target workpiece or "
            "contact region ended up shifted slightly toward the negative lateral axis (-Y / left side in "
            "primary camera view) relative to the nominal expectation. Emit a single `python` tool call "
            "with a small corrective shift toward -Y before continuing."
        ),
        s1_match_hint="Target/object shifted toward negative lateral (-Y / left); apply this lateral correction.",
    ),
    ContingencyScenario(
        option_id="F",
        scenario_label="lateral_offset_pos",
        color_name="red",
        title="Lateral Shift (+Y) -> Positive-Lateral Correction",
        s2_hypothesis=(
            "OUTCOME F (Positive-Lateral Shift): Assume after the current action the target workpiece or "
            "contact region ended up shifted slightly toward the positive lateral axis (+Y / right side in "
            "primary camera view) relative to the nominal expectation. Emit a single `python` tool call "
            "with a small corrective shift toward +Y before continuing."
        ),
        s1_match_hint="Target/object shifted toward positive lateral (+Y / right); apply this lateral correction.",
    ),
    ContingencyScenario(
        option_id="G",
        scenario_label="depth_offset_short",
        color_name="lime",
        title="Short Reach / High Clearance -> Deeper Fine Approach",
        s2_hypothesis=(
            "OUTCOME G (Short Reach / Insufficient Contact Depth): Assume after the current action the "
            "end-effector stopped slightly short along approach depth or slightly above the intended contact "
            "plane (+Z clearance). Emit a single `python` tool call performing a small, controlled step closer "
            "or lower to establish clean contact."
        ),
        s1_match_hint="End-effector stopped slightly short or too high above target; advance slightly closer/lower.",
    ),
    ContingencyScenario(
        option_id="H",
        scenario_label="depth_offset_overshoot",
        color_name="violet",
        title="Overshoot / Tight Contact -> Slight Back-Off & Re-Entry",
        s2_hypothesis=(
            "OUTCOME H (Overshoot / Over-Insertion): Assume after the current action the end-effector "
            "overshot slightly past the target center or pressed too close to the support surface. Emit a "
            "single `python` tool call pulling back slightly to safe clearance and re-aligning cleanly."
        ),
        s1_match_hint="End-effector overshot or pressed too tightly; pull back slightly and re-align.",
    ),
)

_SCENARIO_BY_LABEL: Dict[str, ContingencyScenario] = {s.scenario_label: s for s in CONTINGENCY_SCENARIOS}
_OPTION_PRIORITY_RANK: Dict[str, int] = {s.option_id: idx for idx, s in enumerate(CONTINGENCY_SCENARIOS)}


@dataclass(frozen=True)
class ReadOnlyReplSnapshot:
    """Strictly immutable, side-effect-free snapshot of REPL scalar/3D bindings.

    Background contingency threads operate exclusively on this snapshot and NEVER
    mutate or execute against the live HexaShell REPL or simulator session.
    """

    bindings: Mapping[str, Any] = field(default_factory=dict)
    turn_seq: int = 0
    obs_ts: float = 0.0

    @classmethod
    def from_messages(
        cls,
        messages: Sequence[Mapping[str, Any]],
        *,
        turn_seq: int = 0,
        obs_ts: float = 0.0,
    ) -> "ReadOnlyReplSnapshot":
        extracted = _extract_history_bindings(messages)
        # Shallow-freeze values so background code can never mutate shared state
        frozen: Dict[str, Any] = {}
        for k, v in extracted.items():
            if isinstance(v, list):
                frozen[str(k)] = tuple(v)
            else:
                frozen[str(k)] = v
        return cls(bindings=frozen, turn_seq=int(turn_seq), obs_ts=float(obs_ts))

    def compute_delta(self, code: str) -> Dict[str, Any]:
        """Statically compute variable assignments introduced by `code` without touching live REPL."""
        src = str(code or "").strip()
        if not src:
            return {}
        try:
            tree = ast.parse(src)
        except (SyntaxError, RecursionError, OverflowError):
            return {}
        local_env: Dict[str, Any] = dict(self.bindings)
        delta: Dict[str, Any] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and stmt.targets:
                val = _safe_eval_ast(stmt.value, local_env)
                valid_val = val is not None and not (isinstance(val, (list, tuple)) and any(x is None for x in val))
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        if valid_val:
                            local_env[tgt.id] = val
                            delta[tgt.id] = val
                        else:
                            # F06: Dynamic/partial re-assignment invalidates prior static binding
                            local_env.pop(tgt.id, None)
                            delta.pop(tgt.id, None)
                    elif isinstance(tgt, (ast.Tuple, ast.List)):
                        if isinstance(val, (list, tuple)) and len(tgt.elts) == len(val):
                            for elt, v in zip(tgt.elts, val):
                                if isinstance(elt, ast.Name):
                                    if v is not None:
                                        local_env[elt.id] = v
                                        delta[elt.id] = v
                                    else:
                                        local_env.pop(elt.id, None)
                                        delta.pop(elt.id, None)
                        else:
                            for elt in tgt.elts:
                                if isinstance(elt, ast.Name):
                                    local_env.pop(elt.id, None)
                                    delta.pop(elt.id, None)
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                lf = _as_finite_float(local_env.get(stmt.target.id))
                rf = _as_finite_float(_safe_eval_ast(stmt.value, local_env))
                if lf is not None and rf is not None:
                    new_v: Optional[float] = None
                    if isinstance(stmt.op, ast.Add):
                        new_v = lf + rf
                    elif isinstance(stmt.op, ast.Sub):
                        new_v = lf - rf
                    if new_v is not None and math.isfinite(new_v):
                        local_env[stmt.target.id] = new_v
                        delta[stmt.target.id] = new_v
        return delta


def _normalize_grip_cmd(val: Any) -> Optional[str]:
    if isinstance(val, bool):
        return "open" if val else "close"
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("open", "release"):
            return "open"
        if s in ("close", "grasp", "grab"):
            return "close"
    return None


def extract_structured_actions(
    code: str,
    history_env: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], ...]:
    """Statically extract structured robot action summaries from Python code (zero eval/exec)."""
    src = str(code or "").strip()
    if not src:
        return ()
    try:
        tree = ast.parse(src)
    except (SyntaxError, RecursionError, OverflowError):
        return ()
    env: Dict[str, Any] = dict(history_env) if history_env else {}
    actions: List[Dict[str, Any]] = []

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and stmt.targets:
            val = _safe_eval_ast(stmt.value, env)
            if val is None and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, (str, bool)):
                val = stmt.value.value
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    if val is not None:
                        env[tgt.id] = val
                    else:
                        env.pop(tgt.id, None)
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    if isinstance(val, (list, tuple)) and len(tgt.elts) == len(val):
                        for elt, v in zip(tgt.elts, val):
                            if isinstance(elt, ast.Name):
                                if v is not None:
                                    env[elt.id] = v
                                else:
                                    env.pop(elt.id, None)
                    else:
                        for elt in tgt.elts:
                            if isinstance(elt, ast.Name):
                                env.pop(elt.id, None)
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            fn_name = _call_func_name(node).lower()
            if fn_name not in _ACTION_CALL_NAMES and fn_name not in ("look", "find", "measure", "both", "home"):
                continue
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            rec: Dict[str, Any] = {"fn": fn_name}
            arm = _extract_arm_name(node, kw_map, env)
            if arm:
                rec["arm"] = arm
            if "by" in kw_map:
                rec["has_by"] = True
                by_cand = _as_xyz_tuple(_safe_eval_ast(kw_map["by"], env))
                if by_cand is not None:
                    rec["by_xyz"] = [round(by_cand[0], 4), round(by_cand[1], 4), round(by_cand[2], 4)]
            xyz: Optional[Tuple[float, float, float]] = None
            for arg in node.args[:2]:
                cand = _as_xyz_tuple(_safe_eval_ast(arg, env))
                if cand is not None:
                    xyz = cand
                    break
            if xyz is None:
                for key in ("pos", "target", "xyz", "to", "point"):
                    if key in kw_map:
                        cand = _as_xyz_tuple(_safe_eval_ast(kw_map[key], env))
                        if cand is not None:
                            xyz = cand
                            break
            if xyz is not None:
                rec["target_xyz"] = [round(xyz[0], 4), round(xyz[1], 4), round(xyz[2], 4)]
            grip_cmd: Optional[str] = None
            if "grip" in kw_map:
                g_node = kw_map["grip"]
                g_val = g_node.value if isinstance(g_node, ast.Constant) else (env.get(g_node.id) if isinstance(g_node, ast.Name) else None)
                if g_val is not None:
                    rec["grip"] = g_val
                    grip_cmd = _normalize_grip_cmd(g_val)
            if "open" in kw_map:
                o_node = kw_map["open"]
                o_val = o_node.value if isinstance(o_node, ast.Constant) else (env.get(o_node.id) if isinstance(o_node, ast.Name) else None)
                if o_val is not None:
                    rec["open"] = o_val
                    if grip_cmd is None:
                        grip_cmd = _normalize_grip_cmd(o_val)
            if fn_name == "gripper" and grip_cmd is None:
                for arg in node.args[:2]:
                    v = arg.value if isinstance(arg, ast.Constant) else (env.get(arg.id) if isinstance(arg, ast.Name) else None)
                    if isinstance(v, str) and v.strip().lower() in ("left", "right"):
                        continue
                    gc = _normalize_grip_cmd(v)
                    if gc is not None:
                        grip_cmd = gc
                        break
            if grip_cmd is not None:
                rec["grip_cmd"] = grip_cmd
            actions.append(rec)
    return tuple(actions)


def _to_rgb_float_array(rgb: Any, size: Tuple[int, int]) -> Optional[np.ndarray]:
    if rgb is None:
        return None
    try:
        pil: Optional[Image.Image] = None
        if isinstance(rgb, Image.Image):
            pil = rgb.convert("RGB")
        elif isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] >= 3:
            arr = rgb[:, :, :3]
            if np.issubdtype(arr.dtype, np.floating):
                scale = 255.0 if float(np.nanmax(arr)) <= 1.0 + 1e-6 else 1.0
                arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
            elif arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            pil = Image.fromarray(arr, mode="RGB")
        if pil is None:
            return None
        small = pil.resize(size, Image.Resampling.BILINEAR)
        return np.asarray(small, dtype=np.float32) / 255.0
    except Exception:
        return None


def compute_rgb_change_score(prev_rgb: Any, curr_rgb: Any) -> float:
    """Pure-RGB frame-to-frame normalized mean absolute difference in `[0.0, 1.0]`."""
    a = _to_rgb_float_array(prev_rgb, (32, 32))
    b = _to_rgb_float_array(curr_rgb, (32, 32))
    if a is None or b is None:
        return 0.0
    diff = float(np.mean(np.abs(a - b)))
    return max(0.0, min(1.0, diff)) if math.isfinite(diff) else 0.0


def compute_rgb_complexity_score(rgb: Any) -> float:
    """Pure-RGB downsampled spatial gradient proxy in `[0.0, 1.0]` (zero depth, zero GT)."""
    arr = _to_rgb_float_array(rgb, (48, 48))
    if arr is None:
        return 0.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(gray[:, 1:] - gray[:, :-1])
    gy = np.abs(gray[1:, :] - gray[:-1, :])
    # Typical cluttered RGB manipulation scenes have mean abs gradient ~0.04..0.18; scale to [0, 1]
    grad = float(0.5 * (np.mean(gx) + np.mean(gy))) * 3.5
    return max(0.0, min(1.0, grad)) if math.isfinite(grad) else 0.0


@dataclass(frozen=True)
class ComplexityContext:
    """100% general, task-agnostic physical & pure-RGB complexity signals for branch budgeting."""

    op_name: str = "goto"          # "goto" | "gripper" | "both" | "other"
    move_dist_m: float = 0.0
    delta_z_m: float = 0.0         # target_z - tcp_z (negative = descending toward contact)
    has_grip_arg: bool = False
    cell_motion_count: int = 1
    is_dual_arm: bool = False
    turn_index: int = 0
    recent_retries: int = 0
    recent_early_stops: int = 0
    recent_ik_rejects: int = 0
    recent_mc_replans: int = 0
    visual_change_score: float = 0.0
    visual_complexity_score: float = 0.0


def estimate_branch_budget(
    ctx: ComplexityContext,
    *,
    mode: str = "adaptive",
    fixed_b: int = 4,
    min_b: int = 2,
    max_b: int = 6,
    admission_cap: Optional[int] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Dynamically compute speculative branch count `B` from general robotic complexity signals.

    Supports ablation modes:
    - `off`: returns `0` (disables speculative contingency generation)
    - `fixed`: returns `clamp(fixed_b, 1, 6)` (respecting optional `admission_cap`)
    - `adaptive`: scores action phase, contact proximity, recent execution instability,
      dual-arm coordination, and pure-RGB visual change/complexity -> maps to `B in [min_b, max_b]`.
    """
    eff_mode = str(mode or "adaptive").strip().lower()
    cap_hi = max(1, min(len(CONTINGENCY_SCENARIOS), int(max_b)))
    cap_lo = max(1, min(cap_hi, int(min_b)))

    if eff_mode == "off":
        return 0, {"mode": "off", "score": 0, "raw_b": 0, "final_b": 0, "factors": []}

    if eff_mode == "fixed":
        fb = max(1, min(len(CONTINGENCY_SCENARIOS), int(fixed_b)))
        final_b = min(fb, int(admission_cap)) if (admission_cap is not None and admission_cap > 0) else fb
        final_b = max(1, final_b)
        return final_b, {"mode": "fixed", "score": 0, "raw_b": fb, "final_b": final_b, "factors": ["fixed"]}

    score = 0
    factors: List[str] = []
    op = str(ctx.op_name or "").strip().lower()

    # 1. Action phase & contact proximity
    if op == "gripper" or ctx.has_grip_arg:
        score += 2
        factors.append("gripper_transition:+2")
    elif op == "both":
        score += 2
        factors.append("bimanual_sync:+2")
    elif op == "goto":
        if ctx.move_dist_m <= 0.12 or ctx.delta_z_m <= -0.03:
            score += 2
            factors.append("precision_or_descent:+2")
        elif ctx.move_dist_m <= 0.22:
            score += 1
            factors.append("medium_approach:+1")
        else:
            factors.append("free_transit:+0")

    if ctx.cell_motion_count >= 2:
        score += 1
        factors.append("multi_step_cell:+1")

    # 2. Recent execution instability (retries / blocked / early-stop / IK reject / replan)
    instability = (
        max(0, int(ctx.recent_retries))
        + max(0, int(ctx.recent_early_stops))
        + max(0, int(ctx.recent_ik_rejects))
        + max(0, int(ctx.recent_mc_replans))
    )
    if instability >= 2:
        score += 2
        factors.append(f"instability({instability}):+2")
    elif instability == 1:
        score += 1
        factors.append("instability(1):+1")

    # 3. Pure-RGB visual change & scene clutter complexity
    if ctx.visual_change_score >= 0.08:
        score += 1
        factors.append(f"rgb_change({ctx.visual_change_score:.2f}):+1")
    if ctx.visual_complexity_score >= 0.20:
        score += 1
        factors.append(f"rgb_complexity({ctx.visual_complexity_score:.2f}):+1")

    # 4. Embodiment complexity
    if ctx.is_dual_arm:
        score += 1
        factors.append("dual_arm:+1")

    # Deterministic score -> B mapping (2..8)
    if score <= 1:
        raw_b = 2
    elif score == 2:
        raw_b = 3
    elif score == 3:
        raw_b = 4
    elif score == 4:
        raw_b = 5
    elif score == 5:
        raw_b = 6
    elif score == 6:
        raw_b = 7
    else:
        raw_b = 8

    bounded = max(cap_lo, min(cap_hi, raw_b))
    final_b = min(bounded, int(admission_cap)) if (admission_cap is not None and admission_cap > 0) else bounded
    final_b = max(1, final_b)
    return final_b, {
        "mode": "adaptive",
        "score": score,
        "raw_b": raw_b,
        "final_b": final_b,
        "factors": factors,
    }


@dataclass
class ContingencyOption:
    """One pre-computed executable contingency option prepared by S2 for S1 selection."""

    option_id: str
    scenario_label: str
    scenario_title: str
    color_name: str
    code: str
    reply: Reply
    kind: str  # "action" | "perception"
    extracted_actions: Tuple[Dict[str, Any], ...] = ()
    targets_xyz: Tuple[Tuple[float, float, float], ...] = ()
    angles_deg: Optional[Tuple[float, float, float]] = None
    arm: Optional[str] = None
    ik_valid: Optional[bool] = None
    ik_err_mm: Optional[float] = None
    ik_reason: str = ""
    repl_snapshot_delta: Dict[str, Any] = field(default_factory=dict)
    obs_timestamp: float = 0.0
    created_at: float = 0.0
    gen_latency_s: float = 0.0
    endpoint_url: str = ""
    turn_seq: int = 0
    wave_id: int = 0
    reasoning_tokens: int = 0
    branch_effort: str = ""
    visual_trigger: str = ""
    has_explicit_trigger: bool = False


@dataclass
class ContingencyWave:
    """In-flight / ready bank of speculative contingency options for one physical execution."""

    wave_id: int
    turn_seq: int
    branch_budget: int
    complexity_score: int
    action_summary: str
    started_at: float
    obs_ts: float
    active_reply_code: str = ""
    active_actions: Tuple[Dict[str, Any], ...] = ()
    options: Dict[str, ContingencyOption] = field(default_factory=dict)
    completed_branches: int = 0
    total_branches: int = 0
    active_inflight: int = 0
    early_launched: bool = False
    motion_confirmed: bool = True
    partial_move_occurred: bool = False


@dataclass(frozen=True)
class ContingencySelectionResult:
    """Outcome of S1 Decision2 multiple-choice selection over prepared contingency options."""

    hit: bool
    chosen_option: Optional[ContingencyOption] = None
    reason: str = ""
    choice: str = "none_replan"
    confidence: float = 0.0
    margin: float = 0.0
    s1_latency_ms: float = 0.0
    wait_drain_s: float = 0.0
    wall_saved_s: float = 0.0
    n_candidates_shown: int = 0
    branch_budget: int = 0
    fallback_action_options: Tuple[ContingencyOption, ...] = ()


_TRIGGER_COMMENT_RE = re.compile(r"^\s*#\s*TRIGGER\s*:\s*(.+?)\s*$", re.IGNORECASE)


def _sanitize_single_line(text: str, *, max_len: int = 160) -> str:
    cleaned = "".join(" " if unicodedata.category(ch)[0] == "C" else ch for ch in str(text or ""))
    return re.sub(r"\s+", " ", cleaned).strip()[:max_len]


def _extract_visual_trigger(
    code: str,
    *,
    fallback: str = "",
    max_len: int = 160,
) -> Tuple[str, bool]:
    """Parse leading `# TRIGGER: <observable RGB condition>` from MC branch code (v3.7).

    Only scans leading blank/comment lines before the first executable statement so inline comments
    or string literals are never misparsed. Always sanitizes to a single line capped at `max_len`.
    Returns `(trigger_text, has_explicit_trigger)`.
    """
    src = str(code or "")
    for raw_line in src.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        m = _TRIGGER_COMMENT_RE.match(raw_line)
        if m:
            val = _sanitize_single_line(m.group(1), max_len=max_len)
            if val:
                return val, True
    return _sanitize_single_line(fallback, max_len=max_len), False


def _parse_finite_angles(angles_deg: Any) -> Tuple[bool, Optional[Tuple[float, float, float]]]:
    """Validate optional 3-axis wrist orientation in degrees. Returns `(ok, parsed_or_none)`."""
    if angles_deg is None:
        return True, None
    if not isinstance(angles_deg, (list, tuple)) or len(angles_deg) < 3:
        return False, None
    try:
        vals = (float(angles_deg[0]), float(angles_deg[1]), float(angles_deg[2]))
    except (TypeError, ValueError, OverflowError):
        return False, None
    if not all(math.isfinite(v) for v in vals):
        return False, None
    return True, vals


def _angles_within_deg(
    a: Optional[Tuple[float, float, float]],
    b: Optional[Tuple[float, float, float]],
    *,
    max_diff_deg: float = 10.0,
) -> bool:
    """Compare optional 3-axis orientations; if either specifies angles_deg, both must match within `< max_diff_deg`."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    for va, vb in zip(a, b):
        diff = abs(((va - vb + 180.0) % 360.0) - 180.0)
        if diff >= max_diff_deg:
            return False
    return True


def _option_spatial_signature(
    opt: ContingencyOption,
    *,
    post_tcp: Optional[Tuple[float, float, float]] = None,
    post_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
) -> Optional[Tuple[str, str, Tuple[Tuple[Any, ...], ...], Optional[Tuple[float, float, float]]]]:
    """Extract `(frame, arm_key, ordered_steps, angles_deg)` for full-sequence spatial deduplication (v3.7).

    Each step is `("goto", (x, y, z), grip_cmd)` or `("gripper", grip_cmd)`.
    Fails open (`return None`) on any unknown action `fn not in ("goto", "gripper")`, unparseable dynamic motion,
    multi-arm sequence, invalid angles, or mixed frames — never falsely dropping physically distinct plans.
    """
    ang_ok, parsed_angles = _parse_finite_angles(opt.angles_deg)
    if not ang_ok:
        return None

    acts = [a for a in (opt.extracted_actions or ()) if a.get("fn") != "look"]
    steps: List[Tuple[Any, ...]] = []
    has_goto = False
    frame: Optional[str] = None
    arms_seen: List[str] = []

    if acts:
        cur_by_arm: Dict[str, Optional[Tuple[float, float, float]]] = {}
        for a in acts:
            fn = a.get("fn")
            if fn not in ("goto", "gripper"):
                return None
            raw_arm = str(a.get("arm") or opt.arm or "").strip().lower()
            arm_k = raw_arm if raw_arm in ("left", "right") else "__default__"
            arms_seen.append(arm_k)
            if fn == "gripper":
                gcmd = a.get("grip_cmd")
                if not isinstance(gcmd, str) or not gcmd:
                    return None
                steps.append(("gripper", gcmd))
            else:
                gcmd_raw = a.get("grip_cmd")
                gcmd = gcmd_raw if (isinstance(gcmd_raw, str) and gcmd_raw) else None
                if a.get("target_xyz"):
                    try:
                        pt = (
                            float(a["target_xyz"][0]),
                            float(a["target_xyz"][1]),
                            float(a["target_xyz"][2]),
                        )
                    except (TypeError, ValueError, OverflowError, IndexError):
                        return None
                    if not all(math.isfinite(v) for v in pt):
                        return None
                    if frame == "rel":
                        return None
                    frame = "abs"
                    cur_by_arm[arm_k] = pt
                    steps.append(("goto", pt, gcmd))
                    has_goto = True
                elif isinstance(a.get("by_xyz"), (list, tuple)) and len(a["by_xyz"]) >= 3:
                    try:
                        dx, dy, dz = float(a["by_xyz"][0]), float(a["by_xyz"][1]), float(a["by_xyz"][2])
                    except (TypeError, ValueError, OverflowError):
                        return None
                    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
                        return None
                    if arm_k not in cur_by_arm:
                        base_pt: Optional[Tuple[float, float, float]] = (
                            post_arms_tcp.get(arm_k)
                            if (post_arms_tcp and arm_k in post_arms_tcp)
                            else (post_tcp if arm_k == "__default__" else None)
                        )
                        if base_pt is not None:
                            if frame == "rel":
                                return None
                            frame = "abs"
                            cur_by_arm[arm_k] = base_pt
                        else:
                            if frame == "abs":
                                return None
                            frame = "rel"
                            cur_by_arm[arm_k] = (0.0, 0.0, 0.0)
                    cp = cur_by_arm[arm_k]
                    if cp is None:
                        return None
                    nxt = (cp[0] + dx, cp[1] + dy, cp[2] + dz)
                    if not all(math.isfinite(v) for v in nxt):
                        return None
                    cur_by_arm[arm_k] = nxt
                    steps.append(("goto", nxt, gcmd))
                    has_goto = True
                else:
                    # Unparseable dynamic goto(var) or goto(by=var) -> fail open!
                    return None
    elif opt.targets_xyz:
        frame = "abs"
        raw_arm = str(opt.arm or "").strip().lower()
        arms_seen.append(raw_arm if raw_arm in ("left", "right") else "__default__")
        for p in opt.targets_xyz:
            try:
                pt = (float(p[0]), float(p[1]), float(p[2]))
            except (TypeError, ValueError, OverflowError, IndexError):
                return None
            if not all(math.isfinite(v) for v in pt):
                return None
            steps.append(("goto", pt, None))
            has_goto = True

    if not has_goto or not steps or frame is None:
        return None
    unique_arms = set(arms_seen)
    if len(unique_arms) > 1:
        return None
    arm_key = next(iter(unique_arms), "__default__")
    return (frame, arm_key, tuple(steps), parsed_angles)


def _steps_spatially_equivalent(
    steps_a: Tuple[Tuple[Any, ...], ...],
    steps_b: Tuple[Tuple[Any, ...], ...],
    *,
    min_dist_m: float = 0.015,
) -> bool:
    if len(steps_a) != len(steps_b):
        return False
    for sa, sb in zip(steps_a, steps_b):
        if sa[0] != sb[0]:
            return False
        if sa[0] == "gripper":
            if sa[1] != sb[1]:
                return False
        else:
            # ("goto", xyz, grip_cmd)
            if sa[2] != sb[2]:
                return False
            if math.dist(sa[1], sb[1]) >= min_dist_m:
                return False
    return True


def _sort_options_by_priority(options: Sequence[ContingencyOption]) -> List[ContingencyOption]:
    return [
        opt
        for _idx, opt in sorted(
            enumerate(options),
            key=lambda pair: (_OPTION_PRIORITY_RANK.get(str(pair[1].option_id or "").strip().upper(), 999), pair[0]),
        )
    ]


def _dedupe_spatially_overlapping_options(
    options: Sequence[ContingencyOption],
    *,
    post_tcp: Optional[Tuple[float, float, float]] = None,
    post_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
    min_dist_m: float = 0.015,
    max_angle_diff_deg: float = 10.0,
) -> Tuple[List[ContingencyOption], int]:
    """Drop lower-priority options whose full ordered step sequence is `< min_dist_m` (1.5cm) & `< 10°`
    from a kept option on the same arm with identical step types and gripper timing, strictly preserving
    `A > B > C > D` priority invariant to input order (v3.7)."""
    ordered = _sort_options_by_priority(options)
    kept: List[ContingencyOption] = []
    kept_sigs: List[Tuple[str, str, Tuple[Tuple[Any, ...], ...], Optional[Tuple[float, float, float]]]] = []
    dropped = 0
    for opt in ordered:
        sig = _option_spatial_signature(opt, post_tcp=post_tcp, post_arms_tcp=post_arms_tcp)
        if sig is None:
            kept.append(opt)
            continue
        frame, arm_k, steps, angles = sig
        is_dup = False
        for k_frame, k_arm, k_steps, k_angles in kept_sigs:
            if k_frame != frame or k_arm != arm_k:
                continue
            if not _angles_within_deg(angles, k_angles, max_diff_deg=max_angle_diff_deg):
                continue
            if _steps_spatially_equivalent(steps, k_steps, min_dist_m=min_dist_m):
                is_dup = True
                break
        if is_dup:
            dropped += 1
        else:
            kept.append(opt)
            kept_sigs.append(sig)
    return kept, dropped


def _normalize_code_for_dedup(code: str) -> str:
    """Canonical indentation-preserving AST normalization for deduplication (F16)."""
    src = str(code or "").strip()
    if not src:
        return ""
    try:
        return ast.unparse(ast.parse(src))
    except Exception:
        lines = [ln.rstrip() for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        return "\n".join(lines)


def _extract_code_summary(code: str, *, max_len: int = 140) -> str:
    """Strip ALL leading & inline `#` comments via AST unparse so comments cannot inject instructions (F09)."""
    src = str(code or "").strip()
    if not src:
        return ""
    try:
        unparsed = ast.unparse(ast.parse(src))
        lines = [ln.strip() for ln in unparsed.splitlines() if ln.strip()]
        return " ; ".join(lines)[:max_len]
    except Exception:
        exec_lines = [
            ln.split("#", 1)[0].strip()
            for ln in src.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        exec_lines = [ln for ln in exec_lines if ln]
        return " ; ".join(exec_lines)[:max_len]


def _build_synthetic_tool_outcome(
    scenario: ContingencyScenario,
    action_summary: str,
    active_actions: Sequence[Mapping[str, Any]],
    pre_tcp_xyz: Optional[Tuple[float, float, float]],
) -> str:
    """Construct realistic HexaShell-format simulated tool output for Turn `t-1` conditioned on `scenario` (#85/#86)."""
    gotos = [a for a in active_actions if a.get("fn") == "goto" and a.get("target_xyz")]
    grippers = [a for a in active_actions if a.get("fn") == "gripper"]
    target_pt = gotos[-1]["target_xyz"] if gotos else (list(pre_tcp_xyz) if pre_tcp_xyz is not None else None)
    pt_str = f"({target_pt[0]:.3f}, {target_pt[1]:.3f}, {target_pt[2]:.3f})" if target_pt else "(target pose)"
    last_grip = grippers[-1].get("grip_cmd") if grippers else (gotos[-1].get("grip_cmd") if gotos else None)

    lbl = scenario.scenario_label
    if lbl == "nominal_success":
        lines = [f"Move: at {pt_str}  ±2 mm 0°  (reached target cleanly)"]
        if last_grip == "close":
            lines.append("Grip: closed on workpiece (holding)")
        elif last_grip == "open":
            lines.append("Grip: opened cleanly")
        lines.append(f"[Simulated nominal completion of `{action_summary[:80]}` — emit ONLY the NEXT step.]")
        return "\n".join(lines)
    if lbl == "minor_misalignment":
        return (
            f"Move: at {pt_str}  ±15 mm  (completed with slight positional misalignment relative to target)\n"
            f"[Simulated outcome of `{action_summary[:80]}` — emit ONLY a fine corrective adjustment.]"
        )
    if lbl == "contact_failure_retry":
        if last_grip == "close":
            return (
                f"Move: at {pt_str}\n"
                "Grip: closed empty (not holding — target slipped or grasp missed)\n"
                f"[Simulated failure of `{action_summary[:80]}` — emit safe retract and retry.]"
            )
        return (
            f"Move: stopped slightly short of contact near {pt_str} (incomplete contact/grasp)\n"
            f"[Simulated failure of `{action_summary[:80]}` — emit safe retract and retry.]"
        )
    if lbl == "disturbance_relocalize":
        return (
            f"Move: at {pt_str}\n"
            "  note: unexpected workpiece shift/disturbance occurred during execution\n"
            f"[Simulated disturbance after `{action_summary[:80]}` — emit back-off and visual re-localization.]"
        )
    return (
        f"Move: at {pt_str}  ({scenario.title})\n"
        f"[Simulated outcome of `{action_summary[:80]}` — emit ONLY the NEXT corrective step.]"
    )


_RECOVERY_SCENARIO_LABELS = frozenset(
    {
        "contact_failure_retry",
        "minor_misalignment",
        "lateral_offset_neg",
        "lateral_offset_pos",
        "depth_offset_short",
        "depth_offset_overshoot",
    }
)

# #237/#239 v3.6: Scenarios that MUST NEVER release a held object (`holding=True`), regardless of travel distance!
# Only `nominal_success` or `minor_misalignment` (after moving >= 5cm from grasp pose) may open a held gripper.
_NO_RELEASE_WHILE_HOLDING_SCENARIOS = frozenset(
    {
        "contact_failure_retry",
        "disturbance_relocalize",
        "lateral_offset_neg",
        "lateral_offset_pos",
        "depth_offset_short",
        "depth_offset_overshoot",
    }
)


def _is_stale_replay_option(
    opt: ContingencyOption,
    *,
    active_code: str,
    active_actions: Sequence[Mapping[str, Any]],
    post_tcp_xyz: Optional[Tuple[float, float, float]] = None,
    arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
    holding: Optional[bool] = None,
    partial_move: bool = False,
) -> bool:
    """Hard anti-replay filter (#85/#86/#93): reject options that repeat Turn `t-1` instead of advancing,
    while allowing non-identical corrective retry/re-grasp recovery when live grasp actually missed (`holding is False`)."""
    norm_opt = _normalize_code_for_dedup(opt.code)
    norm_act = _normalize_code_for_dedup(active_code)
    if norm_act and norm_opt and norm_opt == norm_act:
        return True

    opt_acts = [a for a in (opt.extracted_actions or ()) if a.get("fn") != "look"]
    act_non_look = [a for a in (active_actions or ()) if a.get("fn") != "look"]
    # #99-3: Strip look() before holding==False recovery bypass so `look(); <identical executed action>` is ALWAYS rejected!
    if opt_acts and act_non_look and opt_acts == act_non_look:
        return True

    # #93 P1-3 / v3.8.1 (#577): When live post-motion state confirms a missed/empty grasp (`holding is False`)
    # OR a recoverable partial move (`partial_move=True`, e.g. Move short of target / BLOCKED),
    # permit non-identical corrective recovery / re-approach branches (exact replays are still rejected above!).
    if (holding is False or partial_move) and opt.scenario_label in _RECOVERY_SCENARIO_LABELS:
        return False

    if not opt_acts:
        return False
    act_list = list(active_actions or ())
    act_gotos = [a for a in act_list if a.get("fn") == "goto" and not a.get("has_by") and a.get("target_xyz")]
    act_grippers = [a for a in act_list if a.get("fn") == "gripper" and a.get("grip_cmd") is not None]
    opt_gotos = [a for a in opt_acts if a.get("fn") == "goto" and not a.get("has_by") and a.get("target_xyz")]
    opt_grippers = [a for a in opt_acts if a.get("fn") == "gripper" and a.get("grip_cmd") is not None]

    # 1. Duplicate first motion goto (even after leading `look()`): < 2.5cm from executed goto target with same grip
    first = opt_acts[0]
    if first.get("fn") == "goto" and not first.get("has_by") and first.get("target_xyz"):
        opt_xyz = (float(first["target_xyz"][0]), float(first["target_xyz"][1]), float(first["target_xyz"][2]))
        opt_grip = first.get("grip_cmd")
        opt_arm = first.get("arm")
        has_distinct_followup_goto = any(
            math.dist(
                opt_xyz,
                (float(g["target_xyz"][0]), float(g["target_xyz"][1]), float(g["target_xyz"][2])),
            ) >= 0.025
            for g in opt_gotos[1:]
        ) or any(a.get("fn") == "goto" and a.get("has_by") for a in opt_acts[1:])
        last_act_grip = act_grippers[-1].get("grip_cmd") if act_grippers else None
        has_new_gripper = any(g.get("grip_cmd") != last_act_grip for g in opt_grippers)
        for ag in act_gotos:
            if ag.get("arm") != opt_arm:
                continue
            ag_xyz = (float(ag["target_xyz"][0]), float(ag["target_xyz"][1]), float(ag["target_xyz"][2]))
            if math.dist(opt_xyz, ag_xyz) < 0.025 and opt_grip == ag.get("grip_cmd"):
                if not has_distinct_followup_goto and not has_new_gripper:
                    return True
        arm_post_tcp = (arms_tcp.get(opt_arm) if (arms_tcp and opt_arm) else None) or post_tcp_xyz
        if (
            arm_post_tcp is not None
            and len(opt_acts) == 1
            and opt_grip is None
            and math.dist(opt_xyz, arm_post_tcp) < 0.025
        ):
            return True

    # 1b. #237/#239 v3.6: Reject duplicate relative `by=` moves pointing in the same direction (e.g. +z lift right after +z lift)!
    if first.get("fn") == "goto" and isinstance(first.get("by_xyz"), (list, tuple)) and len(first["by_xyz"]) >= 3:
        try:
            o_vec = (float(first["by_xyz"][0]), float(first["by_xyz"][1]), float(first["by_xyz"][2]))
        except (TypeError, ValueError):
            o_vec = None
        if o_vec is not None and all(math.isfinite(v) for v in o_vec):
            o_norm = math.dist((0.0, 0.0, 0.0), o_vec)
            opt_grip = first.get("grip_cmd")
            opt_arm = first.get("arm")
            if o_norm > 1e-4:
                # Find the most recent same-arm goto in active Turn t-1; if it was also a relative `by=` move in the same direction -> replay!
                same_arm_act_gotos = [a for a in act_non_look if a.get("fn") == "goto" and a.get("arm") == opt_arm]
                if same_arm_act_gotos:
                    last_ag = same_arm_act_gotos[-1]
                    ag_by = last_ag.get("by_xyz")
                    if isinstance(ag_by, (list, tuple)) and len(ag_by) >= 3 and opt_grip == last_ag.get("grip_cmd"):
                        try:
                            a_vec = (float(ag_by[0]), float(ag_by[1]), float(ag_by[2]))
                        except (TypeError, ValueError):
                            a_vec = None
                        if a_vec is not None and all(math.isfinite(v) for v in a_vec):
                            a_norm = math.dist((0.0, 0.0, 0.0), a_vec)
                            if a_norm > 1e-4:
                                dot = a_vec[0] * o_vec[0] + a_vec[1] * o_vec[1] + a_vec[2] * o_vec[2]
                                cos_sim = dot / (a_norm * o_norm)
                                a_dom = max(range(3), key=lambda idx: abs(a_vec[idx]))
                                o_dom = max(range(3), key=lambda idx: abs(o_vec[idx]))
                                same_dom_axis_sign = (a_dom == o_dom) and (a_vec[a_dom] * o_vec[o_dom] > 0.0)
                                if dot > 0.0 and (cos_sim >= 0.70 or same_dom_axis_sign):
                                    return True

    # 2. Repeated gripper('close') / gripper('open') without an intervening same-arm move >= 4cm
    if act_grippers and opt_grippers:
        last_ag = act_grippers[-1]
        target_arm = last_ag.get("arm")
        moved_before_grip = False
        for a in opt_acts:
            if a.get("fn") == "goto" and a.get("arm") == target_arm:
                by_xyz = a.get("by_xyz")
                if isinstance(by_xyz, (list, tuple)) and len(by_xyz) >= 3:
                    if math.dist((0.0, 0.0, 0.0), (float(by_xyz[0]), float(by_xyz[1]), float(by_xyz[2]))) >= 0.04:
                        moved_before_grip = True
                elif a.get("target_xyz"):
                    g_xyz = (float(a["target_xyz"][0]), float(a["target_xyz"][1]), float(a["target_xyz"][2]))
                    ref_pt = (arms_tcp.get(target_arm) if (arms_tcp and target_arm) else None) or post_tcp_xyz
                    if ref_pt is None:
                        same_arm_gotos = [ag for ag in act_gotos if ag.get("arm") == target_arm]
                        if same_arm_gotos:
                            t = same_arm_gotos[-1]["target_xyz"]
                            ref_pt = (float(t[0]), float(t[1]), float(t[2]))
                    if ref_pt is not None and math.dist(g_xyz, ref_pt) >= 0.04:
                        moved_before_grip = True
            elif a.get("fn") == "gripper" and a.get("grip_cmd") is not None and a.get("arm") == target_arm:
                if not moved_before_grip and a.get("grip_cmd") == last_ag.get("grip_cmd"):
                    return True
                break
    return False


def _violates_holding_safety(
    opt: ContingencyOption,
    *,
    holding: Optional[bool],
    post_tcp_xyz: Optional[Tuple[float, float, float]] = None,
    arms_holding: Optional[Mapping[str, bool]] = None,
    arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
) -> bool:
    """Hard per-arm gripper-holding safety gate (#85/#86/#93 P1-1/P1-2):
    - Dual-arm isolated: tracks per-arm holding & displacement (`arms_holding`/`arms_tcp`).
    - Updates current arm pose on every `goto` so `goto(far); goto(near); gripper('open')` resets `moved_away=False`.
    - Fails closed on tiny `by=[0,0,0.001]` or unknown TCP (`post_tcp_xyz is None` unless `by_xyz` norm >= 5cm)."""
    has_dual = isinstance(arms_holding, Mapping) and len(arms_holding) > 0
    if has_dual:
        if not any(bool(v) for v in arms_holding.values()):
            return False
    elif holding is not True:
        return False

    opt_acts = list(opt.extracted_actions or ())
    if not opt_acts:
        return False

    def _is_arm_held(arm_k: Optional[str]) -> bool:
        if has_dual:
            if arm_k in ("left", "right"):
                return bool(arms_holding.get(arm_k, False))
            # Unspecified arm on dual-arm robot when any arm is holding -> fail closed
            return any(bool(v) for v in arms_holding.values())
        return holding is True

    def _init_origin(arm_k: str) -> Optional[Tuple[float, float, float]]:
        if isinstance(arms_tcp, Mapping) and arm_k in arms_tcp:
            return arms_tcp[arm_k]
        if not has_dual:
            return post_tcp_xyz
        return None

    arm_origin: Dict[str, Optional[Tuple[float, float, float]]] = {}
    arm_cur: Dict[str, Optional[Tuple[float, float, float]]] = {}
    arm_rel_disp: Dict[str, Optional[Tuple[float, float, float]]] = {}
    arm_moved_away: Dict[str, bool] = {}

    for a in opt_acts:
        fn = a.get("fn")
        arm_raw = a.get("arm")
        arm_k = arm_raw if arm_raw in ("left", "right") else "__default__"
        if arm_k not in arm_origin:
            orig = _init_origin(arm_k)
            arm_origin[arm_k] = orig
            arm_cur[arm_k] = orig
            arm_rel_disp[arm_k] = (0.0, 0.0, 0.0)
            arm_moved_away[arm_k] = False

        if fn == "goto":
            # `goto(..., grip='open')` opens fingers during/at the move, dropping a held workpiece!
            if a.get("grip_cmd") == "open" and _is_arm_held(arm_raw):
                return True
            by_xyz = a.get("by_xyz")
            if isinstance(by_xyz, (list, tuple)) and len(by_xyz) >= 3:
                dx, dy, dz = float(by_xyz[0]), float(by_xyz[1]), float(by_xyz[2])
                if arm_cur[arm_k] is not None and arm_origin[arm_k] is not None:
                    cur = arm_cur[arm_k]
                    new_p = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                    arm_cur[arm_k] = new_p
                    arm_moved_away[arm_k] = math.dist(new_p, arm_origin[arm_k]) >= 0.05
                elif arm_rel_disp[arm_k] is not None:
                    # #99-1: Track cumulative relative displacement when origin is unknown so cancelling by= moves veto!
                    rd = arm_rel_disp[arm_k]
                    new_rd = (rd[0] + dx, rd[1] + dy, rd[2] + dz)
                    arm_rel_disp[arm_k] = new_rd
                    arm_moved_away[arm_k] = math.dist((0.0, 0.0, 0.0), new_rd) >= 0.05
                else:
                    arm_moved_away[arm_k] = False
            elif a.get("has_by"):
                # #99-2: Unparseable dynamic `by=...` invalidates tracked pose -> fail closed!
                arm_cur[arm_k] = None
                arm_rel_disp[arm_k] = None
                arm_moved_away[arm_k] = False
            elif a.get("target_xyz"):
                g_xyz = (float(a["target_xyz"][0]), float(a["target_xyz"][1]), float(a["target_xyz"][2]))
                arm_cur[arm_k] = g_xyz
                if arm_origin[arm_k] is not None:
                    arm_moved_away[arm_k] = math.dist(g_xyz, arm_origin[arm_k]) >= 0.05
                else:
                    # Unknown grasp origin -> absolute goto cannot prove >=5cm from origin; clear relative accumulator too!
                    arm_rel_disp[arm_k] = None
                    arm_moved_away[arm_k] = False
            else:
                arm_cur[arm_k] = None
                arm_rel_disp[arm_k] = None
                arm_moved_away[arm_k] = False
        elif fn == "gripper" and a.get("grip_cmd") == "open":
            if _is_arm_held(arm_raw):
                # #237/#239 v3.6: Never let retry/offset/disturbance recovery branches open a held gripper,
                # even after flying >= 5cm away (prevents false-alarm retry drops!).
                if opt.scenario_label in _NO_RELEASE_WHILE_HOLDING_SCENARIOS:
                    return True
                if not arm_moved_away.get(arm_k, False):
                    return True
    return False


def _is_holding_retry_suppressed(
    opt: ContingencyOption,
    *,
    holding: Optional[bool],
    arms_holding: Optional[Mapping[str, bool]] = None,
) -> bool:
    """v3.7.2 (#390/#391): Suppress `contact_failure_retry` (`opt_C`) when live post-motion state confirms
    the active arm is already `holding=True` (prevents false-alarm retract/retry loops while holding!)."""
    if opt.scenario_label != "contact_failure_retry":
        return False
    has_dual = isinstance(arms_holding, Mapping) and len(arms_holding) > 0
    if has_dual:
        touched: set[str] = set()
        if opt.arm in ("left", "right"):
            touched.add(str(opt.arm))
        for a in (opt.extracted_actions or ()):
            if a.get("fn") == "look":
                continue
            arm_v = a.get("arm")
            if arm_v in ("left", "right"):
                touched.add(str(arm_v))
        if touched:
            return any(bool(arms_holding.get(a, False)) for a in touched)
        return any(bool(v) for v in arms_holding.values())
    return holding is True


_INVALID_GOTO_KWARGS = frozenset({"gripper", "open", "close"})
_PERC_DISCOVERY_CALL_NAMES = frozenset({"find", "measure", "to_world", "segment", "detect"})


def _collect_target_names(target: ast.AST) -> List[str]:
    names: List[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_collect_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.extend(_collect_target_names(target.value))
    return names


def _is_partial_gripper_float(val: Any) -> bool:
    return isinstance(val, float) and math.isfinite(val) and 0.0 < val < 1.0


def _has_invalid_robot_api_usage(code: str) -> Optional[str]:
    """Best-effort zero-cost static AST pre-filter (not a complete Python type checker) rejecting known
    invalid HexaShell robot API calls in MC branches (v3.8).

    Catches:
    1) `goto(..., gripper=...)` / `open=` / `close=` (including `**{'gripper': ...}` dict literal unpack).
    2) Chained `goto(...).holding` AND `<var>.holding` for variables or aliases bound to `goto(...)`
       (handling `Assign`, `AnnAssign`, tuple/list/starred unpacking, `if/else`/`for`/`while`/`try` merges,
       and `for`/`with` target shadowing).
    3) Partial numeric `gripper(0.4)` / `gripper(open=0.4)` instead of `'close'` / `'open'`.
    """
    src = str(code or "").strip()
    if not src:
        return None
    try:
        tree = ast.parse(src)
    except (SyntaxError, RecursionError, OverflowError):
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "holding":
            if isinstance(node.value, ast.Call) and _call_func_name(node.value) == "goto":
                return "invalid_move_attr:goto().holding"
        if not isinstance(node, ast.Call):
            continue
        fn = _call_func_name(node)
        if fn == "goto":
            for kw in node.keywords:
                if kw.arg in _INVALID_GOTO_KWARGS:
                    return f"invalid_goto_kwarg:{kw.arg}"
                if kw.arg is None and isinstance(kw.value, ast.Dict):
                    for dk in kw.value.keys:
                        if isinstance(dk, ast.Constant) and isinstance(dk.value, str) and dk.value in _INVALID_GOTO_KWARGS:
                            return f"invalid_goto_kwarg:{dk.value}"
        elif fn == "gripper":
            if node.args and isinstance(node.args[0], ast.Constant) and _is_partial_gripper_float(node.args[0].value):
                return f"invalid_partial_gripper_arg:{node.args[0].value}"
            for kw in node.keywords:
                if kw.arg == "open" and isinstance(kw.value, ast.Constant) and _is_partial_gripper_float(kw.value.value):
                    return f"invalid_partial_gripper_arg:{kw.value.value}"

    def _rhs_is_move(rhs: Optional[ast.AST], cur_move_vars: set[str]) -> bool:
        if rhs is None:
            return False
        if isinstance(rhs, ast.Call) and _call_func_name(rhs) == "goto":
            return True
        if isinstance(rhs, ast.Name) and rhs.id in cur_move_vars:
            return True
        return False

    def _check_nodes(nodes: Sequence[ast.AST], cur_move_vars: set[str]) -> Optional[str]:
        if not cur_move_vars:
            return None
        for rn in nodes:
            for sub in ast.walk(rn):
                if (
                    isinstance(sub, ast.Attribute)
                    and sub.attr == "holding"
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id in cur_move_vars
                ):
                    return f"invalid_move_attr:{sub.value.id}.holding"
        return None

    def _bind_target(target: ast.AST, rhs: Optional[ast.AST], src_mv: set[str], dst_mv: set[str]) -> None:
        if isinstance(target, ast.Name):
            if _rhs_is_move(rhs, src_mv):
                dst_mv.add(target.id)
            else:
                dst_mv.discard(target.id)
            return
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(rhs, (ast.Tuple, ast.List)):
            rhs_has_star = any(isinstance(e, ast.Starred) for e in rhs.elts)
            if not rhs_has_star:
                star_idxs = [i for i, e in enumerate(target.elts) if isinstance(e, ast.Starred)]
                if not star_idxs and len(target.elts) == len(rhs.elts):
                    for t_elt, r_elt in zip(target.elts, rhs.elts):
                        _bind_target(t_elt, r_elt, src_mv, dst_mv)
                    return
                if len(star_idxs) == 1 and len(rhs.elts) >= len(target.elts) - 1:
                    s = star_idxs[0]
                    n_suf = len(target.elts) - s - 1
                    for t_elt, r_elt in zip(target.elts[:s], rhs.elts[:s]):
                        _bind_target(t_elt, r_elt, src_mv, dst_mv)
                    star_node = target.elts[s]
                    if isinstance(star_node, ast.Starred):
                        mid_list = ast.List(elts=list(rhs.elts[s : len(rhs.elts) - n_suf]), ctx=ast.Load())
                        _bind_target(star_node.value, mid_list, src_mv, dst_mv)
                    if n_suf > 0:
                        for t_elt, r_elt in zip(target.elts[s + 1 :], rhs.elts[len(rhs.elts) - n_suf :]):
                            _bind_target(t_elt, r_elt, src_mv, dst_mv)
                    return
            else:
                for nm in _collect_target_names(target):
                    dst_mv.discard(nm)
                t_first = next((i for i, e in enumerate(target.elts) if isinstance(e, ast.Starred)), len(target.elts))
                r_first = next((i for i, e in enumerate(rhs.elts) if isinstance(e, ast.Starred)), len(rhs.elts))
                pre_n = min(t_first, r_first)
                for i in range(pre_n):
                    _bind_target(target.elts[i], rhs.elts[i], src_mv, dst_mv)
                t_last = max((i for i, e in enumerate(target.elts) if isinstance(e, ast.Starred)), default=-1)
                r_last = max((i for i, e in enumerate(rhs.elts) if isinstance(e, ast.Starred)), default=-1)
                suf_n = min(
                    len(target.elts) - 1 - t_last,
                    len(rhs.elts) - 1 - r_last,
                    len(target.elts) - pre_n,
                )
                for j in range(suf_n):
                    _bind_target(
                        target.elts[len(target.elts) - suf_n + j],
                        rhs.elts[len(rhs.elts) - suf_n + j],
                        src_mv,
                        dst_mv,
                    )
                return
        for nm in _collect_target_names(target):
            dst_mv.discard(nm)

    def _walk_stmts(stmts: Sequence[ast.stmt], cur_move_vars: set[str]) -> Tuple[Optional[str], set[str]]:
        mv = set(cur_move_vars)
        for stmt in stmts:
            rhs_nodes: List[ast.AST] = []
            if isinstance(stmt, ast.Assign):
                rhs_nodes.append(stmt.value)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    rhs_nodes.append(stmt.value)
            elif isinstance(stmt, ast.If):
                rhs_nodes.append(stmt.test)
            elif isinstance(stmt, ast.For):
                rhs_nodes.append(stmt.iter)
            elif isinstance(stmt, ast.While):
                rhs_nodes.append(stmt.test)
            elif isinstance(stmt, ast.With):
                rhs_nodes.extend(item.context_expr for item in stmt.items)
            elif isinstance(stmt, ast.Try):
                pass
            else:
                rhs_nodes.append(stmt)

            err = _check_nodes(rhs_nodes, mv)
            if err:
                return err, mv

            if isinstance(stmt, ast.Assign):
                prev_mv = set(mv)
                for tgt in stmt.targets:
                    _bind_target(tgt, stmt.value, prev_mv, mv)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    _bind_target(stmt.target, stmt.value, set(mv), mv)
            elif isinstance(stmt, ast.If):
                err_b, mv_b = _walk_stmts(stmt.body, mv)
                if err_b:
                    return err_b, mv_b
                err_e, mv_e = _walk_stmts(stmt.orelse, mv)
                if err_e:
                    return err_e, mv_e
                mv = mv_b | mv_e
            elif isinstance(stmt, ast.For):
                loop_mv = set(mv)
                for nm in _collect_target_names(stmt.target):
                    loop_mv.discard(nm)
                err_b, mv_b = _walk_stmts(stmt.body, loop_mv)
                if err_b:
                    return err_b, mv_b
                err_e, mv_e = _walk_stmts(stmt.orelse, mv | mv_b)
                if err_e:
                    return err_e, mv_e
                mv = mv_b | mv_e
            elif isinstance(stmt, ast.While):
                err_b, mv_b = _walk_stmts(stmt.body, mv)
                if err_b:
                    return err_b, mv_b
                err_e, mv_e = _walk_stmts(stmt.orelse, mv | mv_b)
                if err_e:
                    return err_e, mv_e
                mv = mv_b | mv_e
            elif isinstance(stmt, ast.With):
                with_mv = set(mv)
                for item in stmt.items:
                    if item.optional_vars is not None:
                        for nm in _collect_target_names(item.optional_vars):
                            with_mv.discard(nm)
                err_b, mv_b = _walk_stmts(stmt.body, with_mv)
                if err_b:
                    return err_b, mv_b
                mv = mv_b
            elif isinstance(stmt, ast.Try):
                err_b, mv_b = _walk_stmts(stmt.body, mv)
                if err_b:
                    return err_b, mv_b
                merged = set(mv_b)
                for h in stmt.handlers:
                    h_mv = set(mv)
                    if h.name:
                        h_mv.discard(h.name)
                    err_h, mv_h = _walk_stmts(h.body, h_mv)
                    if err_h:
                        return err_h, mv_h
                    merged |= mv_h
                err_o, mv_o = _walk_stmts(stmt.orelse, mv_b)
                if err_o:
                    return err_o, mv_o
                merged |= mv_o
                err_f, mv_f = _walk_stmts(stmt.finalbody, merged)
                if err_f:
                    return err_f, mv_f
                mv = mv_f
        return None, mv

    err_top, _ = _walk_stmts(tree.body, set())
    return err_top


def _is_early_launch_safe_action_cell(code: str) -> bool:
    """Return True if `code` is a direct motion action cell with no perception-discovery calls that would invalidate MC."""
    src = str(code or "").strip()
    if not src:
        return False
    try:
        tree = ast.parse(src)
    except (SyntaxError, RecursionError, OverflowError):
        return False
    has_real_motion = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = _call_func_name(node)
        if fn in _PERC_DISCOVERY_CALL_NAMES:
            return False
        if fn in ("goto", "gripper", "both"):
            if fn == "goto" and any(
                kw.arg == "dry_run" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            ):
                continue
            has_real_motion = True
    return has_real_motion


def _models_url_from_chat_url(chat_url: str) -> str:
    u = str(chat_url or "").strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u[: -len("/chat/completions")] + "/models"
    if u.endswith("/v1"):
        return u + "/models"
    return u + "/v1/models"


def _resolve_mc_endpoints(default_endpoints: Sequence[str]) -> Tuple[List[str], bool]:
    """Resolve optional `V3_MC_API_BASES` dedicated MC endpoints (falling back to `default_endpoints`)."""
    raw = os.environ.get("V3_MC_API_BASES", "").strip()
    if raw:
        mc_eps: List[str] = []
        for tok in re.split(r"[\s,;]+", raw):
            u = _normalize_chat_url(tok)
            if u and u not in mc_eps:
                mc_eps.append(u)
        if mc_eps:
            norm_defaults = {_normalize_chat_url(u) for u in default_endpoints if _normalize_chat_url(u)}
            return mc_eps, set(mc_eps).isdisjoint(norm_defaults)
    return list(default_endpoints), False


def _is_contact_or_descent_motion(
    active_actions: Sequence[Mapping[str, Any]],
    ctx: ComplexityContext,
) -> bool:
    """Strictly task-agnostic generic API check for whether Turn t-1 executed a contact/grasp or downward approach.

    Used by v3.6.1 (#255/#259) to gate `opt_C` (`contact_failure_retry`): NEVER spawn contact-failure retry
    on open-gripper horizontal transit, lift, or release moves!
    """
    has_open_only = False
    for a in active_actions:
        fn = a.get("fn")
        if fn == "gripper":
            gcmd = a.get("grip_cmd")
            if gcmd == "close":
                return True
            if gcmd == "open":
                has_open_only = True
        elif fn == "goto":
            if a.get("grip_cmd") == "close":
                return True
            by_xyz = a.get("by_xyz")
            if isinstance(by_xyz, (list, tuple)) and len(by_xyz) >= 3:
                try:
                    bz = float(by_xyz[2])
                    if math.isfinite(bz) and bz <= -0.015:
                        return True
                except (TypeError, ValueError, OverflowError):
                    pass
    try:
        dz = float(ctx.delta_z_m)
        if math.isfinite(dz) and dz <= -0.015:
            return True
    except (TypeError, ValueError, OverflowError):
        pass
    if str(ctx.op_name or "").strip().lower() == "gripper" and not has_open_only and not active_actions:
        return True
    return False


class ContingencyPreparer:
    """Parallel speculative contingency S2 generator + fast S1 multiple-choice coordinator.

    Thread-safety contract:
    - Main thread calls `update_context`, `start_wave`, `stop_wave`, `invalidate_wave`,
      `record_motion_outcome`, and `select_or_fallback`.
    - Background thread NEVER calls any simulator API and NEVER mutates live REPL state;
      it only executes concurrent HTTP SSE streams to S2 endpoints using immutable
      `LatestObsSlot` + `ReadOnlyReplSnapshot`.
    """

    def __init__(
        self,
        *,
        endpoints: Sequence[str],
        api_key: str,
        body_builder: Callable[[List[Dict[str, Any]], List[Dict[str, Any]], str], Dict[str, Any]],
        pieces_factory: Callable[[], Any],
        run_coro_fn: Callable[[Any], Any],
        decision2_client: Any = None,
        admission: Optional[LoadAdmissionController] = None,
        mc_mode: Optional[str] = None,
        fixed_b: Optional[int] = None,
        min_b: Optional[int] = None,
        max_b: Optional[int] = None,
        drain_s: Optional[float] = None,
        grace_s: Optional[float] = None,
        min_ready: Optional[int] = None,
        max_option_age_s: Optional[float] = None,
        min_prob: Optional[float] = None,
        non_nominal_min_prob: Optional[float] = None,
        min_margin: Optional[float] = None,
        non_nominal_min_margin: Optional[float] = None,
        replan_veto_prob: Optional[float] = None,
        s1_timeout_s: Optional[float] = None,
        branch_reasoning_effort: Optional[str] = None,
        nominal_effort: Optional[str] = None,
        branch_max_tokens: Optional[int] = None,
        fast_budget: Optional[bool] = None,
        disable_thinking: Optional[bool] = None,
        max_consec_hits: Optional[int] = None,
        mc_model: Optional[str] = None,
        stream: bool = True,
        ca_file: Optional[str] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._endpoints, self._dedicated_mc_endpoints = _resolve_mc_endpoints(endpoints)
        raw_mc_key = os.environ.get("V3_MC_API_KEY", "").strip()
        # #472 P0-01: Dedicated MC endpoints NEVER inherit the main provider's `api_key`!
        if self._dedicated_mc_endpoints:
            self._api_key = raw_mc_key if raw_mc_key else "EMPTY"
        else:
            self._api_key = raw_mc_key if raw_mc_key else api_key
        # v3.8 (#469): Support dedicated fast MC model (`V3_MC_MODEL`, e.g. `qwen3.5-9b` or `auto` via `/v1/models`).
        self._mc_model: str = str(mc_model if mc_model is not None else _env_str("V3_MC_MODEL", "")).strip()
        self._mc_model_cache: Dict[str, str] = {}
        self._mc_model_fail_until: Dict[str, float] = {}
        self._body_builder = body_builder
        self._pieces_factory = pieces_factory
        self._run_coro_fn = run_coro_fn
        self._decision2_client = decision2_client
        self._admission = admission
        self._stream = bool(stream)
        self._ca_file = ca_file
        self._async_transport = async_transport

        raw_mode = mc_mode if mc_mode is not None else _env_str("RTC_MC_MODE", "off")
        eff_mode = str(raw_mode or "off").strip().lower()
        if eff_mode not in ("adaptive", "fixed", "off"):
            eff_mode = "adaptive"
        self._mc_mode = eff_mode
        max_scenarios = len(CONTINGENCY_SCENARIOS)
        self._fixed_b = max(1, min(max_scenarios, int(fixed_b if fixed_b is not None else _env_int("RTC_MC_FIXED_B", 4, minimum=1))))
        self._min_b = max(1, min(max_scenarios, int(min_b if min_b is not None else _env_int("RTC_MC_MIN_B", 2, minimum=1))))
        # #255/#259 v3.6.1: Lean high-completion default max_b=3 (RTC_MC_MAX_BRANCHES / RTC_MC_MAX_B overridable).
        raw_max_b_env = os.environ.get("RTC_MC_MAX_BRANCHES", "").strip() or os.environ.get("RTC_MC_MAX_B", "").strip()
        if max_b is not None:
            eff_max_b = int(max_b)
        elif raw_max_b_env:
            try:
                eff_max_b = int(raw_max_b_env)
            except ValueError:
                eff_max_b = 3
        else:
            eff_max_b = 3
        self._max_b = max(self._min_b, min(max_scenarios, eff_max_b))
        self._drain_s = max(0.0, float(drain_s if drain_s is not None else _env_float("RTC_MC_DRAIN_S", 3.5, minimum=0.0)))
        self._grace_s = max(0.0, float(grace_s if grace_s is not None else _env_float("RTC_MC_GRACE_S", 0.50, minimum=0.0)))
        self._min_ready = max(1, int(min_ready if min_ready is not None else _env_int("RTC_MC_MIN_READY", 2, minimum=1)))
        self._max_option_age_s = max(
            0.5, float(max_option_age_s if max_option_age_s is not None else _env_float("RTC_MC_MAX_AGE_S", 15.0, minimum=0.5))
        )
        # #281/#282 v3.6.2 calibrated S1 hit gate: nominal opt_A (0.60/0.22) vs non-nominal opt_B/C/D (0.65/0.28)!
        self._min_prob = max(0.0, min(1.0, float(min_prob if min_prob is not None else _env_float("RTC_MC_MIN_PROB", 0.60, minimum=0.0))))
        self._non_nominal_min_prob = max(
            0.0,
            min(
                1.0,
                float(
                    non_nominal_min_prob
                    if non_nominal_min_prob is not None
                    else _env_float("RTC_MC_NON_NOMINAL_MIN_PROB", 0.65, minimum=0.0)
                ),
            ),
        )
        self._min_margin = max(0.0, min(1.0, float(min_margin if min_margin is not None else _env_float("RTC_MC_MIN_MARGIN", 0.22, minimum=0.0))))
        self._non_nominal_min_margin = max(
            0.0,
            min(
                1.0,
                float(
                    non_nominal_min_margin
                    if non_nominal_min_margin is not None
                    else _env_float("RTC_MC_NON_NOMINAL_MIN_MARGIN", 0.28, minimum=0.0)
                ),
            ),
        )
        self._replan_veto_prob = max(
            0.0, min(1.0, float(replan_veto_prob if replan_veto_prob is not None else _env_float("RTC_MC_REPLAN_VETO_PROB", 0.45, minimum=0.0)))
        )
        self._s1_timeout_s = max(0.5, float(s1_timeout_s if s1_timeout_s is not None else _env_float("RTC_MC_S1_TIMEOUT_S", 7.0, minimum=0.5)))
        # v3.7 (#341): Fast-Arrival Concise MC Budget (`RTC_MC_FAST_BUDGET=1`, default True):
        # MC branches run with `low` effort + `max_tokens=640` (concise continuation reusing already-measured REPL vars)
        # so MC branches finish in ~1.2-2.2s instead of 6-8s while main live K=3 DeepBoK stays at full medium/4096!
        # Setting `RTC_MC_FAST_BUDGET=0` preserves legacy Multi-Effort Swarm (`mixed` / `2048` anti-truncation floor).
        self._fast_budget: bool = bool(fast_budget) if fast_budget is not None else _env_bool("RTC_MC_FAST_BUDGET", True)
        default_eff = "low" if self._fast_budget else "mixed"
        if branch_reasoning_effort is not None:
            raw_eff = branch_reasoning_effort
        elif os.environ.get("RTC_MC_BRANCH_EFFORT", "").strip():
            raw_eff = _env_str("RTC_MC_BRANCH_EFFORT", default_eff)
        else:
            raw_eff = default_eff
        eff_str = str(raw_eff or default_eff).strip().lower()
        self._branch_reasoning_effort = eff_str if eff_str in ("mixed", "low", "medium", "xhigh", "inherit") else default_eff
        raw_nom_eff = nominal_effort if nominal_effort is not None else _env_str("RTC_MC_NOMINAL_EFFORT", "medium")
        nom_str = str(raw_nom_eff or "medium").strip().lower()
        self._nominal_effort = nom_str if nom_str in ("low", "medium", "xhigh") else "medium"
        default_mt = 640 if self._fast_budget else 2048
        if branch_max_tokens is not None:
            raw_mt = int(branch_max_tokens)
        elif os.environ.get("RTC_MC_MAX_TOKENS", "").strip():
            raw_mt = _env_int("RTC_MC_MAX_TOKENS", default_mt, minimum=0)
        elif os.environ.get("RTC_MC_BRANCH_MAX_TOKENS", "").strip():
            raw_mt = _env_int("RTC_MC_BRANCH_MAX_TOKENS", default_mt, minimum=0)
        else:
            raw_mt = default_mt
        mt_floor = 256 if self._fast_budget else 2048
        self._branch_max_tokens = 0 if raw_mt == 0 else max(mt_floor, raw_mt)
        # v3.7.1 (#362): Opt-in no-think MC branches (`RTC_MC_DISABLE_THINKING`, default 0 -> zero change to v3.7).
        # Applies ONLY to MC contingency branch requests (never touches live K=3/K=5 DeepBoK!).
        self._disable_thinking: bool = (
            bool(disable_thinking)
            if disable_thinking is not None
            else _env_bool("RTC_MC_DISABLE_THINKING", False)
        )
        # v3.7.2 (#390/#391): Cap consecutive MC hits without an intervening live S2 grounding turn (`0` = unlimited).
        self._max_consec_hits: int = (
            max(0, int(max_consec_hits))
            if max_consec_hits is not None
            else _env_int("RTC_MC_MAX_CONSEC_HITS", 1, minimum=0)
        )
        self._consec_mc_hits: int = 0
        self._last_consec_cap_turn_seq: int = -1

        # Conversation & execution context state
        self._ctx_lock = threading.Lock()
        self._conv_wire: Tuple[Dict[str, Any], ...] = ()
        self._tools: Tuple[Dict[str, Any], ...] = ()
        self._task_description: str = ""
        self._current_turn_seq: int = 0
        self._active_reply_code: str = ""
        self._prev_primary_rgb: Any = None
        self._ep_cursor: int = 0

        # Instability / complexity tracking (strictly task-agnostic)
        self._recent_retries: int = 0
        self._recent_early_stops: int = 0
        self._recent_ik_rejects: int = 0
        self._recent_mc_replans: int = 0
        self._last_s2_latency_ema_s: float = 5.0

        # Wave & background thread state
        self._wave_lock = threading.Lock()
        self._wave_cond = threading.Condition(self._wave_lock)
        self._wave_seq: int = 0
        self._active_wave: Optional[ContingencyWave] = None
        self._bg_thread: Optional[threading.Thread] = None
        self._bg_hard_stop_evt: Optional[threading.Event] = None
        self._draining_threads: List[Tuple[threading.Thread, threading.Event]] = []

        # Telemetry (100% compatible with ops/v3/summarize.py & required mc_* keys)
        self._tel_lock = threading.Lock()
        self._mc_rounds: int = 0
        self._mc_hits: int = 0
        self._mc_replans: int = 0
        self._mc_explicit_replans: int = 0
        self._mc_low_conf_fallbacks: int = 0
        self._mc_hit_conf_sum: float = 0.0
        self._mc_waves_started: int = 0
        self._mc_branches_spawned: int = 0
        self._mc_options_ready: int = 0
        self._mc_options_with_trigger: int = 0
        self._mc_ik_rejected: int = 0
        self._mc_api_rejected: int = 0
        self._mc_dedup_dropped: int = 0
        self._mc_spatial_dedup_dropped: int = 0
        self._mc_replay_rejected: int = 0
        self._mc_holding_vetoed: int = 0
        self._mc_holding_retry_suppressed: int = 0
        self._mc_consec_cap_skipped: int = 0
        self._mc_partial_move_kept: int = 0
        self._mc_s1_errors: int = 0
        self._mc_s1_latency_sum_ms: float = 0.0
        self._mc_s1_calls: int = 0
        self._mc_branch_latencies_ms: List[float] = []
        self._mc_wall_saved_s: float = 0.0
        self._mc_prompt_tokens: int = 0
        self._mc_completion_tokens: int = 0
        self._mc_branch_hist: Dict[str, int] = {s.scenario_label: 0 for s in CONTINGENCY_SCENARIOS}
        self._mc_samples: List[Dict[str, Any]] = []
        self._last_overlay_meta: Dict[str, Any] = {}

    @property
    def enabled(self) -> bool:
        return self._mc_mode != "off"

    @property
    def mc_mode(self) -> str:
        return self._mc_mode

    def has_active_wave(self, turn_seq: Optional[int] = None) -> bool:
        """Return True if a live or ready contingency wave already exists for the current turn (cell-level lifecycle)."""
        if not self.enabled:
            return False
        with self._ctx_lock:
            req_tseq = self._current_turn_seq if turn_seq is None else int(turn_seq)
        with self._wave_cond:
            w = self._active_wave
            if w is None or w.turn_seq != req_tseq:
                return False
            return (w.active_inflight > 0) or bool(w.options)

    def confirm_motion_started(self, turn_seq: Optional[int] = None) -> bool:
        """Atomically check for a live/ready wave on the current turn and confirm physical motion started (#472 P1-02)."""
        if not self.enabled:
            return False
        with self._ctx_lock:
            req_tseq = self._current_turn_seq if turn_seq is None else int(turn_seq)
        with self._wave_cond:
            w = self._active_wave
            if w is None or w.turn_seq != req_tseq:
                return False
            if not ((w.active_inflight > 0) or bool(w.options)):
                return False
            w.motion_confirmed = True
            return True

    def mark_partial_move(self, turn_seq: Optional[int] = None) -> bool:
        """Mark the active confirmed wave on the current turn as kept after a recoverable partial move (v3.8.1)."""
        if not self.enabled:
            return False
        with self._ctx_lock:
            req_tseq = self._current_turn_seq if turn_seq is None else int(turn_seq)
        with self._wave_cond:
            w = self._active_wave
            if w is None or w.turn_seq != req_tseq or not w.motion_confirmed:
                return False
            if not ((w.active_inflight > 0) or bool(w.options)):
                return False
            w.partial_move_occurred = True
            return True

    def has_partial_move_wave(self, turn_seq: Optional[int] = None) -> bool:
        """Return True if the active confirmed wave on `turn_seq` was kept after a recoverable partial move (v3.8.1)."""
        if not self.enabled:
            return False
        with self._ctx_lock:
            req_tseq = self._current_turn_seq if turn_seq is None else int(turn_seq)
        with self._wave_cond:
            w = self._active_wave
            return bool(w is not None and w.turn_seq == req_tseq and w.motion_confirmed and w.partial_move_occurred)

    def update_context(
        self,
        conv_wire: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        task_description: str = "",
        turn_seq: Optional[int] = None,
        active_reply_code: Optional[str] = None,
        s2_latency_s: Optional[float] = None,
    ) -> None:
        """Update KV-prefix wire history & currently executing assistant cell code from `gateway.ask()`."""
        cw = tuple(dict(m) for m in conv_wire)
        tl = tuple(dict(t) for t in tools)
        turn_advanced = False
        with self._ctx_lock:
            if turn_seq is not None:
                ti = int(turn_seq)
                if ti != self._current_turn_seq:
                    turn_advanced = True
                    self._current_turn_seq = ti
            self._conv_wire = cw
            self._tools = tl
            if task_description:
                self._task_description = str(task_description)
            if active_reply_code is not None:
                self._active_reply_code = str(active_reply_code)
            if s2_latency_s is not None and math.isfinite(float(s2_latency_s)) and float(s2_latency_s) > 0.05:
                v = float(s2_latency_s)
                self._last_s2_latency_ema_s = 0.65 * self._last_s2_latency_ema_s + 0.35 * v
        if turn_advanced:
            self.invalidate_wave()

    def set_active_reply_code(self, code: str) -> None:
        with self._ctx_lock:
            self._active_reply_code = str(code or "")

    def reset_consec_hits(self) -> None:
        """Reset consecutive MC-hit counter after a live S2 grounding turn (v3.7.2)."""
        with self._ctx_lock:
            self._consec_mc_hits = 0
            self._last_consec_cap_turn_seq = -1

    def record_motion_outcome(
        self,
        *,
        success: bool = True,
        early_stopped: bool = False,
    ) -> None:
        with self._ctx_lock:
            if not success:
                self._recent_retries = min(4, self._recent_retries + 1)
            else:
                self._recent_retries = max(0, self._recent_retries - 1)
            if early_stopped:
                self._recent_early_stops = min(4, self._recent_early_stops + 1)
            else:
                self._recent_early_stops = max(0, self._recent_early_stops - 1)
            if success and not early_stopped:
                self._recent_ik_rejects = max(0, self._recent_ik_rejects - 1)

    def record_ik_reject(self, count: int = 1) -> None:
        """Record IK rejections without altering retry/early-stop counters (F20)."""
        if count <= 0:
            return
        with self._ctx_lock:
            self._recent_ik_rejects = min(4, self._recent_ik_rejects + int(count))

    def build_complexity_context(
        self,
        *,
        op_name: str,
        move_dist_m: float = 0.0,
        delta_z_m: float = 0.0,
        has_grip_arg: bool = False,
        cell_motion_count: int = 1,
        is_dual_arm: bool = False,
        primary_rgb: Any = None,
    ) -> ComplexityContext:
        with self._ctx_lock:
            prev_rgb = self._prev_primary_rgb
            if primary_rgb is not None:
                self._prev_primary_rgb = primary_rgb
            turn_idx = self._current_turn_seq
            r_ret = self._recent_retries
            r_es = self._recent_early_stops
            r_ik = self._recent_ik_rejects
            r_rep = self._recent_mc_replans
        vis_change = compute_rgb_change_score(prev_rgb, primary_rgb) if (prev_rgb is not None and primary_rgb is not None) else 0.0
        vis_comp = compute_rgb_complexity_score(primary_rgb) if primary_rgb is not None else 0.0
        return ComplexityContext(
            op_name=op_name,
            move_dist_m=float(move_dist_m),
            delta_z_m=float(delta_z_m),
            has_grip_arg=bool(has_grip_arg),
            cell_motion_count=max(1, int(cell_motion_count)),
            is_dual_arm=bool(is_dual_arm),
            turn_index=turn_idx,
            recent_retries=r_ret,
            recent_early_stops=r_es,
            recent_ik_rejects=r_ik,
            recent_mc_replans=r_rep,
            visual_change_score=vis_change,
            visual_complexity_score=vis_comp,
        )

    def _admission_cap(self) -> Optional[int]:
        if self._admission is None or self._dedicated_mc_endpoints:
            return None
        # Only throttle contingency width when vLLM queue is genuinely SATURATED
        if getattr(self._admission, "level", "") == LEVEL_SATURATED:
            return max(2, min(self._max_b, int(self._admission.target_k()) + 1))
        return None

    def _pick_endpoints(self, count: int) -> List[str]:
        if not self._endpoints:
            return []
        eps = list(self._endpoints)
        with self._ctx_lock:
            start = self._ep_cursor % len(eps)
            self._ep_cursor = (self._ep_cursor + 1) % len(eps)
        # Rotate first so idle endpoints with equal (waiting, running) spread evenly across GPUs (#39/#40)
        eps = eps[start:] + eps[:start]
        if self._admission is not None and not self._dedicated_mc_endpoints and len(eps) > 1:
            eps.sort(key=lambda u: (self._admission.waiting(u), self._admission.running(u) or 0.0))
        return [eps[i % len(eps)] for i in range(count)]

    def start_wave(
        self,
        slot: LatestObsSlot,
        ctx: ComplexityContext,
        *,
        action_summary: str = "",
        early_launch: bool = False,
    ) -> int:
        """Spawn `B` parallel speculative S2 contingency branches while physical motion runs.

        Returns the chosen branch budget `B` (0 if disabled or missing conversation context).
        """
        # F15: Always invalidate any prior wave FIRST before any early return!
        self.invalidate_wave()
        if not self.enabled:
            return 0
        with self._ctx_lock:
            conv_wire = slot.conv_wire if slot.conv_wire else self._conv_wire
            tools = slot.tools if slot.tools else self._tools
            task_desc = slot.task_description or self._task_description
            turn_seq = self._current_turn_seq
            active_code = self._active_reply_code
            consec_capped = self._max_consec_hits > 0 and self._consec_mc_hits >= self._max_consec_hits
            count_cap_skip = consec_capped and (turn_seq != self._last_consec_cap_turn_seq)
            if count_cap_skip:
                self._last_consec_cap_turn_seq = turn_seq
        if consec_capped:
            if count_cap_skip:
                with self._tel_lock:
                    self._mc_consec_cap_skipped += 1
            return 0
        if not conv_wire or not tools or not self._endpoints:
            return 0

        repl_snapshot = ReadOnlyReplSnapshot.from_messages(conv_wire, turn_seq=turn_seq, obs_ts=slot.obs_ts)
        if active_code:
            active_delta = repl_snapshot.compute_delta(active_code)
            if active_delta:
                merged_bindings = dict(repl_snapshot.bindings)
                merged_bindings.update(active_delta)
                repl_snapshot = ReadOnlyReplSnapshot(bindings=merged_bindings, turn_seq=turn_seq, obs_ts=slot.obs_ts)
        active_actions = extract_structured_actions(active_code, history_env=repl_snapshot.bindings) if active_code else ()

        adm_cap = self._admission_cap()
        budget, meta = estimate_branch_budget(
            ctx,
            mode=self._mc_mode,
            fixed_b=self._fixed_b,
            min_b=self._min_b,
            max_b=self._max_b,
            admission_cap=adm_cap,
        )
        if budget <= 0:
            return 0

        if self._mc_mode == "adaptive":
            # #255/#259 v3.6.1 Lean High-Completion Scenario Selection:
            # Always include opt_A (nominal_success) + opt_B (minor_misalignment).
            # Include opt_C (contact_failure_retry) ONLY on contact/grasp or downward approach!
            # Allow opt_D (disturbance_relocalize) ONLY when complexity is high (score >= 4) AND max_b >= 4.
            contact_or_descent = _is_contact_or_descent_motion(active_actions, ctx)
            score = int(meta.get("score", 0))
            eff_cap = min(self._max_b, int(adm_cap)) if (adm_cap is not None and adm_cap > 0) else self._max_b
            eff_budget = min(eff_cap, max(budget, 3)) if (contact_or_descent and eff_cap >= 3) else budget
            chosen_sc: List[ContingencyScenario] = list(CONTINGENCY_SCENARIOS[: min(2, eff_budget)])
            if eff_budget >= 3 and contact_or_descent:
                chosen_sc.append(CONTINGENCY_SCENARIOS[2])  # opt_C: contact_failure_retry
            if eff_budget >= 4 and self._max_b >= 4 and score >= 4:
                chosen_sc.append(CONTINGENCY_SCENARIOS[3])  # opt_D: disturbance_relocalize
            if eff_budget >= 5 and self._max_b >= 5:
                for extra_sc in CONTINGENCY_SCENARIOS[4:]:
                    if len(chosen_sc) >= eff_budget:
                        break
                    chosen_sc.append(extra_sc)
            scenarios = tuple(chosen_sc)
            budget = len(scenarios)
        else:
            scenarios = CONTINGENCY_SCENARIOS[:budget]

        ep_urls = self._pick_endpoints(len(scenarios))
        eff_slot = LatestObsSlot(
            obs_ts=slot.obs_ts,
            primary_rgb=slot.primary_rgb,
            wrist_rgb=slot.wrist_rgb,
            left_wrist_rgb=slot.left_wrist_rgb,
            tcp_xyz=slot.tcp_xyz,
            task_description=task_desc,
            conv_wire=conv_wire,
            tools=tools,
        )
        hard_stop_evt = threading.Event()
        with self._wave_cond:
            self._wave_seq += 1
            wave_id = self._wave_seq
            wave = ContingencyWave(
                wave_id=wave_id,
                turn_seq=turn_seq,
                branch_budget=budget,
                complexity_score=int(meta.get("score", 0)),
                action_summary=str(action_summary or ctx.op_name),
                started_at=time.monotonic(),
                obs_ts=slot.obs_ts,
                active_reply_code=str(active_code or ""),
                active_actions=active_actions,
                total_branches=len(scenarios),
                active_inflight=len(scenarios),
                early_launched=bool(early_launch),
                motion_confirmed=(not bool(early_launch)),
            )
            self._active_wave = wave
            self._bg_hard_stop_evt = hard_stop_evt
            t = threading.Thread(
                target=self._wave_thread_main,
                args=(wave, eff_slot, repl_snapshot, scenarios, ep_urls, active_code, hard_stop_evt),
                name=f"v34-mc-wave-{wave_id}",
                daemon=True,
            )
            self._bg_thread = t
            t.start()

        with self._tel_lock:
            self._mc_waves_started += 1
            self._mc_branches_spawned += len(scenarios)
        return budget

    def stop_wave(self, *, keep_ready: bool = True, drain_inflight: bool = True) -> None:
        """Called when physical motion finishes. If `keep_ready` & `drain_inflight`, let hot branches finish."""
        with self._wave_cond:
            t = self._bg_thread
            evt = self._bg_hard_stop_evt
            self._draining_threads = [(th, ev) for th, ev in self._draining_threads if th.is_alive()]
            if keep_ready and drain_inflight:
                if t is not None and evt is not None and t.is_alive():
                    self._draining_threads.append((t, evt))
                self._bg_thread = None
                self._bg_hard_stop_evt = None
                return
            to_stop = list(self._draining_threads)
            self._draining_threads = []
            if t is not None and evt is not None:
                to_stop.append((t, evt))
            self._bg_thread = None
            self._bg_hard_stop_evt = None
            if not keep_ready:
                self._active_wave = None
                self._wave_cond.notify_all()

        for _th, ev in to_stop:
            ev.set()
        for th, _ev in to_stop:
            if th.is_alive():
                th.join(timeout=1.0)

    def invalidate_wave(self) -> None:
        """Hard-cancel all in-flight contingency branches and clear ready options (e.g., on perception/early-stop)."""
        self.stop_wave(keep_ready=False, drain_inflight=False)

    def close(self) -> None:
        self.invalidate_wave()

    def _build_branch_messages(
        self,
        slot: LatestObsSlot,
        scenario: ContingencyScenario,
        action_summary: str,
        active_reply_code: str,
        active_actions: Sequence[Mapping[str, Any]] = (),
    ) -> List[Dict[str, Any]]:
        """Build KV-prefix-preserving contingency prompt sharing verbatim `slot.conv_wire` + synthetic Turn `t-1` (#85/#86).

        Appending `assistant(tool_call=active_reply_code)` + `tool(simulated_outcome)` directly onto `slot.conv_wire`
        guarantees the model sees Turn `t-1` as ALREADY EXECUTED (eliminating 78% stale Turn `t-1` replays) while
        preserving 99%+ KV-cache prefix sharing across all `B` concurrent branches!
        """
        msgs: List[Dict[str, Any]] = [dict(m) for m in slot.conv_wire]
        if not msgs:
            return msgs
        tcp_str = (
            f"[{slot.tcp_xyz[0]:.3f}, {slot.tcp_xyz[1]:.3f}, {slot.tcp_xyz[2]:.3f}]"
            if slot.tcp_xyz is not None
            else "unknown"
        )
        raw_code = str(active_reply_code or "").strip()
        # #93 P1-5: Only inject synthetic assistant+tool when raw_code is non-empty AND tail isn't already assistant!
        injected_synthetic = bool(raw_code and str(msgs[-1].get("role") or "").strip().lower() != "assistant")
        if injected_synthetic:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "mc_active",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": json.dumps({"code": raw_code}, ensure_ascii=False),
                            },
                        }
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": "mc_active",
                    "content": _build_synthetic_tool_outcome(scenario, action_summary, active_actions, slot.tcp_xyz),
                }
            )
        code_snippet = raw_code.replace("\n", " ; ")[:220]
        exec_line = f"CURRENTLY EXECUTING ACTION: {action_summary}"
        if code_snippet:
            exec_line += f" | CELL: {code_snippet}"
        trigger_contract = (
            "Start your Python code block with a 1-line observable RGB verification comment: "
            "`# TRIGGER: <concise observable post-motion RGB condition that makes this option the right next step>`. "
            "Use `robot.gripper('close')` or `robot.gripper('open')` (never partial numeric values like `0.4`)."
        )
        fast_hint = (
            " Keep it concise (1-line `# TRIGGER:` comment + 1-3 executable lines directly reusing already-measured "
            "REPL variables; avoid verbose prose)."
            if self._fast_budget
            else ""
        )
        if injected_synthetic:
            closing_instr = (
                "CRITICAL: The python cell above ALREADY EXECUTED with the simulated tool outcome above. "
                "Post-action camera views are being captured live as the motion completes and will be visually "
                "verified by the fast S1 selector before execution. Emit ONLY the NEXT physical action `python` "
                "tool call (e.g. `goto`/`gripper`) — NEVER repeat the executed move/grasp, NEVER emit read-only "
                "`look()`/`state()` checks, and NEVER call `finish()`. "
                f"{trigger_contract}{fast_hint}"
            )
        else:
            closing_instr = (
                "Constraints: Assume the currently executing action completes with the outcome above. "
                "Emit ONLY the NEXT executable `python` tool call (never repeat the executing action and never call `finish()`). "
                "Keep reasoning focused and use pure-RGB geometry cleanly. "
                f"{trigger_contract}{fast_hint}"
            )
        prompt_text = (
            f"[Speculative Contingency Preparation | Option {scenario.option_id} ({scenario.scenario_label})]\n"
            f"{exec_line}\n"
            f"LIVE TCP BEFORE COMPLETION: {tcp_str}\n"
            f"{scenario.s2_hypothesis}\n"
            f"{closing_instr}"
        )
        parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        # #119/#120: Do NOT attach stale pre-motion RGB after synthetic Turn t-1 tool completion (pre-motion views
        # are already in `slot.conv_wire`; attaching them after "Move: reached cleanly" contradicts the tool result!).
        if not injected_synthetic:
            for label, frame in (("primary", slot.primary_rgb), ("wrist", slot.wrist_rgb), ("left_wrist", slot.left_wrist_rgb)):
                url = _encode_rgb_data_url(frame)
                if url is not None:
                    parts.append({"type": "text", "text": f"[picture: {label}]"})
                    parts.append({"type": "image_url", "image_url": {"url": url, "detail": "high"}})
        msgs.append({"role": "user", "content": parts})
        return msgs

    def _wave_thread_main(
        self,
        wave: ContingencyWave,
        slot: LatestObsSlot,
        repl_snapshot: ReadOnlyReplSnapshot,
        scenarios: Sequence[ContingencyScenario],
        ep_urls: Sequence[str],
        active_reply_code: str,
        hard_stop_evt: threading.Event,
    ) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                self._run_wave_async(wave, slot, repl_snapshot, scenarios, ep_urls, active_reply_code, hard_stop_evt)
            )
        except Exception:
            pass
        finally:
            with self._wave_cond:
                wave.active_inflight = 0
                self._wave_cond.notify_all()
            try:
                loop.close()
            except Exception:
                pass

    async def _run_wave_async(
        self,
        wave: ContingencyWave,
        slot: LatestObsSlot,
        repl_snapshot: ReadOnlyReplSnapshot,
        scenarios: Sequence[ContingencyScenario],
        ep_urls: Sequence[str],
        active_reply_code: str,
        hard_stop_evt: threading.Event,
    ) -> None:
        client_kwargs: Dict[str, Any] = {
            "headers": {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            "timeout": None,
            "trust_env": False,
        }
        if self._async_transport is not None:
            client_kwargs["transport"] = self._async_transport
        else:
            client_kwargs["verify"] = (
                ssl.create_default_context(cafile=str(Path(self._ca_file).expanduser())) if self._ca_file else True
            )

        async with httpx.AsyncClient(**client_kwargs) as client:
            model_locks: Dict[str, asyncio.Lock] = {ep_url: asyncio.Lock() for ep_url in set(ep_urls)}
            tasks: List[asyncio.Task[None]] = []
            for sc, ep_url in zip(scenarios, ep_urls):
                tasks.append(
                    asyncio.create_task(
                        self._run_one_branch(
                            client,
                            wave,
                            slot,
                            repl_snapshot,
                            sc,
                            ep_url,
                            active_reply_code,
                            hard_stop_evt,
                            model_lock=model_locks.get(ep_url),
                        )
                    )
                )
            try:
                pending = set(tasks)
                while pending:
                    if hard_stop_evt.is_set():
                        break
                    done_set, pending = await asyncio.wait(pending, timeout=0.05, return_when=asyncio.FIRST_COMPLETED)
                    if done_set:
                        for dt in done_set:
                            try:
                                dt.result()
                            except (asyncio.CancelledError, Exception):
                                pass
            finally:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                if tasks:
                    try:
                        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass

    async def _resolve_mc_model_for_endpoint(
        self,
        client: httpx.AsyncClient,
        endpoint_url: str,
        fallback_model: str,
        *,
        model_lock: Optional[asyncio.Lock] = None,
    ) -> str:
        if not self._mc_model:
            return fallback_model
        if self._mc_model.lower() != "auto":
            return self._mc_model

        async def _probe() -> str:
            now = time.monotonic()
            with self._ctx_lock:
                cached = self._mc_model_cache.get(endpoint_url, "")
                fail_until = self._mc_model_fail_until.get(endpoint_url, 0.0)
            if cached:
                return cached
            if now < fail_until:
                return fallback_model
            try:
                resp = await client.get(
                    _models_url_from_chat_url(endpoint_url),
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    timeout=1.5,
                )
                if resp.status_code == 200:
                    body = resp.json()
                    items = body.get("data") if isinstance(body, Mapping) else None
                    if isinstance(items, list) and items and isinstance(items[0], Mapping) and items[0].get("id"):
                        found = str(items[0]["id"]).strip()
                        if found:
                            with self._ctx_lock:
                                self._mc_model_cache[endpoint_url] = found
                                self._mc_model_fail_until.pop(endpoint_url, None)
                            return found
            except Exception:
                pass
            with self._ctx_lock:
                self._mc_model_fail_until[endpoint_url] = time.monotonic() + 10.0
            return fallback_model

        if model_lock is not None:
            async with model_lock:
                return await _probe()
        return await _probe()

    async def _run_one_branch(
        self,
        client: httpx.AsyncClient,
        wave: ContingencyWave,
        slot: LatestObsSlot,
        repl_snapshot: ReadOnlyReplSnapshot,
        scenario: ContingencyScenario,
        endpoint_url: str,
        active_reply_code: str,
        hard_stop_evt: threading.Event,
        *,
        model_lock: Optional[asyncio.Lock] = None,
    ) -> None:
        t0 = time.monotonic()
        try:
            if hard_stop_evt.is_set():
                return
            msgs = self._build_branch_messages(slot, scenario, wave.action_summary, active_reply_code, wave.active_actions)
            if not msgs:
                return
            tools = list(slot.tools)
            body = dict(self._body_builder(msgs, tools, "auto"))
            if self._mc_model:
                resolved_model = await self._resolve_mc_model_for_endpoint(
                    client, endpoint_url, str(body.get("model") or ""), model_lock=model_lock
                )
                if resolved_model:
                    body["model"] = resolved_model
            # Multi-Effort Swarm (#38/#86/#259): medium on opt_A (nominal_effort), opt_B, opt_C, opt_D
            # for full reasoning quality; fast low-effort only on high-fanout lateral branches (E/F), >= 2048 max_tokens!
            if self._branch_reasoning_effort == "mixed":
                if scenario.option_id == "A":
                    branch_eff = self._nominal_effort
                elif scenario.option_id in ("E", "F"):
                    branch_eff = "low"
                else:
                    branch_eff = "medium"
            elif self._branch_reasoning_effort in ("low", "medium", "xhigh"):
                branch_eff = self._branch_reasoning_effort
            else:
                branch_eff = ""
            if self._disable_thinking:
                body.pop("reasoning_effort", None)
                ctk = dict(body.get("chat_template_kwargs") or {})
                ctk.pop("reasoning_effort", None)
                ctk["enable_thinking"] = False
                body["chat_template_kwargs"] = ctk
                branch_eff = "none"
            elif branch_eff:
                body["reasoning_effort"] = branch_eff
                ctk = dict(body.get("chat_template_kwargs") or {})
                ctk["reasoning_effort"] = branch_eff
                body["chat_template_kwargs"] = ctk
            if self._branch_max_tokens > 0:
                cur_mt = body.get("max_tokens")
                try:
                    cur_mt_int = int(cur_mt) if cur_mt is not None else self._branch_max_tokens
                except (TypeError, ValueError):
                    cur_mt_int = self._branch_max_tokens
                eff_mt = min(cur_mt_int, self._branch_max_tokens) if cur_mt_int > 0 else self._branch_max_tokens
                mt_floor = 256 if self._fast_budget else 2048
                body["max_tokens"] = max(mt_floor, eff_mt)
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8", "replace")
            parts = self._pieces_factory()
            done = False
            if not self._stream:
                resp = await client.post(endpoint_url, content=payload, timeout=20.0)
                status, data, _err = _whole(resp)
            else:
                async with client.stream("POST", endpoint_url, content=payload, timeout=20.0) as response:
                    if response.status_code != 200 or "event-stream" not in response.headers.get("content-type", ""):
                        await response.aread()
                        status, data, _err = _whole(response)
                    else:
                        buf = b""
                        async for chunk in response.aiter_bytes():
                            if hard_stop_evt.is_set():
                                return
                            if not chunk:
                                continue
                            buf += chunk
                            while b"\n" in buf:
                                raw_line, buf = buf.split(b"\n", 1)
                                line = raw_line.rstrip(b"\r").decode("utf-8", "replace")
                                if not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    done = True
                                    break
                                if parts.first_s is None:
                                    parts.first_s = time.monotonic() - t0
                                failed = parts.add(data_str)
                                if failed:
                                    return
                            if done:
                                break
                        status, data, _err = parts.answer()

            if hard_stop_evt.is_set():
                return
            if status != 200 or not isinstance(data, dict) or not data.get("choices"):
                return
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            usage = read_usage(data.get("usage"))
            # F18: Track ALL speculative branch tokens honestly so compute cost is never underreported
            with self._tel_lock:
                self._mc_prompt_tokens += int((usage or {}).get("prompt", 0) or 0)
                self._mc_completion_tokens += int((usage or {}).get("completion", 0) or 0)
            gen_s = max(0.0, time.monotonic() - t0)
            reply = Reply(
                text=msg["content"] if isinstance(msg.get("content"), str) else "",
                calls=list(msg.get("tool_calls") or []),
                finish_reason=choice.get("finish_reason"),
                usage=usage,
                reasoning=msg.get("reasoning_content") or msg.get("reasoning"),
                attempts=1,
                seconds=gen_s,
                raw_message=msg,
            )
            cls = classify_reply(
                reply,
                racer_idx=0,
                endpoint_url=endpoint_url,
                history_env=repl_snapshot.bindings,
                arrived_at=time.monotonic(),
            )
            # #119/#120: Action-only MC bank! Never store syntax_error, no_tool, finish(), or 0-step perception
            # (`look()`/`state()`/`dry_run=True`) in speculative contingency bank!
            if cls.kind != "action":
                return
            # #468/#469 v3.8: Static 0ms AST guard rejecting known invalid robot API slips
            # (`goto(..., gripper=...)`, `<move_var>.holding`, partial numeric `gripper(0.4)`).
            if _has_invalid_robot_api_usage(cls.code) is not None:
                with self._tel_lock:
                    self._mc_api_rejected += 1
                return
            if hard_stop_evt.is_set():
                return

            v_trigger, has_trigger = _extract_visual_trigger(
                cls.code,
                fallback=f"{scenario.title}: {scenario.s1_match_hint}",
            )
            opt = ContingencyOption(
                option_id=scenario.option_id,
                scenario_label=scenario.scenario_label,
                scenario_title=scenario.title,
                color_name=scenario.color_name,
                code=cls.code,
                reply=reply,
                kind=cls.kind,
                extracted_actions=extract_structured_actions(cls.code, history_env=repl_snapshot.bindings),
                targets_xyz=tuple(cls.targets_xyz),
                angles_deg=cls.angles_deg,
                arm=cls.arm,
                ik_valid=None,
                repl_snapshot_delta=repl_snapshot.compute_delta(cls.code),
                obs_timestamp=slot.obs_ts,
                created_at=time.monotonic(),
                gen_latency_s=gen_s,
                endpoint_url=endpoint_url,
                turn_seq=wave.turn_seq,
                wave_id=wave.wave_id,
                reasoning_tokens=int((usage or {}).get("reasoning", 0) or len(str(reply.reasoning or "")) // 4),
                branch_effort=branch_eff,
                visual_trigger=v_trigger,
                has_explicit_trigger=has_trigger,
            )
            with self._wave_cond:
                if self._active_wave is wave and not hard_stop_evt.is_set():
                    wave.options[scenario.option_id] = opt
                    with self._tel_lock:
                        self._mc_options_ready += 1
                        if has_trigger:
                            self._mc_options_with_trigger += 1
                        if math.isfinite(gen_s) and gen_s >= 0.0:
                            self._mc_branch_latencies_ms.append(gen_s * 1000.0)
                            if len(self._mc_branch_latencies_ms) > 512:
                                self._mc_branch_latencies_ms = self._mc_branch_latencies_ms[-512:]
                    self._wave_cond.notify_all()
        except asyncio.CancelledError:
            raise
        except Exception:
            return
        finally:
            with self._wave_cond:
                wave.completed_branches += 1
                wave.active_inflight = max(0, wave.active_inflight - 1)
                self._wave_cond.notify_all()

    def _collect_ready_options(
        self,
        *,
        required_turn_seq: int,
        deadline: float,
        stop: Callable[[], bool],
    ) -> Tuple[Optional[ContingencyWave], List[ContingencyOption], float]:
        """Collect ready options from the active wave, waiting up to `drain_s` / `grace_s` for hot branches."""
        t_wait0 = time.monotonic()
        with self._wave_cond:
            wave = self._active_wave
            if wave is None or wave.turn_seq != required_turn_seq:
                return None, [], 0.0

            drain_deadline = min(deadline - 0.5, t_wait0 + self._drain_s)
            min_target = min(self._min_ready, max(1, wave.total_branches))
            grace_deadline: Optional[float] = None
            while True:
                if stop() or self._active_wave is not wave:
                    return None, [], max(0.0, time.monotonic() - t_wait0)
                now = time.monotonic()
                n_ready = len(wave.options)
                if wave.active_inflight <= 0:
                    break
                if n_ready >= wave.total_branches:
                    break
                if n_ready >= min_target:
                    if grace_deadline is None:
                        grace_deadline = min(drain_deadline, now + self._grace_s)
                    if now >= grace_deadline:
                        break
                    rem = max(0.005, min(0.05, grace_deadline - now))
                else:
                    if now >= drain_deadline:
                        break
                    rem = max(0.005, min(0.05, drain_deadline - now))
                self._wave_cond.wait(timeout=rem)

            now_done = time.monotonic()
            order = [s.option_id for s in CONTINGENCY_SCENARIOS]
            opts = [
                wave.options[oid]
                for oid in order
                if oid in wave.options
                and (now_done - wave.options[oid].created_at) <= self._max_option_age_s
                and (wave.options[oid].obs_timestamp <= 0.0 or (now_done - wave.options[oid].obs_timestamp) <= self._max_option_age_s)
            ]
            return wave, opts, max(0.0, now_done - t_wait0)

    def select_or_fallback(
        self,
        *,
        required_turn_seq: int,
        task_description: str,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        overlay_fn: Optional[Callable[[Sequence[Mapping[str, Any]]], Any]] = None,
        post_state_info: Optional[Mapping[str, Any]] = None,
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
    ) -> Optional[ContingencySelectionResult]:
        """Main-thread fast S1 multiple-choice selection over pre-computed contingency options.

        Returns `None` if no contingency wave existed for this turn (e.g. after perception tool).
        Returns `ContingencySelectionResult(hit=True, chosen_option=...)` on confident S1 match.
        Returns `ContingencySelectionResult(hit=False, ...)` on `none_replan` / low confidence / fallback.
        """
        if not self.enabled:
            return None
        if stop():
            self.invalidate_wave()
            return None
        with self._ctx_lock:
            consec_capped = self._max_consec_hits > 0 and self._consec_mc_hits >= self._max_consec_hits
            count_cap_skip = consec_capped and (int(required_turn_seq) != self._last_consec_cap_turn_seq)
            if count_cap_skip:
                self._last_consec_cap_turn_seq = int(required_turn_seq)
        if consec_capped:
            self.invalidate_wave()
            if count_cap_skip:
                with self._tel_lock:
                    self._mc_consec_cap_skipped += 1
            return None

        discard_pairs: List[Tuple[threading.Thread, threading.Event]] = []
        with self._wave_cond:
            w = self._active_wave
            if w is not None and w.turn_seq == required_turn_seq and w.early_launched and not w.motion_confirmed:
                # #472 P1-01: Atomically detach ONLY wave `w` and its own thread/event under lock (0ms drain wait).
                self._active_wave = None
                if self._bg_thread is not None and self._bg_hard_stop_evt is not None:
                    discard_pairs.append((self._bg_thread, self._bg_hard_stop_evt))
                    self._bg_thread = None
                    self._bg_hard_stop_evt = None
                self._wave_cond.notify_all()
                unconfirmed_early = True
            else:
                unconfirmed_early = False
        if unconfirmed_early:
            for _th, ev in discard_pairs:
                ev.set()
            for th, _ev in discard_pairs:
                if th.is_alive():
                    th.join(timeout=1.0)
            return None

        wave, ready_opts, wait_drain_s = self._collect_ready_options(
            required_turn_seq=required_turn_seq,
            deadline=deadline,
            stop=stop,
        )
        if wave is None:
            return None

        # Always stop stragglers and consume this wave once we begin S1 arbitration
        self.invalidate_wave()
        if wave.partial_move_occurred:
            with self._tel_lock:
                self._mc_partial_move_kept += 1

        def _record_replan(
            reason: str,
            *,
            s1_ms: float = 0.0,
            choice: str = "none_replan",
            conf: float = 0.0,
            margin: float = 0.0,
            shown: int = 0,
            reusable_actions: Sequence[ContingencyOption] = (),
        ) -> ContingencySelectionResult:
            with self._ctx_lock:
                self._recent_mc_replans = min(4, self._recent_mc_replans + 1)
            with self._tel_lock:
                self._mc_rounds += 1
                self._mc_replans += 1
                if reason == "s1_replan":
                    self._mc_explicit_replans += 1
                elif reason in ("s1_below_threshold", "s1_replan_veto"):
                    self._mc_low_conf_fallbacks += 1
                sample_rec: Dict[str, Any] = {
                    "wave_id": wave.wave_id,
                    "hit": False,
                    "choice": choice,
                    "reason": reason,
                    "conf": round(conf, 4),
                    "margin": round(margin, 4),
                    "shown": shown,
                    "budget": wave.branch_budget,
                    "s1_ms": round(s1_ms, 1),
                }
                if wave.partial_move_occurred:
                    sample_rec["partial_move"] = True
                self._mc_samples.append(sample_rec)
                if len(self._mc_samples) > 10:
                    self._mc_samples = self._mc_samples[-10:]
            return ContingencySelectionResult(
                hit=False,
                reason=reason,
                choice=choice,
                confidence=conf,
                margin=margin,
                s1_latency_ms=s1_ms,
                wait_drain_s=wait_drain_s,
                n_candidates_shown=shown,
                branch_budget=wave.branch_budget,
                fallback_action_options=tuple(reusable_actions),
            )

        if not ready_opts:
            return _record_replan("no_ready_options")

        # 0. Hard Anti-Replay + Per-Arm Gripper-Holding Safety Gate (#85/#86/#93 — 100% general robotic physics!)
        post_tcp: Optional[Tuple[float, float, float]] = None
        post_holding: Optional[bool] = None
        post_arms_holding: Optional[Dict[str, bool]] = None
        post_arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
        post_state_summary = ""
        if isinstance(post_state_info, Mapping):
            raw_tcp = post_state_info.get("tcp_xyz")
            if isinstance(raw_tcp, (list, tuple)) and len(raw_tcp) >= 3:
                try:
                    pt_t = (float(raw_tcp[0]), float(raw_tcp[1]), float(raw_tcp[2]))
                    if all(math.isfinite(v) for v in pt_t):
                        post_tcp = pt_t
                except (TypeError, ValueError):
                    post_tcp = None
            if isinstance(post_state_info.get("holding"), bool):
                post_holding = bool(post_state_info["holding"])
            raw_ah = post_state_info.get("arms_holding")
            if isinstance(raw_ah, Mapping):
                parsed_ah = {str(k).strip().lower(): bool(v) for k, v in raw_ah.items() if isinstance(v, bool)}
                if parsed_ah:
                    post_arms_holding = parsed_ah
            raw_at = post_state_info.get("arms_tcp")
            if isinstance(raw_at, Mapping):
                parsed_at: Dict[str, Tuple[float, float, float]] = {}
                for k, v in raw_at.items():
                    if isinstance(v, (list, tuple)) and len(v) >= 3:
                        try:
                            pt_a = (float(v[0]), float(v[1]), float(v[2]))
                            if all(math.isfinite(x) for x in pt_a):
                                parsed_at[str(k).strip().lower()] = pt_a
                        except (TypeError, ValueError):
                            pass
                if parsed_at:
                    post_arms_tcp = parsed_at
            post_state_summary = str(post_state_info.get("summary") or "").strip()

        safe_opts: List[ContingencyOption] = []
        replay_rej = 0
        holding_veto = 0
        holding_retry_suppressed = 0
        for opt in ready_opts:
            if _is_stale_replay_option(
                opt,
                active_code=wave.active_reply_code,
                active_actions=wave.active_actions,
                post_tcp_xyz=post_tcp,
                arms_tcp=post_arms_tcp,
                holding=post_holding,
                partial_move=wave.partial_move_occurred,
            ):
                replay_rej += 1
                continue
            if _violates_holding_safety(
                opt,
                holding=post_holding,
                post_tcp_xyz=post_tcp,
                arms_holding=post_arms_holding,
                arms_tcp=post_arms_tcp,
            ):
                holding_veto += 1
                continue
            if _is_holding_retry_suppressed(
                opt,
                holding=post_holding,
                arms_holding=post_arms_holding,
            ):
                holding_retry_suppressed += 1
                continue
            safe_opts.append(opt)
        if replay_rej > 0 or holding_veto > 0 or holding_retry_suppressed > 0:
            with self._tel_lock:
                self._mc_replay_rejected += replay_rej
                self._mc_holding_vetoed += holding_veto
                self._mc_holding_retry_suppressed += holding_retry_suppressed
        if not safe_opts:
            return _record_replan("all_replay_or_unsafe")

        # 1. Read-only IK pre-screening on main thread across ALL waypoints (F04; NEVER from bg threads!)
        valid_opts: List[ContingencyOption] = []
        ik_rej_this_round = 0
        for opt in safe_opts:
            if ik_check_fn is not None and opt.targets_xyz:
                all_ok = True
                checked = 0
                for wp_idx, wp_xyz in enumerate(opt.targets_xyz):
                    wp_ang = opt.angles_deg if wp_idx == 0 else None
                    try:
                        try:
                            res = ik_check_fn(wp_xyz, wp_ang, arm=opt.arm)
                        except TypeError:
                            res = ik_check_fn(wp_xyz, wp_ang)
                        if isinstance(res, Mapping) and isinstance(res.get("ok"), bool):
                            checked += 1
                            if res.get("err_mm") is not None:
                                try:
                                    opt.ik_err_mm = float(res["err_mm"])
                                except (TypeError, ValueError):
                                    pass
                            if res.get("reason"):
                                opt.ik_reason = str(res["reason"])[:120]
                            if not bool(res["ok"]):
                                all_ok = False
                                break
                    except Exception:
                        continue
                if not all_ok:
                    opt.ik_valid = False
                elif checked == len(opt.targets_xyz):
                    opt.ik_valid = True
                else:
                    opt.ik_valid = None
            if opt.ik_valid is False:
                ik_rej_this_round += 1
                continue
            valid_opts.append(opt)

        if ik_rej_this_round > 0:
            with self._tel_lock:
                self._mc_ik_rejected += ik_rej_this_round
            self.record_ik_reject(ik_rej_this_round)

        if not valid_opts:
            return _record_replan("all_ik_unreachable")

        # 2. Deduplicate identical code + full-sequence pairwise spatial dedupe (<1.5cm & <10deg, strict A>B>C>D order)
        ordered_valid = _sort_options_by_priority(valid_opts)
        code_dedup_opts: List[ContingencyOption] = []
        seen_norm: set[str] = set()
        code_dedup_dropped = 0
        for opt in ordered_valid:
            norm = _normalize_code_for_dedup(opt.code)
            if norm and norm in seen_norm:
                code_dedup_dropped += 1
                continue
            if norm:
                seen_norm.add(norm)
            code_dedup_opts.append(opt)
        dedup_opts, spatial_dedup_dropped = _dedupe_spatially_overlapping_options(
            code_dedup_opts,
            post_tcp=post_tcp,
            post_arms_tcp=post_arms_tcp,
            min_dist_m=0.015,
        )
        total_dedup_dropped = code_dedup_dropped + spatial_dedup_dropped
        if total_dedup_dropped > 0:
            with self._tel_lock:
                self._mc_dedup_dropped += total_dedup_dropped
                self._mc_spatial_dedup_dropped += spatial_dedup_dropped

        if self._decision2_client is None or overlay_fn is None:
            return _record_replan("no_s1_or_overlay", shown=len(dedup_opts))

        # 3. Render fresh post-action multi-view pure-RGB overlay with labeled options A..H
        # (#120: also project relative `goto(by=(dx,dy,dz))` moves as `post_tcp + by_xyz`!)
        overlay_metas: List[Dict[str, Any]] = []
        d2_options: List[Dict[str, Any]] = []
        opt_by_key: Dict[str, ContingencyOption] = {}
        for opt in dedup_opts:
            key = f"opt_{opt.option_id.lower()}"
            opt_by_key[key] = opt
            ik_tag = "[IK: ok]" if opt.ik_valid is True else ""
            sc = _SCENARIO_BY_LABEL.get(opt.scenario_label)
            hint = sc.s1_match_hint if sc is not None else opt.scenario_title
            proj_targets: List[List[float]] = [list(xyz) for xyz in opt.targets_xyz]
            if not proj_targets and opt.extracted_actions:
                cur_by_arm: Dict[str, Tuple[float, float, float]] = {}
                for a in opt.extracted_actions:
                    if a.get("fn") != "goto" or not isinstance(a.get("by_xyz"), (list, tuple)) or len(a["by_xyz"]) < 3:
                        continue
                    try:
                        dx, dy, dz = float(a["by_xyz"][0]), float(a["by_xyz"][1]), float(a["by_xyz"][2])
                    except (TypeError, ValueError):
                        continue
                    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
                        continue
                    a_arm = a.get("arm") or opt.arm
                    arm_k = a_arm if a_arm in ("left", "right") else "__default__"
                    if arm_k not in cur_by_arm:
                        if post_arms_tcp:
                            base_pt = post_arms_tcp.get(a_arm) if a_arm in post_arms_tcp else None
                        elif a_arm in ("left", "right"):
                            base_pt = None
                        else:
                            base_pt = post_tcp
                        if base_pt is None:
                            continue
                        cur_by_arm[arm_k] = base_pt
                    cp = cur_by_arm[arm_k]
                    nxt = (round(cp[0] + dx, 4), round(cp[1] + dy, 4), round(cp[2] + dz, 4))
                    if all(math.isfinite(v) for v in nxt):
                        cur_by_arm[arm_k] = nxt
                        proj_targets.append([nxt[0], nxt[1], nxt[2]])
            overlay_metas.append(
                {
                    "option_id": opt.option_id,
                    "scenario_label": opt.scenario_label,
                    "color_name": opt.color_name,
                    "code": opt.code,
                    "targets_xyz": proj_targets,
                    "arm": opt.arm,
                }
            )
            d2_options.append(
                {
                    "option_key": key,
                    "option_id": opt.option_id,
                    "scenario_label": opt.scenario_label,
                    "scenario_title": opt.scenario_title,
                    "color_name": opt.color_name,
                    "match_hint": hint,
                    "visual_trigger": opt.visual_trigger or (f"{opt.scenario_title}: {hint}" if hint else opt.scenario_title),
                    "code": opt.code,
                    "summary": _extract_code_summary(opt.code, max_len=140),
                    "targets_xyz": proj_targets,
                    "arm": opt.arm,
                    "ik_status": ik_tag,
                }
            )

        try:
            overlay_rgb = overlay_fn(overlay_metas)
        except Exception:
            overlay_rgb = None
        if overlay_rgb is None:
            return _record_replan("overlay_none", shown=len(dedup_opts))
        overlay_meta: Dict[str, Any] = {}
        if isinstance(overlay_rgb, dict) and "_overlay_meta" in overlay_rgb:
            raw_meta = overlay_rgb.get("_overlay_meta")
            if isinstance(raw_meta, Mapping):
                overlay_meta = dict(raw_meta)
            overlay_rgb = {k: v for k, v in overlay_rgb.items() if k != "_overlay_meta"}
        self._last_overlay_meta = overlay_meta

        # F08: Hard RGB gate — NEVER call Decision2 or accept a hit with 0 live RGB images!
        if not _collect_overlay_jpegs(overlay_rgb, quality=85):
            return _record_replan("no_rgb_images", shown=len(dedup_opts))

        # F03: Check stop() and deadline budget BEFORE calling Decision2 (never clamp expired deadline up!)
        if stop():
            return _record_replan("stopped", shown=len(dedup_opts))
        rem_budget = deadline - time.monotonic() - 0.5
        if rem_budget <= 0.15:
            return _record_replan("deadline_expired", shown=len(dedup_opts))

        # #72/#74 Zero-Waste MC->BoK Reuse helper: ONLY IK-valid action options, and ONLY on
        # S1 timeout / HTTP_429 / exception / s1_below_threshold (NEVER on explicit s1_replan or s1_replan_veto!).
        def _collect_reusable_actions(preferred_key: str = "") -> List[ContingencyOption]:
            acts: List[ContingencyOption] = []
            pref = opt_by_key.get(preferred_key) if preferred_key else None
            if pref is not None and pref.kind == "action" and pref.ik_valid is not False:
                acts.append(pref)
            for o in dedup_opts:
                if o is pref:
                    continue
                if o.kind == "action" and o.ik_valid is not False:
                    acts.append(o)
            return acts[:2]

        # 4. Call fast S1 Decision2 multiple-choice selector
        eff_to = min(self._s1_timeout_s, rem_budget)
        t_s1 = time.monotonic()
        try:
            d2_kwargs: Dict[str, Any] = {
                "overlay_rgb": overlay_rgb,
                "timeout_s": eff_to,
            }
            try:
                sig = inspect.signature(self._decision2_client.select_contingency)
                if "post_state_summary" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    d2_kwargs["post_state_summary"] = post_state_summary
            except (TypeError, ValueError):
                d2_kwargs["post_state_summary"] = post_state_summary
            verdict = self._run_coro_fn(
                self._decision2_client.select_contingency(
                    task_description or self._task_description,
                    wave.action_summary,
                    d2_options,
                    **d2_kwargs,
                )
            )
        except Exception as exc:
            s1_ms = max(0.0, (time.monotonic() - t_s1) * 1000.0)
            with self._tel_lock:
                self._mc_s1_errors += 1
            return _record_replan(
                f"s1_exception:{type(exc).__name__}",
                s1_ms=s1_ms,
                shown=len(dedup_opts),
                reusable_actions=(_collect_reusable_actions() if not stop() else ()),
            )

        s1_ms = float(getattr(verdict, "latency_ms", 0.0) or max(0.0, (time.monotonic() - t_s1) * 1000.0))
        with self._tel_lock:
            self._mc_s1_calls += 1
            self._mc_s1_latency_sum_ms += s1_ms

        if bool(getattr(verdict, "timed_out", False)):
            with self._tel_lock:
                self._mc_s1_errors += 1
            return _record_replan(
                f"s1_timeout:{getattr(verdict, 'reason', 'timeout')}",
                s1_ms=s1_ms,
                shown=len(dedup_opts),
                reusable_actions=(_collect_reusable_actions() if not stop() else ()),
            )

        if stop():
            return _record_replan("stopped_after_s1", s1_ms=s1_ms, shown=len(dedup_opts))

        choice = str(getattr(verdict, "choice", "none_replan") or "none_replan").strip().lower()
        raw_probs = getattr(verdict, "probs", None)
        if not isinstance(raw_probs, Mapping) or not raw_probs:
            return _record_replan("s1_missing_probs", s1_ms=s1_ms, choice=choice, shown=len(dedup_opts))

        probs: Dict[str, float] = {}
        for k, v in raw_probs.items():
            fv = _as_finite_float(v)
            if fv is not None and 0.0 <= fv <= 1.0:
                probs[str(k).strip().lower()] = fv

        # F07: Require complete probability validation (`none_replan` & `choice` both present; missing -> 1.0 veto!)
        if "none_replan" not in probs or choice not in probs or len(probs) < 2:
            return _record_replan("s1_incomplete_probs", s1_ms=s1_ms, choice=choice, shown=len(dedup_opts))
        p_none = probs.get("none_replan", 1.0)
        if choice == "none_replan" or choice not in opt_by_key:
            return _record_replan(
                "s1_replan",
                s1_ms=s1_ms,
                choice=choice,
                conf=probs.get(choice, p_none),
                shown=len(dedup_opts),
            )

        p_best = probs.get(choice, 0.0)
        other_ps = [v for k, v in probs.items() if k != choice]
        p_second = max(other_ps) if other_ps else 0.0
        margin = p_best - p_second

        if p_none >= self._replan_veto_prob:
            return _record_replan(
                "s1_replan_veto",
                s1_ms=s1_ms,
                choice=choice,
                conf=p_best,
                margin=margin,
                shown=len(dedup_opts),
            )
        chosen_cand = opt_by_key[choice]
        is_nominal = chosen_cand.scenario_label == "nominal_success"
        eff_min_prob = self._min_prob if is_nominal else max(self._min_prob, self._non_nominal_min_prob)
        eff_min_margin = self._min_margin if is_nominal else max(self._min_margin, self._non_nominal_min_margin)
        if p_best < eff_min_prob or margin < (eff_min_margin - 1e-9):
            return _record_replan(
                "s1_below_threshold",
                s1_ms=s1_ms,
                choice=choice,
                conf=p_best,
                margin=margin,
                shown=len(dedup_opts),
                reusable_actions=_collect_reusable_actions(preferred_key=choice),
            )

        # HIT! Zero-wait atomic commit of S1-selected pre-computed contingency option!
        chosen = opt_by_key[choice]
        with self._ctx_lock:
            self._recent_mc_replans = 0
            self._consec_mc_hits += 1
            est_s2_s = max(chosen.gen_latency_s, self._last_s2_latency_ema_s) if chosen.gen_latency_s > 0.05 else self._last_s2_latency_ema_s
        overhead_s = wait_drain_s + (s1_ms / 1000.0)
        wall_saved_s = max(0.0, min(20.0, est_s2_s - overhead_s))

        with self._tel_lock:
            self._mc_rounds += 1
            self._mc_hits += 1
            self._mc_hit_conf_sum += p_best
            self._mc_wall_saved_s += wall_saved_s
            self._mc_branch_hist[chosen.scenario_label] = self._mc_branch_hist.get(chosen.scenario_label, 0) + 1
            hit_rec: Dict[str, Any] = {
                "wave_id": wave.wave_id,
                "hit": True,
                "choice": choice,
                "option_id": chosen.option_id,
                "scenario": chosen.scenario_label,
                "conf": round(p_best, 4),
                "margin": round(margin, 4),
                "shown": len(dedup_opts),
                "budget": wave.branch_budget,
                "s1_ms": round(s1_ms, 1),
                "saved_s": round(wall_saved_s, 2),
            }
            if wave.partial_move_occurred:
                hit_rec["partial_move"] = True
            self._mc_samples.append(hit_rec)
            if len(self._mc_samples) > 10:
                self._mc_samples = self._mc_samples[-10:]

        return ContingencySelectionResult(
            hit=True,
            chosen_option=chosen,
            reason="hit",
            choice=choice,
            confidence=p_best,
            margin=margin,
            s1_latency_ms=s1_ms,
            wait_drain_s=wait_drain_s,
            wall_saved_s=wall_saved_s,
            n_candidates_shown=len(dedup_opts),
            branch_budget=wave.branch_budget,
        )

    def telemetry(self) -> Dict[str, Any]:
        with self._tel_lock:
            avg_b = (
                round(self._mc_branches_spawned / float(self._mc_waves_started), 2)
                if self._mc_waves_started > 0
                else 0.0
            )
            avg_s1_ms = (
                round(self._mc_s1_latency_sum_ms / float(self._mc_s1_calls), 1)
                if self._mc_s1_calls > 0
                else 0.0
            )
            hit_rate = round(self._mc_hits / float(self._mc_rounds), 4) if self._mc_rounds > 0 else 0.0
            avg_hit_conf = round(self._mc_hit_conf_sum / float(self._mc_hits), 4) if self._mc_hits > 0 else 0.0
            if self._mc_branch_latencies_ms:
                sl = sorted(self._mc_branch_latencies_ms)
                mid = len(sl) // 2
                p50_ms = sl[mid] if (len(sl) % 2 == 1) else 0.5 * (sl[mid - 1] + sl[mid])
                branch_p50_ms = round(p50_ms, 1)
            else:
                branch_p50_ms = 0.0
            completion_rate = (
                round(self._mc_options_ready / float(self._mc_branches_spawned), 4)
                if self._mc_branches_spawned > 0
                else 0.0
            )
            return {
                "mc_mode": self._mc_mode,
                "mc_model": self._mc_model,
                "mc_dedicated_endpoints": self._dedicated_mc_endpoints,
                "mc_fast_budget": self._fast_budget,
                "mc_disable_thinking": self._disable_thinking,
                "mc_branch_effort": self._branch_reasoning_effort,
                "mc_branch_max_tokens": self._branch_max_tokens,
                "mc_rounds": self._mc_rounds,
                "mc_hits": self._mc_hits,
                "mc_replans": self._mc_replans,
                "mc_explicit_replans": self._mc_explicit_replans,
                "mc_low_conf_fallbacks": self._mc_low_conf_fallbacks,
                "mc_hit_rate": hit_rate,
                "mc_avg_hit_conf": avg_hit_conf,
                "mc_waves_started": self._mc_waves_started,
                "mc_branches_spawned": self._mc_branches_spawned,
                "mc_avg_branches": avg_b,
                "mc_options_ready": self._mc_options_ready,
                "mc_options_with_trigger": self._mc_options_with_trigger,
                "mc_completion_rate": completion_rate,
                "mc_branch_latency_ms": branch_p50_ms,
                "mc_ik_rejected": self._mc_ik_rejected,
                "mc_api_rejected": self._mc_api_rejected,
                "mc_dedup_dropped": self._mc_dedup_dropped,
                "mc_spatial_dedup_dropped": self._mc_spatial_dedup_dropped,
                "mc_replay_rejected": self._mc_replay_rejected,
                "mc_holding_vetoed": self._mc_holding_vetoed,
                "mc_holding_retry_suppressed": self._mc_holding_retry_suppressed,
                "mc_consec_cap_skipped": self._mc_consec_cap_skipped,
                "mc_partial_move_kept": self._mc_partial_move_kept,
                "mc_max_consec_hits": self._max_consec_hits,
                "mc_s1_calls": self._mc_s1_calls,
                "mc_s1_errors": self._mc_s1_errors,
                "mc_s1_latency_ms": avg_s1_ms,
                "mc_wall_saved_s": round(self._mc_wall_saved_s, 3),
                "mc_prompt_tokens": self._mc_prompt_tokens,
                "mc_completion_tokens": self._mc_completion_tokens,
                "mc_branch_hist": dict(self._mc_branch_hist),
                "mc_samples": list(self._mc_samples[-10:]),
            }


__all__ = [
    "CONTINGENCY_COLORS",
    "CONTINGENCY_COLOR_NAMES",
    "CONTINGENCY_SCENARIOS",
    "ComplexityContext",
    "ContingencyOption",
    "ContingencyPreparer",
    "ContingencyScenario",
    "ContingencySelectionResult",
    "ContingencyWave",
    "ReadOnlyReplSnapshot",
    "compute_rgb_change_score",
    "compute_rgb_complexity_score",
    "estimate_branch_budget",
    "extract_structured_actions",
]
