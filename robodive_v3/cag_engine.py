"""Continuous Asynchronous Generation (CAG) — CAG Dual-Speed 3-Clock Engine for Agentic RTC.

Decouples the three clocks of closed-loop robotic execution with Dual-Speed Async S2:
  - Clock 1 (`ContinuousS2Scheduler`): Persistent background asyncio daemon running fast NoThink
    intra-subgoal continuations (`fast_nominal`) alongside async Deep-Reasoning S2 (`deep_subgoal_next`)
    and differentiated outcome-gated physical recovery (`deep_grasp_fail` / `deep_blocked_retract`).
  - Clock 2 (`ContinuousS1Consumer`): Subgoal-aware multi-candidate Delta-Frame Visual S1 consumer
    with Adaptive ETA-Aware `join_wait` (`0` dead-wait) and True Multi-Candidate Gather (`CAG_MULTI_GATHER_MS`).
  - Clock 3 (`S0` execution hooks in `PreemptibleSessionProxy`): Main-thread-only `LiveObsSnapshot` +
    `progress_ledger` publishing and Active Mid-Motion Failure Preemption (`Mid-Preempt v2`).

Pool, safety guards, immutable detachment, config & timeline live cleanly in `robodive_v3/cag_pool.py`.
"""
from __future__ import annotations

import asyncio
import base64
import collections
import concurrent.futures
import copy
from dataclasses import dataclass, field
import inspect
import io
import json
import logging
import math
import os
from pathlib import Path
import ssl
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import httpx
import numpy as np
from PIL import Image

from hexashell.runtime.llm import Reply, read_usage  # type: ignore[import]

from .decision2 import LocalVLMDecisionClient

from .contingency import (
    ContingencyScenario,
    _build_synthetic_tool_outcome,
    _extract_code_summary,
    _extract_visual_trigger,
    extract_structured_actions,
)
from .cag_pool import (  # noqa: F401 — re-exported for backwards-compatible imports
    CAGConfig,
    CAGCandidate,
    CAGSelectionResult,
    CAGTimelineLogger,
    CandidateEntry,
    CandidatePool,
    LiveObsSnapshot,
    MACRO_CHUNK_GUIDANCE,
    MACRO_CHUNK_LIBERO_GUIDANCE,
    SAFE_MACRO_CHUNK_V2_GUIDANCE,
    classify_safe_macro_chunk,
    safe_macro_first_action_compatible,
    _sanitize_effort_tier,
    _ALLOWED_ERROR_NAMES,
    _BLOCKED_RETRACT_BRANCH_TYPES,
    _DEEP_SUBGOAL_BRANCH_TYPES,
    _DEEP_SUBGOAL_MIN_MARGIN_FLOOR,
    _DEEP_SUBGOAL_MIN_PROB_FLOOR,
    _DEPTH2_BRANCH_TYPES,
    _DEFAULT_ALLOWED_TOOL_NAMES,
    _DetachedPostState,
    _EXPECTED_HOLDING_ELIGIBLE_BRANCHES,
    _FAST_NOMINAL_BRANCH_TYPES,
    _FrozenReplyTemplate,
    _GRASP_FAIL_BRANCH_TYPES,
    _HARD_INVALID_PERC_OPS,
    _LIVE_FRESH_BRANCH_TYPES,
    _MAX_RESPONSE_BYTES,
    _MAX_TOOL_CALLS,
    _MAX_TOOL_CALL_ARGS_BYTES,
    _NOMGATE_MIN_MARGIN_FLOOR,
    _NOMGATE_MIN_PROB_FLOOR,
    _OUTCOME_GATED_RECOVERY_BRANCHES,
    _PERCEPTION_RELOCALIZE_BRANCHES,
    _PoolEntry,
    _RECOVERY_S1_MIN_MARGIN_FLOOR,
    _RECOVERY_S1_MIN_PROB_FLOOR,
    _RELATIVE_GOTO_MAX_DRIFT_M,
    _SAFE_STATUS_TOKENS,
    _blocked_retract_outcome_matched,
    _canonical_actions_from_code,
    _classify_active_phase,
    _classify_code_kind,
    _copy_rgb,
    _count_goto_calls,
    _deep_freeze,
    _derive_canonical_relative_goto_arms,
    _derive_expected_holding,
    _detach_arms_holding_opt,
    _detach_arms_tcp,
    _detach_json_value,
    _detach_opt_xyz,
    _detach_post_state_info,
    _encode_rgb_jpeg_data_url,
    _ends_with_unresolved_tool_call,
    _env_bool,
    _env_float,
    _env_int,
    _extract_all_codes_from_reply,
    _extract_allowed_tool_names,
    _extract_ast_relative_goto_arms,
    _extract_code_from_reply,
    _extract_code_from_tool_call,
    _extract_first_goto_xyz,
    _extract_last_goto_xyz,
    _extract_last_goto_xyz_by_arm,
    _extract_planned_release_arms_from_ast,
    _extract_primary_tool_name,
    _extract_relative_goto_arms,
    _format_active_steps_summary,
    _format_progress_ledger_text,
    _freeze_reply_once,
    _grasp_fail_outcome_matched,
    _has_grounded_robot_perception_call,
    _has_relative_goto,
    _has_valid_rgb_image,
    _ik_result_is_ok,
    _is_finite_xyz,
    _is_valid_image_bytes,
    _last_assistant_code,
    _materialize_candidate,
    _merge_authoritative_snap_state,
    _normalize_chat_completions_url,
    _plain_bool,
    _plain_float,
    _plain_int,
    _plain_str,
    _register_authoritative_scheduler_cls,
    _sanitize_progress_ledger,
    _sanitize_status_reason,
    _sanitize_url,
    _strict_finite_float,
    _strict_int,
    _thaw_reply,
    _unpack_authenticated_motion_outcome,
    _url_origin,
)


@dataclass(frozen=True)
class SlotSpec:
    slot_id: int
    branch_type: str  # fast_nominal | deep_subgoal_next | deep_grasp_fail | deep_blocked_retract | live_fresh_fast | live_fresh_deep | contingency_*
    enable_thinking: bool
    reasoning_effort: Optional[str]
    max_tokens: int
    allow_fast_nominal_override: bool = False
    allow_perception_relocalize: bool = False
    scenario_label: str = ""
    scenario_prompt: str = ""
    temperature: Optional[float] = None
    effort_tier: str = ""
    mid_motion_only: bool = False


_MOTION_ONLY_CONTINUATION_DIRECTIVE = (
    "MOTION-ONLY CONTINUATION: Do NOT call `find()`, `measure()`, `to_world()`, `to_pixel()`, `look()`, "
    "`state()`, `camera()`, `things()`, `wait()`, or `finish()` — any perception-only cell is AUTOMATICALLY "
    "DISCARDED. Reuse the 3D coordinates and Python variables ALREADY present in the REPL history above "
    "together with the latest live RGB frames to emit ONLY direct executable robot motion (`robot.goto(...)`, "
    "`robot.gripper('close'|'open')`, `robot.both(...)`, or `robot.home()`). NEVER repeat any step from the "
    "currently executing cell above — emit ONLY the next phase or a fine-alignment correction."
)

_API_HYGIENE_CONTRACT = (
    "Start your Python code with line-1 `# TRIGGER: <concise observable post-motion RGB condition>`. "
    + _MOTION_ONLY_CONTINUATION_DIRECTIVE
    + " API hygiene: use `robot.gripper('close')` or `robot.gripper('open')` (never partial floats like `0.4`), "
    "use `grip='open'|'close'` on `goto` (never `gripper=`), and never read `.holding` on a `Move` result."
)

_DEEP_SUBGOAL_CONTRACT = (
    "Start your Python code with line-1 `# TRIGGER: <concise observable post-motion RGB condition>`. "
    "NEVER repeat any step from the currently executing cell above, NEVER emit print-only/no-op cells, and NEVER call `finish()`. "
    "You MAY emit EITHER direct executable robot motion (`robot.goto(...)`, `robot.gripper('close'|'open')`, `robot.both(...)`, "
    "`robot.home()`) reusing verified 3D coordinates/variables from REPL history, OR a clean grounded perception relocalization "
    "call (`find(...)`, `measure(...)`, `to_world(...)`, `to_pixel(...)`, `look(...)`, `state()`, `camera()`, `things()`) "
    "ONLY when transitioning to a new subgoal/object whose 3D pose is not yet localized or when recovery requires re-finding a shifted object. "
    "API hygiene: use `robot.gripper('close')` or `robot.gripper('open')` (never partial floats like `0.4`), "
    "use `grip='open'|'close'` on `goto` (never `gripper=`), and never read `.holding` on a `Move` result."
)

# Fastest-first slot order (v3.9.2):
#   t+0.00s Slot 0: contingency_nominal (NoThink max_tokens=384 ~1.0s -> beats even short 1.3s moves!)
#   t+0.35s Slot 1: live_fresh_fast (NoThink max_tokens=384 ~1.5s with LIVE fresh RGB!)
#   t+0.70s Slot 2: contingency_misalign (NoThink max_tokens=384)
#   t+1.05s Slot 3: live_fresh_deep (medium effort, max_tokens=1280)
#   t+1.40s Slot 4: contingency_recovery (NoThink max_tokens=384)
DEFAULT_SLOT_MATRIX: Tuple[SlotSpec, ...] = (
    SlotSpec(
        slot_id=0,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        allow_fast_nominal_override=True,
        scenario_label="nominal_success",
        scenario_prompt=(
            "Assume the currently executing motion block succeeds cleanly. Reuse already-computed 3D coordinates "
            "and variables from the REPL history (never call perception functions) and emit ONLY the next-stage "
            "executable physical motion `python` tool call (1-3 lines). " + _API_HYGIENE_CONTRACT
        ),
    ),
    SlotSpec(
        slot_id=1,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        scenario_label="live_fresh_fast",
        scenario_prompt=(
            "Using the latest live RGB frames and 3D coordinates/variables already in the REPL history (no perception "
            "calls), the active cell above is ALREADY EXECUTING/COMPLETING. Emit ONLY the NEXT distinct executable "
            "physical motion `python` tool call (1-3 lines) without repeating the active cell. " + _API_HYGIENE_CONTRACT
        ),
    ),
    SlotSpec(
        slot_id=2,
        branch_type="contingency_misalign",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        allow_fast_nominal_override=False,
        scenario_label="minor_misalignment",
        scenario_prompt=(
            "Assume the current motion finishes with a small 1-3cm positional offset or stops slightly short of target. "
            "Emit ONLY a corrective fine-alignment executable Python action `python` tool call. " + _API_HYGIENE_CONTRACT
        ),
    ),
    SlotSpec(
        slot_id=3,
        branch_type="live_fresh_deep",
        enable_thinking=True,
        reasoning_effort="medium",
        max_tokens=1280,
        scenario_label="live_fresh_deep",
        scenario_prompt=(
            "Reason carefully about 3D geometry, gripper alignment, and collisions from the latest live RGB frames and "
            "already-computed REPL coordinates/variables (no perception calls); the active cell above is ALREADY "
            "EXECUTING/COMPLETING. Emit ONLY the NEXT distinct executable physical motion `python` tool call. "
            + _API_HYGIENE_CONTRACT
        ),
    ),
    SlotSpec(
        slot_id=4,
        branch_type="contingency_recovery",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        allow_fast_nominal_override=False,
        scenario_label="contact_failure_retry",
        scenario_prompt=(
            "Assume the current motion encounters slip, blocked contact, or an empty grasp. Emit ONLY a safe "
            "retract-and-retry executable Python action `python` tool call. " + _API_HYGIENE_CONTRACT
        ),
    ),
)

# Hyper-Fluid rolling heartbeat matrix (`CAG_ROLLING_LIVE_FRESH=1` / `CAG_SLOTS=4..6`):
# Keeps 3 distinct-temperature NoThink live-RGB slots rolling continuously alongside `s0:nominal`
# so S1 runs multi-trajectory competition on fresh frames while sustaining high `avg_s2_inflight`!
HYPERFLUID_SLOT_MATRIX: Tuple[SlotSpec, ...] = (
    SlotSpec(
        slot_id=0,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        allow_fast_nominal_override=True,
        scenario_label="nominal_success",
        scenario_prompt=(
            "Assume the currently executing motion block succeeds cleanly. Reuse already-computed 3D coordinates "
            "and variables from the REPL history (never call perception functions) and emit ONLY the next-stage "
            "executable physical motion `python` tool call (1-3 lines). " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.20,
    ),
    SlotSpec(
        slot_id=1,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        scenario_label="live_fresh_fast",
        scenario_prompt=(
            "Using the latest live RGB frames and 3D coordinates/variables already in the REPL history (no perception "
            "calls), the active cell above is ALREADY EXECUTING/COMPLETING. Emit ONLY the NEXT distinct executable "
            "physical motion `python` tool call (1-3 lines) without repeating the active cell. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.25,
    ),
    SlotSpec(
        slot_id=2,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        scenario_label="live_fresh_fast",
        scenario_prompt=(
            "Using the latest live RGB frames and already-computed REPL coordinates/variables (no perception calls), "
            "propose a clean, well-aligned NEXT executable physical motion `python` tool call (1-3 lines) strictly "
            "distinct from the currently executing cell above. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.40,
    ),
    SlotSpec(
        slot_id=3,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        scenario_label="live_fresh_fast",
        scenario_prompt=(
            "Using the latest live RGB frames and already-computed REPL coordinates/variables (no perception calls), "
            "account for any small visual positional offset or approach clearance and emit a precise NEXT executable "
            "physical motion `python` tool call (1-3 lines) distinct from the active cell. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.55,
    ),
    SlotSpec(
        slot_id=4,
        branch_type="contingency_misalign",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        allow_fast_nominal_override=False,
        scenario_label="minor_misalignment",
        scenario_prompt=(
            "Assume the current motion finishes with a small 1-3cm positional offset or stops slightly short of target. "
            "Emit ONLY a corrective fine-alignment executable Python action `python` tool call. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.25,
    ),
    SlotSpec(
        slot_id=5,
        branch_type="live_fresh_deep",
        enable_thinking=True,
        reasoning_effort="medium",
        max_tokens=1280,
        scenario_label="live_fresh_deep",
        scenario_prompt=(
            "Reason carefully about 3D geometry, gripper alignment, and collisions from the latest live RGB frames and "
            "already-computed REPL coordinates/variables (no perception calls); the active cell above is ALREADY "
            "EXECUTING/COMPLETING. Emit ONLY the NEXT distinct executable physical motion `python` tool call. "
            + _API_HYGIENE_CONTRACT
        ),
        temperature=0.35,
    ),
)

# CAG Phase-Conditioned 3-Slot S2-for-S1 Matrices (`CAG_PHASE_MATRIX=1`, default `CAG_SLOTS=3`):
# Eliminates 3x live_fresh_fast decode contention while directly covering physical failure branches
# (`grasp_ok` vs `grasp_fail` on grasp-close; `nominal` vs `blocked_retract` on goto) gated deterministically by post-motion telemetry + Delta-S1!
_PHASE_LIVE_FRESH_SLOT = SlotSpec(
    slot_id=2,
    branch_type="live_fresh_fast",
    enable_thinking=False,
    reasoning_effort=None,
    max_tokens=192,
    scenario_label="live_fresh_fast",
    scenario_prompt=(
        "Using the latest live RGB frames and already-computed REPL coordinates/variables (no perception calls), "
        "emit ONLY the NEXT distinct executable physical motion `python` tool call (1-2 lines, concise) after "
        "the currently executing cell finishes. " + _API_HYGIENE_CONTRACT
    ),
    temperature=0.35,
)

_PHASE_EXTRA_SLOTS: Tuple[SlotSpec, ...] = (
    SlotSpec(
        slot_id=3,
        branch_type="contingency_misalign",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=192,
        allow_fast_nominal_override=False,
        scenario_label="minor_misalignment",
        scenario_prompt=(
            "Assume the current motion finishes with a small 1-3cm positional offset or stops slightly short of target. "
            "Emit ONLY a concise corrective fine-alignment executable physical motion `python` tool call (1-2 lines). "
            + _API_HYGIENE_CONTRACT
        ),
        temperature=0.25,
    ),
    SlotSpec(
        slot_id=4,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=192,
        scenario_label="live_fresh_fast",
        scenario_prompt=(
            "Using the latest live RGB frames and already-computed REPL coordinates/variables (no perception calls), "
            "propose an alternative clean NEXT executable physical motion `python` tool call (1-2 lines) distinct "
            "from the active cell. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.50,
    ),
    SlotSpec(
        slot_id=5,
        branch_type="live_fresh_deep",
        enable_thinking=True,
        reasoning_effort="medium",
        max_tokens=1280,
        scenario_label="live_fresh_deep",
        scenario_prompt=(
            "Reason carefully about 3D geometry, gripper alignment, and collisions from the latest live RGB frames and "
            "already-computed REPL coordinates/variables (no perception calls); emit ONLY the NEXT distinct physical "
            "motion `python` tool call. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.35,
    ),
)

PHASE_GRASP_CLOSE_MATRIX: Tuple[SlotSpec, ...] = (
    SlotSpec(
        slot_id=0,
        branch_type="contingency_grasp_ok",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=192,
        allow_fast_nominal_override=True,
        scenario_label="grasp_ok",
        scenario_prompt=(
            "Assume the currently executing grasp-close SUCCEEDS cleanly (`holding=True`). Reuse already-computed 3D "
            "coordinates/variables from the REPL history (no perception calls) and emit ONLY the next-stage lift/carry "
            "physical motion `python` tool call (1-2 lines, concise). " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.20,
    ),
    SlotSpec(
        slot_id=1,
        branch_type="contingency_grasp_fail",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=192,
        allow_fast_nominal_override=False,
        scenario_label="grasp_fail",
        scenario_prompt=(
            "Assume the currently executing grasp-close FAILS (`holding=False`, gripper closed empty or slipped). "
            "Do NOT lift or transport empty air; emit ONLY a safe recovery motion `python` tool call (1-2 lines: open "
            "gripper and retract upward / re-approach above the target using already-computed REPL coordinates). "
            + _API_HYGIENE_CONTRACT
        ),
        temperature=0.25,
    ),
    _PHASE_LIVE_FRESH_SLOT,
) + _PHASE_EXTRA_SLOTS

PHASE_GOTO_MATRIX: Tuple[SlotSpec, ...] = (
    SlotSpec(
        slot_id=0,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=192,
        allow_fast_nominal_override=True,
        scenario_label="nominal_success",
        scenario_prompt=(
            "Assume the currently executing motion succeeds cleanly (`reached=True, blocked=False`). Reuse "
            "already-computed 3D coordinates/variables from the REPL history (no perception calls) and emit ONLY the "
            "next-stage executable physical motion `python` tool call (1-2 lines, concise). " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.20,
    ),
    SlotSpec(
        slot_id=1,
        branch_type="contingency_blocked_retract",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=192,
        allow_fast_nominal_override=False,
        scenario_label="blocked_retract",
        scenario_prompt=(
            "Assume the currently executing motion is BLOCKED by contact/collision or stops short (`blocked=True` or "
            "`reached=False`). Do NOT push further into the obstacle; emit ONLY a safe vertical clearance lift / "
            "retract-and-reapproach physical motion `python` tool call (1-2 lines) using already-computed REPL coordinates. "
            + _API_HYGIENE_CONTRACT
        ),
        temperature=0.25,
    ),
    _PHASE_LIVE_FRESH_SLOT,
) + _PHASE_EXTRA_SLOTS

PHASE_OTHER_MATRIX: Tuple[SlotSpec, ...] = (
    SlotSpec(
        slot_id=0,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=192,
        allow_fast_nominal_override=True,
        scenario_label="nominal_success",
        scenario_prompt=(
            "Assume the currently executing action succeeds cleanly. Reuse already-computed 3D coordinates/variables "
            "from the REPL history (no perception calls) and emit ONLY the next-stage executable physical motion "
            "`python` tool call (1-2 lines, concise). " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.20,
    ),
    SlotSpec(
        slot_id=1,
        branch_type="contingency_misalign",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=192,
        allow_fast_nominal_override=False,
        scenario_label="minor_misalignment",
        scenario_prompt=(
            "Assume the current action finishes with a small 1-3cm positional offset or clearance issue. Emit ONLY a "
            "concise corrective fine-alignment executable physical motion `python` tool call (1-2 lines). "
            + _API_HYGIENE_CONTRACT
        ),
        temperature=0.25,
    ),
    _PHASE_LIVE_FRESH_SLOT,
) + _PHASE_EXTRA_SLOTS


def _build_dual_speed_slots(phase: str, cfg: CAGConfig) -> Tuple[SlotSpec, ...]:
    """CAG Dual-Speed Async S2 slot matrix (`CAG_DUAL_SPEED=1`):
    - s0: `fast_nominal` (NoThink, `bg_max_tokens`, Motion-Only Continuation — sustains ~1s intra-subgoal fluidity)
    - s1: `deep_subgoal_next` (Thinking `deep_reasoning_effort`, `deep_max_tokens`, full conv + `[Progress Ledger]` + live RGB, `allow_perception_relocalize=True`)
    - s2: Phase-conditioned Deep Recovery (`deep_grasp_fail` on grasp_close, `deep_blocked_retract` on goto, `contingency_misalign` on other)
    - s3 (optional when `CAG_SLOTS>=4`): `live_fresh_fast` (NoThink, tightened `0.85/0.45` S1 gate)
    """
    fast_tok = max(64, int(cfg.bg_max_tokens))
    deep_tok = max(128, int(cfg.deep_max_tokens))
    deep_rec_tok = max(128, min(512, deep_tok))
    deep_eff = str(cfg.deep_reasoning_effort or "low").strip().lower() or "low"

    if phase == "grasp_close":
        s0 = SlotSpec(
            slot_id=0,
            branch_type="fast_nominal",
            enable_thinking=False,
            reasoning_effort=None,
            max_tokens=fast_tok,
            allow_fast_nominal_override=True,
            allow_perception_relocalize=False,
            scenario_label="grasp_ok",
            scenario_prompt=(
                "Assume the currently executing grasp-close SUCCEEDS cleanly (`holding=True`). Reuse already-computed 3D "
                "coordinates/variables from the REPL history (no perception calls) and emit ONLY the next-stage lift/carry "
                "physical motion `python` tool call (1-2 lines, concise). " + _API_HYGIENE_CONTRACT
            ),
            temperature=0.20,
        )
        s2 = SlotSpec(
            slot_id=2,
            branch_type="deep_grasp_fail",
            enable_thinking=True,
            reasoning_effort=deep_eff,
            max_tokens=deep_rec_tok,
            allow_fast_nominal_override=False,
            allow_perception_relocalize=True,
            scenario_label="grasp_fail",
            scenario_prompt=(
                "Assume the currently executing grasp-close FAILS (`holding=False`, gripper closed empty or object slipped). "
                "Do NOT lift or transport empty air. Reason over the `[Progress Ledger]` and live RGB to emit a safe "
                "recovery `python` tool call: open gripper and retract upward / re-approach above the target, OR call "
                "`find()`/`measure()` if the target shifted and needs relocalization. " + _DEEP_SUBGOAL_CONTRACT
            ),
            temperature=0.25,
        )
    elif phase == "goto":
        s0 = SlotSpec(
            slot_id=0,
            branch_type="fast_nominal",
            enable_thinking=False,
            reasoning_effort=None,
            max_tokens=fast_tok,
            allow_fast_nominal_override=True,
            allow_perception_relocalize=False,
            scenario_label="nominal_success",
            scenario_prompt=(
                "Assume the currently executing motion succeeds cleanly (`reached=True, blocked=False`). Reuse "
                "already-computed 3D coordinates/variables from the REPL history (no perception calls) and emit ONLY the "
                "next-stage executable physical motion `python` tool call (1-2 lines, concise). " + _API_HYGIENE_CONTRACT
            ),
            temperature=0.20,
        )
        s2 = SlotSpec(
            slot_id=2,
            branch_type="deep_blocked_retract",
            enable_thinking=True,
            reasoning_effort=deep_eff,
            max_tokens=deep_rec_tok,
            allow_fast_nominal_override=False,
            allow_perception_relocalize=True,
            scenario_label="blocked_retract",
            scenario_prompt=(
                "Assume the currently executing motion is BLOCKED by contact/collision or stops short (`blocked=True` or "
                "`reached=False`). Do NOT push further into the obstacle. Reason over the `[Progress Ledger]` and live RGB "
                "to emit a safe vertical clearance retract/re-approach `python` tool call (or grounded perception relocalization "
                "if the target pose is occluded/shifted). " + _DEEP_SUBGOAL_CONTRACT
            ),
            temperature=0.25,
        )
    else:
        s0 = SlotSpec(
            slot_id=0,
            branch_type="fast_nominal",
            enable_thinking=False,
            reasoning_effort=None,
            max_tokens=fast_tok,
            allow_fast_nominal_override=True,
            allow_perception_relocalize=False,
            scenario_label="nominal_success",
            scenario_prompt=(
                "Assume the currently executing action succeeds cleanly. Reuse already-computed 3D coordinates/variables "
                "from the REPL history (no perception calls) and emit ONLY the next-stage executable physical motion "
                "`python` tool call (1-2 lines, concise). " + _API_HYGIENE_CONTRACT
            ),
            temperature=0.20,
        )
        s2 = SlotSpec(
            slot_id=2,
            branch_type="contingency_misalign",
            enable_thinking=False,
            reasoning_effort=None,
            max_tokens=fast_tok,
            allow_fast_nominal_override=False,
            allow_perception_relocalize=False,
            scenario_label="minor_misalignment",
            scenario_prompt=(
                "Assume the current action finishes with a small 1-3cm positional offset or clearance issue. Emit ONLY a "
                "concise corrective fine-alignment executable physical motion `python` tool call (1-2 lines). "
                + _API_HYGIENE_CONTRACT
            ),
            temperature=0.25,
        )

    s1 = SlotSpec(
        slot_id=1,
        branch_type="deep_subgoal_next",
        enable_thinking=True,
        reasoning_effort=deep_eff,
        max_tokens=deep_tok,
        allow_fast_nominal_override=False,
        allow_perception_relocalize=True,
        scenario_label="deep_subgoal_next",
        scenario_prompt=(
            "Reason carefully over the full task goal, `[Progress Ledger]`, REPL history, and latest live RGB frames. "
            "Assume the currently executing cell finishes cleanly: decide the highest-value NEXT subgoal step! "
            "If the next target is already accurately localized in REPL variables, emit direct executable physical motion; "
            "if a new object/container/articulation must now be localized or verified visually before moving, emit a clean "
            "grounded perception relocalization cell (`find()`, `measure()`, `look()`, etc.). " + _DEEP_SUBGOAL_CONTRACT
        ),
        temperature=0.30,
    )
    s3 = SlotSpec(
        slot_id=3,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=fast_tok,
        allow_fast_nominal_override=False,
        allow_perception_relocalize=False,
        scenario_label="live_fresh_fast",
        scenario_prompt=(
            "Using the latest live RGB frames and already-computed REPL coordinates/variables (no perception calls), "
            "emit ONLY the NEXT distinct executable physical motion `python` tool call (1-2 lines, concise) after "
            "the currently executing cell finishes. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.35,
    )
    return (s0, s1, s2, s3)


def _derive_slot_effort_tier(slot: SlotSpec) -> str:
    """Resolve canonical effort tier (`low` | `medium` | `high`) for a CAG background slot."""
    explicit = _sanitize_effort_tier(slot.effort_tier)
    if explicit:
        return explicit
    if not slot.enable_thinking:
        return "low"
    eff = str(slot.reasoning_effort or "").strip().lower()
    if eff in ("high", "xhigh"):
        return "high"
    return "medium"


def _build_bg_effort_mix_slots(cfg: CAGConfig) -> Tuple[SlotSpec, ...]:
    """CAG Track B (`CAG_BG_EFFORT_MIX=1`): Variable-reasoning-intensity + complementary-role CAG slots.
    Eliminates homogeneous clones by pairing ultra-fast low-effort reflex continuation, mid-motion compact-CoT
    fresh-RGB adaptation, directional fine-alignment clearance, and contact-failure recovery."""
    min_low_tok = 256 if bool(getattr(cfg, "safe_macro_chunk_v2", False)) else 64
    low_tok = max(min_low_tok, min(512, int(cfg.bg_effort_low_max_tokens)))
    med_tok = max(128, min(2048, int(cfg.bg_effort_med_max_tokens)))
    use_mid_gate = bool(cfg.mid_motion_dispatch_s > 0.0)
    s0 = SlotSpec(
        slot_id=0,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=low_tok,
        allow_fast_nominal_override=True,
        scenario_label="nominal_success",
        scenario_prompt=(
            "Assume the currently executing motion block succeeds cleanly. Reuse already-computed 3D coordinates "
            "and variables from the REPL history (never call perception functions) and emit ONLY the next-stage "
            "executable physical motion `python` tool call (concise macro-block). " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.20,
        effort_tier="low",
        mid_motion_only=False,
    )
    s1 = SlotSpec(
        slot_id=1,
        branch_type="live_fresh_fast",
        enable_thinking=True,
        reasoning_effort="low",
        max_tokens=med_tok,
        scenario_label="live_fresh_mid_motion_med",
        scenario_prompt=(
            "Using the latest mid-motion live RGB frames and already-computed REPL coordinates/variables (no perception "
            "calls), briefly verify spatial alignment, clearance, and gripper state, then emit ONLY the NEXT distinct "
            "executable physical motion `python` tool call after the active cell completes. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.35,
        effort_tier="medium",
        mid_motion_only=use_mid_gate,
    )
    s2 = SlotSpec(
        slot_id=2,
        branch_type="contingency_misalign",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=low_tok,
        allow_fast_nominal_override=False,
        scenario_label="minor_misalignment",
        scenario_prompt=(
            "Assume the current motion finishes with a small 1-3cm lateral/vertical offset or stops slightly short of "
            "target. Emit ONLY a corrective clearance-first fine-alignment executable physical motion `python` tool "
            "call distinct from nominal continuation. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.35,
        effort_tier="low",
        mid_motion_only=False,
    )
    s3 = SlotSpec(
        slot_id=3,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=low_tok,
        scenario_label="live_fresh_mid_motion_fast",
        scenario_prompt=(
            "Using the latest live RGB frames and already-computed REPL coordinates/variables (no perception calls), "
            "emit ONLY the concise NEXT distinct executable physical motion `python` tool call (1-3 lines) after "
            "the active cell finishes. " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.45,
        effort_tier="low",
        mid_motion_only=use_mid_gate,
    )
    s4 = SlotSpec(
        slot_id=4,
        branch_type="contingency_recovery",
        enable_thinking=True,
        reasoning_effort="low",
        max_tokens=med_tok,
        allow_fast_nominal_override=False,
        scenario_label="contact_failure_retry",
        scenario_prompt=(
            "Assume the current motion encounters slip, blocked contact, or an empty grasp. Briefly reason about safe "
            "vertical clearance and emit ONLY a safe retract-and-retry executable physical motion `python` tool call. "
            + _API_HYGIENE_CONTRACT
        ),
        temperature=0.45,
        effort_tier="medium",
        mid_motion_only=False,
    )
    return (s0, s1, s2, s3, s4)


def _build_phase_diverse_slots(phase: str, cfg: CAGConfig) -> Tuple[SlotSpec, ...]:
    """CAG guard (`CAG_PHASE_DIVERSE_SLOTS=1`, default OFF): 4 fast NoThink (`max_tokens<=224`, `~1.0-1.5s`)
    100%-eligible semantically-diverse action slots + 5th phase-conditioned recovery slot.
    Eliminates slow 10.7s thinking decode drag, normal-turn-dead `blocked_retract` starvation in slots 0-3,
    and perception-triggering phrasing (`Inspect...`) so `supply_p50`, `multi_candidate_rate`, and `cag_hits` surge."""
    fast_tok = max(64, min(224, int(cfg.bg_max_tokens)))

    if phase == "grasp_close":
        s0_prompt = (
            "NOMINAL CONTINUATION (GRASP SUCCEEDED): Assume the active grasp closes securely on the object. "
            "Emit ONLY the 1-3 line next-stage lift-and-transport executable motion `python` tool call using "
            "existing REPL 3D coordinates. " + _API_HYGIENE_CONTRACT
        )
        s4 = SlotSpec(
            slot_id=4,
            branch_type="contingency_grasp_fail",
            enable_thinking=False,
            reasoning_effort=None,
            max_tokens=fast_tok,
            allow_fast_nominal_override=False,
            scenario_label="grasp_fail_retract",
            scenario_prompt=(
                "FAILURE-RECOVERY RETRACT (EMPTY GRASP / SLIP): Assume the active grasp closes empty or slips. "
                "Emit ONLY a safe open-gripper, lift-clear, and re-align retry executable motion `python` tool call. "
                + _API_HYGIENE_CONTRACT
            ),
            temperature=0.25,
            effort_tier="low",
        )
    elif phase == "goto":
        s0_prompt = (
            "NOMINAL CONTINUATION (APPROACH REACHED): Assume the active `goto` reaches its target cleanly. "
            "Emit ONLY the 1-3 line next physical phase (descend/grasp/release/transport) as an executable "
            "`python` tool call reusing existing REPL 3D coordinates. " + _API_HYGIENE_CONTRACT
        )
        s4 = SlotSpec(
            slot_id=4,
            branch_type="contingency_blocked_retract",
            enable_thinking=False,
            reasoning_effort=None,
            max_tokens=fast_tok,
            allow_fast_nominal_override=False,
            scenario_label="blocked_retract",
            scenario_prompt=(
                "FAILURE-RECOVERY RETRACT (BLOCKED / SHORT): Assume the active `goto` is blocked or stops short. "
                "Emit ONLY a safe upward `+Z` clearance retract and obstacle-avoiding retry `python` tool call. "
                + _API_HYGIENE_CONTRACT
            ),
            temperature=0.25,
            effort_tier="low",
        )
    else:
        s0_prompt = (
            "NOMINAL CONTINUATION: Assume the currently executing motion succeeds cleanly. Reuse existing "
            "REPL 3D coordinates and emit ONLY the 1-3 line next-stage executable motion `python` tool call. "
            + _API_HYGIENE_CONTRACT
        )
        s4 = SlotSpec(
            slot_id=4,
            branch_type="contingency_recovery",
            enable_thinking=False,
            reasoning_effort=None,
            max_tokens=fast_tok,
            allow_fast_nominal_override=False,
            scenario_label="recovery_retract",
            scenario_prompt=(
                "FAILURE-RECOVERY RETRACT: Assume the current motion slips, blocks, or loses alignment. "
                "Emit ONLY a safe retract-and-retry executable physical motion `python` tool call. "
                + _API_HYGIENE_CONTRACT
            ),
            temperature=0.25,
            effort_tier="low",
        )

    s0 = SlotSpec(
        slot_id=0,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=fast_tok,
        allow_fast_nominal_override=True,
        scenario_label="nominal_continuation",
        scenario_prompt=s0_prompt,
        temperature=0.15,
        effort_tier="low",
    )
    s1 = SlotSpec(
        slot_id=1,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=fast_tok,
        allow_fast_nominal_override=False,
        scenario_label="fine_local_adjust",
        scenario_prompt=(
            "DIRECT MOTION ONLY (FINE LOCAL ALIGNMENT): Using the latest live RGB frames and existing REPL 3D "
            "coordinates (ZERO perception calls), emit ONLY a 1-3 line precise 1.5-4cm local corrective "
            "`robot.goto(...)` or gripper alignment `python` tool call strictly distinct from the active cell. "
            + _API_HYGIENE_CONTRACT
        ),
        temperature=0.25,
        effort_tier="low",
    )
    s2 = SlotSpec(
        slot_id=2,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=fast_tok,
        allow_fast_nominal_override=False,
        scenario_label="next_subgoal_fast",
        scenario_prompt=(
            "DIRECT MOTION ONLY (NEXT-SUBGOAL CONTINUATION): Using the latest live RGB frames and existing REPL "
            "3D coordinates (ZERO perception calls), emit ONLY the 1-3 line next physical subgoal motion "
            "`python` tool call strictly distinct from both the active cell and minor tweaks. "
            + _API_HYGIENE_CONTRACT
        ),
        temperature=0.45,
        effort_tier="low",
    )
    s3 = SlotSpec(
        slot_id=3,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=fast_tok,
        allow_fast_nominal_override=True,
        scenario_label="approach_clearance",
        scenario_prompt=(
            "ALTERNATE NOMINAL CLEARANCE APPROACH: Assume the active motion succeeds and propose a clean "
            "higher-clearance or re-centered 1-3 line next-stage executable motion `python` tool call reusing "
            "existing REPL 3D coordinates (ZERO perception calls). " + _API_HYGIENE_CONTRACT
        ),
        temperature=0.35,
        effort_tier="low",
    )
    return (s0, s1, s2, s3, s4)


@dataclass(frozen=True)
class _PrevMotionContext:
    hard_epoch: int = 0
    motion_seq: int = 0
    primary_rgb: Any = None
    wrist_rgb: Any = None
    left_wrist_rgb: Any = None
    tcp_xyz: Optional[Tuple[float, float, float]] = None
    arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
    holding: Optional[bool] = None
    arms_holding: Optional[Dict[str, Optional[bool]]] = None
    action_summary: str = ""
    motion_start_ts: float = 0.0
    motion_duration_s: float = 0.0
    exec_status: str = "ok"
    reached: Optional[bool] = None
    blocked: Optional[bool] = None




_RECOVERY_ONLY_BRANCH_TYPES = frozenset({
    "contingency_blocked_retract",
    "contingency_grasp_fail",
    "contingency_recovery",
})


def _parse_streaming_join_cap_s() -> float:
    """CAG Track 7.2B opt-in env `CAG_STREAMING_JOIN_CAP_S` (default 0.0 = OFF, hard-capped at 2.5s)."""
    raw = os.environ.get("CAG_STREAMING_JOIN_CAP_S", "")
    if not str(raw).strip():
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return min(2.5, val)


@dataclass
class _InFlightRecord:
    req_id: str
    slot_id: int
    branch_type: str
    obs_epoch: int
    hard_epoch: int
    spawn_ts: float
    turn_seq: int = 0
    soft_epoch: int = 0
    enable_thinking: bool = False
    effort_tier: str = ""
    mid_motion_dispatched: bool = False
    task: Optional[asyncio.Task[Any]] = None
    first_tok_ts: Optional[float] = None


class ContinuousS2Scheduler:
    """Clock 1: True continuous staggered concurrent S2 generator daemon."""

    def __init__(
        self,
        cfg: CAGConfig,
        pool: CandidatePool,
        timeline: CAGTimelineLogger,
        *,
        endpoints: Sequence[str],
        model: str,
        api_key: str,
        ca_file: Optional[str] = None,
        admission: Any = None,
        async_transport: Any = None,
    ) -> None:
        self._cfg = cfg
        self._pool = pool
        self._timeline = timeline
        self._endpoints = tuple(str(u).strip() for u in endpoints if str(u).strip())
        self._model = str(model or "").strip()
        self._api_key = str(api_key or "EMPTY")
        self._ca_file = ca_file
        self._admission = admission
        self._async_transport = async_transport

        # Credential isolation for optional dedicated fast-nominal endpoints (NEVER inherit main api_key!)
        self._fast_nom_endpoints = cfg.fast_nominal_bases
        self._fast_nom_model = cfg.fast_nominal_model
        if self._fast_nom_endpoints:
            main_origins = {_url_origin(u) for u in self._endpoints}
            fn_origins = {_url_origin(u) for u in self._fast_nom_endpoints}
            if cfg.fast_nominal_api_key:
                self._fast_nom_api_key = cfg.fast_nominal_api_key
            elif fn_origins and fn_origins.issubset(main_origins):
                self._fast_nom_api_key = self._api_key
            else:
                self._fast_nom_api_key = "EMPTY"
        else:
            self._fast_nom_api_key = self._api_key

        self._dual_speed_matrices: Dict[str, Tuple[SlotSpec, ...]] = {
            "grasp_close": _build_dual_speed_slots("grasp_close", cfg),
            "goto": _build_dual_speed_slots("goto", cfg),
            "other": _build_dual_speed_slots("other", cfg),
        }
        self._bg_effort_mix_slots: Tuple[SlotSpec, ...] = _build_bg_effort_mix_slots(cfg)
        self._phase_diverse_matrices: Dict[str, Tuple[SlotSpec, ...]] = {
            "grasp_close": _build_phase_diverse_slots("grasp_close", cfg),
            "goto": _build_phase_diverse_slots("goto", cfg),
            "other": _build_phase_diverse_slots("other", cfg),
        }
        if cfg.dual_speed_enabled:
            slot_matrix = self._dual_speed_matrices["other"]
        elif cfg.phase_matrix_enabled:
            slot_matrix = PHASE_OTHER_MATRIX
        elif cfg.bg_effort_mix_enabled:
            slot_matrix = self._bg_effort_mix_slots
        elif cfg.phase_diverse_slots:
            slot_matrix = self._phase_diverse_matrices["other"]
        elif cfg.rolling_live_fresh:
            slot_matrix = HYPERFLUID_SLOT_MATRIX
        else:
            slot_matrix = DEFAULT_SLOT_MATRIX
        self._slots = slot_matrix[: max(1, min(len(slot_matrix), cfg.concurrency))]
        self._effective_concurrency = len(self._slots)
        self._state_lock = threading.RLock()
        self._pool_cond = threading.Condition(self._state_lock)
        self._live_snap = LiveObsSnapshot()
        self._commit_motion_floor_by_key: Dict[Tuple[int, int, int], int] = {}
        self._prev_motion = _PrevMotionContext()
        self._prev_motion_outcome_tuple: Optional[Tuple[Optional[bool], Optional[bool], int, int]] = None
        if hasattr(pool, "_bind_authoritative_outcome_scheduler"):
            pool._bind_authoritative_outcome_scheduler(self)
        self._armed = False  # Armed after Turn 1 completes (preserves Turn-1 Deep-CoT Anchor!)
        self._context_invalidated = False  # Pauses spawning after hard_invalidate until fresh conv arrives!
        self._spawn_paused_for_non_action = False  # CAG: Pauses NEW spawns during zero-motion perception without aborting streaming deep_subgoal_next!
        self._soft_epoch: int = 0  # ENG-guard: Monotonic soft-invalidation epoch blocking racing pre-perception non-deep admissions!
        self._live_s2_active = False  # Suppresses background spawns while live S2 K=5 is thinking!
        # CAG: Post-carry clean-motion state & perception-streak spawn pause
        self._prev_carry_clean_scalar: bool = False
        self._prev_carry_clean_arms: FrozenSet[str] = frozenset()
        self._perc_streak_paused: bool = False
        self._perc_streak_pause_count: int = 0
        self._cancel_inflight_on_live_s2: bool = _env_bool(
            "CAG_CANCEL_INFLIGHT_ON_LIVE_S2", not bool(cfg.dual_speed_enabled)
        )
        self._cancelled_on_live_s2: int = 0
        # CAG Track B telemetry & mid-motion fresh-RGB dispatch state (guarded by _state_lock)
        self._motion_durations_s: List[float] = []
        self._macro_primitives_counts: List[int] = []
        self._active_motion_start_ts: float = 0.0
        self._motion_start_rgb_ts: float = 0.0
        self._mid_motion_dispatched_key: Tuple[int, int] = (0, 0)
        self._mid_motion_dispatched_slots: Set[int] = set()
        self._mid_motion_fresh_spawned: int = 0
        self._mid_motion_fresh_admitted: int = 0
        self._closed = False
        self._disabled_due_to_error = False
        self._init_error = ""
        self._req_seq = 0
        self._rr_slot_cursor = 0
        self._rr_ep_cursor = 0
        self._ep_lru_seq = 0
        self._ep_last_used: Dict[int, int] = {}
        self._fast_nom_ep_lru_seq = 0
        self._fast_nom_ep_last_used: Dict[int, int] = {}
        self._last_spawn_ts = 0.0
        self._last_spawn_obs_epoch = -1
        self._inflight: Dict[str, _InFlightRecord] = {}
        self._inflight_slots: Set[int] = set()
        self._arrival_seq = 0

        # Telemetry counters
        self._spawned_total = 0
        self._completed_total = 0
        self._cancelled_total = 0
        self._failed_total = 0
        self._prompt_tokens_total = 0
        self._completion_tokens_total = 0
        self._inflight_samples: List[int] = []
        self._supply_done_ts: List[float] = []
        self._nothink_latencies: "collections.deque[float]" = collections.deque(maxlen=32)

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_client: Optional[httpx.AsyncClient] = None
        self._active_tasks: Optional[Set[asyncio.Task[Any]]] = None
        self._wake_event: Optional[asyncio.Event] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # CAG guard: Uncontended tiny leaf lock mirroring `(hard_epoch, active_motion_seq)` and
        # monotonic `motion_outcome` version so O(1) visual polling NEVER contends with `_state_lock` image copies!
        self._meta_mirror_lock = threading.Lock()
        self._mirror_hard_epoch: int = 0
        self._mirror_motion_seq: int = 0
        self._mirror_outcome_ver: int = 0
        self._mirror_outcome: Optional[Tuple[Optional[bool], Optional[bool], int, int]] = None
        # CAG NEW guard / CAG: Bounded identity ring + per-camera latest map linking scheduler-published RGB
        # arrays to their C-level immutable `(bytes, (H, W, 3))` snapshots taken BEFORE exposure (immune to `setflags(write=True)`
        # AND never evicting a carried-over wrist camera during primary-only updates!).
        self._owned_frozen_rgbs: "collections.deque[Tuple[Any, bytes, Tuple[int, int, int]]]" = collections.deque(
            maxlen=24
        )
        self._latest_cam_immut_bytes: Dict[str, Tuple[Any, bytes, Tuple[int, int, int]]] = {}

    def lookup_owned_frozen_rgb_bytes(self, raw: Any) -> Optional[Tuple[bytes, Tuple[int, int, int]]]:
        """CAG/8.2 NEW guard: O(1) lookup returning a C-immutable `(bytes, (H, W, 3))` snapshot for a published RGB image."""
        if not isinstance(raw, (np.ndarray, Image.Image)):
            return None
        with self._meta_mirror_lock:
            for arr, immut_bytes, shape in self._latest_cam_immut_bytes.values():
                if raw is arr:
                    return immut_bytes, shape
            for arr, immut_bytes, shape in self._owned_frozen_rgbs:
                if raw is arr:
                    return immut_bytes, shape
        return None

    def is_owned_frozen_rgb(self, raw: Any) -> bool:
        """CAG NEW guard: O(1) identity check that `raw` has a C-immutable snapshot registered by this scheduler."""
        return self.lookup_owned_frozen_rgb_bytes(raw) is not None

    def fast_motion_meta(self) -> Tuple[int, int]:
        """CAG guard: Uncontended O(1) read of `(hard_epoch, active_motion_seq)` without touching `_state_lock`."""
        with self._meta_mirror_lock:
            return self._mirror_hard_epoch, self._mirror_motion_seq

    def fast_outcome_state(self) -> Tuple[int, Optional[Tuple[Optional[bool], Optional[bool], int, int]]]:
        """CAG guard: Uncontended O(1) read of `(outcome_ver, authenticated_outcome_tuple)`."""
        with self._meta_mirror_lock:
            return self._mirror_outcome_ver, self._mirror_outcome

    def note_active_motion_seq(self, motion_seq: int) -> None:
        """CAG guard: Monotonically advance mirrored `active_motion_seq` as soon as a new motion starts."""
        if type(motion_seq) is int and motion_seq > 0:
            with self._meta_mirror_lock:
                self._mirror_motion_seq = max(self._mirror_motion_seq, motion_seq)

    @property
    def disabled_due_to_error(self) -> bool:
        with self._state_lock:
            return self._disabled_due_to_error

    @property
    def init_error(self) -> str:
        with self._state_lock:
            return self._init_error

    def start(self) -> None:
        with self._state_lock:
            if self._closed or self._disabled_due_to_error or self._thread is not None:
                return
            self._stop_event.clear()
            th = threading.Thread(target=self._thread_main, name="cag-s2-scheduler", daemon=True)
            self._thread = th
        try:
            th.start()
        except BaseException as exc:
            with self._state_lock:
                self._thread = None
                self._init_error = type(exc).__name__
                self._disabled_due_to_error = True
                self._armed = False
                self._pool_cond.notify_all()

    def arm(self) -> None:
        with self._state_lock:
            if not self._closed and not self._disabled_due_to_error:
                self._armed = True
        self._notify_loop()

    def pause(self) -> None:
        with self._state_lock:
            self._armed = False
        self._notify_loop()

    def pause_for_live_s2(self) -> None:
        """v3.9.1  + CAG : Suppress background spawns AND (under CAG_CANCEL_INFLIGHT_ON_LIVE_S2)
        immediately cancel obsolete in-flight background CAG streams + bump `_soft_epoch` + drain stale non-deep
        pool entries so live `K=5` BoK racers get 100% uncontended vLLM bandwidth with zero post-cancel admission race!"""
        stale_tasks: List[asyncio.Task[Any]] = []
        removed: List[_PoolEntry] = []
        loop: Optional[asyncio.AbstractEventLoop] = None
        with self._state_lock:
            self._live_s2_active = True
            if self._cancel_inflight_on_live_s2:
                self._soft_epoch += 1
                preserve_deep = bool(self._cfg.dual_speed_enabled and self._cfg.deep_max_turn_age > 0)
                if preserve_deep:
                    # Lock order: _state_lock -> _pool._lock (strict DAG, zero cycle)
                    removed, _ = self._pool.drain_non_deep(
                        current_turn_seq=self._live_snap.turn_seq,
                        deep_max_turn_age=self._cfg.deep_max_turn_age,
                    )
                    stale_tasks = [
                        rec.task
                        for rec in self._inflight.values()
                        if rec.branch_type not in _DEEP_SUBGOAL_BRANCH_TYPES
                        and rec.task is not None
                        and not rec.task.done()
                    ]
                else:
                    # CAG Fast-First (`dual_speed_enabled=False`): drain ALL stale pre-live-S2 entries & cancel ALL obsolete streams!
                    removed, _ = self._pool.drain_non_deep(current_turn_seq=0, deep_max_turn_age=-1)
                    stale_tasks = [
                        rec.task
                        for rec in self._inflight.values()
                        if rec.task is not None and not rec.task.done()
                    ]
                self._cancelled_on_live_s2 += len(stale_tasks)
                loop = self._loop
                self._pool_cond.notify_all()
        for c in removed:
            self._pool._record_evict(c, "superseded_turn")
        if loop is not None and stale_tasks:
            for t in stale_tasks:
                try:
                    loop.call_soon_threadsafe(t.cancel)
                except RuntimeError:
                    pass
        self._notify_loop()

    def resume_after_live_s2(self) -> None:
        """Resume Clock-1 spawning once live S2 fallback completes."""
        with self._state_lock:
            self._live_s2_active = False
        self._notify_loop()

    @property
    def armed(self) -> bool:
        with self._state_lock:
            return self._armed

    @property
    def is_context_invalidated(self) -> bool:
        with self._state_lock:
            return self._context_invalidated

    def latest_snapshot(self) -> LiveObsSnapshot:
        with self._state_lock:
            return self._live_snap

    def set_perc_streak_paused(self, paused: bool) -> None:
        """CAG: Pause NEW background action-CAG spawns on consecutive perception streaks
        without flushing already-valid pool entries; immediately resumes on action commit or reset."""
        want = bool(paused and self._cfg.pause_on_perc_streak)
        with self._state_lock:
            if want and not self._perc_streak_paused:
                self._perc_streak_pause_count += 1
            self._perc_streak_paused = want
        if not want:
            self._notify_loop()

    def atomic_consume_candidate(
        self,
        req_id: str,
        *,
        expected_hard_epoch: int,
        expected_obs_epoch: int,
        post_state_info: Optional[Mapping[str, Any]] = None,
        max_obs_age_s: Optional[float] = None,
        deadline: Optional[float] = None,
        stop: Callable[[], bool] = lambda: False,
        commit_lock: Optional[threading.Lock] = None,
        pre_pop_guard: Optional[Callable[[], bool]] = None,
        on_pop_commit: Optional[Callable[[], None]] = None,
        allow_stale_contingency: bool = True,
        allow_depth2_stale_exempt: bool = False,
        visual_release_verified_by_s1: bool = False,
    ) -> Tuple[Optional[CAGCandidate], LiveObsSnapshot]:
        """guard & E-guard & CAG guard: Normalize caller inputs & config floats and check external `stop` strictly
        BEFORE locks; enforce `expected_hard_epoch`, `expected_obs_epoch`, and optional `commit_lock`/`pre_pop_guard`
        atomically under `_state_lock -> _pool._lock [-> commit_lock]` so cancellation NEVER destructively pops!"""
        req_id_s = _plain_str(req_id)
        exp_hard = _strict_int(expected_hard_epoch)
        if exp_hard is None:
            return None, self.latest_snapshot()
        exp_obs = _strict_int(expected_obs_epoch)
        if exp_obs is None:
            return None, self.latest_snapshot()
        dl_f: Optional[float] = None
        if deadline is not None:
            dl_f = _strict_finite_float(deadline)
            if dl_f is None:
                return None, self.latest_snapshot()
        eff_obs_override: Optional[float] = None
        if max_obs_age_s is not None:
            eff_obs_override = _strict_finite_float(max_obs_age_s)
            if eff_obs_override is None or eff_obs_override <= 0.0:
                return None, self.latest_snapshot()
        post = _detach_post_state_info(post_state_info)
        ttl_s = _plain_float(self._cfg.ttl_s)
        max_tcp_drift_m = _plain_float(self._cfg.max_tcp_drift_m)

        if stop():
            return None, self.latest_snapshot()
        deferred_evicts: List[Tuple[_PoolEntry, str]] = []
        consumed: Optional[CAGCandidate] = None
        with self._state_lock:
            with self._pool._lock:
                snap = self._live_snap
                if not (
                    self._closed
                    or self._stop_event.is_set()
                    or self._context_invalidated
                    or snap.hard_epoch != exp_hard
                    or snap.obs_epoch != exp_obs
                ):
                    merged = _merge_authoritative_snap_state(snap, post)
                    if merged is not None:
                        eff_hold, eff_arms_hold, eff_tcp, eff_arms_tcp, post_tcp_extra, post_arms_tcp_extra = merged

                        def _do_pop() -> Optional[CAGCandidate]:
                            if pre_pop_guard is not None and not pre_pop_guard():
                                return None
                            cand_out = self._pool.consume(
                                req_id_s,
                                expected_hard_epoch=snap.hard_epoch,
                                expected_obs_epoch=snap.obs_epoch,
                                current_turn_seq=snap.turn_seq,
                                current_motion_seq=snap.motion_seq,
                                deadline=dl_f,
                                live_holding=eff_hold,
                                live_arms_holding=eff_arms_hold,
                                live_in_motion=bool(snap.is_in_motion),
                                check_holding=True,
                                live_tcp=eff_tcp,
                                live_arms_tcp=eff_arms_tcp,
                                post_tcp_extra=post_tcp_extra,
                                post_arms_tcp_extra=post_arms_tcp_extra,
                                check_tcp=True,
                                ttl_s=ttl_s,
                                max_obs_age_s=eff_obs_override,
                                max_tcp_drift_m=max_tcp_drift_m,
                                defer_evict_log=deferred_evicts,
                                allow_stale_contingency=bool(allow_stale_contingency),
                                allow_depth2_stale_exempt=bool(allow_depth2_stale_exempt),
                                visual_release_verified_by_s1=bool(visual_release_verified_by_s1),
                                live_snap_for_vrv=snap,
                            )
                            if cand_out is not None and on_pop_commit is not None:
                                on_pop_commit()
                            return cand_out

                        if commit_lock is not None:
                            with commit_lock:
                                consumed = _do_pop()
                        else:
                            consumed = _do_pop()
        # guard: Log deferred evictions strictly AFTER BOTH `_state_lock` and `_pool._lock` have exited!
        for ev_ent, ev_r in deferred_evicts:
            self._pool._record_evict(ev_ent, ev_r)
        return consumed, snap


    def record_motion_outcome(
        self,
        *,
        motion_seq: int,
        duration_s: float,
        exec_status: str = "ok",
        reached: Optional[bool] = None,
        blocked: Optional[bool] = None,
        origin_hard_epoch: Optional[int] = None,
        post_tcp: Optional[Tuple[float, float, float]] = None,
        post_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        post_holding: Optional[bool] = None,
        post_arms_holding: Optional[Mapping[str, Optional[bool]]] = None,
        arm: Optional[str] = None,
    ) -> None:
        # guard: Strict exact-`int` `origin_hard_epoch` (unconditionally rejects `"1"`, `1.9`, `True`, `None`!)
        if type(origin_hard_epoch) is not int:
            return
        try:
            orig_he = origin_hard_epoch
            m_seq_i = _plain_int(motion_seq)
        except (TypeError, ValueError, OverflowError):
            return
        safe_st = _sanitize_status_reason(exec_status)
        dur = max(0.0, float(duration_s)) if math.isfinite(float(duration_s)) else 0.0
        norm_reached = _plain_bool(reached)
        norm_blocked = _plain_bool(blocked)
        with self._state_lock:
            pm = self._prev_motion
            cur_he = self._live_snap.hard_epoch
            if (
                pm.motion_seq > 0
                and pm.motion_seq == m_seq_i
                and pm.hard_epoch == cur_he
                and orig_he == cur_he
            ):
                new_reached = norm_reached if norm_reached is not None else pm.reached
                new_blocked = norm_blocked if norm_blocked is not None else pm.blocked
                self._prev_motion = _PrevMotionContext(
                    hard_epoch=cur_he,
                    motion_seq=m_seq_i,
                    primary_rgb=pm.primary_rgb,
                    wrist_rgb=pm.wrist_rgb,
                    left_wrist_rgb=pm.left_wrist_rgb,
                    tcp_xyz=pm.tcp_xyz,
                    arms_tcp=pm.arms_tcp,
                    holding=pm.holding,
                    arms_holding=pm.arms_holding,
                    action_summary=pm.action_summary,
                    motion_start_ts=pm.motion_start_ts,
                    motion_duration_s=dur,
                    exec_status=safe_st,
                    reached=new_reached,
                    blocked=new_blocked,
                )
                self._prev_motion_outcome_tuple = (new_blocked, new_reached, cur_he, m_seq_i)
                with self._meta_mirror_lock:
                    self._mirror_hard_epoch = cur_he
                    self._mirror_outcome_ver += 1
                    self._mirror_outcome = (new_blocked, new_reached, cur_he, m_seq_i)
                cur_snap = self._live_snap
                # CAG: Compute general-physics post-carry clean-motion authorization
                # (>= 5cm displacement while continuously holding, clean exec_status=="ok", reached=True, blocked=False).
                new_carry_scalar = False
                new_carry_arms_set: Set[str] = set()
                clean_carry_base = (safe_st == "ok" and new_reached is True and new_blocked is False)
                if clean_carry_base:
                    eff_post_tcp = post_tcp if _is_finite_xyz(post_tcp) else cur_snap.tcp_xyz
                    norm_post_h = _plain_bool(post_holding) if post_holding is not None else None
                    eff_post_ah: Dict[str, Optional[bool]] = {}
                    if isinstance(cur_snap.arms_holding, Mapping):
                        for _ak, _av in cur_snap.arms_holding.items():
                            if isinstance(_ak, str):
                                _aks = _ak.strip().lower()
                                if _aks in ("left", "right"):
                                    eff_post_ah[_aks] = _plain_bool(_av) if _av is not None else None
                    if isinstance(post_arms_holding, Mapping):
                        for _ak, _av in post_arms_holding.items():
                            if isinstance(_ak, str):
                                _aks = _ak.strip().lower()
                                if _aks in ("left", "right") and _av is not None:
                                    eff_post_ah[_aks] = _plain_bool(_av)
                    eff_post_atcp: Dict[str, Tuple[float, float, float]] = {}
                    if isinstance(cur_snap.arms_tcp, Mapping):
                        for _ak, _av in cur_snap.arms_tcp.items():
                            if isinstance(_ak, str) and _is_finite_xyz(_av):
                                eff_post_atcp[_ak.strip().lower()] = (float(_av[0]), float(_av[1]), float(_av[2]))
                    if isinstance(post_arms_tcp, Mapping):
                        for _ak, _av in post_arms_tcp.items():
                            if isinstance(_ak, str) and _is_finite_xyz(_av):
                                eff_post_atcp[_ak.strip().lower()] = (float(_av[0]), float(_av[1]), float(_av[2]))
                    pm_ah = pm.arms_holding if isinstance(pm.arms_holding, Mapping) else None
                    pm_atcp = pm.arms_tcp if isinstance(pm.arms_tcp, Mapping) else None
                    if pm_ah and pm_atcp:
                        for _an in ("left", "right"):
                            _pre_h_a = _plain_bool(pm_ah.get(_an))
                            _post_h_arg = _plain_bool(post_arms_holding.get(_an)) if isinstance(post_arms_holding, Mapping) else None
                            _post_h_a = eff_post_ah.get(_an)
                            _still_held_a = (
                                _pre_h_a is True
                                and _post_h_arg is not False
                                and _post_h_a is not False
                                and (_post_h_a is True or _post_h_arg is True or _pre_h_a is True)
                            )
                            _pre_xyz_a = pm_atcp.get(_an)
                            _post_xyz_a = eff_post_atcp.get(_an)
                            if (
                                _still_held_a
                                and _is_finite_xyz(_pre_xyz_a)
                                and _is_finite_xyz(_post_xyz_a)
                                and math.dist(_pre_xyz_a, _post_xyz_a) >= 0.05
                            ):
                                new_carry_arms_set.add(_an)
                    is_dual_snap = bool(pm_ah) and (not bool(self._cfg.single_arm_topology))
                    if not is_dual_snap:
                        _pre_h_s = _plain_bool(pm.holding)
                        _snap_h_s = _plain_bool(cur_snap.holding)
                        _still_held_s = (
                            _pre_h_s is True
                            and norm_post_h is not False
                            and _snap_h_s is not False
                            and (norm_post_h is True or _snap_h_s is True or _pre_h_s is True)
                        )
                        if (
                            _still_held_s
                            and _is_finite_xyz(pm.tcp_xyz)
                            and _is_finite_xyz(eff_post_tcp)
                            and math.dist(pm.tcp_xyz, eff_post_tcp) >= 0.05
                        ):
                            new_carry_scalar = True
                self._prev_carry_clean_scalar = new_carry_scalar
                self._prev_carry_clean_arms = frozenset(new_carry_arms_set)
                if cur_snap.hard_epoch == cur_he:
                    self._live_snap = LiveObsSnapshot(
                        obs_epoch=cur_snap.obs_epoch,
                        hard_epoch=cur_snap.hard_epoch,
                        turn_seq=cur_snap.turn_seq,
                        motion_seq=cur_snap.motion_seq,
                        committed_seq=cur_snap.committed_seq,
                        obs_ts=cur_snap.obs_ts,
                        rgb_ts=cur_snap.rgb_ts,
                        primary_rgb_ts=cur_snap.primary_rgb_ts,
                        wrist_rgb_ts=cur_snap.wrist_rgb_ts,
                        left_wrist_rgb_ts=cur_snap.left_wrist_rgb_ts,
                        primary_rgb=cur_snap.primary_rgb,
                        wrist_rgb=cur_snap.wrist_rgb,
                        left_wrist_rgb=cur_snap.left_wrist_rgb,
                        projectors=cur_snap.projectors,
                        tcp_xyz=cur_snap.tcp_xyz,
                        arms_tcp=cur_snap.arms_tcp,
                        holding=cur_snap.holding,
                        arms_holding=cur_snap.arms_holding,
                        active_summary=cur_snap.active_summary,
                        active_code=cur_snap.active_code,
                        active_actions=cur_snap.active_actions,
                        conv_wire=cur_snap.conv_wire,
                        tools=cur_snap.tools,
                        task_description=cur_snap.task_description,
                        is_in_motion=cur_snap.is_in_motion,
                        progress_ledger=cur_snap.progress_ledger,
                        last_motion_reached=new_reached,
                        last_motion_blocked=new_blocked,
                        last_motion_outcome_seq=m_seq_i,
                        prev_carry_clean_scalar=self._prev_carry_clean_scalar,
                        prev_carry_clean_arms=self._prev_carry_clean_arms,
                    )
                if math.isfinite(dur) and 0.0 < dur <= 120.0:
                    self._motion_durations_s.append(dur)
                    if len(self._motion_durations_s) > 64:
                        self._motion_durations_s = self._motion_durations_s[-64:]

    def build_delta_s1_context(
        self,
        snap: LiveObsSnapshot,
        post_state_info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Build `(prev_frame, delta_telemetry)` matching `spec` interface for Delta-Frame S1 (guard: epoch-bound & deep-copied!)."""
        with self._state_lock:
            pm = self._prev_motion
        if pm.motion_seq <= 0 or pm.hard_epoch != snap.hard_epoch:
            return None, None
        prev_imgs: Dict[str, Any] = {}
        if _has_valid_rgb_image(pm.primary_rgb):
            prev_imgs["primary"] = _copy_rgb(pm.primary_rgb)
        if _has_valid_rgb_image(pm.wrist_rgb):
            prev_imgs["wrist"] = _copy_rgb(pm.wrist_rgb)
        if _has_valid_rgb_image(pm.left_wrist_rgb):
            prev_imgs["left_wrist"] = _copy_rgb(pm.left_wrist_rgb)
        prev_frame: Optional[Dict[str, Any]] = prev_imgs if prev_imgs else None

        cur_tcp = snap.tcp_xyz
        cur_arms_tcp = snap.arms_tcp
        cur_hold = snap.holding
        cur_arms_hold = snap.arms_holding
        if post_state_info:
            ph = _plain_bool(post_state_info.get("holding"))
            if cur_hold is None and ph is not None:
                cur_hold = ph
            if cur_arms_hold is None and isinstance(post_state_info.get("arms_holding"), Mapping):
                cur_arms_hold = {str(k): _plain_bool(v) for k, v in post_state_info["arms_holding"].items()}

        dtcp_xyz: Any = None
        dtcp_m: Optional[float] = None
        if pm.arms_tcp and cur_arms_tcp:
            arm_d: Dict[str, List[float]] = {}
            max_d = 0.0
            for ak in ("left", "right"):
                p0 = pm.arms_tcp.get(ak)
                p1 = cur_arms_tcp.get(ak)
                if _is_finite_xyz(p0) and _is_finite_xyz(p1):
                    dvec = [round(float(p1[i]) - float(p0[i]), 4) for i in range(3)]  # type: ignore[index]
                    arm_d[ak] = dvec
                    max_d = max(max_d, math.sqrt(dvec[0] ** 2 + dvec[1] ** 2 + dvec[2] ** 2))
            if arm_d:
                dtcp_xyz = arm_d
                dtcp_m = round(max_d, 4)
        elif _is_finite_xyz(pm.tcp_xyz) and _is_finite_xyz(cur_tcp):
            dvec = [round(float(cur_tcp[i]) - float(pm.tcp_xyz[i]), 4) for i in range(3)]  # type: ignore[index]
            dtcp_xyz = dvec
            dtcp_m = round(math.sqrt(dvec[0] ** 2 + dvec[1] ** 2 + dvec[2] ** 2), 4)

        hold_prev: Any = dict(pm.arms_holding) if pm.arms_holding else pm.holding
        hold_curr: Any = dict(cur_arms_hold) if cur_arms_hold else cur_hold
        delta_tel: Dict[str, Any] = {
            "last_action": str(pm.action_summary or snap.active_summary or "")[:180],
            "delta_tcp_xyz": dtcp_xyz,
            "dtcp_xyz": dtcp_xyz,
            "delta_tcp_m": dtcp_m,
            "tcp_prev": ([round(float(v), 4) for v in pm.tcp_xyz] if _is_finite_xyz(pm.tcp_xyz) else None),
            "tcp_curr": ([round(float(v), 4) for v in cur_tcp] if _is_finite_xyz(cur_tcp) else None),
            "holding_prev": hold_prev,
            "holding_curr": hold_curr,
            "arms_holding_prev": (dict(pm.arms_holding) if pm.arms_holding else None),
            "arms_holding_curr": (dict(cur_arms_hold) if cur_arms_hold else None),
            "motion_duration_s": round(float(pm.motion_duration_s), 3),
            "exec_status": str(pm.exec_status or "ok"),
            "reached": pm.reached,
            "blocked": pm.blocked,
            "progress_ledger": (_detach_json_value(snap.progress_ledger) if snap.progress_ledger else None),
        }
        return prev_frame, delta_tel

    def submit_background_coro(self, coro: Any) -> Any:
        """Schedule a pure-async coroutine (ZERO session/IK access!) on the persistent scheduler event loop."""
        with self._state_lock:
            loop = self._loop
            if self._closed or self._stop_event.is_set() or loop is None:
                if inspect.iscoroutine(coro):
                    coro.close()
                return None
        try:
            return asyncio.run_coroutine_threadsafe(coro, loop)
        except RuntimeError:
            if inspect.iscoroutine(coro):
                coro.close()
            return None

    def arrival_seq(self) -> int:
        with self._state_lock:
            return self._arrival_seq

    def update_progress_ledger(self, ledger: Optional[Mapping[str, Any]]) -> LiveObsSnapshot:
        """CAG: Publish sanitized immutable episode progress ledger for Deep Async S2 & Subgoal-Aware S1."""
        san = _sanitize_progress_ledger(ledger)
        with self._state_lock:
            prev = self._live_snap
            snap = LiveObsSnapshot(
                obs_epoch=prev.obs_epoch,
                hard_epoch=prev.hard_epoch,
                turn_seq=prev.turn_seq,
                motion_seq=prev.motion_seq,
                committed_seq=prev.committed_seq,
                obs_ts=prev.obs_ts,
                rgb_ts=prev.rgb_ts,
                primary_rgb_ts=prev.primary_rgb_ts,
                wrist_rgb_ts=prev.wrist_rgb_ts,
                left_wrist_rgb_ts=prev.left_wrist_rgb_ts,
                primary_rgb=prev.primary_rgb,
                wrist_rgb=prev.wrist_rgb,
                left_wrist_rgb=prev.left_wrist_rgb,
                projectors=prev.projectors,
                tcp_xyz=prev.tcp_xyz,
                arms_tcp=prev.arms_tcp,
                holding=prev.holding,
                arms_holding=prev.arms_holding,
                active_summary=prev.active_summary,
                active_code=prev.active_code,
                active_actions=prev.active_actions,
                conv_wire=prev.conv_wire,
                tools=prev.tools,
                task_description=prev.task_description,
                is_in_motion=prev.is_in_motion,
                progress_ledger=san,
                last_motion_reached=prev.last_motion_reached,
                last_motion_blocked=prev.last_motion_blocked,
                last_motion_outcome_seq=prev.last_motion_outcome_seq,
                prev_carry_clean_scalar=prev.prev_carry_clean_scalar,
                prev_carry_clean_arms=prev.prev_carry_clean_arms,
            )
            self._live_snap = snap
            return snap

    def update_conversation_context(
        self,
        conv_wire: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        task_description: str = "",
        turn_seq: int = 0,
        active_code: str = "",
        active_summary: str = "",
        active_actions: Sequence[Mapping[str, Any]] = (),
        committed: bool = False,
        expected_hard_epoch: Optional[int] = None,
        expected_turn_seq: Optional[int] = None,
        expected_committed_seq: Optional[int] = None,
    ) -> Optional[LiveObsSnapshot]:
        """Update conversation wire & active action; on committed action cells, clear obsolete earlier-turn slots so all C=4 fire fresh!"""
        raw_act = str(active_code or "").strip()
        is_non_action_cell = bool(raw_act and _classify_code_kind(raw_act) != "action")
        is_committed_action = bool(committed and raw_act and not is_non_action_cell)
        stale_tasks: List[asyncio.Task[Any]] = []
        removed_cands: List[CAGCandidate] = []
        loop: Optional[asyncio.AbstractEventLoop] = None
        with self._state_lock:
            prev = self._live_snap
            # CAG safety guard: Optional atomic `(expected_hard_epoch, expected_turn_seq, expected_committed_seq)`
            # CAS inside `_state_lock` prevents both hard-invalidation races AND same-turn concurrent commits!
            if expected_hard_epoch is not None:
                exp_he_u = _strict_int(expected_hard_epoch)
                if (
                    self._closed
                    or self._context_invalidated
                    or prev is None
                    or exp_he_u is None
                    or int(prev.hard_epoch) != exp_he_u
                ):
                    return None
            if expected_turn_seq is not None:
                exp_ts_u = _strict_int(expected_turn_seq)
                if (
                    self._closed
                    or self._context_invalidated
                    or prev is None
                    or exp_ts_u is None
                    or int(prev.turn_seq) != exp_ts_u
                ):
                    return None
            if expected_committed_seq is not None:
                exp_cs_u = _strict_int(expected_committed_seq)
                if (
                    self._closed
                    or self._context_invalidated
                    or prev is None
                    or exp_cs_u is None
                    or int(prev.committed_seq) != exp_cs_u
                ):
                    return None
            new_committed = prev.committed_seq + (1 if committed else 0)
            clear_outcome_ucc = bool(committed or int(turn_seq) != prev.turn_seq)
            snap = LiveObsSnapshot(
                obs_epoch=prev.obs_epoch,
                hard_epoch=prev.hard_epoch,
                turn_seq=int(turn_seq),
                motion_seq=prev.motion_seq,
                committed_seq=new_committed,
                obs_ts=prev.obs_ts,
                rgb_ts=prev.rgb_ts,
                primary_rgb_ts=prev.primary_rgb_ts,
                wrist_rgb_ts=prev.wrist_rgb_ts,
                left_wrist_rgb_ts=prev.left_wrist_rgb_ts,
                primary_rgb=prev.primary_rgb,
                wrist_rgb=prev.wrist_rgb,
                left_wrist_rgb=prev.left_wrist_rgb,
                projectors=prev.projectors,
                tcp_xyz=prev.tcp_xyz,
                arms_tcp=prev.arms_tcp,
                holding=prev.holding,
                arms_holding=prev.arms_holding,
                active_summary=str(active_summary or prev.active_summary),
                active_code=str(active_code),
                active_actions=tuple(copy.deepcopy(dict(a)) for a in active_actions),
                conv_wire=tuple(copy.deepcopy(dict(m)) for m in conv_wire),
                tools=tuple(copy.deepcopy(dict(t)) for t in tools),
                task_description=str(task_description or prev.task_description),
                is_in_motion=prev.is_in_motion,
                progress_ledger=prev.progress_ledger,
                last_motion_reached=(None if clear_outcome_ucc else prev.last_motion_reached),
                last_motion_blocked=(None if clear_outcome_ucc else prev.last_motion_blocked),
                last_motion_outcome_seq=(0 if clear_outcome_ucc else prev.last_motion_outcome_seq),
                prev_carry_clean_scalar=(False if clear_outcome_ucc else prev.prev_carry_clean_scalar),
                prev_carry_clean_arms=(frozenset() if clear_outcome_ucc else prev.prev_carry_clean_arms),
            )
            if clear_outcome_ucc:
                self._prev_carry_clean_scalar = False
                self._prev_carry_clean_arms = frozenset()
            self._live_snap = snap
            if committed and self._cfg.depth2_chain_enabled:
                ckey_m = (int(snap.hard_epoch), int(snap.turn_seq), int(snap.committed_seq))
                self._commit_motion_floor_by_key.pop(ckey_m, None)
                self._commit_motion_floor_by_key[ckey_m] = int(prev.motion_seq)
                while len(self._commit_motion_floor_by_key) > 64:
                    oldest_cm = next(iter(self._commit_motion_floor_by_key))
                    if oldest_cm == ckey_m:
                        break
                    self._commit_motion_floor_by_key.pop(oldest_cm, None)
            if is_committed_action:
                n_prims = len(snap.active_actions)
                if n_prims == 0 and raw_act:
                    try:
                        n_prims = len(extract_structured_actions(raw_act))
                    except Exception:
                        n_prims = 0
                if n_prims > 0:
                    self._macro_primitives_counts.append(n_prims)
                    if len(self._macro_primitives_counts) > 256:
                        self._macro_primitives_counts = self._macro_primitives_counts[-256:]
            deep_age = self._cfg.deep_max_turn_age if self._cfg.dual_speed_enabled else 0
            deep_inflight_survived = 0
            # CAG: Under dual-speed cross-turn survival, pause NEW spawns during pure perception cells
            # without setting `_context_invalidated` (which would abort streaming `deep_subgoal_next` futures!).
            if is_non_action_cell:
                if deep_age > 0:
                    self._spawn_paused_for_non_action = True
                else:
                    self._context_invalidated = True
                    self._spawn_paused_for_non_action = False
            else:
                self._context_invalidated = False
                self._spawn_paused_for_non_action = False
            if is_committed_action or is_non_action_cell or int(turn_seq) != prev.turn_seq:
                self._active_motion_start_ts = 0.0
                self._motion_start_rgb_ts = 0.0
                self._mid_motion_dispatched_key = (snap.hard_epoch, snap.turn_seq)
                self._mid_motion_dispatched_slots.clear()
            if is_committed_action:
                # v3.9.1  + CAG: Cancel obsolete earlier-turn slots & flush earlier-turn pool
                # while allowing `deep_subgoal_next` to survive across up to `deep_max_turn_age` fast turns!
                new_ts_i = int(turn_seq)
                stale_tasks = []
                for rec in self._inflight.values():
                    if rec.turn_seq < new_ts_i:
                        if (
                            deep_age > 0
                            and rec.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                            and rec.turn_seq > 0
                            and 0 <= (new_ts_i - rec.turn_seq) <= deep_age
                        ):
                            deep_inflight_survived += 1
                            continue
                        if rec.task is not None:
                            stale_tasks.append(rec.task)
                removed_cands = self._pool.drain_below_turn_seq(new_ts_i, deep_max_turn_age=deep_age)
                self._rr_slot_cursor = 0
                self._last_spawn_ts = 0.0
                loop = self._loop
        if deep_inflight_survived > 0:
            self._pool.record_deep_survived_cross_turn(deep_inflight_survived)
        for c in removed_cands:
            self._pool._record_evict(c, "superseded_turn")
        if loop is not None and stale_tasks:
            for t in stale_tasks:
                try:
                    loop.call_soon_threadsafe(t.cancel)
                except RuntimeError:
                    pass
        self._notify_loop()
        return snap

    def publish_live_obs(
        self,
        *,
        primary_rgb: Any = None,
        wrist_rgb: Any = None,
        left_wrist_rgb: Any = None,
        projectors: Optional[Dict[str, Any]] = None,
        tcp_xyz: Optional[Tuple[float, float, float]] = None,
        arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None,
        holding: Optional[bool] = None,
        arms_holding: Optional[Dict[str, Optional[bool]]] = None,
        motion_seq: Optional[int] = None,
        active_summary: Optional[str] = None,
        is_in_motion: Optional[bool] = None,
        obs_ts: Optional[float] = None,
    ) -> LiveObsSnapshot:
        """Main-thread-only immutable LiveObsSnapshot publication. Deep-copies RGB & dicts; tracks per-camera RGB timestamps."""
        now = float(obs_ts if obs_ts is not None else time.monotonic())
        # CAG NEW guard / CAG: Allocate a fresh owned copy, freeze it BEFORE exposure, AND capture a C-level
        # immutable `bytes` snapshot in `_owned_frozen_rgbs` + `_latest_cam_immut_bytes` so even `arr.setflags(write=True)`
        # can NEVER mutate worker bytes and carried-over cameras never get evicted!
        newly_frozen: List[Tuple[str, Any, bytes, Tuple[int, int, int]]] = []

        def _freeze_owned_rgb(cam_key: str, img: Any) -> Any:
            if isinstance(img, np.ndarray):
                arr = np.array(img, copy=True)
                arr.setflags(write=False)
                if (
                    arr.dtype == np.uint8
                    and arr.ndim == 3
                    and arr.shape[2] == 3
                    and arr.shape[0] > 0
                    and arr.shape[1] > 0
                    and (int(arr.shape[0]) * int(arr.shape[1])) <= 4_194_304
                    and arr.nbytes <= (16 * 1024 * 1024)
                ):
                    newly_frozen.append((cam_key, arr, arr.tobytes(), (int(arr.shape[0]), int(arr.shape[1]), 3)))
                return arr
            if isinstance(img, Image.Image):
                try:
                    w, h = img.size
                    if img.mode == "RGB" and w > 0 and h > 0 and (int(w) * int(h)) <= 4_194_304:
                        pil_c = img.copy()
                        pil_c.load()
                        if getattr(pil_c, "im", None) is not None:
                            raw_b = pil_c.tobytes()
                            if len(raw_b) == (int(h) * int(w) * 3) <= (16 * 1024 * 1024):
                                newly_frozen.append((cam_key, pil_c, raw_b, (int(h), int(w), 3)))
                                return pil_c
                except Exception:
                    return img
            return img

        c_primary = _freeze_owned_rgb("primary", _copy_rgb(primary_rgb)) if primary_rgb is not None else None
        c_wrist = _freeze_owned_rgb("wrist", _copy_rgb(wrist_rgb)) if wrist_rgb is not None else None
        c_left_wrist = _freeze_owned_rgb("left_wrist", _copy_rgb(left_wrist_rgb)) if left_wrist_rgb is not None else None
        if newly_frozen:
            with self._meta_mirror_lock:
                for _ck, _arr, _raw_b, _shp in newly_frozen:
                    _entry = (_arr, _raw_b, _shp)
                    self._owned_frozen_rgbs.append(_entry)
                    self._latest_cam_immut_bytes[_ck] = _entry
        c_proj = copy.deepcopy(dict(projectors)) if projectors is not None else None
        c_arms_tcp = (
            {str(k): (float(v[0]), float(v[1]), float(v[2])) for k, v in arms_tcp.items() if len(v) >= 3}
            if arms_tcp is not None
            else None
        )
        c_arms_hold = (
            {str(k): (bool(v) if isinstance(v, bool) else None) for k, v in arms_holding.items()}
            if arms_holding is not None
            else None
        )
        with self._state_lock:
            prev = self._live_snap
            eff_p = c_primary if c_primary is not None else prev.primary_rgb
            eff_w = c_wrist if c_wrist is not None else prev.wrist_rgb
            eff_lw = c_left_wrist if c_left_wrist is not None else prev.left_wrist_rgb
            p_ts = now if c_primary is not None else prev.primary_rgb_ts
            w_ts = now if c_wrist is not None else prev.wrist_rgb_ts
            lw_ts = now if c_left_wrist is not None else prev.left_wrist_rgb_ts
            present_cam_ts = [
                t
                for img, t in ((eff_p, p_ts), (eff_w, w_ts), (eff_lw, lw_ts))
                if img is not None and t > 0.0 and (now - t) <= self._cfg.max_obs_age_s
            ]
            eff_rgb_ts = min(present_cam_ts) if present_cam_ts else 0.0
            eff_mseq = int(motion_seq) if motion_seq is not None else prev.motion_seq
            eff_in_motion = bool(is_in_motion) if is_in_motion is not None else prev.is_in_motion
            starting_new_motion = bool(
                eff_in_motion
                and eff_mseq > 0
                and (eff_mseq != self._prev_motion.motion_seq or prev.hard_epoch != self._prev_motion.hard_epoch)
            )
            eff_hold_plo = holding if holding is not None else prev.holding
            eff_ah_plo = c_arms_hold if c_arms_hold is not None else prev.arms_holding
            if eff_in_motion or starting_new_motion or eff_mseq != prev.motion_seq:
                self._prev_carry_clean_scalar = False
                self._prev_carry_clean_arms = frozenset()
            else:
                if eff_hold_plo is False:
                    self._prev_carry_clean_scalar = False
                if isinstance(eff_ah_plo, Mapping) and self._prev_carry_clean_arms:
                    self._prev_carry_clean_arms = frozenset(
                        a for a in self._prev_carry_clean_arms if eff_ah_plo.get(a) is not False
                    )
            snap = LiveObsSnapshot(
                obs_epoch=prev.obs_epoch + 1,
                hard_epoch=prev.hard_epoch,
                turn_seq=prev.turn_seq,
                motion_seq=eff_mseq,
                committed_seq=prev.committed_seq,
                obs_ts=now,
                rgb_ts=eff_rgb_ts,
                primary_rgb_ts=p_ts,
                wrist_rgb_ts=w_ts,
                left_wrist_rgb_ts=lw_ts,
                primary_rgb=eff_p,
                wrist_rgb=eff_w,
                left_wrist_rgb=eff_lw,
                projectors=c_proj if c_proj is not None else prev.projectors,
                tcp_xyz=tcp_xyz if tcp_xyz is not None else prev.tcp_xyz,
                arms_tcp=c_arms_tcp if c_arms_tcp is not None else prev.arms_tcp,
                holding=eff_hold_plo,
                arms_holding=eff_ah_plo,
                active_summary=str(active_summary) if active_summary is not None else prev.active_summary,
                active_code=prev.active_code,
                active_actions=prev.active_actions,
                conv_wire=prev.conv_wire,
                tools=prev.tools,
                task_description=prev.task_description,
                is_in_motion=eff_in_motion,
                progress_ledger=prev.progress_ledger,
                last_motion_reached=(None if starting_new_motion else prev.last_motion_reached),
                last_motion_blocked=(None if starting_new_motion else prev.last_motion_blocked),
                last_motion_outcome_seq=(0 if starting_new_motion else prev.last_motion_outcome_seq),
                prev_carry_clean_scalar=self._prev_carry_clean_scalar,
                prev_carry_clean_arms=self._prev_carry_clean_arms,
            )
            self._live_snap = snap
            # CAG: Key macro-cell mid-motion window by `(hard_epoch, turn_seq)` (initialized on Primitive #1 of the turn
            # and preserved across inter-primitive `is_in_motion=False` boundaries and `motion_seq` increments within the same
            # macro-cell; reset ONLY on new turn / perception cell / invalidation).
            # ENG-guard: Anchor `_motion_start_rgb_ts` at max capture ts already present at Primitive #1 start so no pre-motion
            # RGB frame can ever satisfy `cam_ts > _motion_start_rgb_ts`.
            mono_now = time.monotonic()
            if bool(snap.is_in_motion):
                cur_tkey = (snap.hard_epoch, snap.turn_seq)
                if cur_tkey != self._mid_motion_dispatched_key or self._active_motion_start_ts <= 0.0:
                    self._active_motion_start_ts = mono_now
                    baseline_ts = [
                        float(t)
                        for t in (snap.obs_ts, snap.primary_rgb_ts, snap.wrist_rgb_ts, snap.left_wrist_rgb_ts)
                        if isinstance(t, (int, float))
                        and not isinstance(t, bool)
                        and math.isfinite(float(t))
                        and float(t) > 0.0
                    ]
                    self._motion_start_rgb_ts = max([mono_now, *baseline_ts])
                    self._mid_motion_dispatched_key = cur_tkey
                    self._mid_motion_dispatched_slots.clear()
            # guard: Capture deep-copied pre-motion RGB & epoch-bound state snapshot on new motion start!
            if bool(is_in_motion) and snap.motion_seq > 0 and (
                snap.motion_seq != self._prev_motion.motion_seq or snap.hard_epoch != self._prev_motion.hard_epoch
            ):
                self._prev_motion = _PrevMotionContext(
                    hard_epoch=snap.hard_epoch,
                    motion_seq=snap.motion_seq,
                    primary_rgb=_copy_rgb(eff_p) if eff_p is not None else None,
                    wrist_rgb=_copy_rgb(eff_w) if eff_w is not None else None,
                    left_wrist_rgb=_copy_rgb(eff_lw) if eff_lw is not None else None,
                    tcp_xyz=snap.tcp_xyz,
                    arms_tcp=dict(snap.arms_tcp) if snap.arms_tcp else None,
                    holding=snap.holding,
                    arms_holding=dict(snap.arms_holding) if snap.arms_holding else None,
                    action_summary=snap.active_summary,
                    motion_start_ts=now,
                    motion_duration_s=0.0,
                    exec_status="ok",
                )
                self._prev_motion_outcome_tuple = None
                with self._meta_mirror_lock:
                    self._mirror_outcome_ver += 1
                    self._mirror_outcome = None
            with self._meta_mirror_lock:
                # CAG guard: Strictly monotonic `_mirror_motion_seq` within same `hard_epoch` (lagged M-1 never overwrites M!)
                if int(snap.hard_epoch) != self._mirror_hard_epoch:
                    self._mirror_hard_epoch = int(snap.hard_epoch)
                    self._mirror_motion_seq = max(0, int(snap.motion_seq))
                elif snap.motion_seq > 0:
                    self._mirror_motion_seq = max(self._mirror_motion_seq, int(snap.motion_seq))
        self._notify_loop()
        return snap

    def invalidate_hard(
        self,
        reason: str,
        *,
        expected_hard_epoch: Optional[int] = None,
        expected_turn_seq: Optional[int] = None,
        expected_committed_seq: Optional[int] = None,
    ) -> int:
        """Hard invalidation: bump hard_epoch, pause spawns until fresh conv arrives, drain pool atomically, cancel stale.
        When any `expected_*` CAS kwarg is supplied, atomically skips invalidation under `_state_lock` if the scheduler
        has already advanced to newer authoritative state."""
        safe_reason = _sanitize_status_reason(reason)
        with self._state_lock:
            exp_he_inv = _strict_int(expected_hard_epoch) if expected_hard_epoch is not None else None
            exp_ts_inv = _strict_int(expected_turn_seq) if expected_turn_seq is not None else None
            exp_cs_inv = _strict_int(expected_committed_seq) if expected_committed_seq is not None else None
            bad_cas_inv = (
                (expected_hard_epoch is not None and exp_he_inv is None)
                or (expected_turn_seq is not None and exp_ts_inv is None)
                or (expected_committed_seq is not None and exp_cs_inv is None)
            )
            prev = self._live_snap
            if (
                bad_cas_inv
                or (exp_he_inv is not None and int(prev.hard_epoch) != exp_he_inv)
                or (exp_ts_inv is not None and int(prev.turn_seq) != exp_ts_inv)
                or (exp_cs_inv is not None and int(prev.committed_seq) != exp_cs_inv)
            ):
                return int(prev.hard_epoch)
            new_hard = prev.hard_epoch + 1
            self._live_snap = LiveObsSnapshot(
                obs_epoch=prev.obs_epoch + 1,
                hard_epoch=new_hard,
                turn_seq=prev.turn_seq,
                motion_seq=prev.motion_seq,
                committed_seq=prev.committed_seq,
                obs_ts=prev.obs_ts,
                rgb_ts=0.0,
                primary_rgb_ts=0.0,
                wrist_rgb_ts=0.0,
                left_wrist_rgb_ts=0.0,
                primary_rgb=None,
                wrist_rgb=None,
                left_wrist_rgb=None,
                projectors=prev.projectors,
                tcp_xyz=prev.tcp_xyz,
                arms_tcp=prev.arms_tcp,
                holding=prev.holding,
                arms_holding=prev.arms_holding,
                active_summary="",
                active_code="",
                active_actions=(),
                conv_wire=prev.conv_wire,
                tools=prev.tools,
                task_description=prev.task_description,
                is_in_motion=False,
                progress_ledger=prev.progress_ledger,
            )
            self._context_invalidated = True
            with self._meta_mirror_lock:
                self._mirror_hard_epoch = int(new_hard)
                self._mirror_outcome_ver += 1
                self._mirror_outcome = None
            self._spawn_paused_for_non_action = False
            self._perc_streak_paused = False
            self._prev_carry_clean_scalar = False
            self._prev_carry_clean_arms = frozenset()
            self._soft_epoch += 1
            self._prev_motion = _PrevMotionContext()
            self._prev_motion_outcome_tuple = None
            self._active_motion_start_ts = 0.0
            self._motion_start_rgb_ts = 0.0
            self._mid_motion_dispatched_key = (new_hard, prev.turn_seq)
            self._mid_motion_dispatched_slots.clear()
            # Lock order: _state_lock -> _pool._lock (strict DAG, zero cycle)
            removed = self._pool.drain_below_hard_epoch(new_hard)
            stale_tasks = [
                rec.task for rec in self._inflight.values() if rec.hard_epoch < new_hard and rec.task is not None
            ]
            loop = self._loop
            self._pool_cond.notify_all()
        for c in removed:
            self._pool._record_evict(c, safe_reason)
        if loop is not None and stale_tasks:
            for t in stale_tasks:
                try:
                    loop.call_soon_threadsafe(t.cancel)
                except RuntimeError:
                    pass
        self._notify_loop()
        return new_hard

    def invalidate_perception_soft(self, reason: str) -> int:
        """CAG: Soft zero-motion perception invalidation — drains/cancels non-`deep_subgoal_next` entries &
        in-flight tasks and pauses new spawns WITHOUT bumping `hard_epoch`, so slow `deep_subgoal_next` plans survive
        read-only perception ops (`measure`/`find`/`to_world`/`to_pixel`/`look_crop`) until live RGB Delta-S1 checks them."""
        if not (self._cfg.dual_speed_enabled and self._cfg.deep_max_turn_age > 0):
            return self.invalidate_hard(reason)
        safe_reason = _sanitize_status_reason(reason)
        kept_deep_inflight = 0
        with self._state_lock:
            prev = self._live_snap
            cur_hard = prev.hard_epoch
            self._prev_carry_clean_scalar = False
            self._prev_carry_clean_arms = frozenset()
            self._live_snap = LiveObsSnapshot(
                obs_epoch=prev.obs_epoch + 1,
                hard_epoch=cur_hard,
                turn_seq=prev.turn_seq,
                motion_seq=prev.motion_seq,
                committed_seq=prev.committed_seq,
                obs_ts=prev.obs_ts,
                rgb_ts=prev.rgb_ts,
                primary_rgb_ts=prev.primary_rgb_ts,
                wrist_rgb_ts=prev.wrist_rgb_ts,
                left_wrist_rgb_ts=prev.left_wrist_rgb_ts,
                primary_rgb=prev.primary_rgb,
                wrist_rgb=prev.wrist_rgb,
                left_wrist_rgb=prev.left_wrist_rgb,
                projectors=prev.projectors,
                tcp_xyz=prev.tcp_xyz,
                arms_tcp=prev.arms_tcp,
                holding=prev.holding,
                arms_holding=prev.arms_holding,
                active_summary="",
                active_code="",
                active_actions=(),
                conv_wire=prev.conv_wire,
                tools=prev.tools,
                task_description=prev.task_description,
                is_in_motion=False,
                progress_ledger=prev.progress_ledger,
            )
            self._spawn_paused_for_non_action = True
            self._soft_epoch += 1
            self._prev_motion = _PrevMotionContext()
            self._prev_motion_outcome_tuple = None
            self._active_motion_start_ts = 0.0
            self._motion_start_rgb_ts = 0.0
            self._mid_motion_dispatched_key = (cur_hard, prev.turn_seq)
            self._mid_motion_dispatched_slots.clear()
            # Lock order: _state_lock -> _pool._lock (strict DAG, zero cycle)
            deep_age = self._cfg.deep_max_turn_age
            removed, _kept_deep_pool = self._pool.drain_non_deep(
                current_turn_seq=prev.turn_seq,
                deep_max_turn_age=deep_age,
            )
            stale_tasks = []
            for rec in self._inflight.values():
                if rec.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES and rec.hard_epoch == cur_hard:
                    turn_ok = (rec.turn_seq == prev.turn_seq) or (
                        rec.turn_seq > 0 and prev.turn_seq > 0 and 0 <= (prev.turn_seq - rec.turn_seq) <= deep_age
                    )
                    if turn_ok:
                        kept_deep_inflight += 1
                        continue
                if rec.task is not None:
                    stale_tasks.append(rec.task)
            loop = self._loop
            self._pool_cond.notify_all()
        if kept_deep_inflight > 0:
            self._pool.record_deep_survived_perception_op(kept_deep_inflight)
        for c in removed:
            self._pool._record_evict(c, safe_reason)
        if loop is not None and stale_tasks:
            for t in stale_tasks:
                try:
                    loop.call_soon_threadsafe(t.cancel)
                except RuntimeError:
                    pass
        self._notify_loop()
        return cur_hard

    def latest_motion_outcome(
        self, hard_epoch: int, motion_seq: int
    ) -> Optional[Tuple[Optional[bool], Optional[bool], int, int]]:
        """guard: Return authenticated `(blocked, reached, origin_hard_epoch, origin_motion_seq)` strictly when
        `_prev_motion` matches `(hard_epoch, motion_seq)`, else `None`."""
        with self._state_lock:
            pm = self._prev_motion
            if pm.motion_seq > 0 and pm.hard_epoch == int(hard_epoch) and pm.motion_seq == int(motion_seq):
                return (pm.blocked, pm.reached, pm.hard_epoch, pm.motion_seq)
            return None

    def nothink_latency_p75_s(self) -> Optional[float]:
        """Return rolling p75 completion latency (s) of admitted NoThink S2 slots, or None if < 3 samples."""
        with self._state_lock:
            if len(self._nothink_latencies) < 3:
                return None
            sl = sorted(self._nothink_latencies)
            return sl[min(len(sl) - 1, int(0.75 * (len(sl) - 1)))]

    def inflight_join_eta_info(
        self,
        hard_epoch: int,
        *,
        min_obs_epoch: int = 0,
        allowed_branch_prefixes: Optional[Tuple[str, ...]] = None,
    ) -> Tuple[bool, Optional[float], Optional[float]]:
        """CAG Adaptive ETA-Aware `join_wait`: return `(has_healthy, oldest_healthy_age_s, l_s2_p75_s)`."""
        now = time.monotonic()
        with self._state_lock:
            matching = [
                rec
                for rec in self._inflight.values()
                if rec.hard_epoch == hard_epoch
                and rec.obs_epoch >= min_obs_epoch
                and (
                    not allowed_branch_prefixes
                    or any(rec.branch_type.startswith(p) for p in allowed_branch_prefixes)
                )
            ]
            if not matching:
                return False, None, None
            nt = [r for r in matching if not r.enable_thinking]
            ref = nt if nt else matching
            oldest_age = max(0.0, now - min(r.spawn_ts for r in ref))
            if len(self._nothink_latencies) >= 3:
                sl = sorted(self._nothink_latencies)
                l_p75 = sl[min(len(sl) - 1, int(0.75 * (len(sl) - 1)))]
            else:
                l_p75 = min(float(self._cfg.adaptive_join_max_s), max(float(self._cfg.join_wait_s), 1.5))
            return True, oldest_age, l_p75

    def has_streaming_nothink_inflight(
        self,
        hard_epoch: int,
        *,
        min_obs_epoch: int = 0,
        turn_seq: int = 0,
        allowed_branch_prefixes: Optional[Tuple[str, ...]] = None,
        exclude_recovery_only: bool = True,
    ) -> bool:
        """CAG Track 7.2B: True iff >=1 healthy same-epoch/turn/obs-floor NoThink in-flight slot matching
        `allowed_branch_prefixes` has already emitted `first_tok` OR reached elapsed >= 0.5 * median NoThink done dur."""
        now = time.monotonic()
        with self._state_lock:
            med_dur: Optional[float] = None
            if len(self._nothink_latencies) >= 3:
                sl = sorted(self._nothink_latencies)
                med_dur = float(sl[len(sl) // 2])
            for rec in self._inflight.values():
                if rec.hard_epoch != hard_epoch:
                    continue
                if rec.obs_epoch < min_obs_epoch:
                    continue
                if self._soft_epoch > 0 and rec.soft_epoch != self._soft_epoch:
                    continue
                if turn_seq > 0 and rec.turn_seq > 0 and rec.turn_seq != turn_seq:
                    continue
                if rec.enable_thinking:
                    continue
                if exclude_recovery_only and rec.branch_type in _RECOVERY_ONLY_BRANCH_TYPES:
                    continue
                if allowed_branch_prefixes and not any(
                    rec.branch_type.startswith(p) for p in allowed_branch_prefixes
                ):
                    continue
                if rec.first_tok_ts is not None:
                    return True
                if med_dur is not None and med_dur > 0.0 and (now - rec.spawn_ts) >= (0.5 * med_dur):
                    return True
            return False

    def motion_dur_p50_s(self) -> Optional[float]:
        with self._state_lock:
            if not self._motion_durations_s:
                return None
            ordered = sorted(self._motion_durations_s)
            return float(ordered[len(ordered) // 2])

    def inflight_arrival_counts(
        self,
        hard_epoch: int,
        *,
        turn_seq: int = 0,
        eta_rem_s: float = 0.0,
        allow_fresh: bool = True,
        allow_stale: bool = True,
    ) -> Tuple[int, int]:
        """CAG guard (ENG-guard): Return `(inflight_total, inflight_arriving_within_eta)` filtered by
        same-epoch/turn and consecutive-hit `(allow_fresh, allow_stale)` eligibility under `_state_lock`."""
        now = time.monotonic()
        eff_eta = max(0.0, float(eta_rem_s)) if math.isfinite(float(eta_rem_s)) else 0.0
        if not (allow_fresh or allow_stale):
            return 0, 0
        with self._state_lock:
            if len(self._nothink_latencies) >= 3:
                sl = sorted(self._nothink_latencies)
                nt_est = float(sl[min(len(sl) - 1, int(0.75 * (len(sl) - 1)))])
            else:
                nt_est = 1.2
            deep_est = max(2.5, nt_est * 2.0)
            deep_age = self._cfg.deep_max_turn_age if self._cfg.dual_speed_enabled else 0
            total = 0
            arriving = 0
            for rec in self._inflight.values():
                if rec.hard_epoch != hard_epoch:
                    continue
                is_fresh_rec = rec.branch_type.startswith("live_fresh")
                if is_fresh_rec and not allow_fresh:
                    continue
                if (not is_fresh_rec) and not allow_stale:
                    continue
                if turn_seq > 0 and rec.turn_seq != turn_seq:
                    if not (
                        deep_age > 0
                        and rec.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                        and rec.turn_seq > 0
                        and 0 <= (turn_seq - rec.turn_seq) <= deep_age
                    ):
                        continue
                total += 1
                elapsed = max(0.0, now - rec.spawn_ts)
                est_dur = deep_est if rec.enable_thinking else nt_est
                est_rem = max(0.0, est_dur - elapsed)
                if est_rem <= (eff_eta + 0.15):
                    arriving += 1
            return total, arriving

    def has_healthy_inflight(
        self,
        hard_epoch: int,
        *,
        min_obs_epoch: int = 0,
        allowed_branch_prefixes: Optional[Tuple[str, ...]] = None,
    ) -> bool:
        with self._state_lock:
            for rec in self._inflight.values():
                if rec.hard_epoch != hard_epoch:
                    continue
                if rec.obs_epoch < min_obs_epoch:
                    continue
                if allowed_branch_prefixes and not any(rec.branch_type.startswith(p) for p in allowed_branch_prefixes):
                    continue
                return True
            return False

    def has_distinct_branch_inflight(
        self,
        hard_epoch: int,
        existing_branches: Sequence[str],
        *,
        allowed_branch_prefixes: Optional[Tuple[str, ...]] = None,
    ) -> bool:
        """CAG Multi-Candidate Gather: True iff a same-epoch in-flight slot has a distinct branch_type."""
        existing = {str(b) for b in existing_branches}
        with self._state_lock:
            for rec in self._inflight.values():
                if rec.hard_epoch != hard_epoch:
                    continue
                if allowed_branch_prefixes and not any(rec.branch_type.startswith(p) for p in allowed_branch_prefixes):
                    continue
                if rec.branch_type not in existing:
                    return True
            return False

    def wait_for_inflight_join(
        self,
        hard_epoch: int,
        timeout_s: float,
        *,
        after_seq: Optional[int] = None,
        min_obs_epoch: int = 0,
        allowed_branch_prefixes: Optional[Tuple[str, ...]] = None,
        exclude_branches: Optional[Set[str]] = None,
        stop: Callable[[], bool] = lambda: False,
    ) -> Tuple[bool, int, float]:
        """Block up to `timeout_s` waiting for the next healthy in-flight staggered S2 request (NEVER calls `stop` under lock)."""
        t0 = time.monotonic()
        start_seq = self.arrival_seq() if after_seq is None else int(after_seq)
        # E-guard: Fail closed on non-finite or non-positive timeout_s!
        to_f = _strict_finite_float(timeout_s)
        if to_f is None or to_f <= 0.0:
            return False, start_seq, 0.0
        deadline = t0 + to_f
        while True:
            if stop():
                return False, self.arrival_seq(), max(0.0, time.monotonic() - t0)
            with self._pool_cond:
                if self._closed or self._disabled_due_to_error:
                    return False, self._arrival_seq, max(0.0, time.monotonic() - t0)
                # E-guard: Check hard_epoch BEFORE arrival_seq so epoch rollover ALWAYS aborts wait!
                if self._live_snap.hard_epoch != hard_epoch:
                    return False, self._arrival_seq, max(0.0, time.monotonic() - t0)
                if self._arrival_seq > start_seq:
                    return True, self._arrival_seq, max(0.0, time.monotonic() - t0)
                any_matching = any(
                    rec.hard_epoch == hard_epoch
                    and rec.obs_epoch >= min_obs_epoch
                    and (
                        not allowed_branch_prefixes
                        or any(rec.branch_type.startswith(p) for p in allowed_branch_prefixes)
                    )
                    and (not exclude_branches or rec.branch_type not in exclude_branches)
                    for rec in self._inflight.values()
                )
                if not any_matching:
                    return False, self._arrival_seq, max(0.0, time.monotonic() - t0)
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False, self._arrival_seq, max(0.0, time.monotonic() - t0)
                self._pool_cond.wait(timeout=min(0.05, rem))

    def close(self) -> None:
        with self._state_lock:
            if self._closed and (self._thread is None or not self._thread.is_alive()):
                return
            self._armed = False
            self._stop_event.set()
            loop = self._loop
            th = self._thread
            self._pool_cond.notify_all()
        if loop is not None:
            self._notify_loop()
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        with self._state_lock:
            if th is None or not th.is_alive():
                self._closed = True
                self._thread = None

    def _notify_loop(self) -> None:
        loop = self._loop
        ev = self._wake_event
        if loop is not None and ev is not None:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    def _thread_main(self) -> None:
        loop: Optional[asyncio.AbstractEventLoop] = None
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._wake_event = asyncio.Event()
            loop.run_until_complete(self._scheduler_loop())
        except BaseException as exc:
            with self._state_lock:
                self._init_error = type(exc).__name__
                self._disabled_due_to_error = True
                self._armed = False
                self._pool_cond.notify_all()
        finally:
            if loop is not None:
                try:
                    loop.close()
                except Exception:
                    pass
            with self._state_lock:
                self._loop = None
                self._wake_event = None
                if self._disabled_due_to_error or self._stop_event.is_set():
                    self._thread = None

    def _pick_endpoint(self, slot: SlotSpec) -> Tuple[str, str, str]:
        """Return `(endpoint_url, model_name, api_key)` respecting admission load and credential isolation.

        CAG: Score each endpoint individually (isolating exceptions and rejecting negative,
        boolean, or non-finite load values whenever any valid endpoint exists), then break ties
        among minimum-load endpoints via per-pool LRU `last_used` sequence numbers so tied
        endpoints spread evenly with zero starvation even under alternating partial-tie sets.
        """
        use_fast_nom = bool(slot.allow_fast_nominal_override and self._fast_nom_endpoints and self._fast_nom_model)
        if use_fast_nom:
            eps = self._fast_nom_endpoints
            model = self._fast_nom_model
            key = self._fast_nom_api_key
        else:
            eps = self._endpoints
            model = self._model
            key = self._api_key
        if not eps:
            return "", model, key
        if len(eps) == 1:
            return eps[0], model, key
        eps_list = list(eps)
        candidate_indices = list(range(len(eps_list)))
        if self._admission is not None:
            def _parse_load(raw: Any) -> Optional[float]:
                if raw is None:
                    return 0.0
                if isinstance(raw, bool):
                    return None
                val = float(raw)
                if not math.isfinite(val) or val < 0.0:
                    return None
                return val

            valid_scored: List[Tuple[int, Tuple[float, float]]] = []
            for idx, u in enumerate(eps_list):
                try:
                    w = _parse_load(self._admission.waiting(u))
                    r = _parse_load(self._admission.running(u))
                except Exception:
                    continue
                if w is not None and r is not None:
                    valid_scored.append((idx, (w, r)))
            if valid_scored:
                min_load = min(lk for _, lk in valid_scored)
                candidate_indices = [idx for idx, lk in valid_scored if lk == min_load]
        with self._state_lock:
            if use_fast_nom:
                chosen_idx = min(
                    candidate_indices,
                    key=lambda idx: (self._fast_nom_ep_last_used.get(idx, 0), idx),
                )
                self._fast_nom_ep_lru_seq += 1
                self._fast_nom_ep_last_used[chosen_idx] = self._fast_nom_ep_lru_seq
            else:
                chosen_idx = min(
                    candidate_indices,
                    key=lambda idx: (self._ep_last_used.get(idx, 0), idx),
                )
                self._ep_lru_seq += 1
                self._ep_last_used[chosen_idx] = self._ep_lru_seq
        return eps_list[chosen_idx], model, key

    def _active_phase_slots(self, snap: LiveObsSnapshot) -> Tuple[SlotSpec, ...]:
        """CAG Dual-Speed (`CAG_DUAL_SPEED=1`) or CAG Phase-Conditioned (`CAG_PHASE_MATRIX=1`) slot matrix."""
        if self._cfg.dual_speed_enabled:
            phase = _classify_active_phase(snap.active_actions, snap.active_code)
            mat = self._dual_speed_matrices.get(phase, self._dual_speed_matrices["other"])
            return mat[: max(1, min(len(mat), self._effective_concurrency))]
        if (not self._cfg.phase_matrix_enabled) and (not self._cfg.bg_effort_mix_enabled) and self._cfg.phase_diverse_slots:
            phase = _classify_active_phase(snap.active_actions, snap.active_code)
            mat = self._phase_diverse_matrices.get(phase, self._phase_diverse_matrices["other"])
            return mat[: max(1, min(len(mat), self._effective_concurrency))]
        if not self._cfg.phase_matrix_enabled:
            return self._slots
        phase = _classify_active_phase(snap.active_actions, snap.active_code)
        if phase == "grasp_close":
            mat = PHASE_GRASP_CLOSE_MATRIX
        elif phase == "goto":
            mat = PHASE_GOTO_MATRIX
        else:
            mat = PHASE_OTHER_MATRIX
        return mat[: max(1, min(len(mat), self._effective_concurrency))]

    def _compute_mid_motion_delay_s_locked(self) -> float:
        """Compute adaptive mid-motion dispatch delay from rolling motion_dur_p50 (caller holds `_state_lock`)."""
        base_s = float(self._cfg.mid_motion_dispatch_s)
        if base_s <= 0.0:
            return 0.0
        if len(self._motion_durations_s) >= 3:
            ordered = sorted(self._motion_durations_s)
            p50 = ordered[len(ordered) // 2]
            return min(base_s, max(0.35, float(self._cfg.mid_motion_dispatch_frac) * p50))
        return base_s

    def _slot_mid_motion_status_locked(
        self,
        sl: SlotSpec,
        snap: LiveObsSnapshot,
        now_mono: float,
    ) -> Tuple[bool, bool]:
        """Return `(allowed_now, is_mid_motion_dispatched)` under `_state_lock`.
        ENG-guard: `mid_motion_only` slots NEVER dispatch outside motion (`snap.is_in_motion=False`).
        ENG-guard: Require >=1 valid attachable RGB frame captured strictly after Primitive #1 start (`cam_ts > _motion_start_rgb_ts`) within `max_obs_age_s`.
        ENG-guard: Deduplicate per `(hard_epoch, turn_seq)` unconditionally (even when `rolling_live_fresh=True`)."""
        mmd_s = float(self._cfg.mid_motion_dispatch_s)
        is_fresh_slot = bool(sl.mid_motion_only or sl.branch_type.startswith("live_fresh"))
        if mmd_s <= 0.0 or not is_fresh_slot:
            return True, False
        if not snap.is_in_motion:
            return (not sl.mid_motion_only), False
        cur_tkey = (snap.hard_epoch, snap.turn_seq)
        if self._active_motion_start_ts <= 0.0 or cur_tkey != self._mid_motion_dispatched_key:
            return False, False
        if sl.slot_id in self._mid_motion_dispatched_slots:
            return False, False
        target_delay = self._compute_mid_motion_delay_s_locked()
        elapsed = max(0.0, float(now_mono) - self._active_motion_start_ts)
        if elapsed < target_delay:
            return False, False
        # ENG-guard: Require >=1 valid attachable RGB image captured STRICTLY AFTER Primitive #1 start (`cam_ts > _motion_start_rgb_ts`)
        # and within `[0, max_obs_age_s]` of `now_mono` (never consume dedup on pre-motion or stale/empty frames!).
        max_age = float(self._cfg.max_obs_age_s)
        fresh_cam_found = False
        for img, cam_ts in (
            (snap.primary_rgb, snap.primary_rgb_ts),
            (snap.wrist_rgb, snap.wrist_rgb_ts),
            (snap.left_wrist_rgb, snap.left_wrist_rgb_ts),
        ):
            if not _has_valid_rgb_image(img):
                continue
            if not isinstance(cam_ts, (int, float)) or isinstance(cam_ts, bool):
                continue
            cts = float(cam_ts)
            if not math.isfinite(cts) or cts <= 0.0:
                continue
            if cts > self._motion_start_rgb_ts and 0.0 <= (float(now_mono) - cts) <= max_age:
                fresh_cam_found = True
                break
        if not fresh_cam_found:
            return False, False
        return True, True

    def _pick_next_slot(
        self,
        snap: Optional[LiveObsSnapshot] = None,
        *,
        now_mono: Optional[float] = None,
    ) -> Optional[SlotSpec]:
        if (
            now_mono is not None
            and not isinstance(now_mono, bool)
            and isinstance(now_mono, (int, float))
            and math.isfinite(float(now_mono))
        ):
            eff_now = float(now_mono)
        else:
            eff_now = time.monotonic()
        with self._state_lock:
            eff_snap = snap if snap is not None else self._live_snap
            slots = self._active_phase_slots(eff_snap)
            n = len(slots)
            for offset in range(n):
                idx = (self._rr_slot_cursor + offset) % n
                sl = slots[idx]
                if sl.slot_id not in self._inflight_slots:
                    if (
                        sl.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                        and self._cfg.dual_speed_enabled
                        and self._cfg.deep_max_turn_age > 0
                        and self._pool.has_fresh_deep_subgoal(eff_snap, max_turn_age=1)
                    ):
                        continue
                    mm_ok, _mm_tag = self._slot_mid_motion_status_locked(sl, eff_snap, eff_now)
                    if not mm_ok:
                        continue
                    self._rr_slot_cursor = (idx + 1) % n
                    return sl
            return None

    async def _scheduler_loop(self) -> None:
        client_kwargs: Dict[str, Any] = {
            "timeout": None,
            "trust_env": False,
            "follow_redirects": False,
        }
        if self._async_transport is not None:
            client_kwargs["transport"] = self._async_transport
        else:
            client_kwargs["verify"] = (
                ssl.create_default_context(cafile=str(Path(self._ca_file).expanduser())) if self._ca_file else True
            )

        active_tasks: Set[asyncio.Task[Any]] = set()
        async with httpx.AsyncClient(**client_kwargs) as client:
            with self._state_lock:
                self._async_client = client
                self._active_tasks = active_tasks
            try:
                while not self._stop_event.is_set():
                    self._maybe_spawn_one(client, active_tasks)
                    if self._wake_event is not None:
                        self._wake_event.clear()
                        try:
                            await asyncio.wait_for(self._wake_event.wait(), timeout=0.05)
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(0.05)
            finally:
                with self._state_lock:
                    self._async_client = None
                    self._active_tasks = None
                for t in list(active_tasks):
                    if not t.done():
                        t.cancel()
                if active_tasks:
                    try:
                        await asyncio.wait_for(asyncio.gather(*active_tasks, return_exceptions=True), timeout=1.5)
                    except asyncio.TimeoutError:
                        pass

    def _maybe_spawn_one(self, client: httpx.AsyncClient, active_tasks: Set[asyncio.Task[Any]]) -> None:
        now = time.monotonic()
        with self._state_lock:
            if (
                self._closed
                or self._disabled_due_to_error
                or not self._armed
                or self._context_invalidated
                or self._spawn_paused_for_non_action
                or self._perc_streak_paused
                or self._live_s2_active
            ):
                return
            snap = self._live_snap
            if not snap.conv_wire or not snap.tools or not _extract_allowed_tool_names(snap.tools):
                return
            # guard: Never append user context directly after an unresolved assistant tool call
            if _ends_with_unresolved_tool_call(snap.conv_wire):
                return
            if len(self._inflight) >= self._effective_concurrency:
                return
            elapsed = now - self._last_spawn_ts
            min_gap = self._cfg.stagger_s * 0.5 if snap.obs_epoch > self._last_spawn_obs_epoch else self._cfg.stagger_s
            if self._last_spawn_ts > 0.0 and elapsed < min_gap:
                return

        slot = self._pick_next_slot(snap, now_mono=now)
        if slot is None:
            return
        ep_url, model_name, api_key = self._pick_endpoint(slot)
        if not ep_url or not model_name:
            return

        with self._state_lock:
            if (
                self._closed
                or self._disabled_due_to_error
                or not self._armed
                or self._context_invalidated
                or self._spawn_paused_for_non_action
                or self._perc_streak_paused
                or self._live_s2_active
                or len(self._inflight) >= self._effective_concurrency
            ):
                return
            if slot.slot_id in self._inflight_slots:
                return
            # Re-read latest snapshot atomically under lock
            snap = self._live_snap
            if (
                not snap.conv_wire
                or not snap.tools
                or not _extract_allowed_tool_names(snap.tools)
                or _ends_with_unresolved_tool_call(snap.conv_wire)
            ):
                return
            # guard & ENG-guard: Re-sample monotonic clock under lock & revalidate phase + mid-motion gate (zero TOCTOU!)
            now_final = time.monotonic()
            if slot not in self._active_phase_slots(snap):
                return
            mm_ok, is_mid_dispatched = self._slot_mid_motion_status_locked(slot, snap, now_final)
            if not mm_ok:
                return
            if is_mid_dispatched:
                cur_tkey = (snap.hard_epoch, snap.turn_seq)
                if cur_tkey != self._mid_motion_dispatched_key:
                    self._mid_motion_dispatched_key = cur_tkey
                    self._mid_motion_dispatched_slots.clear()
                self._mid_motion_dispatched_slots.add(slot.slot_id)
                self._mid_motion_fresh_spawned += 1
            self._req_seq += 1
            req_id = f"cag-{self._req_seq:04d}-s{slot.slot_id}"
            self._last_spawn_ts = now_final
            self._last_spawn_obs_epoch = snap.obs_epoch
            self._spawned_total += 1
            rec = _InFlightRecord(
                req_id=req_id,
                slot_id=slot.slot_id,
                branch_type=slot.branch_type,
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                spawn_ts=now_final,
                turn_seq=snap.turn_seq,
                soft_epoch=self._soft_epoch,
                enable_thinking=bool(slot.enable_thinking),
                effort_tier=_derive_slot_effort_tier(slot),
                mid_motion_dispatched=is_mid_dispatched,
            )
            self._inflight[req_id] = rec
            self._inflight_slots.add(slot.slot_id)
            self._inflight_samples.append(len(self._inflight))
            # guard: Assign rec.task BEFORE releasing _state_lock so invalidate_hard can NEVER miss cancelling it!
            task = asyncio.create_task(self._run_slot_request(client, rec, slot, snap, ep_url, model_name, api_key))
            rec.task = task
            active_tasks.add(task)
            task.add_done_callback(active_tasks.discard)

        self._timeline.log_s2(
            event="spawn",
            req_id=req_id,
            slot_id=slot.slot_id,
            model=model_name,
            endpoint=ep_url,
            branch_type=slot.branch_type,
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            t_spawn=now,
            status="in_flight",
        )

    def _build_slot_messages(self, snap: LiveObsSnapshot, slot: SlotSpec) -> List[Dict[str, Any]]:
        """Share verbatim `conv_wire` prefix (90%+ KV cache hit) + synthetic Turn-(t-1) + compact live-obs tail."""
        msgs, _used_rgb_ts, _syn_no_rgb = self._build_slot_messages_with_rgb_ts(snap, slot)
        return msgs

    def _build_slot_messages_with_rgb_ts(
        self, snap: LiveObsSnapshot, slot: SlotSpec, *, skip_synthetic_turn: bool = False
    ) -> Tuple[List[Dict[str, Any]], float, bool]:
        """Build S2 prompt messages excluding expired cameras, returning `(msgs, min_included_cam_ts, used_synthetic_no_rgb)`."""
        msgs: List[Dict[str, Any]] = [copy.deepcopy(dict(m)) for m in snap.conv_wire]
        tool_name = _extract_primary_tool_name(snap.tools)

        # Synthetic Turn-(t-1) anti-replay guard (spec + v3.9.1 spec §2):
        # Skipped on post-motion fast-track replan (`skip_synthetic_turn=True`) where Turn-(t-1) is already in conv_wire!
        raw_code = "" if skip_synthetic_turn else str(snap.active_code or "").strip()
        injected_synthetic = False
        if raw_code and msgs:
            tail_role = str(msgs[-1].get("role") or "").strip().lower()
            prev_asst_code = _last_assistant_code(msgs)
            if tail_role != "assistant" and prev_asst_code != raw_code:
                injected_synthetic = True
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "cag_active",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps({"code": raw_code}, ensure_ascii=False),
                                },
                            }
                        ],
                    }
                )
                exp_h, exp_arms_h = _derive_expected_holding(
                    snap.active_actions,
                    snap.arms_holding,
                    holding_at_spawn=snap.holding,
                    branch_type=slot.branch_type,
                    active_code=snap.active_code,
                    allow_planned_release=bool(self._cfg.allow_planned_release_handoff),
                    single_arm_topology=bool(
                        self._cfg.single_arm_topology
                        and (self._cfg.allow_planned_release_handoff or self._cfg.depth2_chain_enabled)
                    ),
                )
                steps_summary, n_phys_steps = _format_active_steps_summary(snap.active_actions, exp_h, exp_arms_h)
                if not slot.branch_type.startswith("live_fresh"):
                    syn_scen = ContingencyScenario(
                        option_id=f"S{slot.slot_id}",
                        scenario_label=slot.scenario_label,
                        color_name="GREEN",
                        title=slot.branch_type,
                        s2_hypothesis=slot.scenario_prompt,
                        s1_match_hint="",
                    )
                    status_txt = _build_synthetic_tool_outcome(
                        syn_scen,
                        snap.active_summary or _extract_code_summary(raw_code),
                        snap.active_actions,
                        snap.tcp_xyz,
                    )
                    # v3.9.2 (spec / guard) + CAG Dual-Speed: Hypothetical completion phrasing strictly on nominal/grasp_ok/deep_subgoal_next!
                    if slot.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES and n_phys_steps > 0 and steps_summary:
                        status_txt += (
                            f"\nHypothetical nominal completion of ALL {n_phys_steps} step(s) in this cell: {steps_summary}. "
                            f"Do NOT repeat ANY step above; inspect the `[Progress Ledger]` and live RGB to emit the NEXT "
                            f"subgoal step (direct motion or clean grounded perception relocalization if a new object must be found)."
                        )
                    elif slot.scenario_label in ("nominal_success", "grasp_ok") and n_phys_steps > 0 and steps_summary:
                        status_txt += (
                            f"\nHypothetical nominal completion of ALL {n_phys_steps} step(s) in this cell: {steps_summary}. "
                            f"Do NOT repeat ANY step above (including intermediate gripper or lift calls); "
                            f"emit ONLY the NEXT stage after step {n_phys_steps}."
                        )
                    elif slot.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                        status_txt = (
                            f"Hypothetical physical outcome: GRASP FAILED (`holding=False`, gripper closed empty or object slipped "
                            f"during: {steps_summary or snap.active_summary or _extract_code_summary(raw_code)}). "
                            f"Do NOT lift or transport empty air; emit a safe recovery (`gripper('open')` + vertical retract/re-approach"
                            + (" or grounded `find()`/`measure()` if the target shifted)." if slot.allow_perception_relocalize else ").")
                        )
                    elif slot.branch_type in _BLOCKED_RETRACT_BRANCH_TYPES:
                        status_txt = (
                            f"Hypothetical physical outcome: MOVE BLOCKED / NOT REACHED (`blocked=True` or `reached=False` "
                            f"during: {steps_summary or snap.active_summary or _extract_code_summary(raw_code)}). "
                            f"Do NOT push into the obstacle; emit a safe vertical clearance lift / retract-and-reapproach"
                            + (" (or grounded perception relocalization if occluded)." if slot.allow_perception_relocalize else " motion.")
                        )
                else:
                    # guard: On live_fresh_*, label steps strictly as planned in-flight (never claim conditional steps already ran)!
                    if n_phys_steps > 0 and steps_summary:
                        status_txt = (
                            f"IN-FLIGHT (currently executing cell, planned steps: {steps_summary}). "
                            f"Your proposed cell runs ONLY AFTER the active cell finishes: do NOT repeat ANY step above "
                            f"and do NOT call find/measure/to_world/to_pixel/look/state. Using the latest live RGB frames "
                            f"below and 3D coordinates/variables already in the REPL history, emit ONLY the NEXT distinct physical motion."
                        )
                    else:
                        status_txt = (
                            f"IN-FLIGHT (currently executing cell: {snap.active_summary or _extract_code_summary(raw_code)}). "
                            f"Your proposed cell runs ONLY AFTER the active cell finishes: do NOT repeat it and "
                            f"do NOT call find/measure/to_world/to_pixel/look/state. Using the latest live RGB frames "
                            f"below and 3D coordinates/variables already in the REPL history, emit ONLY the NEXT distinct physical motion."
                        )
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": "cag_active",
                        "content": status_txt,
                    }
                )

        state_lines = [f"[CAG Continuous Live Context | obs_epoch={snap.obs_epoch} | slot={slot.branch_type}]"]
        if snap.tcp_xyz is not None:
            state_lines.append(
                f"Live TCP: ({snap.tcp_xyz[0]:.3f}, {snap.tcp_xyz[1]:.3f}, {snap.tcp_xyz[2]:.3f}) | "
                f"Holding: {snap.holding}"
            )
        if snap.arms_tcp:
            arm_bits = [
                f"{k}=({v[0]:.3f},{v[1]:.3f},{v[2]:.3f})"
                for k, v in sorted(snap.arms_tcp.items())
                if isinstance(v, (list, tuple)) and len(v) >= 3
            ]
            if arm_bits:
                state_lines.append("Arms TCP: " + ", ".join(arm_bits))
        if snap.active_summary:
            state_lines.append(
                f"CURRENTLY EXECUTING CELL (will finish before your code runs): {snap.active_summary}"
            )
        if snap.progress_ledger and (
            slot.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES or slot.branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES
        ):
            ledger_txt = _format_progress_ledger_text(snap.progress_ledger)
            if ledger_txt:
                state_lines.append(ledger_txt)
        state_lines.append(slot.scenario_prompt)
        if self._cfg.safe_macro_chunk_v2:
            state_lines.append(SAFE_MACRO_CHUNK_V2_GUIDANCE.strip())
        elif self._cfg.macro_chunk_libero:
            state_lines.append(MACRO_CHUNK_LIBERO_GUIDANCE.strip())
        elif self._cfg.macro_chunk:
            state_lines.append(MACRO_CHUNK_GUIDANCE)

        parts: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(state_lines)}]
        now_img = time.monotonic()
        included_cam_ts: List[float] = []
        # spec + CAG: Do NOT attach pre-motion RGB on fast NoThink contingency slots with synthetic completion;
        # DO attach live RGB on `live_fresh_*` and CAG deep reasoning slots (`deep_subgoal_next`, `deep_grasp_fail`, `deep_blocked_retract`).
        attach_live_rgb = (
            slot.branch_type.startswith("live_fresh")
            or slot.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            or slot.branch_type in ("deep_grasp_fail", "deep_blocked_retract")
            or (not injected_synthetic)
        )
        if attach_live_rgb:
            for label, rgb, cam_ts in (
                ("primary", snap.primary_rgb, snap.primary_rgb_ts),
                ("wrist", snap.wrist_rgb, snap.wrist_rgb_ts),
                ("left_wrist", snap.left_wrist_rgb, snap.left_wrist_rgb_ts),
            ):
                if rgb is None:
                    continue
                # guard: Exclude individually expired cameras so 1 stale wrist camera never stalls S2 supply!
                if not (isinstance(cam_ts, (int, float)) and math.isfinite(float(cam_ts)) and float(cam_ts) > 0.0):
                    continue
                if (now_img - float(cam_ts)) > self._cfg.max_obs_age_s:
                    continue
                data_url = _encode_rgb_jpeg_data_url(
                    rgb, max_side=self._cfg.image_max_side, quality=self._cfg.image_quality
                )
                if data_url:
                    included_cam_ts.append(float(cam_ts))
                    parts.append({"type": "text", "text": f"[live_{label}_rgb]"})
                    parts.append({"type": "image_url", "image_url": {"url": data_url}})
        used_rgb_ts = min(included_cam_ts) if included_cam_ts else 0.0
        used_synthetic_no_rgb = bool(injected_synthetic and (not included_cam_ts))
        if msgs and str(msgs[-1].get("role") or "").strip().lower() == "user":
            tail_u = dict(msgs[-1])
            prev_c = tail_u.get("content")
            if isinstance(prev_c, list):
                tail_u["content"] = list(prev_c) + parts
            elif isinstance(prev_c, str) and prev_c:
                tail_u["content"] = [{"type": "text", "text": prev_c}] + parts
            else:
                tail_u["content"] = parts
            msgs[-1] = tail_u
        else:
            msgs.append({"role": "user", "content": parts})
        return msgs, used_rgb_ts, used_synthetic_no_rgb

    async def _stream_slot_http(
        self,
        client: httpx.AsyncClient,
        rec: _InFlightRecord,
        slot: SlotSpec,
        snap: LiveObsSnapshot,
        ep_url: str,
        model_name: str,
        api_key: str,
        tool_name: str,
        *,
        skip_synthetic_turn: bool = False,
        request_timeout_override_s: Optional[float] = None,
    ) -> Tuple[Optional[float], List[str], List[str], Dict[int, Dict[str, str]], Optional[str], Dict[str, Any], bool, float, bool]:
        msgs, used_rgb_ts, used_synthetic_no_rgb = self._build_slot_messages_with_rgb_ts(
            snap, slot, skip_synthetic_turn=skip_synthetic_turn
        )
        allowed_tool_names = _extract_allowed_tool_names(snap.tools)
        tc_mode = self._cfg.tool_choice_mode
        if not snap.tools or not allowed_tool_names:
            eff_tool_choice: Any = "auto"
        elif tc_mode == "required":
            eff_tool_choice = "required"
        elif tc_mode == "function" and tool_name in allowed_tool_names:
            eff_tool_choice = {"type": "function", "function": {"name": tool_name}}
        else:
            eff_tool_choice = "auto"

        eff_temp = (
            float(slot.temperature)
            if slot.temperature is not None
            else (0.4 if slot.branch_type.startswith("live_fresh") else 0.2)
        )
        _is_d2_slot_tok = (
            slot.branch_type in _DEPTH2_BRANCH_TYPES and int(getattr(self._cfg, "depth2_max_tokens", 0) or 0) > 0
        )
        eff_max_tokens = (
            max(64, int(slot.max_tokens))
            if (slot.enable_thinking or self._cfg.bg_effort_mix_enabled or _is_d2_slot_tok)
            else max(64, min(int(slot.max_tokens), int(self._cfg.bg_max_tokens)))
        )
        if self._cfg.safe_macro_chunk_v2 and not slot.enable_thinking and not _is_d2_slot_tok:
            eff_max_tokens = max(256, eff_max_tokens)
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": msgs,
            "tools": list(snap.tools),
            "tool_choice": eff_tool_choice,
            "max_tokens": eff_max_tokens,
            "temperature": eff_temp,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not slot.enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif slot.reasoning_effort:
            payload["reasoning_effort"] = slot.reasoning_effort
            payload["chat_template_kwargs"] = {"reasoning_effort": slot.reasoning_effort}

        url = _normalize_chat_completions_url(ep_url)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }

        t_first_tok: Optional[float] = None
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tc_acc: Dict[int, Dict[str, str]] = {}
        finish_reason: Optional[str] = None
        raw_usage: Dict[str, Any] = {}
        saw_done = False

        req_to = float(request_timeout_override_s) if request_timeout_override_s is not None else self._cfg.request_timeout_s
        async with client.stream(
            "POST",
            url,
            json=payload,
            headers=headers,
            timeout=req_to,
        ) as resp:
            resp.raise_for_status()
            ce = str(resp.headers.get("content-encoding") or "").strip().lower()
            if ce and ce != "identity":
                raise ValueError("unsupported_content_encoding")

            is_deep_protected_stream = (
                self._cfg.dual_speed_enabled
                and self._cfg.deep_max_turn_age > 0
                and slot.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            )

            def _soft_or_hard_stale() -> bool:
                with self._state_lock:
                    if self._closed or self._context_invalidated or self._live_snap.hard_epoch != rec.hard_epoch:
                        return True
                    if (not is_deep_protected_stream) and self._soft_epoch != rec.soft_epoch:
                        return True
                    return False

            async def _iter_raw_chunks() -> Any:
                if getattr(resp, "is_stream_consumed", False):
                    if _soft_or_hard_stale():
                        raise asyncio.CancelledError()
                    raw_b = resp.content
                    if len(raw_b) > _MAX_RESPONSE_BYTES:
                        raise RuntimeError("response_too_large")
                    for off in range(0, len(raw_b), 65536):
                        if _soft_or_hard_stale():
                            raise asyncio.CancelledError()
                        yield raw_b[off : off + 65536]
                    return
                async for ch in resp.aiter_raw():
                    if _soft_or_hard_stale():
                        raise asyncio.CancelledError()
                    yield ch

            ctype = str(resp.headers.get("content-type") or "").lower()
            if "event-stream" not in ctype:
                buf = bytearray()
                async for chunk in _iter_raw_chunks():
                    if self._stop_event.is_set():
                        raise asyncio.CancelledError()
                    if len(buf) + len(chunk) > _MAX_RESPONSE_BYTES:
                        raise RuntimeError("response_too_large")
                    buf.extend(chunk)
                obj = json.loads(bytes(buf).decode("utf-8", "replace"))
                if not isinstance(obj, dict):
                    raise RuntimeError("non_dict_json_response")
                if "error" in obj and obj["error"]:
                    raise RuntimeError("api_error")
                t_first_tok = time.monotonic()
                with self._state_lock:
                    rec.first_tok_ts = t_first_tok
                self._timeline.log_s2(
                    event="first_tok",
                    req_id=rec.req_id,
                    slot_id=slot.slot_id,
                    model=model_name,
                    endpoint=ep_url,
                    branch_type=slot.branch_type,
                    obs_epoch=snap.obs_epoch,
                    hard_epoch=snap.hard_epoch,
                    motion_seq=snap.motion_seq,
                    t_spawn=rec.spawn_ts,
                    t_first_tok=t_first_tok,
                    status="streaming",
                )
                if isinstance(obj.get("usage"), dict):
                    raw_usage = dict(obj["usage"])
                choices = obj.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    c0 = choices[0]
                    finish_reason = c0.get("finish_reason")
                    msg0 = c0.get("message") or {}
                    if isinstance(msg0.get("content"), str):
                        content_parts.append(msg0["content"])
                    if msg0.get("reasoning_content") or msg0.get("reasoning"):
                        reasoning_parts.append(str(msg0.get("reasoning_content") or msg0.get("reasoning")))
                    raw_tcs = msg0.get("tool_calls")
                    if raw_tcs is not None:
                        if not isinstance(raw_tcs, list):
                            raise RuntimeError("non_list_tool_calls")
                        if len(raw_tcs) > _MAX_TOOL_CALLS:
                            raise RuntimeError("too_many_tool_calls")
                        for idx_t, tc in enumerate(raw_tcs):
                            if not isinstance(tc, dict):
                                raise RuntimeError("non_dict_tool_call")
                            fn0 = tc.get("function")
                            if not isinstance(fn0, dict):
                                raise RuntimeError("non_dict_tool_call_function")
                            arg_s = str(fn0.get("arguments") or "")
                            if len(arg_s.encode("utf-8", "replace")) > _MAX_TOOL_CALL_ARGS_BYTES:
                                raise RuntimeError("tool_call_args_too_large")
                            tc_acc[idx_t] = {
                                "id": str(tc.get("id") or f"{rec.req_id}_tc{idx_t}"),
                                "name": str(fn0.get("name") or ""),
                                "arguments": arg_s,
                            }
                saw_done = True
            else:
                total_sse_bytes = 0
                sse_buf = bytearray()

                def _process_sse_line(raw_line: bytes) -> bool:
                    nonlocal t_first_tok, finish_reason, raw_usage, saw_done
                    s = raw_line.rstrip(b"\r").decode("utf-8", "replace").strip()
                    if not s or not s.startswith("data:"):
                        return False
                    data_s = s[5:].strip()
                    if data_s == "[DONE]":
                        saw_done = True
                        return True
                    obj = json.loads(data_s)
                    if not isinstance(obj, dict):
                        return False
                    if "error" in obj and obj["error"]:
                        raise RuntimeError("sse_error")
                    u = obj.get("usage")
                    if isinstance(u, dict):
                        raw_usage = dict(u)
                    choices = obj.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        return False
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    if not isinstance(delta, dict):
                        return False
                    c_txt = delta.get("content") or ""
                    r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tcs = delta.get("tool_calls") or []
                    if c_txt or r_txt or tcs:
                        if t_first_tok is None:
                            t_first_tok = time.monotonic()
                            with self._state_lock:
                                rec.first_tok_ts = t_first_tok
                            self._timeline.log_s2(
                                event="first_tok",
                                req_id=rec.req_id,
                                slot_id=slot.slot_id,
                                model=model_name,
                                endpoint=ep_url,
                                branch_type=slot.branch_type,
                                obs_epoch=snap.obs_epoch,
                                hard_epoch=snap.hard_epoch,
                                motion_seq=snap.motion_seq,
                                t_spawn=rec.spawn_ts,
                                t_first_tok=t_first_tok,
                                status="streaming",
                            )
                        if c_txt:
                            content_parts.append(str(c_txt))
                        if r_txt:
                            reasoning_parts.append(str(r_txt))
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                raise RuntimeError("non_dict_tool_call")
                            ti = int(tc.get("index") or 0)
                            if ti < 0 or ti >= _MAX_TOOL_CALLS:
                                raise RuntimeError("too_many_tool_calls")
                            ent = tc_acc.setdefault(ti, {"id": "", "name": "", "arguments": ""})
                            if len(tc_acc) > _MAX_TOOL_CALLS:
                                raise RuntimeError("too_many_tool_calls")
                            if tc.get("id"):
                                ent["id"] = str(tc["id"])
                            fn = tc.get("function")
                            if fn is not None and not isinstance(fn, dict):
                                raise RuntimeError("non_dict_tool_call_function")
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    ent["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    ent["arguments"] += str(fn["arguments"])
                                    if len(ent["arguments"].encode("utf-8", "replace")) > _MAX_TOOL_CALL_ARGS_BYTES:
                                        raise RuntimeError("tool_call_args_too_large")
                    return False

                async for chunk in _iter_raw_chunks():
                    if self._stop_event.is_set():
                        raise asyncio.CancelledError()
                    if total_sse_bytes + len(chunk) > _MAX_RESPONSE_BYTES:
                        raise RuntimeError("response_too_large")
                    total_sse_bytes += len(chunk)
                    sse_buf.extend(chunk)
                    while b"\n" in sse_buf:
                        nl = sse_buf.index(b"\n")
                        raw_ln = bytes(sse_buf[:nl])
                        del sse_buf[: nl + 1]
                        if _process_sse_line(raw_ln):
                            break
                    if saw_done:
                        break
                if (not saw_done) and sse_buf:
                    _process_sse_line(bytes(sse_buf))
        return t_first_tok, content_parts, reasoning_parts, tc_acc, finish_reason, raw_usage, saw_done, used_rgb_ts, used_synthetic_no_rgb

    async def _run_slot_request(
        self,
        client: httpx.AsyncClient,
        rec: _InFlightRecord,
        slot: SlotSpec,
        snap: LiveObsSnapshot,
        ep_url: str,
        model_name: str,
        api_key: str,
    ) -> None:
        t_first_tok: Optional[float] = None
        status = "ok"
        prompt_tok = comp_tok = reas_tok = 0
        has_trigger = False
        admitted_cand: Optional[CAGCandidate] = None
        tool_name = _extract_primary_tool_name(snap.tools)
        allowed_tool_names = _extract_allowed_tool_names(snap.tools)

        try:
            # guard: Immediate guard against hard_invalidation occurring right at task startup
            with self._state_lock:
                is_deep_protected = (
                    self._cfg.dual_speed_enabled
                    and self._cfg.deep_max_turn_age > 0
                    and slot.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                )
                if (
                    self._closed
                    or self._context_invalidated
                    or self._live_snap.hard_epoch != rec.hard_epoch
                    or ((not is_deep_protected) and self._soft_epoch != rec.soft_epoch)
                ):
                    raise asyncio.CancelledError()

            # guard: Overall per-request wall deadline (prevents SSE keepalives from pinning slots indefinitely!)
            (
                t_first_tok,
                content_parts,
                reasoning_parts,
                tc_acc,
                finish_reason,
                raw_usage,
                saw_done,
                used_rgb_ts,
                used_synthetic_no_rgb,
            ) = await asyncio.wait_for(
                self._stream_slot_http(client, rec, slot, snap, ep_url, model_name, api_key, tool_name),
                timeout=self._cfg.request_timeout_s,
            )

            # guard: Strict completion check — require saw_done AND finish_reason in ("stop", "tool_calls")!
            if not saw_done or finish_reason not in ("stop", "tool_calls"):
                raise RuntimeError("incomplete_or_truncated_stream")

            done_ts = time.monotonic()
            parsed_calls: List[Dict[str, Any]] = []
            for ti in sorted(tc_acc):
                ent = tc_acc[ti]
                raw_args = ent["arguments"]
                nm = str(ent["name"] or "").strip()
                # guard: Require explicit allowed tool name & valid JSON object arguments (empty allowlist rejects ALL)!
                if not nm or nm not in allowed_tool_names:
                    raise RuntimeError("disallowed_tool_name")
                try:
                    arg_obj = json.loads(raw_args) if raw_args.strip() else None
                except Exception as exc:
                    raise RuntimeError("invalid_tool_call_json") from exc
                if not isinstance(arg_obj, dict) or not isinstance(arg_obj.get("code"), str) or not arg_obj["code"].strip():
                    raise RuntimeError("invalid_tool_call_args")
                parsed_calls.append(
                    {
                        "id": ent["id"] or f"{rec.req_id}_tc{ti}",
                        "type": "function",
                        "function": {"name": nm, "arguments": json.dumps(arg_obj, ensure_ascii=False)},
                    }
                )

            full_text = "".join(content_parts)
            full_reas = "".join(reasoning_parts)
            usage = read_usage(raw_usage) if raw_usage else {}
            prompt_tok = int(usage.get("prompt", 0) or raw_usage.get("prompt_tokens", 0) or 0)
            comp_tok = int(usage.get("completion", 0) or raw_usage.get("completion_tokens", 0) or 0)
            det = raw_usage.get("completion_tokens_details") or {}
            reas_tok = int(
                (det.get("reasoning_tokens") if isinstance(det, dict) else 0) or usage.get("reasoning", 0) or 0
            )
            if reas_tok == 0 and full_reas:
                reas_tok = max(1, len(full_reas) // 4)
            norm_usage = {"prompt": prompt_tok, "completion": comp_tok, "reasoning": reas_tok}

            raw_msg: Dict[str, Any] = {"role": "assistant", "content": full_text}
            if full_reas:
                raw_msg["reasoning_content"] = full_reas
            if parsed_calls:
                raw_msg["tool_calls"] = parsed_calls

            reply = Reply(
                text=full_text,
                calls=parsed_calls,
                finish_reason=finish_reason,
                usage=norm_usage,
                reasoning=(full_reas or None),
                attempts=1,
                seconds=max(0.0, done_ts - rec.spawn_ts),
                raw_message=raw_msg,
            )
            code = _extract_code_from_reply(reply, allowed_tool_names=allowed_tool_names)
            if not reply.calls and code:
                if tool_name not in allowed_tool_names:
                    raise RuntimeError("disallowed_tool_name")
                syn_args = json.dumps({"code": code}, ensure_ascii=False)
                if len(syn_args.encode("utf-8", "replace")) > _MAX_TOOL_CALL_ARGS_BYTES:
                    raise RuntimeError("tool_call_args_too_large")
                syn_call = {
                    "id": f"{rec.req_id}_tc0",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": syn_args},
                }
                reply.calls = [syn_call]
                reply.raw_message["tool_calls"] = [syn_call]

            trigger, has_trigger = _extract_visual_trigger(code)
            actions = list(extract_structured_actions(code)) if code else []
            exp_tcp = _extract_first_goto_xyz(actions)
            exp_holding, exp_arms_holding = _derive_expected_holding(
                snap.active_actions,
                snap.arms_holding,
                holding_at_spawn=snap.holding,
                branch_type=slot.branch_type,
                active_code=snap.active_code,
                allow_planned_release=bool(self._cfg.allow_planned_release_handoff),
                single_arm_topology=bool(
                    self._cfg.single_arm_topology
                    and (self._cfg.allow_planned_release_handoff or self._cfg.depth2_chain_enabled)
                ),
            )

            cand_kind = _classify_code_kind(code) if code else "action"
            cand = CAGCandidate(
                req_id=rec.req_id,
                slot_id=slot.slot_id,
                model=model_name,
                endpoint=_sanitize_url(ep_url),
                branch_type=slot.branch_type,
                scenario_label=slot.scenario_label,
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                motion_seq=snap.motion_seq,
                turn_seq=snap.turn_seq,
                spawn_ts=rec.spawn_ts,
                first_tok_ts=t_first_tok,
                done_ts=done_ts,
                obs_ts=snap.obs_ts,
                rgb_ts=used_rgb_ts,
                used_synthetic_no_rgb=used_synthetic_no_rgb,
                expected_tcp=exp_tcp,
                tcp_at_spawn=snap.tcp_xyz,
                arms_tcp_at_spawn=(dict(snap.arms_tcp) if snap.arms_tcp else None),
                active_target_tcp=_extract_last_goto_xyz(snap.active_actions),
                active_arms_target_tcp=_extract_last_goto_xyz_by_arm(snap.active_actions),
                holding_at_spawn=snap.holding,
                arms_holding_at_spawn=(dict(snap.arms_holding) if snap.arms_holding else None),
                expected_holding=exp_holding,
                expected_arms_holding=exp_arms_holding,
                trigger=trigger,
                code=code,
                reply=reply,
                kind=cand_kind,
                actions=actions,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                reasoning_tokens=reas_tok,
                effort_tier=rec.effort_tier or _derive_slot_effort_tier(slot),
                mid_motion_dispatched=bool(rec.mid_motion_dispatched),
            )

            # guard + v3.9.1 + CAG: Atomic hard_epoch + turn_seq check (with bounded cross-turn window for deep_subgoal_next)
            with self._state_lock:
                deep_age = self._cfg.deep_max_turn_age if self._cfg.dual_speed_enabled else 0
                if deep_age > 0 and slot.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES:
                    turn_ok = (self._live_snap.turn_seq == rec.turn_seq) or (
                        rec.turn_seq > 0 and 0 <= (self._live_snap.turn_seq - rec.turn_seq) <= deep_age
                    )
                else:
                    turn_ok = self._live_snap.turn_seq == rec.turn_seq
                soft_ok = (
                    deep_age > 0 and slot.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                ) or (self._soft_epoch == rec.soft_epoch)
                still_valid_epoch = (
                    (not self._closed)
                    and (not self._context_invalidated)
                    and (self._live_snap.hard_epoch == rec.hard_epoch)
                    and soft_ok
                    and turn_ok
                )
                if not still_valid_epoch:
                    status = "stale_hard_epoch"
                else:
                    ok_adm, adm_reason = self._pool.admit(cand, allowed_tool_names=allowed_tool_names)
                    if ok_adm:
                        admitted_cand = cand
                        status = "admitted"
                    else:
                        status = f"rejected_{adm_reason}"

            self._timeline.log_s2(
                event="done",
                req_id=rec.req_id,
                slot_id=slot.slot_id,
                model=model_name,
                endpoint=ep_url,
                branch_type=slot.branch_type,
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                motion_seq=snap.motion_seq,
                t_spawn=rec.spawn_ts,
                t_first_tok=t_first_tok,
                t_done=done_ts,
                status=status,
                prompt_tok=prompt_tok,
                comp_tok=comp_tok,
                reas_tok=reas_tok,
                has_trigger=has_trigger,
            )
            with self._state_lock:
                self._completed_total += 1
                self._prompt_tokens_total += prompt_tok
                self._completion_tokens_total += comp_tok
                if admitted_cand is not None:
                    self._supply_done_ts.append(done_ts)
                    if admitted_cand.mid_motion_dispatched:
                        self._mid_motion_fresh_admitted += 1
                    if not slot.enable_thinking:
                        lat_s = done_ts - rec.spawn_ts
                        if math.isfinite(lat_s) and 0.0 < lat_s <= 30.0:
                            self._nothink_latencies.append(lat_s)
        except asyncio.CancelledError:
            self._timeline.log_s2(
                event="cancel",
                req_id=rec.req_id,
                slot_id=slot.slot_id,
                model=model_name,
                endpoint=ep_url,
                branch_type=slot.branch_type,
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                motion_seq=snap.motion_seq,
                t_spawn=rec.spawn_ts,
                t_first_tok=t_first_tok,
                t_done=time.monotonic(),
                status="cancelled",
            )
            with self._state_lock:
                self._cancelled_total += 1
        except Exception as exc:
            self._timeline.log_s2(
                event="done",
                req_id=rec.req_id,
                slot_id=slot.slot_id,
                model=model_name,
                endpoint=ep_url,
                branch_type=slot.branch_type,
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                motion_seq=snap.motion_seq,
                t_spawn=rec.spawn_ts,
                t_first_tok=t_first_tok,
                t_done=time.monotonic(),
                status=f"error:{type(exc).__name__}",
            )
            with self._state_lock:
                self._failed_total += 1
        finally:
            with self._pool_cond:
                self._inflight.pop(rec.req_id, None)
                self._inflight_slots.discard(slot.slot_id)
                if admitted_cand is not None:
                    self._arrival_seq += 1
                self._pool_cond.notify_all()
            self._notify_loop()


    def stats(self) -> Dict[str, Any]:
        with self._state_lock:
            avg_inf = (
                round(sum(self._inflight_samples) / len(self._inflight_samples), 3)
                if self._inflight_samples
                else 0.0
            )
            dts = [
                self._supply_done_ts[i] - self._supply_done_ts[i - 1]
                for i in range(1, len(self._supply_done_ts))
                if self._supply_done_ts[i] >= self._supply_done_ts[i - 1]
            ]
            supply_p50 = round(sorted(dts)[len(dts) // 2], 3) if dts else 0.0
            motion_dur_p50 = (
                round(sorted(self._motion_durations_s)[len(self._motion_durations_s) // 2], 3)
                if self._motion_durations_s
                else 0.0
            )
            macro_prims = (
                round(sum(self._macro_primitives_counts) / len(self._macro_primitives_counts), 3)
                if self._macro_primitives_counts
                else 0.0
            )
            bg_cancel_waste = (
                round(min(1.0, max(0.0, self._cancelled_total / self._spawned_total)), 4)
                if self._spawned_total > 0
                else 0.0
            )
            return {
                "cag_spawned": self._spawned_total,
                "cag_completed": self._completed_total,
                "cag_cancelled": self._cancelled_total,
                "cag_cancelled_on_live_s2": self._cancelled_on_live_s2,
                "cag_failed": self._failed_total,
                "cag_avg_s2_inflight": avg_inf,
                "cag_supply_interval_p50_s": supply_p50,
                "cag_prompt_tokens": self._prompt_tokens_total,
                "cag_completion_tokens": self._completion_tokens_total,
                "cag_init_error": self._init_error,
                "cag_perc_streak_paused": int(self._perc_streak_pause_count),
                "macro_primitives_per_turn": macro_prims,
                "motion_dur_p50": motion_dur_p50,
                "bg_cancel_waste_rate": bg_cancel_waste,
                "mid_motion_fresh_spawned": self._mid_motion_fresh_spawned,
                "mid_motion_fresh_admitted": self._mid_motion_fresh_admitted,
            }


def _filter_reusable_non_vrv(cands: Sequence[CAGCandidate]) -> List[CAGCandidate]:
    """CAG: Never expose `requires_visual_release_verify=True` candidates in `reusable_candidates`
    so unverified/S1-rejected pure-release candidates can NEVER bypass VRV via Live BoK head-start."""
    return [c for c in (cands or ()) if not bool(getattr(c, "requires_visual_release_verify", False))]


class ContinuousS1Consumer:
    """Clock 2: Sub-second visual candidate discriminator with adaptive in-flight join & multi-candidate gather."""

    def __init__(
        self,
        cfg: CAGConfig,
        scheduler: ContinuousS2Scheduler,
        pool: CandidatePool,
        timeline: CAGTimelineLogger,
        *,
        decision2_client: Any = None,
        run_coro_fn: Optional[Callable[[Any], Any]] = None,
        render_contingency_overlay_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
    ) -> None:
        self._cfg = cfg
        self._scheduler = scheduler
        self._pool = pool
        self._timeline = timeline
        self._d2 = decision2_client
        self._run_coro_fn = run_coro_fn
        self._render_overlay_fn = render_contingency_overlay_fn
        self._ik_check_fn = ik_check_fn

        self._lock = threading.RLock()
        self._fresh_consec = 0
        self._stale_consec = 0
        self._d2_consec = 0
        self._last_commit_hard_epoch = -1
        self._zero_progress_consec = 0
        self._last_commit_tcp: Optional[Tuple[float, float, float]] = None
        self._last_holding: Optional[bool] = None

        # Telemetry
        self._rounds = 0
        self._hits_fresh = 0
        self._hits_contingency = 0
        self._hits_joined = 0
        self._hits_deep_subgoal = 0
        self._deep_presented_to_s1 = 0
        self._hits_recovery = 0
        self._hits_by_effort_tier: Dict[str, int] = {"low": 0, "medium": 0, "high": 0}
        self._hits_mid_motion_fresh = 0
        self._join_wait_extended = 0
        self._streaming_join_cap_s = _parse_streaming_join_cap_s()
        self._streaming_join_extended = 0
        self._multi_gather_waits = 0
        self._multi_gather_hits = 0
        self._candidate_ready_rounds = 0
        self._multi_candidate_rounds = 0
        self._replans = 0
        self._low_conf = 0
        self._empty_misses = 0
        self._consec_cap_resets = 0
        self._s1_calls = 0
        self._s1_errors = 0
        self._safe_macro_tiebreak_wins = 0
        self._d2_stale_cap_exempted = 0
        self._visual_release_verify_accepted = 0
        self._visual_release_verify_rejected = 0
        self._s1_latencies_ms: List[float] = []
        self._wall_saved_s = 0.0
        self._pre_arrival_s1_hook: Optional[Callable[..., Optional[CAGSelectionResult]]] = None

    def reset_consec(self) -> None:
        with self._lock:
            self._fresh_consec = 0
            self._stale_consec = 0
            self._d2_consec = 0
            self._last_commit_hard_epoch = -1
            self._zero_progress_consec = 0
            self._last_commit_tcp = None
            self._last_holding = None

    def allowed_candidate_modes(self) -> Tuple[bool, bool]:
        """Return `(allow_fresh, allow_stale)` respecting consecutive-hit caps under `_lock`."""
        with self._lock:
            allow_fresh = self._fresh_consec < int(self._cfg.max_fresh_consec)
            allow_stale = self._stale_consec < int(self._cfg.max_stale_consec)
            return allow_fresh, allow_stale

    def allowed_depth2_stale_exempt(self) -> bool:
        """CAG: True iff promoted Depth-2 is allowed past `allow_stale=False` (`_d2_consec < depth2_max_consec`)."""
        with self._lock:
            return bool(
                self._cfg.depth2_chain_enabled
                and self._cfg.depth2_exempt_stale_cap
                and self._d2_consec < int(self._cfg.depth2_max_consec)
            )


    def _build_s1_options_and_overlay(
        self,
        shown: Sequence[CAGCandidate],
        snap: LiveObsSnapshot,
        *,
        allow_live_renderer: bool = True,
    ) -> Tuple[Dict[str, CAGCandidate], List[Dict[str, Any]], Any]:
        """Build S1 option dicts (with `branch_type`/`source_type`/`is_fresh`/`candidate_age_s`) + overlay RGB on main thread."""
        letters = ["A", "B", "C", "D"]
        colors = ["GREEN", "BLUE", "ORANGE", "CYAN"]
        now_opt = time.monotonic()
        opt_by_key: Dict[str, CAGCandidate] = {}
        overlay_metas: List[Dict[str, Any]] = []
        d2_options: List[Dict[str, Any]] = []
        for idx, c in enumerate(list(shown)[: len(letters)]):
            let = letters[idx]
            col = colors[idx]
            key = f"opt_{let.lower()}"
            opt_by_key[key] = c
            proj_targets: List[List[float]] = []
            arm_hint: Optional[str] = None
            for act in c.actions:
                if act.get("arm") and arm_hint is None:
                    arm_hint = str(act.get("arm"))
                if act.get("fn") == "goto" and act.get("target_xyz") is not None:
                    xyz = act.get("target_xyz")
                    if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
                        try:
                            pt = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
                            if all(math.isfinite(v) for v in pt):
                                proj_targets.append(pt)
                        except (TypeError, ValueError):
                            pass
            overlay_metas.append(
                {
                    "option_id": let,
                    "scenario_label": c.scenario_label,
                    "color_name": col,
                    "code": c.code,
                    "targets_xyz": proj_targets,
                    "arm": arm_hint,
                }
            )
            opt_entry: Dict[str, Any] = {
                "option_key": key,
                "option_id": let,
                "scenario_label": c.scenario_label,
                "scenario_title": c.branch_type,
                "branch_type": c.branch_type,
                "source_type": c.branch_type,
                "kind": str(c.kind or "action"),
                "is_fresh": bool(c.is_fresh),
                "candidate_age_s": round(max(0.0, now_opt - float(c.done_ts)), 3),
                "color_name": col,
                "match_hint": "",
                "visual_trigger": c.trigger or c.branch_type,
                "code": c.code,
                "summary": _extract_code_summary(c.code, max_len=140),
                "targets_xyz": proj_targets,
                "arm": arm_hint,
            }
            if c.ik_verified:
                opt_entry["ik_status"] = "IK_OK"
            d2_options.append(opt_entry)

        overlay_rgb: Any = None
        if allow_live_renderer and self._render_overlay_fn is not None:
            try:
                overlay_rgb = self._render_overlay_fn(overlay_metas)
            except Exception:
                overlay_rgb = None
        if isinstance(overlay_rgb, dict) and "_overlay_meta" in overlay_rgb:
            overlay_rgb = {k: v for k, v in overlay_rgb.items() if k != "_overlay_meta"}
        if not _has_valid_rgb_image(overlay_rgb):
            now_fb = time.monotonic()

            def _cam_fresh(img: Any, cam_ts: float) -> bool:
                return (
                    _has_valid_rgb_image(img)
                    and isinstance(cam_ts, (int, float))
                    and math.isfinite(float(cam_ts))
                    and float(cam_ts) > 0.0
                    and (now_fb - float(cam_ts)) <= self._cfg.max_obs_age_s
                )

            fallback_imgs: Dict[str, Any] = {}
            if _cam_fresh(snap.primary_rgb, snap.primary_rgb_ts):
                fallback_imgs["primary"] = snap.primary_rgb
            if _cam_fresh(snap.wrist_rgb, snap.wrist_rgb_ts):
                fallback_imgs["wrist"] = snap.wrist_rgb
            if _cam_fresh(snap.left_wrist_rgb, snap.left_wrist_rgb_ts):
                fallback_imgs["left_wrist"] = snap.left_wrist_rgb
            overlay_rgb = fallback_imgs if fallback_imgs else None
        return opt_by_key, d2_options, overlay_rgb

    def _d2_accepts_delta_context(self) -> bool:
        """Skip unnecessary RGB copies in `build_delta_s1_context` when S1 client doesn't accept delta kwargs."""
        if self._d2 is None or not hasattr(self._d2, "select_contingency"):
            return False
        try:
            sig = inspect.signature(self._d2.select_contingency)
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                return True
            return ("prev_frame" in sig.parameters) or ("delta_telemetry" in sig.parameters)
        except (TypeError, ValueError):
            return False

    def _build_d2_select_kwargs(
        self,
        *,
        overlay_rgb: Any,
        timeout_s: float,
        post_state_summary: str,
        prev_frame: Any = None,
        delta_telemetry: Optional[Mapping[str, Any]] = None,
        selection_mode: str = "auto",
        include_none_replan: bool = True,
    ) -> Dict[str, Any]:
        """Inspect `select_contingency` signature and pass only supported optional kwargs (100% backward-compatible)."""
        d2_kwargs: Dict[str, Any] = {
            "overlay_rgb": overlay_rgb,
            "timeout_s": timeout_s,
        }
        opt_map: Dict[str, Any] = {
            "post_state_summary": post_state_summary,
            "prev_frame": prev_frame,
            "delta_telemetry": delta_telemetry,
            "selection_mode": selection_mode,
            "include_none_replan": include_none_replan,
        }
        try:
            sig = inspect.signature(self._d2.select_contingency)
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            for k, v in opt_map.items():
                if has_varkw or k in sig.parameters:
                    d2_kwargs[k] = v
        except (TypeError, ValueError):
            d2_kwargs["post_state_summary"] = post_state_summary
        return d2_kwargs

    @staticmethod
    def _parse_s1_verdict(verdict: Any) -> Tuple[str, float, float]:
        """guard: Guarded S1 probability & margin parsing (fail-closed on timed_out / NaN / inf / out-of-range!)."""
        if bool(getattr(verdict, "timed_out", False)):
            return "none_replan", 0.0, 0.0
        choice = str(getattr(verdict, "choice", "none_replan") or "none_replan").strip().lower()
        raw_probs = getattr(verdict, "probs", None)
        probs: Dict[str, float] = {}
        if isinstance(raw_probs, Mapping):
            for pk, pv in raw_probs.items():
                fv = float(pv)
                if not (math.isfinite(fv) and 0.0 <= fv <= 1.0):
                    raise ValueError("non_finite_s1_prob")
                probs[str(pk).strip().lower()] = fv
        raw_conf = probs.get(choice, getattr(verdict, "confidence", 0.0))
        conf = float(raw_conf if raw_conf is not None else 0.0)
        if not (math.isfinite(conf) and 0.0 <= conf <= 1.0):
            raise ValueError("non_finite_s1_conf")
        other_probs = [v for k, v in probs.items() if k != choice]
        margin = conf - (max(other_probs) if other_probs else 0.0)
        if not math.isfinite(margin):
            raise ValueError("non_finite_s1_margin")
        return choice, conf, margin

    def _required_thresholds(self, chosen: CAGCandidate, *, outcome_matched: bool = False) -> Tuple[float, float]:
        if chosen.branch_type in _FAST_NOMINAL_BRANCH_TYPES:
            base_p, base_m = self._cfg.min_prob, self._cfg.min_margin
        elif chosen.branch_type in _DEPTH2_BRANCH_TYPES and self._cfg.depth2_chain_enabled:
            base_p, base_m = self._cfg.min_prob, self._cfg.min_margin
        elif chosen.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES:
            base_p, base_m = (
                max(_DEEP_SUBGOAL_MIN_PROB_FLOOR, float(self._cfg.deep_subgoal_min_prob)),
                max(_DEEP_SUBGOAL_MIN_MARGIN_FLOOR, float(self._cfg.deep_subgoal_min_margin)),
            )
        elif chosen.is_fresh:
            base_p, base_m = self._cfg.live_fresh_min_prob, self._cfg.live_fresh_min_margin
        elif outcome_matched and chosen.branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES:
            base_p, base_m = (
                max(_RECOVERY_S1_MIN_PROB_FLOOR, float(self._cfg.recovery_s1_min_prob)),
                max(_RECOVERY_S1_MIN_MARGIN_FLOOR, float(self._cfg.recovery_s1_min_margin)),
            )
        else:
            # guard: Immutable NomGate floor (>= 0.92 / >= 0.75) for ALL other non-nominal contingencies!
            base_p, base_m = (
                max(_NOMGATE_MIN_PROB_FLOOR, float(self._cfg.non_nominal_min_prob)),
                max(_NOMGATE_MIN_MARGIN_FLOOR, float(self._cfg.non_nominal_min_margin)),
            )
        if bool(getattr(chosen, "requires_visual_release_verify", False)):
            return max(0.88, float(base_p)), max(0.55, float(base_m))
        return base_p, base_m

    def select_or_join(
        self,
        *,
        turn_seq: int,
        active_code: str = "",
        active_actions: Sequence[Mapping[str, Any]] = (),
        post_state_info: Optional[Mapping[str, Any]] = None,
        history_env: Optional[Mapping[str, Any]] = None,
        estimated_live_s2_s: float = 5.0,
        deadline: Optional[float] = None,
        stop: Callable[[], bool] = lambda: False,
        prefer_recovery: bool = False,
        tool_completion_ok: Optional[bool] = None,
    ) -> CAGSelectionResult:
        """Consume best ready candidate from pool or join earliest healthy in-flight staggered S2."""
        # E-guard: Validate deadline strictly at entry — nonfinite deadline fails closed immediately (0 S1, 0 waits, 0 consumes)!
        eff_deadline: Optional[float] = None
        if deadline is not None:
            eff_deadline = _strict_finite_float(deadline)
            if eff_deadline is None:
                return CAGSelectionResult(hit=False, decision="deadline_expired")

        # v3.9.2 : Do not log misleading S1 "empty" events when CAG was intentionally paused on a perception turn!
        if self._scheduler.is_context_invalidated and self._pool.size() == 0:
            if self._pre_arrival_s1_hook is not None:
                # Fail closed & clear any stale Pre-Arrival S1 handle immediately on invalidation!
                self._pre_arrival_s1_hook(
                    turn_seq=turn_seq,
                    selection_hard_epoch=self._scheduler.latest_snapshot().hard_epoch,
                    allow_fresh=False,
                    allow_stale=False,
                    active_code=active_code,
                    active_actions=active_actions,
                    post_state_info=post_state_info,
                    history_env=history_env,
                    estimated_live_s2_s=estimated_live_s2_s,
                    eff_deadline=eff_deadline,
                    stop=stop,
                    prefer_recovery=prefer_recovery,
                    tool_completion_ok=tool_completion_ok,
                    cur_tcp_tuple=None,
                    cur_holding=None,
                    zero_progress_now=False,
                )
            return CAGSelectionResult(hit=False, decision="paused_perception")

        with self._lock:
            self._rounds += 1
        snap = self._scheduler.latest_snapshot()
        # E-guard: Pin selection to entry hard_epoch — NEVER cross a hard invalidation during join/gather/S1/replan!
        selection_hard_epoch = snap.hard_epoch

        # Check holding flip & 2-consecutive zero-progress safety valve (update _last_commit_tcp ONLY on committed hits!)
        cur_holding = (post_state_info or {}).get("holding", snap.holding)
        raw_tcp = (post_state_info or {}).get("tcp_xyz", snap.tcp_xyz)
        cur_tcp_tuple: Optional[Tuple[float, float, float]] = None
        if isinstance(raw_tcp, (list, tuple)) and len(raw_tcp) >= 3:
            try:
                pt = (float(raw_tcp[0]), float(raw_tcp[1]), float(raw_tcp[2]))
                if all(math.isfinite(v) for v in pt):
                    cur_tcp_tuple = pt
            except (TypeError, ValueError):
                cur_tcp_tuple = None

        zero_progress_now = False
        with self._lock:
            if (
                isinstance(cur_holding, bool)
                and isinstance(self._last_holding, bool)
                and cur_holding != self._last_holding
            ):
                self._fresh_consec = 0
                self._stale_consec = 0
                self._d2_consec = 0
                self._zero_progress_consec = 0
            if cur_tcp_tuple is not None and self._last_commit_tcp is not None:
                try:
                    d_m = math.dist(cur_tcp_tuple, self._last_commit_tcp)
                    zero_progress_now = d_m < 0.015
                except Exception:
                    zero_progress_now = False
            if self._last_commit_hard_epoch >= 0 and selection_hard_epoch != self._last_commit_hard_epoch:
                self._d2_consec = 0
            if zero_progress_now and (self._zero_progress_consec + 1) >= 2:
                self._zero_progress_consec = 0
                self._fresh_consec = 0
                self._stale_consec = 0
                self._d2_consec = 0
                self._last_commit_tcp = None
                self._consec_cap_resets += 1
                return CAGSelectionResult(hit=False, decision="consec_cap")

            allow_fresh = self._fresh_consec < self._cfg.max_fresh_consec
            allow_stale = self._stale_consec < self._cfg.max_stale_consec
            allow_d2 = bool(
                self._cfg.depth2_chain_enabled
                and self._cfg.depth2_exempt_stale_cap
                and self._d2_consec < int(self._cfg.depth2_max_consec)
            )

        if not allow_fresh and not allow_stale and not allow_d2:
            with self._lock:
                self._consec_cap_resets += 1
            return CAGSelectionResult(hit=False, decision="consec_cap")

        # CAG A1: Attempt <1ms post-arrival consumption of in-motion Pre-Arrival S1 verdict (when enabled & valid)!
        if self._pre_arrival_s1_hook is not None:
            _pre_kw: Dict[str, Any] = dict(
                turn_seq=turn_seq,
                selection_hard_epoch=selection_hard_epoch,
                allow_fresh=allow_fresh,
                allow_stale=allow_stale,
                active_code=active_code,
                active_actions=active_actions,
                post_state_info=post_state_info,
                history_env=history_env,
                estimated_live_s2_s=estimated_live_s2_s,
                eff_deadline=eff_deadline,
                stop=stop,
                prefer_recovery=prefer_recovery,
                tool_completion_ok=tool_completion_ok,
                cur_tcp_tuple=cur_tcp_tuple,
                cur_holding=cur_holding,
                zero_progress_now=zero_progress_now,
            )
            try:
                _psig = inspect.signature(self._pre_arrival_s1_hook)
                if "allow_depth2_stale_exempt" in _psig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in _psig.parameters.values()
                ):
                    _pre_kw["allow_depth2_stale_exempt"] = allow_d2
            except Exception:
                pass
            pre_res = self._pre_arrival_s1_hook(**_pre_kw)
            if pre_res is not None and pre_res.hit and pre_res.chosen is not None:
                return pre_res

        # guard: Capture arrival_seq BEFORE pool scan to eliminate lost-arrival races!
        seq_before = self._scheduler.arrival_seq()
        motion_outcome = self._scheduler.latest_motion_outcome(snap.hard_epoch, snap.motion_seq)
        cands, raw_sz = self._pool.select_eligible(
            snap,
            ik_check_fn=self._ik_check_fn,
            allow_fresh=allow_fresh,
            allow_stale_contingency=allow_stale,
            allow_depth2_stale_exempt=allow_d2,
            active_code=active_code,
            active_actions=active_actions,
            post_state_info=post_state_info,
            history_env=history_env,
            motion_outcome=motion_outcome,
            prefer_recovery=prefer_recovery,
        )
        if cands:
            with self._lock:
                self._candidate_ready_rounds += 1

        joined_inflight = False
        wait_join_s = 0.0

        # guard & guard + CAG Adaptive ETA-Aware `join_wait`:
        # When `CAG_ADAPTIVE_JOIN=1` and a healthy same-epoch slot is mid-decode, extend join_wait up to
        # `clamp(L_s2_p75 - oldest_age + 0.35s, cfg.join_wait_s, min(adaptive_join_max_s, 0.35 * est_live_s2_s))`;
        # if NO healthy slot is in-flight (and no lost arrival), return `empty` IMMEDIATELY (zero dead-wait!).
        allowed_pref_list: List[str] = []
        if allow_fresh:
            allowed_pref_list.append("live_fresh")
        if allow_stale:
            allowed_pref_list.extend(("contingency_", "fast_", "deep_"))
        elif allow_d2:
            allowed_pref_list.append("depth2_")
        allowed_pref = tuple(allowed_pref_list)
        eff_join_wait_s = float(self._cfg.join_wait_s)
        if not cands and allowed_pref and not stop():
            if self._cfg.adaptive_join_enabled:
                has_h, oldest_age, l_p75 = self._scheduler.inflight_join_eta_info(
                    selection_hard_epoch,
                    allowed_branch_prefixes=allowed_pref,
                )
                if not has_h:
                    if self._scheduler.arrival_seq() > seq_before:
                        seq_before = self._scheduler.arrival_seq()
                        ref_snap = self._scheduler.latest_snapshot()
                        if ref_snap.hard_epoch == selection_hard_epoch:
                            snap = ref_snap
                            motion_outcome = self._scheduler.latest_motion_outcome(selection_hard_epoch, snap.motion_seq)
                            cands, raw_sz = self._pool.select_eligible(
                                snap,
                                ik_check_fn=self._ik_check_fn,
                                allow_fresh=allow_fresh,
                                allow_stale_contingency=allow_stale,
                                allow_depth2_stale_exempt=allow_d2,
                                active_code=active_code,
                                active_actions=active_actions,
                                post_state_info=post_state_info,
                                history_env=history_env,
                                motion_outcome=motion_outcome,
                                prefer_recovery=prefer_recovery,
                            )
                            if cands:
                                joined_inflight = True
                    if not cands:
                        eff_join_wait_s = 0.0
                elif oldest_age is not None and l_p75 is not None:
                    max_aj = float(self._cfg.adaptive_join_max_s)
                    base_join = min(float(self._cfg.join_wait_s), max_aj)
                    eta_rem = max(0.0, l_p75 - oldest_age) + 0.35
                    est_live = _strict_finite_float(estimated_live_s2_s)
                    live_cap = (0.35 * max(0.0, est_live)) if est_live is not None else max_aj
                    hi_cap = min(max_aj, max(base_join, live_cap))
                    eff_join_wait_s = max(base_join, min(eta_rem, hi_cap))
                    if eff_join_wait_s > base_join + 1e-6:
                        with self._lock:
                            self._join_wait_extended += 1
            elif eff_join_wait_s > 0.0:
                raw_sc = _strict_finite_float(self._streaming_join_cap_s)
                stream_cap = min(2.5, max(0.0, raw_sc)) if raw_sc is not None else 0.0
                eff_obs_ep = int(snap.obs_epoch)
                if isinstance(post_state_info, Mapping) and type(post_state_info.get("obs_epoch")) is int:
                    eff_obs_ep = max(eff_obs_ep, int(post_state_info["obs_epoch"]))
                min_obs_floor = max(0, eff_obs_ep) if (not allow_stale) else max(0, eff_obs_ep - 6)
                if (
                    stream_cap > eff_join_wait_s + 1e-6
                    and self._scheduler.has_streaming_nothink_inflight(
                        selection_hard_epoch,
                        min_obs_epoch=min_obs_floor,
                        turn_seq=snap.turn_seq,
                        allowed_branch_prefixes=allowed_pref,
                        exclude_recovery_only=(not prefer_recovery),
                    )
                ):
                    est_live_s = _strict_finite_float(estimated_live_s2_s)
                    if est_live_s is not None and est_live_s > 0.0:
                        live_bound = max(eff_join_wait_s, 0.35 * est_live_s)
                        target_join = min(stream_cap, live_bound)
                    else:
                        target_join = eff_join_wait_s
                    if target_join > eff_join_wait_s + 1e-6:
                        eff_join_wait_s = target_join
                        with self._lock:
                            self._streaming_join_extended += 1

        if not cands and eff_join_wait_s > 0.0 and not stop():
            join_t0 = time.monotonic()
            join_deadline = join_t0 + eff_join_wait_s
            if eff_deadline is not None:
                join_deadline = min(join_deadline, eff_deadline - 0.8)
            cur_seq = seq_before
            while allowed_pref and not cands and not stop():
                rem = join_deadline - time.monotonic()
                if rem <= 0.0:
                    break
                if self._scheduler.latest_snapshot().hard_epoch != selection_hard_epoch:
                    break
                # Re-check pool immediately if an arrival already landed since cur_seq
                latest_seq = self._scheduler.arrival_seq()
                if latest_seq > cur_seq:
                    cur_seq = latest_seq
                    ref_snap = self._scheduler.latest_snapshot()
                    if ref_snap.hard_epoch != selection_hard_epoch:
                        cands = []
                        break
                    snap = ref_snap
                    motion_outcome = self._scheduler.latest_motion_outcome(selection_hard_epoch, snap.motion_seq)
                    cands, raw_sz = self._pool.select_eligible(
                        snap,
                        ik_check_fn=self._ik_check_fn,
                        allow_fresh=allow_fresh,
                        allow_stale_contingency=allow_stale,
                        allow_depth2_stale_exempt=allow_d2,
                        active_code=active_code,
                        active_actions=active_actions,
                        post_state_info=post_state_info,
                        history_env=history_env,
                        motion_outcome=motion_outcome,
                        prefer_recovery=prefer_recovery,
                    )
                    if cands:
                        joined_inflight = True
                        break
                    continue
                if not self._scheduler.has_healthy_inflight(selection_hard_epoch, allowed_branch_prefixes=allowed_pref):
                    # Lost-arrival guard: check once more if an arrival finished right as inflight cleared
                    if self._scheduler.arrival_seq() > cur_seq and self._scheduler.latest_snapshot().hard_epoch == selection_hard_epoch:
                        continue
                    break
                got_new, cur_seq, _dt = self._scheduler.wait_for_inflight_join(
                    selection_hard_epoch,
                    rem,
                    after_seq=cur_seq,
                    allowed_branch_prefixes=allowed_pref,
                    stop=stop,
                )
                wait_join_s = max(0.0, time.monotonic() - join_t0)
                if not got_new:
                    break
                ref_snap = self._scheduler.latest_snapshot()
                if ref_snap.hard_epoch != selection_hard_epoch:
                    cands = []
                    break
                snap = ref_snap
                motion_outcome = self._scheduler.latest_motion_outcome(selection_hard_epoch, snap.motion_seq)
                cands, raw_sz = self._pool.select_eligible(
                    snap,
                    ik_check_fn=self._ik_check_fn,
                    allow_fresh=allow_fresh,
                    allow_stale_contingency=allow_stale,
                    allow_depth2_stale_exempt=allow_d2,
                    active_code=active_code,
                    active_actions=active_actions,
                    post_state_info=post_state_info,
                    history_env=history_env,
                    motion_outcome=motion_outcome,
                    prefer_recovery=prefer_recovery,
                )
                if cands:
                    joined_inflight = True
                    break
            seq_before = cur_seq

        # CAG True Multi-Candidate Gather (`CAG_MULTI_GATHER_MS`, default 250ms when `CAG_DUAL_SPEED=1`):
        # When exactly 1 candidate is ready and another distinct-branch same-epoch slot (e.g. `deep_subgoal_next`
        # alongside `fast_nominal`) is in-flight, wait briefly so Delta-S1 compares >=2 genuinely distinct candidates!
        if len(cands) == 1 and self._cfg.multi_gather_ms > 0.0 and allowed_pref and not stop():
            gather_s = float(self._cfg.multi_gather_ms) / 1000.0
            gather_t0 = time.monotonic()
            gather_deadline = gather_t0 + gather_s
            if eff_deadline is not None:
                gather_deadline = min(gather_deadline, eff_deadline - 0.8)
            existing_branches = tuple(c.branch_type for c in cands)
            cur_g_seq = seq_before
            has_pending_or_new = (
                self._scheduler.arrival_seq() > cur_g_seq
                or self._scheduler.has_distinct_branch_inflight(
                    selection_hard_epoch, existing_branches, allowed_branch_prefixes=allowed_pref
                )
            )
            if has_pending_or_new and gather_deadline > gather_t0 and self._scheduler.latest_snapshot().hard_epoch == selection_hard_epoch:
                with self._lock:
                    self._multi_gather_waits += 1
                while len(cands) < 2 and not stop():
                    rem_g = gather_deadline - time.monotonic()
                    if rem_g <= 0.0:
                        break
                    if self._scheduler.latest_snapshot().hard_epoch != selection_hard_epoch:
                        cands = []
                        break
                    latest_g_seq = self._scheduler.arrival_seq()
                    if latest_g_seq > cur_g_seq:
                        cur_g_seq = latest_g_seq
                        ref_snap = self._scheduler.latest_snapshot()
                        if ref_snap.hard_epoch != selection_hard_epoch:
                            cands = []
                            break
                        snap = ref_snap
                        motion_outcome = self._scheduler.latest_motion_outcome(selection_hard_epoch, snap.motion_seq)
                        cands, raw_sz = self._pool.select_eligible(
                            snap,
                            ik_check_fn=self._ik_check_fn,
                            allow_fresh=allow_fresh,
                            allow_stale_contingency=allow_stale,
                            allow_depth2_stale_exempt=allow_d2,
                            active_code=active_code,
                            active_actions=active_actions,
                            post_state_info=post_state_info,
                            history_env=history_env,
                            motion_outcome=motion_outcome,
                            prefer_recovery=prefer_recovery,
                        )
                        if len(cands) >= 2 or not cands:
                            break
                        existing_branches = tuple(c.branch_type for c in cands)
                        continue
                    if not self._scheduler.has_distinct_branch_inflight(
                        selection_hard_epoch, existing_branches, allowed_branch_prefixes=allowed_pref
                    ):
                        if self._scheduler.arrival_seq() > cur_g_seq and self._scheduler.latest_snapshot().hard_epoch == selection_hard_epoch:
                            continue
                        break
                    got_g, cur_g_seq, _dt_g = self._scheduler.wait_for_inflight_join(
                        selection_hard_epoch,
                        rem_g,
                        after_seq=cur_g_seq,
                        allowed_branch_prefixes=allowed_pref,
                        exclude_branches=set(existing_branches),
                        stop=stop,
                    )
                    if not got_g:
                        break
                    ref_snap = self._scheduler.latest_snapshot()
                    if ref_snap.hard_epoch != selection_hard_epoch:
                        cands = []
                        break
                    snap = ref_snap
                    motion_outcome = self._scheduler.latest_motion_outcome(selection_hard_epoch, snap.motion_seq)
                    cands, raw_sz = self._pool.select_eligible(
                        snap,
                        ik_check_fn=self._ik_check_fn,
                        allow_fresh=allow_fresh,
                        allow_stale_contingency=allow_stale,
                        allow_depth2_stale_exempt=allow_d2,
                        active_code=active_code,
                        active_actions=active_actions,
                        post_state_info=post_state_info,
                        history_env=history_env,
                        motion_outcome=motion_outcome,
                        prefer_recovery=prefer_recovery,
                    )
                    if len(cands) >= 2 or not cands:
                        break
                    existing_branches = tuple(c.branch_type for c in cands)
                wait_join_s += max(0.0, time.monotonic() - gather_t0)
                if self._scheduler.latest_snapshot().hard_epoch != selection_hard_epoch:
                    cands = []
                elif len(cands) >= 2:
                    with self._lock:
                        self._multi_gather_hits += 1

        if self._scheduler.latest_snapshot().hard_epoch != selection_hard_epoch:
            cands = []

        if not cands:
            self._empty_misses += 1
            t_now = time.monotonic()
            self._timeline.log_s1(
                turn_seq=turn_seq,
                obs_epoch=snap.obs_epoch,
                t_start=t_now,
                t_end=t_now,
                backend="none",
                pool_size_raw=raw_sz,
                candidate_ids=[],
                chosen_id=None,
                decision="empty",
                conf=0.0,
                margin=0.0,
            )
            return CAGSelectionResult(hit=False, decision="empty", wait_join_s=wait_join_s)

        # 3. Visual discrimination via Decision2Client / LocalVLMDecisionClient (`select_contingency`)
        if self._d2 is None or not hasattr(self._d2, "select_contingency"):
            self._empty_misses += 1
            return CAGSelectionResult(
                hit=False,
                decision="no_s1_client",
                wait_join_s=wait_join_s,
                reusable_candidates=_filter_reusable_non_vrv(cands),
            )

        if stop():
            return CAGSelectionResult(hit=False, decision="empty", wait_join_s=wait_join_s)

        t_s1_start = time.monotonic()
        shown = cands[:4]
        opt_by_key, d2_options, overlay_rgb = self._build_s1_options_and_overlay(shown, snap)

        # guard / F08 Hard RGB Gate: require >= 1 real non-empty RGB image array/bytes!
        if not _has_valid_rgb_image(overlay_rgb):
            self._empty_misses += 1
            t_now = time.monotonic()
            self._timeline.log_s1(
                turn_seq=turn_seq,
                obs_epoch=snap.obs_epoch,
                t_start=t_now,
                t_end=t_now,
                backend="none",
                pool_size_raw=raw_sz,
                candidate_ids=[c.req_id for c in shown],
                chosen_id=None,
                decision="no_rgb_images",
                conf=0.0,
                margin=0.0,
            )
            return CAGSelectionResult(
                hit=False,
                decision="no_rgb_images",
                wait_join_s=wait_join_s,
                reusable_candidates=_filter_reusable_non_vrv(shown),
            )

        # NEW-01 & E-guard: Compute remaining S1 timeout AFTER overlay render using validated finite `eff_deadline`!
        eff_s1_timeout = self._cfg.s1_timeout_s
        if eff_deadline is not None:
            rem_budget = eff_deadline - time.monotonic() - 0.5
            if rem_budget <= 0.15:
                return CAGSelectionResult(
                    hit=False,
                    decision="deadline_expired",
                    wait_join_s=wait_join_s,
                    reusable_candidates=_filter_reusable_non_vrv(shown),
                )
            eff_s1_timeout = min(eff_s1_timeout, rem_budget)

        post_state_summary = str((post_state_info or {}).get("summary") or "")
        prev_frame, delta_tel = (
            self._scheduler.build_delta_s1_context(snap, post_state_info=post_state_info)
            if self._d2_accepts_delta_context()
            else (None, None)
        )
        self._s1_calls += 1
        with self._lock:
            if len(shown) >= 2:
                self._multi_candidate_rounds += 1
            if any(c.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES for c in shown):
                self._deep_presented_to_s1 += 1
        backend_name = str(getattr(getattr(self._d2, "config", None), "backend", "local_vllm") or "local_vllm")
        try:
            d2_kwargs = self._build_d2_select_kwargs(
                overlay_rgb=overlay_rgb,
                timeout_s=eff_s1_timeout,
                post_state_summary=post_state_summary,
                prev_frame=prev_frame,
                delta_telemetry=delta_tel,
                selection_mode="auto",
                include_none_replan=True,
            )

            maybe_verdict = self._d2.select_contingency(
                snap.task_description,
                snap.active_summary or _extract_code_summary(active_code),
                d2_options,
                **d2_kwargs,
            )
            if inspect.iscoroutine(maybe_verdict):
                if self._run_coro_fn is not None:
                    verdict = self._run_coro_fn(maybe_verdict)
                else:
                    verdict = asyncio.run(maybe_verdict)
            else:
                verdict = maybe_verdict

            choice, conf, margin = self._parse_s1_verdict(verdict)
        except Exception:
            self._s1_errors += 1
            t_s1_end = time.monotonic()
            self._timeline.log_s1(
                turn_seq=turn_seq,
                obs_epoch=snap.obs_epoch,
                t_start=t_s1_start,
                t_end=t_s1_end,
                backend=backend_name,
                pool_size_raw=raw_sz,
                candidate_ids=[c.req_id for c in shown],
                chosen_id=None,
                decision="s1_error",
                conf=0.0,
                margin=0.0,
            )
            return CAGSelectionResult(
                hit=False,
                decision="s1_error",
                s1_latency_ms=(t_s1_end - t_s1_start) * 1000.0,
                wait_join_s=wait_join_s,
                reusable_candidates=_filter_reusable_non_vrv(shown),
            )

        t_s1_end = time.monotonic()
        s1_ms = max(0.0, (t_s1_end - t_s1_start) * 1000.0)
        self._s1_latencies_ms.append(s1_ms)

        # 4. Evaluate S1 verdict (with optional CAG accuracy-preserving safe-macro tiebreak)
        if choice in opt_by_key:
            merged_chk = _merge_authoritative_snap_state(snap, _detach_post_state_info(post_state_info))

            def _cand_outcome_matched(cand_obj: CAGCandidate) -> bool:
                if merged_chk is None:
                    return False
                eff_h_chk, eff_arms_h_chk = merged_chk[0], merged_chk[1]
                if cand_obj.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                    return (
                        snap.motion_seq > 0
                        and cand_obj.motion_seq == snap.motion_seq
                        and cand_obj.hard_epoch == selection_hard_epoch
                        and _grasp_fail_outcome_matched(cand_obj, eff_h_chk, eff_arms_h_chk)
                    )
                if cand_obj.branch_type in _BLOCKED_RETRACT_BRANCH_TYPES:
                    m_blk_v, m_rch_v, orig_he_v, orig_ms_v = _unpack_authenticated_motion_outcome(motion_outcome)
                    return (
                        snap.motion_seq > 0
                        and cand_obj.motion_seq == snap.motion_seq
                        and orig_he_v is not None
                        and orig_he_v == selection_hard_epoch
                        and orig_he_v == cand_obj.hard_epoch
                        and orig_ms_v is not None
                        and orig_ms_v == snap.motion_seq
                        and _blocked_retract_outcome_matched(m_blk_v, m_rch_v)
                    )
                return False

            chosen = opt_by_key[choice]
            outcome_matched = _cand_outcome_matched(chosen)
            req_prob, req_margin = self._required_thresholds(chosen, outcome_matched=outcome_matched)
            tiebreak_passed = False
            tb_margin = float(self._cfg.safe_macro_chunk_tiebreak_margin)
            if (
                self._cfg.safe_macro_chunk_v2
                and (not bool(getattr(chosen, "requires_visual_release_verify", False)))
                and tb_margin > 0.0
                and len(opt_by_key) >= 2
            ):
                top_safe, top_n = classify_safe_macro_chunk(chosen.code)
                want_promote_macro = (not top_safe) and top_n == 1
                want_rescue_macro = top_safe and not (conf >= req_prob and margin >= req_margin)
                if (want_promote_macro or want_rescue_macro) and conf >= 0.40:
                    raw_probs_tb = getattr(verdict, "probs", None)
                    clean_probs_tb: Dict[str, float] = {}
                    probs_ok_tb = isinstance(raw_probs_tb, Mapping)
                    if probs_ok_tb:
                        for pk, pv in raw_probs_tb.items():
                            if type(pk) is not str or isinstance(pv, bool) or not isinstance(pv, (int, float)):
                                probs_ok_tb = False
                                break
                            try:
                                fv = float(pv)
                            except (TypeError, ValueError, OverflowError):
                                probs_ok_tb = False
                                break
                            if not (math.isfinite(fv) and 0.0 <= fv <= 1.0):
                                probs_ok_tb = False
                                break
                            nk = pk.strip().lower()
                            if not nk or nk in clean_probs_tb:
                                probs_ok_tb = False
                                break
                            clean_probs_tb[nk] = fv
                    expected_keys_tb = set(opt_by_key.keys()) | {"none_replan"}
                    if (
                        probs_ok_tb
                        and set(clean_probs_tb.keys()) == expected_keys_tb
                        and abs(sum(clean_probs_tb.values()) - 1.0) <= 1e-3
                        and choice in clean_probs_tb
                        and abs(clean_probs_tb[choice] - conf) <= 1e-6
                        and conf >= max(clean_probs_tb.values()) - 1e-9
                    ):
                        p_none_tb = clean_probs_tb["none_replan"]
                        if p_none_tb <= 0.20:
                            if want_promote_macro:
                                best_alt_key: Optional[str] = None
                                best_alt_sort: Optional[Tuple[float, int, str]] = None
                                for alt_k, alt_c in opt_by_key.items():
                                    if alt_k == choice:
                                        continue
                                    p_alt = clean_probs_tb[alt_k]
                                    if p_alt < 0.40 or p_alt < (conf - tb_margin - 1e-9):
                                        continue
                                    alt_safe, alt_n = classify_safe_macro_chunk(alt_c.code)
                                    if not alt_safe:
                                        continue
                                    # guard: Only pool probability mass when first physical primitive is verified compatible!
                                    if not safe_macro_first_action_compatible(chosen.code, chosen.actions, alt_c.code, alt_c.actions):
                                        continue
                                    alt_om = _cand_outcome_matched(alt_c)
                                    alt_rp, alt_rm = self._required_thresholds(alt_c, outcome_matched=alt_om)
                                    comb_p = conf + p_alt
                                    other_p = [v for k, v in clean_probs_tb.items() if k not in (choice, alt_k)]
                                    max_other = max(other_p) if other_p else 0.0
                                    if comb_p >= max(req_prob, alt_rp) and (comb_p - max_other) >= max(req_margin, alt_rm):
                                        sort_k = (p_alt, -abs(alt_n - 3), alt_k)
                                        if best_alt_sort is None or sort_k > best_alt_sort:
                                            best_alt_sort = sort_k
                                            best_alt_key = alt_k
                                if best_alt_key is not None:
                                    chosen = opt_by_key[best_alt_key]
                                    choice = best_alt_key
                                    conf = clean_probs_tb[best_alt_key]
                                    other_all = [v for k, v in clean_probs_tb.items() if k != best_alt_key]
                                    margin = conf - (max(other_all) if other_all else 0.0)
                                    outcome_matched = _cand_outcome_matched(chosen)
                                    req_prob, req_margin = self._required_thresholds(chosen, outcome_matched=outcome_matched)
                                    tiebreak_passed = True
                            else:
                                # Case B (symmetry rescue): top-1 is already a verified safe 2-4 prim macro
                                # whose margin was split solely by a compatible tied clean 1-prim micro stub.
                                for alt_k, alt_c in opt_by_key.items():
                                    if alt_k == choice:
                                        continue
                                    p_alt = clean_probs_tb[alt_k]
                                    if p_alt < 0.40 or p_alt < (conf - tb_margin - 1e-9):
                                        continue
                                    alt_safe, alt_n = classify_safe_macro_chunk(alt_c.code)
                                    if alt_safe or alt_n != 1:
                                        continue
                                    if not safe_macro_first_action_compatible(chosen.code, chosen.actions, alt_c.code, alt_c.actions):
                                        continue
                                    alt_om = _cand_outcome_matched(alt_c)
                                    alt_rp, alt_rm = self._required_thresholds(alt_c, outcome_matched=alt_om)
                                    comb_p = conf + p_alt
                                    other_p = [v for k, v in clean_probs_tb.items() if k not in (choice, alt_k)]
                                    max_other = max(other_p) if other_p else 0.0
                                    if comb_p >= max(req_prob, alt_rp) and (comb_p - max_other) >= max(req_margin, alt_rm):
                                        tiebreak_passed = True
                                        break
            if tiebreak_passed or (conf >= req_prob and margin >= req_margin):
                # guard & E-guard & E-guard: Atomically re-verify pinned `selection_hard_epoch`, `snap.obs_epoch`,
                # obs_epoch-ordered holding, TTL, and pop candidate under a single `_state_lock -> _pool._lock` critical section!
                _chosen_vrv = bool(getattr(chosen, "requires_visual_release_verify", False))
                consumed, live_after = self._scheduler.atomic_consume_candidate(
                    chosen.req_id,
                    expected_hard_epoch=selection_hard_epoch,
                    expected_obs_epoch=snap.obs_epoch,
                    post_state_info=post_state_info,
                    deadline=eff_deadline,
                    stop=stop,
                    allow_stale_contingency=allow_stale,
                    allow_depth2_stale_exempt=allow_d2,
                    visual_release_verified_by_s1=_chosen_vrv,
                )
                if consumed is None:
                    if _chosen_vrv:
                        with self._lock:
                            self._visual_release_verify_rejected += 1
                    self._replans += 1
                    self._timeline.log_s1(
                        turn_seq=turn_seq,
                        obs_epoch=live_after.obs_epoch,
                        t_start=t_s1_start,
                        t_end=t_s1_end,
                        backend=backend_name,
                        pool_size_raw=raw_sz,
                        candidate_ids=[c.req_id for c in shown],
                        chosen_id=None,
                        decision="stale_after_s1",
                        conf=conf,
                        margin=margin,
                    )
                    return CAGSelectionResult(
                        hit=False,
                        decision="stale_after_s1",
                        conf=conf,
                        margin=margin,
                        s1_latency_ms=s1_ms,
                        wait_join_s=wait_join_s,
                    )

                if joined_inflight:
                    decision = "joined_inflight"
                    source = "cag_joined_inflight"
                    self._hits_joined += 1
                elif consumed.is_fresh:
                    decision = "hit_fresh"
                    source = "cag_hit_fresh"
                    self._hits_fresh += 1
                else:
                    decision = "hit_contingency"
                    source = "cag_hit_contingency"
                    self._hits_contingency += 1
                if consumed.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES:
                    self._hits_deep_subgoal += 1
                if outcome_matched and consumed.branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES:
                    self._hits_recovery += 1

                # guard: Update _last_commit_tcp, _last_holding, zero_progress_consec, and CAG hit tiers ONLY on committed hits!
                with self._lock:
                    if tiebreak_passed:
                        self._safe_macro_tiebreak_wins += 1
                    tier_tok = _sanitize_effort_tier(getattr(consumed, "effort_tier", ""))
                    if tier_tok in self._hits_by_effort_tier:
                        self._hits_by_effort_tier[tier_tok] += 1
                    if bool(getattr(consumed, "mid_motion_dispatched", False)):
                        self._hits_mid_motion_fresh += 1
                    if consumed.is_fresh:
                        self._fresh_consec += 1
                        self._stale_consec = 0
                    else:
                        self._stale_consec += 1
                        self._fresh_consec = 0
                    if consumed.branch_type in _DEPTH2_BRANCH_TYPES:
                        if (not allow_stale) and allow_d2:
                            self._d2_stale_cap_exempted += 1
                        self._d2_consec += 1
                    else:
                        self._d2_consec = 0
                    self._last_commit_hard_epoch = selection_hard_epoch
                    if _chosen_vrv or bool(getattr(consumed, "requires_visual_release_verify", False)):
                        self._visual_release_verify_accepted += 1
                    if zero_progress_now:
                        self._zero_progress_consec += 1
                    else:
                        self._zero_progress_consec = 0
                    if cur_tcp_tuple is not None:
                        self._last_commit_tcp = cur_tcp_tuple
                    if isinstance(cur_holding, bool):
                        self._last_holding = cur_holding

                wall_saved = max(0.0, float(estimated_live_s2_s) - wait_join_s - (s1_ms / 1000.0))
                self._wall_saved_s += wall_saved
                self._timeline.log_s1(
                    turn_seq=turn_seq,
                    obs_epoch=snap.obs_epoch,
                    t_start=t_s1_start,
                    t_end=t_s1_end,
                    backend=backend_name,
                    pool_size_raw=raw_sz,
                    candidate_ids=[c.req_id for c in shown],
                    chosen_id=consumed.req_id,
                    decision=decision,
                    conf=conf,
                    margin=margin,
                )
                return CAGSelectionResult(
                    hit=True,
                    chosen=consumed,
                    decision=decision,
                    conf=conf,
                    margin=margin,
                    s1_latency_ms=s1_ms,
                    wait_join_s=wait_join_s,
                    wall_saved_s=wall_saved,
                    source=source,
                )

            if bool(getattr(chosen, "requires_visual_release_verify", False)):
                with self._lock:
                    self._visual_release_verify_rejected += 1
            self._low_conf += 1
            self._timeline.log_s1(
                turn_seq=turn_seq,
                obs_epoch=snap.obs_epoch,
                t_start=t_s1_start,
                t_end=t_s1_end,
                backend=backend_name,
                pool_size_raw=raw_sz,
                candidate_ids=[c.req_id for c in shown],
                chosen_id=None,
                decision="low_conf",
                conf=conf,
                margin=margin,
            )
            return CAGSelectionResult(
                hit=False,
                decision="low_conf",
                conf=conf,
                margin=margin,
                s1_latency_ms=s1_ms,
                wait_join_s=wait_join_s,
                reusable_candidates=_filter_reusable_non_vrv(shown),
            )

        # 5. S1 chose `none_replan`: join any NEWER live_fresh_* in-flight slot (respecting allow_fresh, selection_hard_epoch & eff_deadline!)
        if any(bool(getattr(c, "requires_visual_release_verify", False)) for c in shown):
            with self._lock:
                self._visual_release_verify_rejected += 1
        self._replans += 1
        max_shown_obs = max((c.obs_epoch for c in shown), default=0)
        replan_reusable: List[CAGCandidate] = []
        if allow_fresh and self._cfg.replan_join_wait_s > 0.0 and not stop():
            rep_deadline = time.monotonic() + self._cfg.replan_join_wait_s
            if eff_deadline is not None:
                rep_deadline = min(rep_deadline, eff_deadline - 0.8)
            # guard: Capture arrival_seq BEFORE pool scan
            cur_seq = self._scheduler.arrival_seq()
            newer_snap = self._scheduler.latest_snapshot()
            if newer_snap.hard_epoch == selection_hard_epoch:
                replan_reusable, _ = self._pool.select_eligible(
                    newer_snap,
                    ik_check_fn=self._ik_check_fn,
                    allow_fresh=allow_fresh,
                    allow_stale_contingency=False,
                    active_code=active_code,
                    active_actions=active_actions,
                    post_state_info=post_state_info,
                    history_env=history_env,
                    min_obs_epoch=max_shown_obs + 1,
                )
            while not replan_reusable and not stop():
                rem = rep_deadline - time.monotonic()
                if rem <= 0.0:
                    break
                if self._scheduler.latest_snapshot().hard_epoch != selection_hard_epoch:
                    replan_reusable = []
                    break
                latest_seq = self._scheduler.arrival_seq()
                if latest_seq > cur_seq:
                    cur_seq = latest_seq
                    newer_snap = self._scheduler.latest_snapshot()
                    if newer_snap.hard_epoch != selection_hard_epoch:
                        replan_reusable = []
                        break
                    replan_reusable, _ = self._pool.select_eligible(
                        newer_snap,
                        ik_check_fn=self._ik_check_fn,
                        allow_fresh=allow_fresh,
                        allow_stale_contingency=False,
                        active_code=active_code,
                        active_actions=active_actions,
                        post_state_info=post_state_info,
                        history_env=history_env,
                        min_obs_epoch=max_shown_obs + 1,
                    )
                    if replan_reusable:
                        break
                    continue
                if not self._scheduler.has_healthy_inflight(
                    selection_hard_epoch,
                    min_obs_epoch=max_shown_obs + 1,
                    allowed_branch_prefixes=("live_fresh",),
                ):
                    if self._scheduler.arrival_seq() > cur_seq and self._scheduler.latest_snapshot().hard_epoch == selection_hard_epoch:
                        continue
                    break
                got_newer, cur_seq, _w = self._scheduler.wait_for_inflight_join(
                    selection_hard_epoch,
                    rem,
                    after_seq=cur_seq,
                    min_obs_epoch=max_shown_obs + 1,
                    allowed_branch_prefixes=("live_fresh",),
                    stop=stop,
                )
                if not got_newer:
                    break
                newer_snap = self._scheduler.latest_snapshot()
                if newer_snap.hard_epoch != selection_hard_epoch:
                    replan_reusable = []
                    break
                replan_reusable, _ = self._pool.select_eligible(
                    newer_snap,
                    ik_check_fn=self._ik_check_fn,
                    allow_fresh=allow_fresh,
                    allow_stale_contingency=False,
                    active_code=active_code,
                    active_actions=active_actions,
                    post_state_info=post_state_info,
                    history_env=history_env,
                    min_obs_epoch=max_shown_obs + 1,
                )

        self._timeline.log_s1(
            turn_seq=turn_seq,
            obs_epoch=snap.obs_epoch,
            t_start=t_s1_start,
            t_end=t_s1_end,
            backend=backend_name,
            pool_size_raw=raw_sz,
            candidate_ids=[c.req_id for c in shown],
            chosen_id=None,
            decision="replan",
            conf=conf,
            margin=margin,
        )
        return CAGSelectionResult(
            hit=False,
            decision="replan",
            conf=conf,
            margin=margin,
            s1_latency_ms=s1_ms,
            wait_join_s=wait_join_s,
            reusable_candidates=_filter_reusable_non_vrv(replan_reusable),
        )

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            rounds_snap = int(self._rounds)
            tier_hits_snap = dict(self._hits_by_effort_tier)
            mid_fresh_hits_snap = int(self._hits_mid_motion_fresh)
            ready_rounds_snap = int(self._candidate_ready_rounds)
            multi_rounds_snap = int(self._multi_candidate_rounds)
            join_ext_snap = int(self._join_wait_extended)
            stream_join_ext_snap = int(self._streaming_join_extended)
            safe_macro_tb_snap = int(self._safe_macro_tiebreak_wins)
            d2_exempt_snap = int(self._d2_stale_cap_exempted)
            vrv_acc_snap = int(self._visual_release_verify_accepted)
            vrv_rej_snap = int(self._visual_release_verify_rejected)
        tot_hits = self._hits_fresh + self._hits_contingency + self._hits_joined
        p50_ms = (
            round(sorted(self._s1_latencies_ms)[len(self._s1_latencies_ms) // 2], 1)
            if self._s1_latencies_ms
            else 0.0
        )
        return {
            "cag_rounds": rounds_snap,
            "cag_hits": tot_hits,
            "cag_hits_fresh": self._hits_fresh,
            "cag_hits_contingency": self._hits_contingency,
            "cag_hits_joined": self._hits_joined,
            "cag_hits_deep_subgoal": self._hits_deep_subgoal,
            "cag_deep_presented_to_s1": self._deep_presented_to_s1,
            "cag_hits_recovery": self._hits_recovery,
            "cag_bg_effort_tier_hits": tier_hits_snap,
            "mid_motion_fresh_hits": mid_fresh_hits_snap,
            "cag_join_wait_extended": join_ext_snap,
            "cag_streaming_join_cap_s": round(float(self._streaming_join_cap_s), 3),
            "cag_streaming_join_extended": stream_join_ext_snap,
            "cag_multi_gather_waits": self._multi_gather_waits,
            "cag_multi_gather_hits": self._multi_gather_hits,
            "cag_candidate_ready_rounds": ready_rounds_snap,
            "candidate_ready_rate": (round(ready_rounds_snap / rounds_snap, 4) if rounds_snap > 0 else 0.0),
            "cag_multi_candidate_rounds": multi_rounds_snap,
            "multi_candidate_rate": (round(multi_rounds_snap / rounds_snap, 4) if rounds_snap > 0 else 0.0),
            "cag_hit_rate": round(tot_hits / max(1, rounds_snap), 4),
            "cag_replans": self._replans,
            "cag_low_conf": self._low_conf,
            "cag_empty_misses": self._empty_misses,
            "cag_consec_cap_resets": self._consec_cap_resets,
            "cag_s1_calls": self._s1_calls,
            "cag_s1_errors": self._s1_errors,
            "cag_safe_macro_tiebreak_wins": safe_macro_tb_snap,
            "d2_stale_cap_exempted": d2_exempt_snap,
            "visual_release_verify_accepted": vrv_acc_snap,
            "visual_release_verify_rejected": vrv_rej_snap,
            "cag_s1_latency_ms": p50_ms,
            "cag_wall_saved_s": round(self._wall_saved_s, 3),
        }


# CAG A1: Strictly bounded key set for Pre-Arrival In-Motion S1 rejection telemetry.
_INMOTION_PRE_S1_REJECT_REASONS: frozenset[str] = frozenset(
    {
        "cancel_non_motion",
        "cancel_exception",
        "cancel_mid_preempt",
        "cancel_switch",
        "cancel_close",
        "cancel_other",
        "pre_s1_cancelled",
        "pre_s1_timeout",
        "pre_s1_empty_pool",
        "pre_s1_invalid_overlay",
        "pre_s1_replan_or_low_conf",
        "pre_s1_epoch_or_seq",
        "pre_s1_motion_outcome",
        "pre_s1_tool_completion",
        "pre_s1_holding",
        "pre_s1_drift",
        "pre_s1_ik_invalid",
        "pre_s1_atomic_consume",
    }
)

# CAG Track B: Strictly bounded closed allowlist for Depth-2 `planned_end` queue drops.
_D2_DROP_REASONS: frozenset[str] = frozenset(
    {
        "superseded_parent",
        "parent_not_committed",
        "parent_non_motion",
        "parent_exception",
        "parent_partial_move",
        "parent_mid_preempt",
        "parent_switch",
        "parent_trailing_error",
        "parent_trailing_perception",
        "parent_tool_incomplete",
        "parent_epoch_or_turn",
        "parent_motion_outcome",
        "parent_tcp_drift",
        "parent_holding_mismatch",
        "ttl_expired",
        "admit_rejected",
        "promotion_pending_cancelled",
        "live_s2_preempt",
        "engine_closed",
    }
)


def _d2_xyz_dist(
    a: Optional[Tuple[float, float, float]], b: Optional[Tuple[float, float, float]]
) -> Optional[float]:
    if not (_is_finite_xyz(a) and _is_finite_xyz(b)):
        return None
    assert a is not None and b is not None
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    return d if math.isfinite(d) else None


@dataclass
class _Depth2ParentContext:
    parent_req_id: str
    parent_code: str
    parent_actions: Tuple[Dict[str, Any], ...]
    parent_expected_tcp: Optional[Tuple[float, float, float]]
    parent_expected_arms_tcp: Optional[Dict[str, Tuple[float, float, float]]]
    parent_tcp_at_trigger: Optional[Tuple[float, float, float]]
    parent_arms_tcp_at_trigger: Optional[Dict[str, Tuple[float, float, float]]]
    parent_holding_at_trigger: Optional[bool]
    parent_arms_holding_at_trigger: Optional[Dict[str, Optional[bool]]]
    parent_expected_holding: Optional[bool]
    parent_expected_arms_holding: Optional[Dict[str, bool]]
    expected_parent_hard_epoch: int
    expected_parent_turn_seq: int
    parent_committed: bool
    d2_gen: int
    expected_parent_soft_epoch: int = 0
    parent_min_motion_seq: int = 0
    parent_rev: int = 0
    parent_targeted_arms: frozenset[str] = field(default_factory=frozenset)
    parent_commit_tcp: Optional[Tuple[float, float, float]] = None
    parent_commit_arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
    expected_parent_committed_seq: Optional[int] = None
    trigger_turn_seq: int = 0
    trigger_committed_seq: int = -1
    created_ts: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class _Depth2Record:
    parent_req_id: str
    d2_gen: int
    cand: CAGCandidate
    allowed_tool_names: Tuple[str, ...]
    soft_epoch: int = 0
    created_ts: float = field(default_factory=time.monotonic)


def _is_plausible_watchdog_rgb_fast(raw: Any) -> bool:
    """CAG guard / NEW guard: Strict O(1) caller-thread immutable RGB pre-check (ZERO copy, ZERO decode!).

    Accepts ONLY C-level immutable inputs: `bytes`, `str`, OR a scheduler-owned `(bytes, (H, W, 3))` raw RGB tuple.
    Rejects ALL raw `np.ndarray`, `bytearray`, and `memoryview` fail-closed!
    """
    if raw is None:
        return False
    if type(raw) is tuple and len(raw) == 2 and type(raw[0]) is bytes and type(raw[1]) is tuple and len(raw[1]) == 3:
        raw_b, shp = raw
        h, w, c = shp
        return bool(
            type(h) is int
            and type(w) is int
            and type(c) is int
            and c == 3
            and h > 0
            and w > 0
            and (h * w) <= 4_194_304
            and len(raw_b) == (h * w * 3)
            and len(raw_b) <= (16 * 1024 * 1024)
        )
    if type(raw) is bytes:
        return 0 < len(raw) <= (8 * 1024 * 1024)
    if type(raw) is str:
        return 0 < len(raw) <= 12_000_000
    return False


def _normalize_inmotion_watchdog_rgb(raw: Any) -> Any:
    """CAG guard / NEW guard: Strict worker-thread 8-bit 3-channel pure RGB decoder.

    Accepts ONLY C-level immutable inputs: `(bytes, (H, W, 3))` raw RGB tuple (reconstructed zero-copy over immutable
    `bytes` via `np.frombuffer`), `bytes` (8-bit RGB PNG/JPEG), or base64 `str`. Rejects ALL `np.ndarray`, RGBA,
    16-bit PNGs (`bit_depth==8, color_type==2`), depth arrays, truncated JPEGs (`img.load`), and `bytearray`/`memoryview`!
    """
    if raw is None:
        return None
    if type(raw) is tuple and len(raw) == 2 and type(raw[0]) is bytes and type(raw[1]) is tuple and len(raw[1]) == 3:
        raw_b, shp = raw
        h, w, c = shp
        if (
            type(h) is not int
            or type(w) is not int
            or type(c) is not int
            or c != 3
            or h <= 0
            or w <= 0
            or (h * w) > 4_194_304
            or len(raw_b) != (h * w * 3)
            or len(raw_b) > (16 * 1024 * 1024)
        ):
            return None
        return np.frombuffer(raw_b, dtype=np.uint8).reshape((h, w, 3))
    raw_bytes: Optional[bytes] = None
    if type(raw) is bytes:
        if len(raw) <= 0 or len(raw) > (8 * 1024 * 1024):
            return None
        raw_bytes = raw
    elif type(raw) is str:
        s = raw.strip()
        if not s or len(s) > 12_000_000:
            return None
        if s.startswith("data:"):
            comma = s.find(",")
            if comma < 0 or ";base64" not in s[:comma].lower():
                return None
            s = s[comma + 1 :].strip()
        try:
            raw_bytes = base64.b64decode(s, validate=True)
        except Exception:
            return None
        if not raw_bytes or len(raw_bytes) > (8 * 1024 * 1024):
            return None
    else:
        return None
    # guard: For PNG bytes, enforce exact IHDR 8-bit truecolor RGB ONLY (`bit_depth==8, color_type==2`) BEFORE Pillow!
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(raw_bytes) < 29 or raw_bytes[12:16] != b"IHDR":
            return None
        bit_depth = raw_bytes[24]
        color_type = raw_bytes[25]
        if bit_depth != 8 or color_type != 2:
            return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            # guard: Strictly require 8-bit 3-channel RGB ONLY (reject RGBA, L, I, I;16, F, P, etc.!)
            if img.mode != "RGB":
                return None
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > 4_194_304:
                return None
            img.load()  # Full decode: rejects truncated JPEGs & spoofed headers!
            out_arr = np.asarray(img, dtype=np.uint8).copy()
            out_arr.setflags(write=False)
            return out_arr
    except Exception:
        return None


def _has_strict_uint8_rgb_overlay(overlay_rgb: Any) -> bool:
    """CAG/8.2 guard: Strict 8-bit 3-channel pure RGB overlay gate for A1 (accepts uint8 RGB ndarray,
    `PIL.Image.Image(mode="RGB")`, and 8-bit RGB PNG/JPEG `bytes`; rejects float/depth/RGBA/L/I;16/F/P/mutable!)."""
    if overlay_rgb is None:
        return False
    items: List[Any] = list(overlay_rgb.values()) if isinstance(overlay_rgb, Mapping) else [overlay_rgb]
    found_valid = False
    for v in items:
        if v is None:
            continue
        if isinstance(v, np.ndarray):
            if (
                v.dtype != np.uint8
                or v.ndim != 3
                or v.shape[2] != 3
                or v.shape[0] <= 0
                or v.shape[1] <= 0
                or (int(v.shape[0]) * int(v.shape[1])) > 4_194_304
                or v.nbytes > (16 * 1024 * 1024)
            ):
                return False
            found_valid = True
        elif isinstance(v, Image.Image):
            try:
                w, h = v.size
                if v.mode != "RGB" or w <= 0 or h <= 0 or (int(w) * int(h)) > 4_194_304:
                    return False
                v.load()
                if getattr(v, "im", None) is None:
                    return False
            except Exception:
                return False
            found_valid = True
        elif type(v) is bytes:
            if _normalize_inmotion_watchdog_rgb(v) is None:
                return False
            found_valid = True
        else:
            return False
    return found_valid


def _verify_candidate_ik_strict(
    actions: Sequence[Mapping[str, Any]],
    *,
    ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]],
    base_tcp: Optional[Tuple[float, float, float]],
    base_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]],
) -> bool:
    """CAG guard: Exact per-action arm/angles/relative-target IK validation mirroring `CandidatePool.select_eligible`.

    Fail-closed on invalid arm, invalid/missing `by_xyz` base pose, invalid orientation, or missing/failed IK!
    NEVER catches TypeError to drop `arm=a_arm`.
    """
    cur_tcp_by_arm: Dict[str, Tuple[float, float, float]] = {}
    if _is_finite_xyz(base_tcp):
        cur_tcp_by_arm["_default"] = (float(base_tcp[0]), float(base_tcp[1]), float(base_tcp[2]))  # type: ignore[index]
    if isinstance(base_arms_tcp, Mapping):
        for ak, av in base_arms_tcp.items():
            if type(ak) is str and _is_finite_xyz(av):
                aks = ak.strip().lower()
                if aks in ("left", "right"):
                    cur_tcp_by_arm[aks] = (float(av[0]), float(av[1]), float(av[2]))

    resolved_targets: List[Tuple[Tuple[float, float, float], Optional[Tuple[Optional[float], Optional[float], Optional[float]]], Optional[str]]] = []
    for act in actions:
        if not isinstance(act, Mapping):
            continue
        if str(act.get("fn") or "").strip().lower() != "goto":
            continue
        raw_arm = act.get("arm")
        a_arm: Optional[str] = None
        if raw_arm is not None and str(raw_arm).strip():
            norm_arm = str(raw_arm).strip().lower()
            if norm_arm not in ("left", "right"):
                return False
            a_arm = norm_arm
        arm_key = a_arm if a_arm is not None else "_default"
        txyz = act.get("target_xyz")
        eff_xyz: Optional[Tuple[float, float, float]] = None
        if _is_finite_xyz(txyz):
            eff_xyz = (float(txyz[0]), float(txyz[1]), float(txyz[2]))  # type: ignore[index]
        elif act.get("has_by") and _is_finite_xyz(act.get("by_xyz")):
            base_pt = cur_tcp_by_arm.get(a_arm) if a_arm is not None else cur_tcp_by_arm.get("_default")
            if base_pt is None:
                return False
            by = act["by_xyz"]
            cand_pt = (base_pt[0] + float(by[0]), base_pt[1] + float(by[1]), base_pt[2] + float(by[2]))
            if not _is_finite_xyz(cand_pt):
                return False
            eff_xyz = cand_pt
        if eff_xyz is None:
            return False
        cur_tcp_by_arm[arm_key] = eff_xyz

        angles_arg: Optional[Tuple[Optional[float], Optional[float], Optional[float]]] = None
        if any(act.get(k) is not None for k in ("pitch", "yaw", "roll")):
            parsed_ang: List[Optional[float]] = []
            for k in ("pitch", "yaw", "roll"):
                raw_v = act.get(k)
                if raw_v is None:
                    parsed_ang.append(None)
                else:
                    if isinstance(raw_v, bool):
                        return False
                    try:
                        fv = float(raw_v)
                    except (TypeError, ValueError, OverflowError):
                        return False
                    if not math.isfinite(fv):
                        return False
                    parsed_ang.append(fv)
            angles_arg = (parsed_ang[0], parsed_ang[1], parsed_ang[2])
        resolved_targets.append((eff_xyz, angles_arg, a_arm))

    if not resolved_targets:
        return True
    if ik_check_fn is None:
        return False
    for eff_xyz, angles_arg, a_arm in resolved_targets:
        try:
            res = ik_check_fn(eff_xyz, angles_arg, arm=a_arm)
        except Exception:
            return False
        if not _ik_result_is_ok(res):
            return False
    return True


@dataclass
class _PreArrivalS1Handle:
    """CAG A1: Lock-protected background handle for in-motion Pre-Arrival Local-S1 discrimination."""

    launch_id: int
    launch_gen: int
    hard_epoch: int
    obs_epoch: int
    motion_seq: int
    turn_seq: int
    expected_target_xyz: Tuple[float, float, float]
    arm: Optional[str]
    holding_at_launch: Optional[bool]
    arms_holding_at_launch: Dict[str, Optional[bool]]
    active_code: str
    launched_ts: float
    pool_size_raw: int = 0
    shown_cands: Tuple[CAGCandidate, ...] = ()
    backend_name: str = "local_vllm"
    stop_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    future: Optional[concurrent.futures.Future[Any]] = None
    selected_cand: Optional[CAGCandidate] = None
    conf: float = 0.0
    margin: float = 0.0
    s1_start_ts: float = 0.0
    s1_end_ts: float = 0.0
    d2_cancel_ver: Optional[int] = None
    origin_turn_seq: Optional[int] = None
    origin_committed_seq: Optional[int] = None
    s1_elapsed_s: float = 0.0
    error: Optional[str] = None
    timed_out: bool = False


class CAGEngine:
    """Facade uniting Clock 1 (`ContinuousS2Scheduler`), Clock 2 (`ContinuousS1Consumer`), Pool & Timeline."""

    def __init__(
        self,
        cfg: CAGConfig,
        *,
        endpoints: Sequence[str],
        model: str,
        api_key: str,
        ca_file: Optional[str] = None,
        admission: Any = None,
        decision2_client: Any = None,
        run_coro_fn: Optional[Callable[[Any], Any]] = None,
        render_contingency_overlay_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        async_transport: Any = None,
        ep_t0: Optional[float] = None,
        inmotion_pre_s1_enabled: Optional[bool] = None,
        inmotion_pre_s1_lead_s: Optional[float] = None,
        inmotion_pre_s1_max_drift_m: Optional[float] = None,
        inmotion_pre_s1_timeout_s: Optional[float] = None,
        inmotion_pre_s1_drain_s: Optional[float] = None,
        inmotion_visual_preempt_enabled: Optional[bool] = None,
        inmotion_preempt_conf: Optional[float] = None,
        inmotion_preempt_streak: Optional[int] = None,
        inmotion_preempt_timeout_s: Optional[float] = None,
    ) -> None:
        self.config = cfg
        self.timeline = CAGTimelineLogger(ep_t0=ep_t0)
        self.pool = CandidatePool(cfg, self.timeline)
        self.scheduler = ContinuousS2Scheduler(
            cfg,
            self.pool,
            self.timeline,
            endpoints=endpoints,
            model=model,
            api_key=api_key,
            ca_file=ca_file,
            admission=admission,
            async_transport=async_transport,
        )
        self.consumer = ContinuousS1Consumer(
            cfg,
            self.scheduler,
            self.pool,
            self.timeline,
            decision2_client=decision2_client,
            run_coro_fn=run_coro_fn,
            render_contingency_overlay_fn=render_contingency_overlay_fn,
            ik_check_fn=ik_check_fn,
        )
        self._last_cell_source = "live_s2_bok"
        self._last_turn_seq = 0
        self._last_cell_wm: Tuple[int, int, int] = (-1, -1, -1)
        self._cell_idx = 0
        self._motion_seq = 0
        self._mid_preempt_aborts = 0
        self._mid_preempt_tail_skipped = 0
        self._mid_preempt_pending = False
        self._mid_preempt_reason = ""
        self._in_motion_switch_count = 0
        self._ik_check_fn = ik_check_fn
        self._meta_lock = threading.Lock()

        # CAG A1 & A2: Opt-in True In-Motion Visual S1 Discrimination (ALL default OFF / 0!)
        self._inmotion_pre_s1_enabled: bool = (
            bool(inmotion_pre_s1_enabled)
            if inmotion_pre_s1_enabled is not None
            else _env_bool("RTC_CAG_INMOTION_PRE_S1", False)
        )
        raw_lead = (
            float(inmotion_pre_s1_lead_s)
            if inmotion_pre_s1_lead_s is not None
            else _env_float("RTC_CAG_INMOTION_PRE_S1_LEAD_S", 0.6, 0.1, 2.0)
        )
        self._inmotion_pre_s1_lead_s: float = max(0.1, min(2.0, raw_lead if math.isfinite(raw_lead) else 0.6))
        raw_drift = (
            float(inmotion_pre_s1_max_drift_m)
            if inmotion_pre_s1_max_drift_m is not None
            else _env_float("RTC_CAG_INMOTION_PRE_S1_MAX_DRIFT_M", 0.035, 0.005, 0.06)
        )
        self._inmotion_pre_s1_max_drift_m: float = max(0.005, min(0.06, raw_drift if math.isfinite(raw_drift) else 0.035))
        raw_pre_to = (
            float(inmotion_pre_s1_timeout_s)
            if inmotion_pre_s1_timeout_s is not None
            else _env_float("RTC_CAG_INMOTION_PRE_S1_TIMEOUT_S", 1.5, 0.2, 1.5)
        )
        self._inmotion_pre_s1_timeout_s: float = max(0.2, min(1.5, raw_pre_to if math.isfinite(raw_pre_to) else 1.5))
        raw_pre_drain = (
            float(inmotion_pre_s1_drain_s)
            if inmotion_pre_s1_drain_s is not None
            else _env_float("RTC_CAG_INMOTION_PRE_S1_DRAIN_S", 0.35, 0.0, 0.8)
        )
        self._inmotion_pre_s1_drain_s: float = max(0.0, min(0.8, raw_pre_drain if math.isfinite(raw_pre_drain) else 0.35))

        self._inmotion_visual_preempt_enabled: bool = (
            bool(inmotion_visual_preempt_enabled)
            if inmotion_visual_preempt_enabled is not None
            else _env_bool("RTC_CAG_INMOTION_VISUAL_PREEMPT", False)
        )
        raw_vconf = (
            float(inmotion_preempt_conf)
            if inmotion_preempt_conf is not None
            else _env_float("RTC_CAG_INMOTION_PREEMPT_CONF", 0.85, 0.55, 0.99)
        )
        self._inmotion_preempt_conf: float = max(0.55, min(0.99, raw_vconf if math.isfinite(raw_vconf) else 0.85))
        raw_vstreak = (
            int(inmotion_preempt_streak)
            if inmotion_preempt_streak is not None
            else _env_int("RTC_CAG_INMOTION_PREEMPT_STREAK", 2, 1, 5)
        )
        self._inmotion_preempt_streak: int = max(1, min(5, raw_vstreak))
        raw_vto = (
            float(inmotion_preempt_timeout_s)
            if inmotion_preempt_timeout_s is not None
            else _env_float("RTC_CAG_INMOTION_PREEMPT_TIMEOUT_S", 0.8, 0.2, 1.5)
        )
        self._inmotion_preempt_timeout_s: float = max(0.2, min(1.5, raw_vto if math.isfinite(raw_vto) else 0.8))

        self._inmotion_lock = threading.Lock()
        self._inmotion_closed = False
        self._bg_local_s1: Any = None
        self._bg_local_s1_forked = False
        self._inmotion_fallback_exec: Optional[concurrent.futures.ThreadPoolExecutor] = None

        # A1 Pre-Arrival S1 state & telemetry
        self._pre_s1_seq = 0
        self._pre_s1_gen = 0
        self._pre_s1_hwm: Optional[Tuple[int, int]] = None
        self._pre_s1_handle: Optional[_PreArrivalS1Handle] = None
        self._pre_s1_consuming: Optional[_PreArrivalS1Handle] = None
        self._inmotion_pre_s1_launches = 0
        self._inmotion_pre_s1_hits = 0
        self._inmotion_pre_s1_wall_saved_s = 0.0
        self._inmotion_pre_s1_reject_hist: Dict[str, int] = {}

        # A2 Mid-Motion Visual Watchdog state & telemetry (dedicated leaf lock `_visual_lock`, guard!)
        self._visual_lock = threading.Lock()
        self._visual_closed = False
        self._watchdog_gen = 0
        self._watchdog_inflight = False
        self._watchdog_inflight_gen = 0
        self._watchdog_motion_seq = 0
        self._watchdog_hard_epoch = -1
        self._watchdog_streak = 0
        self._watchdog_armed = False
        self._watchdog_reason = ""
        self._watchdog_conf = 0.0
        self._watchdog_future: Optional[concurrent.futures.Future[Any]] = None
        self._inmotion_visual_checks = 0
        self._inmotion_visual_preempts = 0
        # CAG: O(1) A2 Visual Watchdog calibration telemetry (guarded by leaf `_visual_lock`, zero behavior change!)
        self._inmotion_visual_ok = 0
        self._inmotion_visual_timeouts = 0
        self._inmotion_visual_errors = 0
        self._inmotion_visual_max_p_anom = 0.0
        self._inmotion_visual_p_anom_ge_50 = 0

        # CAG Track B: Opt-in Depth-2 `planned_end` speculative queue chaining (dedicated leaf lock `_d2_lock`!).
        # Quarantine storage is STRICTLY isolated from `self.pool._entries` until `promote_depth2_if_clean` succeeds!
        self._d2_lock = threading.Lock()
        self._d2_closed = False
        self._d2_gen = 0
        self._d2_cancel_ver = 0
        self._d2_committed_watermark: Tuple[int, int] = (-1, -1)
        self._d2_terminal_watermark: Tuple[int, int] = (-1, -1)
        self._d2_executed_parent_by_turn: Dict[Tuple[int, int], Tuple[str, str, int]] = {}
        self._d2_reserved_cver: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._d2_promoted_ids: "collections.deque[Tuple[str, str, int, int, int]]" = collections.deque()
        self._d2_promoted_id_set: Set[Tuple[str, str, int, int, int]] = set()
        self._d2_revoke_only_promoted_ids: "collections.deque[Tuple[str, str, int, int, int]]" = collections.deque()
        self._d2_revoke_only_promoted_id_set: Set[Tuple[str, str, int, int, int]] = set()
        self._d2_revoked_commits_q: "collections.deque[Tuple[int, int, int]]" = collections.deque()
        self._d2_revoked_commits: Set[Tuple[int, int, int]] = set()
        self._d2_ineligible_retired_q: "collections.deque[Tuple[int, int, str, str, int]]" = collections.deque()
        self._d2_ineligible_retired: Set[Tuple[int, int, str, str, int]] = set()
        self._d2_ever_promoted_rids_q: "collections.deque[str]" = collections.deque()
        self._d2_ever_promoted_rids: Set[str] = set()
        self._d2_seq = 0
        self._d2_active_parent: Optional[_Depth2ParentContext] = None
        self._d2_quarantine: Dict[str, List[_Depth2Record]] = {}
        self._d2_inflight_futures: Dict[str, concurrent.futures.Future[Any]] = {}
        self._d2_inflight_tasks: Dict[str, Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = {}
        self._d2_inflight_stops: Dict[str, threading.Event] = {}
        self._d2_inflight_spawn_ts: Dict[str, float] = {}
        self._d2_spawned = 0
        self._d2_promoted = 0
        self._d2_dropped_reasons: Dict[str, int] = {}
        self._d2_hits = 0
        self._d2_wall_saved_s = 0.0
        self._d2_failed = 0
        self._d2_promote_wait_count = 0
        self._d2_promote_wait_hits = 0
        self._d2_promote_wait_total_s = 0.0

        self.consumer._pre_arrival_s1_hook = self._try_consume_pre_arrival_s1

        if cfg.enabled:
            self.scheduler.start()

    @property
    def inmotion_pre_s1_enabled(self) -> bool:
        return bool(self.enabled and self._inmotion_pre_s1_enabled)

    @property
    def inmotion_pre_s1_lead_s(self) -> float:
        return float(self._inmotion_pre_s1_lead_s)

    @property
    def inmotion_visual_preempt_enabled(self) -> bool:
        return bool(self.enabled and self._inmotion_visual_preempt_enabled)

    def consume_best(self, **kwargs: Any) -> CAGSelectionResult:
        """Convenience facade forwarding directly to `self.consumer.select_or_join(**kwargs)`."""
        return self.consumer.select_or_join(**kwargs)

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled and not self.scheduler.disabled_due_to_error)

    @property
    def _current_turn_seq(self) -> int:
        return int(self.scheduler.latest_snapshot().turn_seq)

    def _purge_promoted_ids_locked(
        self,
        *,
        max_wm: Optional[Tuple[int, int]] = None,
        retain_for_revocation: bool = False,
    ) -> None:
        """CAG safety guard: Caller MUST hold `self._d2_lock`. Purge ALL promoted `depth2_chained` keys
        whose originating parent `(hard_epoch, target_turn_seq - 1) <= max_wm` (or all keys if `max_wm is None`),
        EVEN IF a consumer already removed the entry from `self.pool` prior to revocation! When `retain_for_revocation=True`
        (ineligible parent retirement), retain bounded revocation-only auth records so conflicting sibling callbacks still
        trigger authoritative revocation without allowing execution, hit accounting, or registration."""
        def _retain_revoke_only(pk: Tuple[str, str, int, int, int]) -> None:
            if pk not in self._d2_revoke_only_promoted_id_set:
                self._d2_revoke_only_promoted_ids.append(pk)
                self._d2_revoke_only_promoted_id_set.add(pk)
                while len(self._d2_revoke_only_promoted_ids) > 512:
                    old_rk = self._d2_revoke_only_promoted_ids.popleft()
                    self._d2_revoke_only_promoted_id_set.discard(old_rk)

        if max_wm is None:
            if retain_for_revocation:
                for pk in self._d2_promoted_ids:
                    _retain_revoke_only(pk)
            else:
                self._d2_revoke_only_promoted_ids.clear()
                self._d2_revoke_only_promoted_id_set.clear()
            self._d2_promoted_ids.clear()
            self._d2_promoted_id_set.clear()
            return
        kept: "collections.deque[Tuple[str, str, int, int, int]]" = collections.deque()
        for pk in self._d2_promoted_ids:
            if (int(pk[2]), int(pk[3]) - 1) <= max_wm:
                self._d2_promoted_id_set.discard(pk)
                if retain_for_revocation:
                    _retain_revoke_only(pk)
            else:
                kept.append(pk)
        self._d2_promoted_ids = kept
        if not retain_for_revocation and self._d2_revoke_only_promoted_ids:
            kept_ro: "collections.deque[Tuple[str, str, int, int, int]]" = collections.deque()
            for rpk in self._d2_revoke_only_promoted_ids:
                if (int(rpk[2]), int(rpk[3]) - 1) <= max_wm:
                    self._d2_revoke_only_promoted_id_set.discard(rpk)
                else:
                    kept_ro.append(rpk)
            self._d2_revoke_only_promoted_ids = kept_ro

    def note_cell_committed(
        self,
        *,
        turn_seq: int,
        source: str,
        expected_hard_epoch: Optional[int] = None,
        expected_committed_seq: Optional[int] = None,
    ) -> int:
        # CAG safety guard: When `depth2_chain_enabled=True`,
        # BOTH non-CAG and CAG commits MUST supply originating `expected_hard_epoch` AND `expected_committed_seq`
        # (never borrowing a newer epoch or committed_seq!), and BOTH paths guard `_last_turn_seq`/`_last_cell_source`
        # with strictly-increasing 3-tuple `_last_cell_wm = (hard_epoch, turn_seq, committed_seq)`!
        exp_cseq_nc = _strict_int(expected_committed_seq) if expected_committed_seq is not None else None
        if self.config.depth2_chain_enabled and not str(source or "").startswith("cag"):
            if expected_hard_epoch is None:
                raise ValueError("expected_hard_epoch is required for non-CAG note_cell_committed when depth2_chain_enabled=True")
            ts_i = _strict_int(turn_seq)
            exp_he_nc = _strict_int(expected_hard_epoch)
            nc_auth_ok = False
            wm_nc_pub: Tuple[int, int, int] = (-1, -1, -1)
            committed_cell_idx = 0
            if (
                ts_i is not None
                and ts_i > 0
                and exp_he_nc is not None
                and exp_he_nc >= 0
                and exp_cseq_nc is not None
                and exp_cseq_nc >= 0
            ):
                nc_futs: List[concurrent.futures.Future[Any]] = []
                nc_tasks: List[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []
                nc_pool_evicted: List[_PoolEntry] = []
                committed_cell_idx = 0
                with self.scheduler._state_lock:
                    live_s = self.scheduler._live_snap
                    _nc_non_action_ctx_ok = (
                        live_s is not None
                        and int(live_s.turn_seq) == ts_i
                        and bool(str(live_s.active_code or "").strip())
                        and _classify_code_kind(str(live_s.active_code or "").strip()) != "action"
                    )
                    if (
                        (not self.scheduler._closed)
                        and ((not self.scheduler._context_invalidated) or _nc_non_action_ctx_ok)
                        and live_s is not None
                        and int(live_s.hard_epoch) == exp_he_nc
                        and ts_i in (int(live_s.turn_seq), int(live_s.turn_seq) + 1)
                        and int(live_s.committed_seq) == exp_cseq_nc
                    ):
                        wm_nc = (int(live_s.hard_epoch), ts_i)
                        # CAG safety guard: Normalize pre-commit notifications (`ts_i == live_s.turn_seq + 1`) to the
                        # expected post-commit sequence (`committed_seq + 1`) so pre-commit + post-commit callbacks
                        # for the same logical cell never double-increment `_cell_idx`!
                        norm_cseq_nc = int(live_s.committed_seq) + (1 if ts_i == (int(live_s.turn_seq) + 1) else 0)
                        wm_nc_pub = (int(live_s.hard_epoch), ts_i, norm_cseq_nc)
                        # CAG safety guard: Decouple metadata watermark deduplication (`_last_cell_wm`) from
                        # revocation deduplication (`_d2_revoked_commits`) so `wm_nc_pub <= _last_cell_wm` skips ONLY
                        # metadata/`_cell_idx` publication while still running the `_d2_revoked_commits`-guarded
                        # revocation block!
                        with self._meta_lock:
                            if wm_nc_pub > self._last_cell_wm:
                                self._cell_idx += 1
                                self._last_cell_wm = wm_nc_pub
                                self._last_turn_seq = int(turn_seq)
                                self._last_cell_source = str(source)
                            committed_cell_idx = self._cell_idx
                        nc_auth_ok = True
                        with self.pool._lock:
                            with self._d2_lock:
                                # CAG safety guard: Guard revocation dedup by normalized
                                # 3-tuple `(hard_epoch, turn_seq, normalized_committed_seq)` so pre-/post-commit
                                # duplicates for the same commit are idempotent while a genuinely newer same-turn
                                # commit `(H, T, C+1)` still triggers full authoritative revocation!
                                if wm_nc_pub not in self._d2_revoked_commits:
                                    self._d2_revoked_commits_q.append(wm_nc_pub)
                                    self._d2_revoked_commits.add(wm_nc_pub)
                                    while len(self._d2_revoked_commits_q) > 512:
                                        old_rk_nc = self._d2_revoked_commits_q.popleft()
                                        self._d2_revoked_commits.discard(old_rk_nc)
                                    self._d2_cancel_ver += 1
                                    self._record_d2_executed_parent_locked(wm_nc, "", "", -1)
                                    self._d2_terminal_watermark = max(self._d2_terminal_watermark, wm_nc)
                                    self._purge_promoted_ids_locked(max_wm=(wm_nc[0], wm_nc[1] + 1))
                                    nc_pool_evicted = self.pool.drain_depth2_locked(max_wm=(wm_nc[0], wm_nc[1] + 1))
                                    if nc_pool_evicted:
                                        self._record_d2_drop_locked("parent_not_committed", len(nc_pool_evicted))
                                    cur_nc = self._d2_active_parent
                                    if cur_nc is not None and (
                                        (
                                            int(cur_nc.expected_parent_hard_epoch),
                                            int(cur_nc.expected_parent_turn_seq),
                                        )
                                        <= (wm_nc[0], wm_nc[1] + 1)
                                        or (
                                            (not cur_nc.parent_committed)
                                            and int(cur_nc.expected_parent_hard_epoch) == wm_nc[0]
                                        )
                                    ):
                                        distinct_nc: Set[str] = (
                                            {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                                            | set(self._d2_inflight_futures.keys())
                                            | set(self._d2_inflight_tasks.keys())
                                            | set(self._d2_inflight_stops.keys())
                                        )
                                        self._d2_gen += 1
                                        self._d2_active_parent = None
                                        self._d2_quarantine.clear()
                                        for ev in self._d2_inflight_stops.values():
                                            try:
                                                ev.set()
                                            except Exception:
                                                pass
                                        self._d2_inflight_stops.clear()
                                        self._d2_inflight_spawn_ts.clear()
                                        nc_futs = list(self._d2_inflight_futures.values())
                                        self._d2_inflight_futures.clear()
                                        nc_tasks = list(self._d2_inflight_tasks.values())
                                        self._d2_inflight_tasks.clear()
                                        if distinct_nc:
                                            self._record_d2_drop_locked("parent_not_committed", len(distinct_nc))
                for ev_p in nc_pool_evicted:
                    self.pool._record_evict(ev_p, "parent_not_committed")
                self._cancel_d2_handles(nc_futs, nc_tasks)
            if nc_auth_ok:
                return committed_cell_idx
            # CAG safety guard: Reject stale/delayed old-epoch callbacks WITHOUT mutating `_cell_idx`/`_last_turn_seq`!
            with self._meta_lock:
                return self._cell_idx
        if self.config.depth2_chain_enabled:
            # CAG safety guard: Require BOTH explicit `expected_hard_epoch` AND `expected_committed_seq`
            # on CAG metadata updates too (never borrowing newer epoch/seq!) and guard with strictly-increasing `_last_cell_wm`!
            ts_cag = _strict_int(turn_seq)
            exp_he_cag = _strict_int(expected_hard_epoch) if expected_hard_epoch is not None else None
            cag_auth_ok = False
            wm_cag_pub: Tuple[int, int, int] = (-1, -1, -1)
            if (
                ts_cag is not None
                and ts_cag > 0
                and exp_he_cag is not None
                and exp_he_cag >= 0
                and exp_cseq_nc is not None
                and exp_cseq_nc >= 0
            ):
                with self.scheduler._state_lock:
                    live_sc = self.scheduler._live_snap
                    if (
                        (not self.scheduler._closed)
                        and (not self.scheduler._context_invalidated)
                        and live_sc is not None
                        and int(live_sc.hard_epoch) == exp_he_cag
                        and ts_cag in (int(live_sc.turn_seq), int(live_sc.turn_seq) + 1)
                        and int(live_sc.committed_seq) == exp_cseq_nc
                    ):
                        norm_cseq_cag = int(live_sc.committed_seq) + (1 if ts_cag == (int(live_sc.turn_seq) + 1) else 0)
                        wm_cag_pub = (int(live_sc.hard_epoch), ts_cag, norm_cseq_cag)
                        # CAG safety guard: Perform leaf `_meta_lock` watermark check & publication INSIDE
                        # `scheduler._state_lock` (matching non-CAG path so hard invalidation cannot race!).
                        with self._meta_lock:
                            if wm_cag_pub <= self._last_cell_wm:
                                return self._cell_idx
                            self._cell_idx += 1
                            self._last_cell_wm = wm_cag_pub
                            self._last_turn_seq = int(turn_seq)
                            self._last_cell_source = str(source)
                            return self._cell_idx
            with self._meta_lock:
                return self._cell_idx
        with self._meta_lock:
            self._cell_idx += 1
            self._last_turn_seq = int(turn_seq)
            self._last_cell_source = str(source)
            return self._cell_idx

    def next_motion_seq(self) -> Tuple[int, int, int, str]:
        cur_t = self._current_turn_seq
        with self._meta_lock:
            self._motion_seq += 1
            m_seq = self._motion_seq
            eff_turn = max(self._last_turn_seq, cur_t)
            c_idx = self._cell_idx
            last_src = self._last_cell_source
        self.scheduler.note_active_motion_seq(m_seq)
        return m_seq, c_idx, eff_turn, last_src

    def update_progress_ledger(self, ledger: Optional[Mapping[str, Any]]) -> LiveObsSnapshot:
        """CAG: Publish sanitized episode progress ledger for Deep Async S2 & Subgoal-Aware S1."""
        return self.scheduler.update_progress_ledger(ledger)

    def has_ready_recovery(self) -> bool:
        """CAG Mid-Preempt v2: True iff an unexpired recovery branch is ready in pool for the active motion."""
        snap = self.scheduler.latest_snapshot()
        motion_outcome = self.scheduler.latest_motion_outcome(snap.hard_epoch, snap.motion_seq)
        return self.pool.has_ready_recovery(snap, motion_outcome=motion_outcome)

    def estimate_motion_eta_rem_s(
        self,
        dist_m: float,
        elapsed_s: float = 0.0,
        moved_m: float = 0.0,
    ) -> float:
        """CAG guard: Estimate remaining motion time (seconds) from remaining distance, elapsed time, and rolling speed."""
        if (
            isinstance(dist_m, bool)
            or not isinstance(dist_m, (int, float))
            or not math.isfinite(float(dist_m))
        ):
            return 0.0
        rem_d = max(0.0, float(dist_m))
        if rem_d <= 0.005:
            return 0.0
        el = (
            max(0.0, float(elapsed_s))
            if (isinstance(elapsed_s, (int, float)) and not isinstance(elapsed_s, bool) and math.isfinite(float(elapsed_s)))
            else 0.0
        )
        mv = (
            max(0.0, float(moved_m))
            if (isinstance(moved_m, (int, float)) and not isinstance(moved_m, bool) and math.isfinite(float(moved_m)))
            else 0.0
        )
        if el >= 0.15 and mv >= 0.005:
            speed = max(0.04, min(0.60, mv / el))
            eta = rem_d / speed
        else:
            p50 = self.scheduler.motion_dur_p50_s()
            if p50 is not None and p50 > 0.0 and el > 0.0:
                eta = max(0.0, p50 - el)
            else:
                eta = rem_d / 0.15
        return round(max(0.0, min(30.0, eta)), 3)

    def predict_likely_miss_detail(self, eta_rem_s: float = 0.0) -> Dict[str, Any]:
        """CAG guard: Thread-safe read-only CAG-miss predictor for Track 7A speculative early Live-S2 pre-launch."""
        eff_eta = (
            max(0.0, min(60.0, float(eta_rem_s)))
            if (isinstance(eta_rem_s, (int, float)) and not isinstance(eta_rem_s, bool) and math.isfinite(float(eta_rem_s)))
            else 0.0
        )
        snap = self.scheduler.latest_snapshot()
        if not self.enabled or not self.scheduler.armed or self.scheduler.is_context_invalidated:
            return {
                "likely_miss": True,
                "reason": "not_armed_or_invalidated",
                "hard_epoch": int(snap.hard_epoch),
                "obs_epoch": int(snap.obs_epoch),
                "turn_seq": int(snap.turn_seq),
                "motion_seq": int(snap.motion_seq),
                "eta_rem_s": round(eff_eta, 3),
                "ready_total": 0,
                "ready_fresh": 0,
                "distinct_branches": 0,
                "inflight_total": 0,
                "inflight_arriving_soon": 0,
            }
        allow_fresh, allow_stale = self.consumer.allowed_candidate_modes()
        allow_d2 = self.consumer.allowed_depth2_stale_exempt()
        motion_outcome = self.scheduler.latest_motion_outcome(snap.hard_epoch, snap.motion_seq)
        ready = self.pool.count_healthy_ready(snap, motion_outcome=motion_outcome)
        ready_d2 = int(ready.get("ready_depth2", 0))
        ready_stale_non_d2 = max(0, int(ready["ready_total"]) - int(ready["ready_fresh"]) - ready_d2)
        eff_ready = (
            (int(ready["ready_fresh"]) if allow_fresh else 0)
            + (ready_stale_non_d2 if allow_stale else 0)
            + (ready_d2 if (allow_stale or allow_d2) else 0)
        )
        inf_total, inf_soon = self.scheduler.inflight_arrival_counts(
            snap.hard_epoch,
            turn_seq=snap.turn_seq,
            eta_rem_s=eff_eta,
            allow_fresh=allow_fresh,
            allow_stale=allow_stale,
        )
        if not (allow_fresh or allow_stale or allow_d2):
            likely_miss = True
            reason = "consec_cap_exhausted"
        elif eff_ready >= 1:
            likely_miss = False
            reason = "ready_candidate_in_pool"
        elif inf_soon >= 1 and eff_eta > 0.25:
            likely_miss = False
            reason = "inflight_arriving_soon"
        else:
            likely_miss = True
            reason = "empty_pool_no_imminent_arrival"
        return {
            "likely_miss": likely_miss,
            "reason": reason,
            "hard_epoch": int(snap.hard_epoch),
            "obs_epoch": int(snap.obs_epoch),
            "turn_seq": int(snap.turn_seq),
            "motion_seq": int(snap.motion_seq),
            "eta_rem_s": round(eff_eta, 3),
            "ready_total": int(ready["ready_total"]),
            "ready_fresh": int(ready["ready_fresh"]),
            "distinct_branches": int(ready["distinct_branches"]),
            "inflight_total": int(inf_total),
            "inflight_arriving_soon": int(inf_soon),
        }

    def predict_likely_miss(self, eta_rem_s: float = 0.0) -> bool:
        """CAG guard (spec contract): Return True iff CAG pool has no ready candidate and no imminent arrival."""
        return bool(self.predict_likely_miss_detail(eta_rem_s=eta_rem_s)["likely_miss"])

    def record_in_motion_switch(
        self,
        *,
        req_id: str,
        arm: Optional[str] = None,
        from_target: Optional[Tuple[float, float, float]] = None,
        to_target: Optional[Tuple[float, float, float]] = None,
        conf: float = 0.0,
        between_call: bool = False,
    ) -> int:
        """CAG guard: Record a confirmed unified CAG in-motion switch on the timeline & telemetry."""
        self.cancel_pre_arrival_s1("cancel_switch")
        self.drop_depth2("parent_switch")
        self._reset_inmotion_watchdog("in_motion_switch")
        # CAG safety guard: Preserve exact `bf007c3` read-inside-`_meta_lock` on default-OFF; keep `_meta_lock`
        # a strict leaf lock when `depth2_chain_enabled` is active!
        if self.config.depth2_chain_enabled:
            cur_t_sw = self._current_turn_seq
            with self._meta_lock:
                self._in_motion_switch_count += 1
                sw_cnt = self._in_motion_switch_count
                c_idx = self._cell_idx
                m_seq = self._motion_seq
                t_seq = max(self._last_turn_seq, cur_t_sw)
        else:
            with self._meta_lock:
                self._in_motion_switch_count += 1
                sw_cnt = self._in_motion_switch_count
                c_idx = self._cell_idx
                m_seq = self._motion_seq
                t_seq = max(self._last_turn_seq, self._current_turn_seq)
        t_now = time.monotonic()
        op_lbl = "in_motion_switch"
        self.timeline.log_s0(
            event="in_motion_switch",
            cell_idx=c_idx,
            turn_seq=int(t_seq),
            motion_seq=int(m_seq),
            op=op_lbl,
            t_start=t_now,
            t_end=t_now,
            steps=0,
            source="cag_in_motion_switch",
        )
        return sw_cnt

    def inspect_in_motion_switch(
        self,
        *,
        active_target: Tuple[float, float, float],
        active_angles: Optional[Tuple[float, float, float]] = None,
        arm: Optional[str] = None,
        current_tcp: Optional[Tuple[float, float, float]] = None,
        active_code: str = "",
        active_summary: str = "",
        between_call: bool = False,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """CAG guard Unified CAG -> In-Motion Monitor Bridge (`CAG_UNIFIED_INMOTION_BRIDGE=1`, default OFF).
        ENG-guard: Fail-closed IK check with exact execution orientation before consumption.
        ENG-guard: Enforced <=0.35s monotonic deadline via owning-loop bridge (NEVER `asyncio.run`).
        ENG-guard: Complete `[0, 1]` probability validation across offered options + `none_replan` & real runner-up margin.
        ENG-guard: Strict strip/lower arm normalization rejecting invalid explicit arm values."""
        if not (self.enabled and self.config.unified_inmotion_bridge):
            return None
        if (
            not isinstance(active_target, (list, tuple))
            or len(active_target) != 3
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in active_target)
        ):
            return None
        act_tgt = (float(active_target[0]), float(active_target[1]), float(active_target[2]))

        # ENG-guard: Validate active_angles strictly (exact 3 finite non-bool floats, reject 4-tuples/malformed!)
        eff_active_angles: Optional[Tuple[float, float, float]] = None
        if active_angles is not None:
            if (
                not isinstance(active_angles, (list, tuple))
                or len(active_angles) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in active_angles)
            ):
                return None
            eff_active_angles = (float(active_angles[0]), float(active_angles[1]), float(active_angles[2]))

        # ENG-guard: Normalize arm BEFORE membership check; reject explicitly supplied invalid arm strings!
        eff_arm: Optional[str] = None
        if arm is not None:
            if not isinstance(arm, str):
                return None
            norm_arm = arm.strip().lower()
            if norm_arm not in ("left", "right"):
                return None
            eff_arm = norm_arm

        # ENG-guard: Fail-closed if no IK checker is configured!
        eff_ik = ik_check_fn if ik_check_fn is not None else self._ik_check_fn
        if not callable(eff_ik):
            return None

        d2 = getattr(self.consumer, "_d2", None)
        if d2 is None or not hasattr(d2, "select_contingency"):
            return None
        if self.scheduler.is_context_invalidated:
            return None

        snap = self.scheduler.latest_snapshot()
        if not _has_valid_rgb_image(snap.primary_rgb) and not _has_valid_rgb_image(snap.wrist_rgb) and not _has_valid_rgb_image(snap.left_wrist_rgb):
            return None
        motion_outcome = self.scheduler.latest_motion_outcome(snap.hard_epoch, snap.motion_seq)
        cands, _raw_sz = self.pool.select_eligible(
            snap,
            ik_check_fn=eff_ik,
            allow_fresh=True,
            allow_stale_contingency=False,
            active_code=active_code,
            max_candidates=3,
            min_obs_epoch=max(1, snap.obs_epoch - 2),
            motion_outcome=motion_outcome,
        )
        if not cands:
            return None

        switchable: List[
            Tuple[CAGCandidate, Tuple[float, float, float], Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]]]
        ] = []
        for c in cands:
            if not c.branch_type.startswith("live_fresh"):
                continue
            acts = extract_structured_actions(c.code)
            if not acts:
                continue
            first = acts[0]
            if first.get("fn") != "goto":
                continue
            c_arm_raw = first.get("arm")
            c_arm: Optional[str] = None
            if c_arm_raw is not None:
                if not isinstance(c_arm_raw, str):
                    continue
                c_arm_norm = c_arm_raw.strip().lower()
                if c_arm_norm not in ("left", "right"):
                    continue
                c_arm = c_arm_norm
            if eff_arm is not None and c_arm != eff_arm:
                continue
            if eff_arm is None and c_arm is not None:
                continue
            txyz = first.get("target_xyz")
            if not (isinstance(txyz, (list, tuple)) and len(txyz) == 3):
                continue
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in txyz):
                continue
            new_pt = (float(txyz[0]), float(txyz[1]), float(txyz[2]))
            shift_m = math.dist(new_pt, act_tgt)
            if shift_m < 0.015 or shift_m > 0.25:
                continue
            # ENG-guard: Reject partial/malformed orientation (never silently drop to None!)
            ang_vals = [first.get(k) for k in ("pitch", "yaw", "roll")]
            new_ang: Optional[Tuple[float, float, float]] = None
            if any(v is not None for v in ang_vals):
                if not all(
                    v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                    for v in ang_vals
                ):
                    continue
                new_ang = (float(ang_vals[0]), float(ang_vals[1]), float(ang_vals[2]))
            exec_ang = new_ang if new_ang is not None else eff_active_angles
            # ENG-guard: Explicit fail-closed IK check for exact final `(arm, new_pt, exec_ang)`!
            try:
                ik_res = eff_ik(new_pt, exec_ang, arm=eff_arm)
            except Exception:
                continue
            if not _ik_result_is_ok(ik_res):
                continue
            switchable.append((c, new_pt, new_ang, exec_ang))

        if not switchable:
            return None

        shown = [item[0] for item in switchable[:3]]
        meta_by_id = {item[0].req_id: (item[1], item[2], item[3]) for item in switchable[:3]}
        opt_by_key, d2_options, overlay_rgb = self.consumer._build_s1_options_and_overlay(shown, snap)
        if not _has_valid_rgb_image(overlay_rgb):
            return None

        eff_timeout = min(0.35, float(self.config.s1_timeout_s))
        if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
            return None
        deadline_mono = time.monotonic() + eff_timeout
        d2_kwargs = self.consumer._build_d2_select_kwargs(
            overlay_rgb=overlay_rgb,
            timeout_s=eff_timeout,
            post_state_summary=str(active_summary or snap.active_summary or ""),
            selection_mode="auto",
            include_none_replan=True,
        )

        # ENG-guard & ENG-guard: Enforce STRICT external monotonic deadline via background scheduler loop ONLY!
        # Never call sync callables unbounded on main thread, never call unbounded `run_fn`, never call `asyncio.run`,
        # and never apply a `max(0.01, ...)` floor past `deadline_mono`!
        verdict = None
        try:
            sched_loop = getattr(self.scheduler, "_loop", None)
            cur_running_loop = None
            try:
                cur_running_loop = asyncio.get_running_loop()
            except RuntimeError:
                cur_running_loop = None

            if not (sched_loop is not None and sched_loop.is_running() and cur_running_loop is not sched_loop):
                return None

            rem_submit = deadline_mono - time.monotonic()
            if rem_submit <= 0.0:
                return None

            task_desc_arg = snap.task_description
            active_sum_arg = active_summary or snap.active_summary or _extract_code_summary(active_code)
            is_async_fn = inspect.iscoroutinefunction(d2.select_contingency)

            async def _bounded_s1_call() -> Any:
                if is_async_fn:
                    return await d2.select_contingency(task_desc_arg, active_sum_arg, d2_options, **d2_kwargs)
                sync_res = await asyncio.to_thread(
                    d2.select_contingency, task_desc_arg, active_sum_arg, d2_options, **d2_kwargs
                )
                if inspect.iscoroutine(sync_res):
                    try:
                        sync_res.close()
                    except Exception:
                        pass
                    return None
                return sync_res

            fut = self.scheduler.submit_background_coro(asyncio.wait_for(_bounded_s1_call(), timeout=rem_submit))
            if fut is None:
                return None
            wait_rem = deadline_mono - time.monotonic()
            if wait_rem <= 0.0:
                fut.cancel()
                return None
            try:
                verdict = fut.result(timeout=wait_rem)
            except Exception:
                fut.cancel()
                return None
        except Exception:
            return None

        # ENG-guard: Hard monotonic deadline enforcement!
        if time.monotonic() > deadline_mono:
            return None

        if verdict is None or getattr(verdict, "timed_out", False) or getattr(verdict, "error", None):
            return None
        choice = str(getattr(verdict, "choice", "") or "").strip().lower()
        chosen = opt_by_key.get(choice)
        if chosen is None or chosen.req_id not in meta_by_id:
            return None

        # ENG-guard: Strict probability distribution validation — reject duplicate normalized keys, extra/missing keys,
        # non-finite / out-of-[0,1] values, and invalid total probability mass (`abs(sum - 1.0) > 0.05`)!
        raw_probs = getattr(verdict, "probs", None)
        if not isinstance(raw_probs, Mapping) or not raw_probs:
            return None
        norm_probs: Dict[str, float] = {}
        for k, v in raw_probs.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
                return None
            nk = str(k).strip().lower()
            if not nk or nk in norm_probs:
                return None
            norm_probs[nk] = fv
        expected_keys = {str(k).strip().lower() for k in opt_by_key.keys()} | {"none_replan"}
        if set(norm_probs.keys()) != expected_keys:
            return None
        prob_sum = sum(norm_probs.values())
        if not math.isfinite(prob_sum) or abs(prob_sum - 1.0) > 0.05:
            return None
        conf = norm_probs[choice]
        alt_keys = expected_keys - {choice}
        if not alt_keys:
            return None
        second_p = max(norm_probs[k] for k in alt_keys)
        margin = conf - second_p
        min_p = max(0.80, float(self.config.live_fresh_min_prob))
        min_m = max(0.30, float(self.config.live_fresh_min_margin))
        if conf < min_p or margin < min_m:
            return None

        # ENG-guard: Re-verify IK for exact final `(arm, new_pt, exec_ang)` immediately before atomic consumption!
        new_pt, _new_ang, exec_ang = meta_by_id[chosen.req_id]
        try:
            ik_final = eff_ik(new_pt, exec_ang, arm=eff_arm)
        except Exception:
            return None
        if not _ik_result_is_ok(ik_final):
            return None

        consumed, _cur_snap = self.scheduler.atomic_consume_candidate(
            chosen.req_id,
            expected_hard_epoch=snap.hard_epoch,
            expected_obs_epoch=snap.obs_epoch,
        )
        if consumed is None:
            return None
        self.record_in_motion_switch(
            req_id=consumed.req_id,
            arm=eff_arm,
            from_target=act_tgt,
            to_target=new_pt,
            conf=conf,
            between_call=between_call,
        )
        # CAG safety guard: Preserve `bf007c3` post-switch `cancel_pre_arrival_s1("cancel_switch")` parity!
        self.cancel_pre_arrival_s1("cancel_switch")
        return {
            "action": "switch",
            "arm": eff_arm,
            "target_xyz": new_pt,
            "angles": exec_ang,
            "obs_ts": float(consumed.obs_ts),
            "req_id": str(consumed.req_id),
            "conf": round(conf, 4),
            "margin": round(margin, 4),
            "branch_type": str(consumed.branch_type),
        }

    # =========================================================================
    # CAG A1 & A2: True In-Motion Visual S1 Discrimination (Opt-In, Default OFF)
    # =========================================================================

    def _record_pre_s1_reject(self, reason: str, *, _locked: bool = False) -> None:
        key = str(reason or "cancel_other").strip().lower()
        if key not in _INMOTION_PRE_S1_REJECT_REASONS:
            key = "cancel_other"
        if _locked:
            self._inmotion_pre_s1_reject_hist[key] = self._inmotion_pre_s1_reject_hist.get(key, 0) + 1
            return
        with self._inmotion_lock:
            self._inmotion_pre_s1_reject_hist[key] = self._inmotion_pre_s1_reject_hist.get(key, 0) + 1

    def _extract_base_local_s1(self) -> Optional[LocalVLMDecisionClient]:
        """CAG guard: Strictly require `LocalVLMDecisionClient` (NEVER accept Cloud or arbitrary unverified clients!)."""
        d2 = getattr(self.consumer, "_d2", None)
        if isinstance(d2, LocalVLMDecisionClient):
            return d2
        if d2 is not None and hasattr(d2, "_local_client"):
            lc = getattr(d2, "_local_client", None)
            if isinstance(lc, LocalVLMDecisionClient):
                return lc
        return None

    def _resolve_inmotion_local_s1(self, *, for_own_loop: bool = False) -> Tuple[Optional[LocalVLMDecisionClient], bool]:
        """CAG guard & guard: Loop-isolated Local-S1 resolver.

        Returns `(client, caller_must_close)`:
        - `for_own_loop=False` (scheduler event loop): caches one `fork_for_loop` under `_inmotion_lock`
          (closed in `CAGEngine.close`); fails closed (`None, False`) if `fork_for_loop` raises or closed.
        - `for_own_loop=True` (fallback `asyncio.run` loop): creates a fresh `fork_for_loop` per invocation
          with `caller_must_close=True` so no HTTP client is EVER reused across distinct event loops!
        """
        base_local = self._extract_base_local_s1()
        if base_local is None:
            return None, False
        if for_own_loop:
            with self._inmotion_lock:
                if self._inmotion_closed:
                    return None, False
            try:
                forked = base_local.fork_for_loop()
            except Exception:
                return None, False
            if not isinstance(forked, LocalVLMDecisionClient):
                return None, False
            return forked, True

        with self._inmotion_lock:
            if self._inmotion_closed:
                return None, False
            if self._bg_local_s1 is not None:
                return self._bg_local_s1, False
            try:
                forked = base_local.fork_for_loop()
            except Exception:
                return None, False
            if not isinstance(forked, LocalVLMDecisionClient):
                return None, False
            self._bg_local_s1 = forked
            self._bg_local_s1_forked = True
            return self._bg_local_s1, False

    def _submit_inmotion_task(
        self, coro_factory: Callable[[bool], Any]
    ) -> Optional[concurrent.futures.Future[Any]]:
        """CAG guard: Dispatch `coro_factory(for_own_loop)` onto scheduler loop (`False`) or bounded fallback (`True`)."""
        sched_loop = getattr(self.scheduler, "_loop", None)
        if sched_loop is not None and sched_loop.is_running():
            coro = coro_factory(False)
            fut = self.scheduler.submit_background_coro(coro)
            if fut is not None:
                return fut
            try:
                coro.close()
            except Exception:
                pass
        with self._inmotion_lock:
            if self._inmotion_closed:
                return None
            if self._inmotion_fallback_exec is None:
                self._inmotion_fallback_exec = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="cag-inmotion-s1"
                )
            ex = self._inmotion_fallback_exec
        # NEW guard: Pass a factory callable (NOT a pre-created coroutine) so cancelling a queued future never leaks an unawaited coroutine!
        try:
            return ex.submit(lambda: asyncio.run(coro_factory(True)))
        except Exception:
            return None

    def _reset_inmotion_watchdog(self, reason: str = "") -> None:
        """CAG guard & guard: Bump `_watchdog_gen`, clear watchdog state under leaf `_visual_lock`, and cancel pending future."""
        wd_fut: Optional[concurrent.futures.Future[Any]] = None
        with self._visual_lock:
            self._watchdog_gen += 1
            self._watchdog_streak = 0
            self._watchdog_armed = False
            self._watchdog_reason = ""
            self._watchdog_conf = 0.0
            self._watchdog_inflight = False
            self._watchdog_inflight_gen = 0
            wd_fut = self._watchdog_future
            self._watchdog_future = None
        if wd_fut is not None:
            try:
                wd_fut.cancel()
            except Exception:
                pass

    def cancel_pre_arrival_s1(self, reason: str = "") -> bool:
        """CAG A1 & guard: Atomically bump `_pre_s1_gen`, detach & cancel any active/consuming Pre-Arrival S1 handle."""
        r_norm = str(reason or "").strip().lower()
        if "non_motion" in r_norm or "look" in r_norm or "in_cell" in r_norm or "perc" in r_norm:
            bucket = "cancel_non_motion"
        elif "exc" in r_norm or "err" in r_norm:
            bucket = "cancel_exception"
        elif "preempt" in r_norm:
            bucket = "cancel_mid_preempt"
        elif "switch" in r_norm:
            bucket = "cancel_switch"
        elif "close" in r_norm:
            bucket = "cancel_close"
        else:
            bucket = "cancel_other"
        handles: List[_PreArrivalS1Handle] = []
        with self._inmotion_lock:
            self._pre_s1_gen += 1
            if self._pre_s1_handle is not None:
                handles.append(self._pre_s1_handle)
                self._pre_s1_handle = None
            if self._pre_s1_consuming is not None:
                handles.append(self._pre_s1_consuming)
                self._pre_s1_consuming = None
            for h in handles:
                try:
                    h.stop_event.set()
                except Exception:
                    pass
            if handles:
                self._record_pre_s1_reject(bucket, _locked=True)
        if not handles:
            return False
        for h in handles:
            if h.future is not None:
                try:
                    h.future.cancel()
                except Exception:
                    pass
        return True

    def launch_pre_arrival_s1(
        self,
        obs_snap: Optional[LiveObsSnapshot] = None,
        expected_target_xyz: Optional[Tuple[float, float, float]] = None,
        motion_seq: Optional[int] = None,
        holding_at_launch: Optional[bool] = None,
        turn_seq: Optional[int] = None,
        *,
        arm: Optional[str] = None,
        arms_holding: Optional[Mapping[str, Optional[bool]]] = None,
        eta_rem_s: Optional[float] = None,
        active_code: Optional[str] = None,
    ) -> bool:
        """CAG A1 (guard O(1) caller thread): Non-blocking Pre-Arrival In-Motion Local-S1 launch.

        Caller thread performs ONLY O(1) validation + generation/high-water reservation (`<0.2ms`).
        All pool selection, IK, overlay render, Local-S1 fork, and inference run on the background worker!
        """
        if not self.inmotion_pre_s1_enabled:
            return False
        # guard: Capture generation at VERY TOP before ANY scheduler/pool/consumer checks!
        with self._inmotion_lock:
            if self._inmotion_closed:
                return False
            pre_gen = self._pre_s1_gen
        if not self.scheduler.armed or self.scheduler.is_context_invalidated:
            return False
        if self._extract_base_local_s1() is None:
            return False
        if self.pool.size() <= 0:
            return False
        allow_fresh, allow_stale = self.consumer.allowed_candidate_modes()
        allow_d2 = self.consumer.allowed_depth2_stale_exempt()
        if not (allow_fresh or allow_stale or allow_d2):
            return False

        # Strict target, ETA & arm validation (zero non-finite / bool inputs)
        if not _is_finite_xyz(expected_target_xyz):
            return False
        exp_tgt = (
            float(expected_target_xyz[0]),  # type: ignore[index]
            float(expected_target_xyz[1]),  # type: ignore[index]
            float(expected_target_xyz[2]),  # type: ignore[index]
        )
        if eta_rem_s is not None:
            eta_f = _strict_finite_float(eta_rem_s)
            if eta_f is None or eta_f < 0.0 or eta_f > self._inmotion_pre_s1_lead_s:
                return False
        eff_arm: Optional[str] = None
        if arm is not None:
            if type(arm) is not str:
                return False
            an = arm.strip().lower()
            if an not in ("left", "right"):
                return False
            eff_arm = an

        # CAG safety guard: Atomically capture BOTH `live_snap` AND originating `_d2_cancel_ver` under strict 1-way
        # DAG `_state_lock -> _d2_lock` so an authoritative revocation between snapshot capture and launch can NEVER
        # let pre-revocation Pre-S1 work inherit a post-revocation cancel version!
        launch_d2_cver: Optional[int] = None
        launch_origin_ts: Optional[int] = None
        launch_origin_cseq: Optional[int] = None
        if self.config.depth2_chain_enabled:
            with self.scheduler._state_lock:
                live_snap = self.scheduler._live_snap
                if live_snap is not None:
                    launch_origin_ts = int(live_snap.turn_seq)
                    launch_origin_cseq = int(live_snap.committed_seq)
                with self._d2_lock:
                    if self._d2_closed:
                        return False
                    launch_d2_cver = int(self._d2_cancel_ver)
        else:
            live_snap = self.scheduler.latest_snapshot()
        if live_snap is None:
            return False
        snap = obs_snap if isinstance(obs_snap, LiveObsSnapshot) else live_snap
        if snap.hard_epoch != live_snap.hard_epoch:
            return False
        # CAG safety guard: When Depth-2 chaining is enabled and caller supplied `obs_snap`, require exact
        # `(hard_epoch, turn_seq, committed_seq)` parity with `live_snap` before authorizing Depth-2 speculation
        # (preserving ordinary Pre-S1 when disabled or when only ordinary Pre-S1 runs!).
        if self.config.depth2_chain_enabled and isinstance(obs_snap, LiveObsSnapshot):
            snap_he_d2 = _strict_int(getattr(snap, "hard_epoch", None))
            snap_ts_d2 = _strict_int(getattr(snap, "turn_seq", None))
            snap_cseq_d2 = _strict_int(getattr(snap, "committed_seq", None))
            if (
                snap_he_d2 is None
                or snap_ts_d2 is None
                or snap_cseq_d2 is None
                or snap_he_d2 != int(live_snap.hard_epoch)
                or snap_ts_d2 != launch_origin_ts
                or snap_cseq_d2 != launch_origin_cseq
            ):
                launch_d2_cver = None
                launch_origin_ts = None
                launch_origin_cseq = None
        eff_mseq = int(motion_seq) if (type(motion_seq) is int and motion_seq > 0) else int(live_snap.motion_seq)
        if eff_mseq <= 0:
            return False
        if obs_snap is not None and snap.motion_seq != eff_mseq:
            return False
        if live_snap.motion_seq > 0 and eff_mseq != live_snap.motion_seq:
            return False
        eff_tseq = int(turn_seq) if (type(turn_seq) is int and turn_seq >= 0) else int(snap.turn_seq)

        # guard: On dual-arm snapshots (`arms_tcp` present), require explicit `arm` ("left"|"right")!
        if snap.arms_tcp and eff_arm is None:
            return False

        # guard: Strictly reconcile caller vs snapshot holding & per-arm holding (never overwrite with empty `{}`!)
        if holding_at_launch is not None and type(holding_at_launch) is not bool:
            return False
        snap_h = snap.holding if type(snap.holding) is bool else None
        if holding_at_launch is not None and snap_h is not None and holding_at_launch != snap_h:
            return False
        eff_h_launch: Optional[bool] = holding_at_launch if holding_at_launch is not None else snap_h

        caller_ah: Dict[str, Optional[bool]] = {}
        if arms_holding is not None:
            if not isinstance(arms_holding, Mapping):
                return False
            for ak, av in arms_holding.items():
                if type(ak) is not str:
                    return False
                aks = ak.strip().lower()
                if aks not in ("left", "right") or aks in caller_ah:
                    return False
                if av is not None and type(av) is not bool:
                    return False
                caller_ah[aks] = av
        snap_ah: Dict[str, Optional[bool]] = {}
        if isinstance(snap.arms_holding, Mapping):
            for ak, av in snap.arms_holding.items():
                if type(ak) is str:
                    aks = ak.strip().lower()
                    if aks in ("left", "right") and (av is None or type(av) is bool):
                        snap_ah[aks] = av
        eff_ah_launch: Dict[str, Optional[bool]] = dict(snap_ah)
        for ak, av in caller_ah.items():
            sv = eff_ah_launch.get(ak)
            if type(av) is bool and type(sv) is bool and av != sv:
                return False
            if type(av) is bool or ak not in eff_ah_launch:
                eff_ah_launch[ak] = av
        # guard: Require the ACTIVE arm's holding to be explicitly known `bool` (dual-arm), or scalar `holding` to be `bool` (single-arm)!
        if eff_arm in ("left", "right"):
            if type(eff_ah_launch.get(eff_arm)) is not bool:
                return False
        else:
            if type(eff_h_launch) is not bool:
                return False

        eff_active_code = str(active_code if active_code is not None else snap.active_code or "").strip()
        dedup_key = (int(snap.hard_epoch), eff_mseq)

        # CAG: O(1) lock-free non-empty pool pre-check BEFORE incrementing launches / locking runner trigger!
        # Returning False when empty lets runner.py retry 0.15s later if a CAG candidate lands before arrival.
        if not self.pool.has_ready_candidate_fast(expected_hard_epoch=int(snap.hard_epoch)):
            return False

        # CAG: Capture O(1) C-level immutable `(bytes, shape)` snapshots for `snap` RGB views on the caller thread
        # so the background `_run_pre_s1` thread NEVER races with mutable caller buffers or main-thread `session.dispatch`!
        snap_immut_rgb: Dict[str, Tuple[bytes, Tuple[int, int, int]]] = {}
        for _ck, _cimg in (
            ("primary", snap.primary_rgb),
            ("wrist", snap.wrist_rgb),
            ("left_wrist", snap.left_wrist_rgb),
        ):
            if isinstance(_cimg, (np.ndarray, Image.Image)):
                _immut = self.scheduler.lookup_owned_frozen_rgb_bytes(_cimg)
                if _immut is not None:
                    snap_immut_rgb[_ck] = _immut

        stale_handle: Optional[_PreArrivalS1Handle] = None
        prev_hwm: Optional[Tuple[int, int]] = None
        with self._inmotion_lock:
            if self._inmotion_closed or self._pre_s1_gen != pre_gen:
                return False
            # guard: Enforce monotonic high-water `(hard_epoch, motion_seq)` (blocks dup & out-of-order M->M+1->M!)
            if self._pre_s1_hwm is not None and dedup_key <= self._pre_s1_hwm:
                return False
            cur_he_fast, cur_ms_fast = self.scheduler.fast_motion_meta()
            if cur_he_fast != snap.hard_epoch or (cur_ms_fast > 0 and cur_ms_fast != eff_mseq):
                return False
            prev_hwm = self._pre_s1_hwm
            stale_handle = self._pre_s1_handle
            if stale_handle is not None:
                self._record_pre_s1_reject("cancel_other", _locked=True)
            self._pre_s1_seq += 1
            handle = _PreArrivalS1Handle(
                launch_id=self._pre_s1_seq,
                launch_gen=pre_gen,
                hard_epoch=int(snap.hard_epoch),
                obs_epoch=int(snap.obs_epoch),
                motion_seq=eff_mseq,
                turn_seq=eff_tseq,
                expected_target_xyz=exp_tgt,
                arm=eff_arm,
                holding_at_launch=eff_h_launch,
                arms_holding_at_launch=eff_ah_launch,
                active_code=eff_active_code,
                launched_ts=time.monotonic(),
                d2_cancel_ver=launch_d2_cver,
                origin_turn_seq=launch_origin_ts,
                origin_committed_seq=launch_origin_cseq,
            )
            self._pre_s1_handle = handle
            self._pre_s1_hwm = dedup_key
            self._inmotion_pre_s1_launches += 1

        if stale_handle is not None:
            try:
                stale_handle.stop_event.set()
            except Exception:
                pass
            if stale_handle.future is not None:
                try:
                    stale_handle.future.cancel()
                except Exception:
                    pass

        eff_timeout = float(self._inmotion_pre_s1_timeout_s)

        def _make_pre_s1_coro(for_own_loop: bool) -> Any:
            async def _run_pre_s1() -> None:
                t_s = time.monotonic()
                dl_mono = t_s + eff_timeout
                local_s1: Optional[LocalVLMDecisionClient] = None
                must_close = False
                try:
                    if handle.stop_event.is_set() or self._inmotion_closed:
                        return
                    # guard: All heavy prep (pool scan, IK, overlay render, delta context, client fork) runs HERE off caller thread!
                    cands, raw_sz = self.pool.select_eligible(
                        snap,
                        ik_check_fn=self._ik_check_fn,
                        allow_fresh=allow_fresh,
                        allow_stale_contingency=allow_stale,
                        allow_depth2_stale_exempt=allow_d2,
                        for_pre_arrival_s1=True,
                        active_code=eff_active_code,
                        max_candidates=4,
                        motion_outcome=None,
                    )
                    if not cands:
                        with self._inmotion_lock:
                            handle.s1_start_ts = t_s
                            handle.s1_end_ts = time.monotonic()
                            handle.s1_elapsed_s = max(0.0, handle.s1_end_ts - t_s)
                            handle.error = "empty_pool"
                            # NEW guard: Roll back high-water mark on empty_pool (when gen unchanged) so a later arrival can retry!
                            if self._pre_s1_gen == handle.launch_gen and self._pre_s1_hwm == dedup_key:
                                self._pre_s1_hwm = prev_hwm
                            if self._pre_s1_handle is handle:
                                self._pre_s1_handle = None
                                self._record_pre_s1_reject("pre_s1_empty_pool", _locked=True)
                        return

                    shown = tuple(cands[:4])
                    # CAG: NEVER invoke main-thread `self._render_overlay_fn` (`session.dispatch`) from the
                    # background Pre-Arrival S1 thread! Build strictly from `snap`'s frozen Pure RGB frames, replacing
                    # scheduler-owned arrays with zero-copy read-only views backed by C-immutable `bytes`!
                    opt_by_key, d2_options, overlay_rgb = self.consumer._build_s1_options_and_overlay(
                        shown, snap, allow_live_renderer=False
                    )
                    if isinstance(overlay_rgb, Mapping):
                        safe_overlay: Dict[str, Any] = {}
                        for _ok, _ov in overlay_rgb.items():
                            if _ok in snap_immut_rgb:
                                _rb, _rshp = snap_immut_rgb[_ok]
                                _norm_arr = _normalize_inmotion_watchdog_rgb((_rb, _rshp))
                                if _norm_arr is None:
                                    safe_overlay = {}
                                    break
                                safe_overlay[_ok] = _norm_arr
                            elif isinstance(_ov, (np.ndarray, Image.Image)):
                                # Fail closed on any non-scheduler-owned ndarray or PIL Image in background Pre-Arrival S1!
                                safe_overlay = {}
                                break
                            else:
                                safe_overlay[_ok] = _ov
                        overlay_rgb = safe_overlay if safe_overlay else None
                    # guard / CAG: Strict 8-bit 3-channel pure RGB overlay check (accepts RGB PIL/ndarray/bytes!)
                    if not _has_strict_uint8_rgb_overlay(overlay_rgb):
                        with self._inmotion_lock:
                            handle.s1_start_ts = t_s
                            handle.s1_end_ts = time.monotonic()
                            handle.s1_elapsed_s = max(0.0, handle.s1_end_ts - t_s)
                            handle.error = "invalid_rgb_overlay"
                        return

                    local_s1, must_close = self._resolve_inmotion_local_s1(for_own_loop=for_own_loop)
                    if local_s1 is None:
                        with self._inmotion_lock:
                            handle.s1_start_ts = t_s
                            handle.s1_end_ts = time.monotonic()
                            handle.s1_elapsed_s = max(0.0, handle.s1_end_ts - t_s)
                            handle.error = "no_local_s1"
                        return

                    with self._inmotion_lock:
                        handle.pool_size_raw = int(raw_sz)
                        handle.shown_cands = shown
                        handle.backend_name = "local_vllm"

                    rem_to = dl_mono - time.monotonic()
                    if rem_to <= 0.02 or handle.stop_event.is_set() or self._inmotion_closed:
                        with self._inmotion_lock:
                            handle.s1_start_ts = t_s
                            handle.s1_end_ts = time.monotonic()
                            handle.s1_elapsed_s = max(0.0, handle.s1_end_ts - t_s)
                            handle.timed_out = True
                            handle.error = "timed_out"
                        return

                    prev_frame, delta_tel = (
                        self.scheduler.build_delta_s1_context(snap, post_state_info=None)
                        if self.consumer._d2_accepts_delta_context()
                        else (None, None)
                    )
                    d2_kwargs = self.consumer._build_d2_select_kwargs(
                        overlay_rgb=overlay_rgb,
                        timeout_s=rem_to,
                        post_state_summary=str(snap.active_summary or ""),
                        prev_frame=prev_frame,
                        delta_telemetry=delta_tel,
                        selection_mode="auto",
                        include_none_replan=True,
                    )
                    task_desc_arg = snap.task_description
                    active_sum_arg = snap.active_summary or _extract_code_summary(eff_active_code)

                    # guard: Strictly await async LocalVLMDecisionClient coroutine (no un-cancellable to_thread workers!)
                    verdict = await asyncio.wait_for(
                        local_s1.select_contingency(task_desc_arg, active_sum_arg, d2_options, **d2_kwargs),
                        timeout=rem_to,
                    )
                    t_e = time.monotonic()
                    el_s = max(0.0, t_e - t_s)
                    if t_e > dl_mono + 0.05:
                        with self._inmotion_lock:
                            handle.s1_start_ts = t_s
                            handle.s1_end_ts = t_e
                            handle.s1_elapsed_s = el_s
                            handle.timed_out = True
                            handle.error = "timed_out"
                        return
                    if verdict is None:
                        with self._inmotion_lock:
                            handle.s1_start_ts = t_s
                            handle.s1_end_ts = t_e
                            handle.s1_elapsed_s = el_s
                            handle.error = "empty_verdict"
                        return
                    if bool(getattr(verdict, "timed_out", False)):
                        with self._inmotion_lock:
                            handle.s1_start_ts = t_s
                            handle.s1_end_ts = t_e
                            handle.s1_elapsed_s = el_s
                            handle.timed_out = True
                            handle.error = "timed_out"
                        return

                    choice, conf, margin = self.consumer._parse_s1_verdict(verdict)
                    picked = opt_by_key.get(choice)
                    # ENG-guard: Strict probability distribution validation (finite [0,1], exact expected keys, sum~=1.0)
                    raw_probs = getattr(verdict, "probs", None)
                    probs_valid = False
                    if picked is not None and isinstance(raw_probs, Mapping) and raw_probs:
                        norm_p: Dict[str, float] = {}
                        ok_p = True
                        for pk, pv in raw_probs.items():
                            if isinstance(pv, bool) or not isinstance(pv, (int, float)):
                                ok_p = False
                                break
                            fv = float(pv)
                            if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
                                ok_p = False
                                break
                            nk = str(pk).strip().lower()
                            if not nk or nk in norm_p:
                                ok_p = False
                                break
                            norm_p[nk] = fv
                        exp_keys = {str(k).strip().lower() for k in opt_by_key.keys()} | {"none_replan"}
                        if (
                            ok_p
                            and set(norm_p.keys()) == exp_keys
                            and abs(sum(norm_p.values()) - 1.0) <= 0.05
                            and choice in norm_p
                        ):
                            alt_vals = [v for k, v in norm_p.items() if k != choice]
                            conf = norm_p[choice]
                            margin = conf - (max(alt_vals) if alt_vals else 0.0)
                            probs_valid = True
                    d2_locked_cand: Optional[CAGCandidate] = None
                    with self._inmotion_lock:
                        handle.s1_start_ts = t_s
                        handle.s1_end_ts = t_e
                        handle.s1_elapsed_s = el_s
                        if (
                            not handle.stop_event.is_set()
                            and self._pre_s1_gen == handle.launch_gen
                            and picked is not None
                            and probs_valid
                        ):
                            handle.selected_cand = picked
                            handle.conf = float(conf)
                            handle.margin = float(margin)
                            d2_locked_cand = picked
                        else:
                            handle.error = "replan_or_stopped"
                    if (
                        d2_locked_cand is not None
                        and self.config.depth2_chain_enabled
                        and handle.d2_cancel_ver is not None
                        and handle.origin_turn_seq is not None
                        and handle.origin_committed_seq is not None
                    ):
                        try:
                            self.trigger_depth2_for_parent(
                                d2_locked_cand,
                                parent_committed=False,
                                expected_hard_epoch=handle.hard_epoch,
                                expected_turn_seq=int(snap.turn_seq) + 1,
                                expected_pre_s1_gen=handle.launch_gen,
                                pre_s1_stop_event=handle.stop_event,
                                expected_cancel_ver=handle.d2_cancel_ver,
                                expected_origin_turn_seq=handle.origin_turn_seq,
                                expected_origin_committed_seq=handle.origin_committed_seq,
                            )
                        except Exception:
                            pass
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    t_e = time.monotonic()
                    with self._inmotion_lock:
                        handle.s1_start_ts = t_s
                        handle.s1_end_ts = t_e
                        handle.s1_elapsed_s = max(0.0, t_e - t_s)
                        handle.timed_out = True
                        handle.error = "timed_out"
                except asyncio.CancelledError:
                    t_e = time.monotonic()
                    with self._inmotion_lock:
                        handle.s1_start_ts = t_s
                        handle.s1_end_ts = t_e
                        handle.s1_elapsed_s = max(0.0, t_e - t_s)
                        handle.error = "cancelled"
                    raise
                except Exception as exc:
                    t_e = time.monotonic()
                    with self._inmotion_lock:
                        handle.s1_start_ts = t_s
                        handle.s1_end_ts = t_e
                        handle.s1_elapsed_s = max(0.0, t_e - t_s)
                        handle.error = type(exc).__name__
                finally:
                    if must_close and local_s1 is not None:
                        try:
                            await local_s1.close()
                        except Exception:
                            pass
                    handle.done_event.set()

            return _run_pre_s1()

        fut = self._submit_inmotion_task(_make_pre_s1_coro)
        if fut is None:
            handle.stop_event.set()
            handle.done_event.set()
            with self._inmotion_lock:
                if self._pre_s1_handle is handle:
                    self._pre_s1_handle = None
                if self._pre_s1_gen == pre_gen and self._pre_s1_hwm == dedup_key:
                    self._pre_s1_hwm = prev_hwm
                self._inmotion_pre_s1_launches = max(0, self._inmotion_pre_s1_launches - 1)
            return False
        handle.future = fut
        return True

    def _try_consume_pre_arrival_s1(
        self,
        *,
        turn_seq: int,
        selection_hard_epoch: int,
        allow_fresh: bool,
        allow_stale: bool,
        active_code: str = "",
        active_actions: Sequence[Mapping[str, Any]] = (),
        post_state_info: Optional[Mapping[str, Any]] = None,
        history_env: Optional[Mapping[str, Any]] = None,
        estimated_live_s2_s: float = 5.0,
        eff_deadline: Optional[float] = None,
        stop: Callable[[], bool] = lambda: False,
        prefer_recovery: bool = False,
        tool_completion_ok: Optional[bool] = None,
        cur_tcp_tuple: Optional[Tuple[float, float, float]] = None,
        cur_holding: Optional[bool] = None,
        zero_progress_now: bool = False,
        allow_depth2_stale_exempt: bool = False,
    ) -> Optional[CAGSelectionResult]:
        """CAG A1: Strict <1ms post-arrival parity validation & zero-wait commit of Pre-Arrival In-Motion S1."""
        if not self.inmotion_pre_s1_enabled:
            return None
        if prefer_recovery:
            self.cancel_pre_arrival_s1("cancel_mid_preempt")
            return None
        with self._inmotion_lock:
            if self._inmotion_closed:
                return None
            handle = self._pre_s1_handle
            self._pre_s1_handle = None
            if handle is None:
                return None
            self._pre_s1_consuming = handle

        consume_entry_ts = time.monotonic()

        def _fail(reason: str) -> None:
            try:
                handle.stop_event.set()
            except Exception:
                pass
            if handle.future is not None:
                try:
                    handle.future.cancel()
                except Exception:
                    pass
            with self._inmotion_lock:
                if self._pre_s1_consuming is handle:
                    self._pre_s1_consuming = None
                self._record_pre_s1_reject(reason, _locked=True)
            return None

        try:
            # 1) Optional short cooperative drain (<= 0.35s) if Pre-Arrival S1 is milliseconds from finishing
            drain_waited_s = 0.0
            if not handle.done_event.is_set() and self._inmotion_pre_s1_drain_s > 0.0 and not stop() and not handle.stop_event.is_set():
                d_end = consume_entry_ts + self._inmotion_pre_s1_drain_s
                if eff_deadline is not None:
                    d_end = min(d_end, eff_deadline - 0.5)
                while not handle.done_event.is_set() and not stop() and not handle.stop_event.is_set():
                    rem_d = d_end - time.monotonic()
                    if rem_d <= 0.0:
                        break
                    handle.done_event.wait(timeout=min(0.02, rem_d))
                drain_waited_s = max(0.0, time.monotonic() - consume_entry_ts)

            # 2) Strict <1ms post-arrival parity validation (ALL gates fail closed!)
            if stop() or self._inmotion_closed or handle.stop_event.is_set():
                return _fail("pre_s1_cancelled")
            if not handle.done_event.is_set():
                return _fail("pre_s1_timeout")
            gen_mismatch = False
            with self._inmotion_lock:
                if self._pre_s1_gen != handle.launch_gen:
                    gen_mismatch = True
                else:
                    chosen = handle.selected_cand
                    conf = float(handle.conf)
                    margin = float(handle.margin)
                    err = handle.error
                    timed_out = bool(handle.timed_out)
                    s1_start_ts = float(handle.s1_start_ts or handle.launched_ts)
                    s1_end_ts = float(handle.s1_end_ts or time.monotonic())
                    s1_elapsed_s = float(handle.s1_elapsed_s)
                    pool_sz_raw = int(handle.pool_size_raw)
                    shown_cands = tuple(handle.shown_cands)
                    backend_name = str(handle.backend_name or "local_vllm")
            if gen_mismatch:
                return _fail("pre_s1_cancelled")
            if timed_out:
                return _fail("pre_s1_timeout")
            if err == "empty_pool":
                return _fail("pre_s1_empty_pool")
            if err == "invalid_rgb_overlay":
                return _fail("pre_s1_invalid_overlay")
            if err is not None or chosen is None:
                return _fail("pre_s1_replan_or_low_conf")

            # Epoch, motion_seq, context invalidation parity (checked BEFORE consec-mode!)
            cur_snap = self.scheduler.latest_snapshot()
            if (
                cur_snap is None
                or self.scheduler.is_context_invalidated
                or cur_snap.hard_epoch != selection_hard_epoch
                or cur_snap.hard_epoch != handle.hard_epoch
                or cur_snap.motion_seq != handle.motion_seq
            ):
                return _fail("pre_s1_epoch_or_seq")

            # CAG: ZERO Pre-Arrival S1 shortcut for visual-release-verify candidates!
            if bool(getattr(chosen, "requires_visual_release_verify", False)):
                return _fail("pre_s1_holding")
            # Consec-cap mode match (CAG: exempt promoted depth2_chained when allowed)
            if chosen.is_fresh and not allow_fresh:
                return _fail("pre_s1_replan_or_low_conf")
            _is_d2_pre = chosen.branch_type in _DEPTH2_BRANCH_TYPES
            if (not chosen.is_fresh) and not (allow_stale or (_is_d2_pre and allow_depth2_stale_exempt)):
                return _fail("pre_s1_replan_or_low_conf")

            # guard: Authenticated motion outcome + monotonic version capture!
            pre_outcome_ver, fast_outcome = self.scheduler.fast_outcome_state()
            motion_outcome = self.scheduler.latest_motion_outcome(handle.hard_epoch, handle.motion_seq)
            m_blk, m_rch, orig_he, orig_ms = _unpack_authenticated_motion_outcome(motion_outcome)
            if (
                orig_he != handle.hard_epoch
                or orig_ms != handle.motion_seq
                or m_blk is True
                or m_rch is not True
                or fast_outcome != motion_outcome
                or getattr(cur_snap, "is_in_motion", False) is True
            ):
                return _fail("pre_s1_motion_outcome")

            # Positive tool completion check (strictly fail-closed unless True!)
            if tool_completion_ok is not True:
                return _fail("pre_s1_tool_completion")

            # Authoritative holding & TCP merge from detached post_state_info + cur_snap
            detached_post = _detach_post_state_info(post_state_info)
            merged = _merge_authoritative_snap_state(cur_snap, detached_post)
            if merged is None:
                return _fail("pre_s1_holding")
            eff_h, eff_ah_raw, eff_tcp, eff_atcp_raw, _eff_tgt, _eff_atgt = merged
            eff_ah: Dict[str, Optional[bool]] = dict(eff_ah_raw or {})
            eff_atcp: Dict[str, Tuple[float, float, float]] = dict(eff_atcp_raw or {})

            # guard: Strict active-arm & scalar holding parity (active arm/scalar MUST be exact bool match!)
            if handle.arm in ("left", "right"):
                exp_arm_h = handle.arms_holding_at_launch.get(handle.arm)
                if type(exp_arm_h) is not bool or eff_ah.get(handle.arm) is not exp_arm_h:
                    return _fail("pre_s1_holding")
            else:
                if type(handle.holding_at_launch) is not bool or eff_h is not handle.holding_at_launch:
                    return _fail("pre_s1_holding")
            if handle.holding_at_launch is not None:
                if eff_h is not handle.holding_at_launch:
                    return _fail("pre_s1_holding")
                if handle.holding_at_launch is False and any(v is True for v in eff_ah.values()):
                    return _fail("pre_s1_holding")
            elif not any(v is True for v in handle.arms_holding_at_launch.values()) and eff_h is True:
                return _fail("pre_s1_holding")
            if handle.arms_holding_at_launch:
                for ak, hv in handle.arms_holding_at_launch.items():
                    pv = eff_ah.get(ak)
                    if hv is True and pv is not True:
                        return _fail("pre_s1_holding")
                    if hv is False and pv is not False:
                        return _fail("pre_s1_holding")
                    if hv is None and pv is True:
                        return _fail("pre_s1_holding")
                for ak, pv in eff_ah.items():
                    if ak not in handle.arms_holding_at_launch and pv is True:
                        return _fail("pre_s1_holding")
            elif any(v is True for v in eff_ah.values()) and handle.holding_at_launch is not True:
                return _fail("pre_s1_holding")

            # guard: Strict active-arm + post-state TCP drift check (<= max_drift_m, default 0.035m)!
            post_tcp_det = getattr(detached_post, "tcp_xyz", None)
            post_atcp_det = getattr(detached_post, "arms_tcp", None) or {}
            snap_atcp = cur_snap.arms_tcp or {}
            if handle.arm in ("left", "right"):
                tcp_checks: List[Optional[Tuple[float, float, float]]] = [eff_atcp.get(handle.arm)]
                if handle.arm in snap_atcp:
                    tcp_checks.append(snap_atcp[handle.arm])
                if handle.arm in post_atcp_det:
                    tcp_checks.append(post_atcp_det[handle.arm])
                if not tcp_checks or any((not _is_finite_xyz(pt)) for pt in tcp_checks):
                    return _fail("pre_s1_drift")
                for pt in tcp_checks:
                    if math.dist(pt, handle.expected_target_xyz) > self._inmotion_pre_s1_max_drift_m:  # type: ignore[arg-type]
                        return _fail("pre_s1_drift")
            else:
                # Single-arm mode: fail closed if dual-arm map unexpectedly appeared!
                if snap_atcp or eff_atcp or post_atcp_det:
                    return _fail("pre_s1_drift")
                tcp_checks_s: List[Optional[Tuple[float, float, float]]] = [eff_tcp]
                if cur_snap.tcp_xyz is not None:
                    tcp_checks_s.append(cur_snap.tcp_xyz)
                if post_tcp_det is not None:
                    tcp_checks_s.append(post_tcp_det)
                if not tcp_checks_s or any((not _is_finite_xyz(pt)) for pt in tcp_checks_s):
                    return _fail("pre_s1_drift")
                for pt in tcp_checks_s:
                    if math.dist(pt, handle.expected_target_xyz) > self._inmotion_pre_s1_max_drift_m:  # type: ignore[arg-type]
                        return _fail("pre_s1_drift")

            # Confidence & margin thresholds
            req_prob, req_margin = self.consumer._required_thresholds(chosen, outcome_matched=False)
            if conf < req_prob or margin < req_margin:
                return _fail("pre_s1_replan_or_low_conf")

            # Post-arrival anti-replay & holding safety re-check
            from .contingency import (
                ContingencyOption,
                _is_stale_replay_option,
                _violates_holding_safety,
            )

            eff_act_code = active_code or handle.active_code
            eff_act_actions = active_actions or extract_structured_actions(eff_act_code, history_env=history_env)
            chosen_acts = extract_structured_actions(chosen.code, history_env=history_env)
            chosen_targets_opt: List[Tuple[float, float, float]] = []
            chosen_arm_opt: Optional[str] = None
            for a_item in chosen_acts:
                if chosen_arm_opt is None and isinstance(a_item.get("arm"), str):
                    an_c = str(a_item["arm"]).strip().lower()
                    if an_c in ("left", "right"):
                        chosen_arm_opt = an_c
                txyz_c = a_item.get("target_xyz")
                if _is_finite_xyz(txyz_c):
                    chosen_targets_opt.append((float(txyz_c[0]), float(txyz_c[1]), float(txyz_c[2])))
            tmp_opt = ContingencyOption(
                option_id="PRE_S1",
                scenario_label="nominal_success",
                scenario_title="pre_arrival_s1",
                color_name="green",
                code=chosen.code,
                reply=chosen.reply,
                kind=chosen.kind,
                extracted_actions=chosen_acts,
                targets_xyz=tuple(chosen_targets_opt),
                angles_deg=None,
                arm=chosen_arm_opt,
            )
            clean_ah: Dict[str, bool] = {k: v for k, v in eff_ah.items() if type(v) is bool}
            if _is_stale_replay_option(
                tmp_opt,
                active_code=eff_act_code,
                active_actions=eff_act_actions,
                post_tcp_xyz=eff_tcp,
                arms_tcp=dict(eff_atcp) or None,
                holding=eff_h,
            ):
                return _fail("pre_s1_replan_or_low_conf")
            if _violates_holding_safety(
                tmp_opt,
                holding=eff_h,
                post_tcp_xyz=eff_tcp,
                arms_holding=clean_ah or None,
                arms_tcp=dict(eff_atcp) or None,
            ):
                return _fail("pre_s1_holding")

            # guard: Exact per-action arm/angles/relative-target IK validation mirroring CandidatePool.select_eligible!
            if not _verify_candidate_ik_strict(
                chosen_acts,
                ik_check_fn=self._ik_check_fn,
                base_tcp=eff_tcp,
                base_arms_tcp=eff_atcp,
            ):
                return _fail("pre_s1_ik_invalid")

            # guard & guard: Indivisible pre-pop guard + pop + commit inside `_state_lock -> _pool._lock -> _inmotion_lock`
            # (ZERO destructive pool pop on concurrent cancel or outcome change; ZERO TOCTOU window!).
            def _stop_with_handle() -> bool:
                return bool(stop() or handle.stop_event.is_set() or self._inmotion_closed)

            overlap_saved_s = min(max(0.0, s1_elapsed_s), max(0.0, consume_entry_ts - handle.launched_ts))
            guard_fail_reason: List[str] = [""]

            def _atomic_pre_pop_guard() -> bool:
                # Called with `_state_lock -> _pool._lock -> _inmotion_lock` held (strict 1-way DAG!).
                cur_ov, cur_out = self.scheduler.fast_outcome_state()
                if cur_ov != pre_outcome_ver or cur_out != motion_outcome:
                    guard_fail_reason[0] = "pre_s1_motion_outcome"
                    return False
                if (
                    self._inmotion_closed
                    or self._pre_s1_consuming is not handle
                    or self._pre_s1_gen != handle.launch_gen
                    or handle.stop_event.is_set()
                ):
                    guard_fail_reason[0] = "pre_s1_cancelled"
                    return False
                return True

            def _atomic_on_pop_commit() -> None:
                # Called ONLY if `_pool.consume` succeeded, STILL holding `_state_lock -> _pool._lock -> _inmotion_lock`!
                self._pre_s1_consuming = None
                self._inmotion_pre_s1_hits += 1
                self._inmotion_pre_s1_wall_saved_s += overlap_saved_s

            consumed, _live_after = self.scheduler.atomic_consume_candidate(
                chosen.req_id,
                expected_hard_epoch=handle.hard_epoch,
                expected_obs_epoch=cur_snap.obs_epoch,
                post_state_info=post_state_info,
                deadline=eff_deadline,
                stop=_stop_with_handle,
                commit_lock=self._inmotion_lock,
                pre_pop_guard=_atomic_pre_pop_guard,
                on_pop_commit=_atomic_on_pop_commit,
                allow_stale_contingency=allow_stale,
                allow_depth2_stale_exempt=allow_depth2_stale_exempt,
                visual_release_verified_by_s1=False,
            )
            if consumed is None:
                return _fail(guard_fail_reason[0] or "pre_s1_atomic_consume")

            decision = "hit_fresh" if consumed.is_fresh else "hit_contingency"
            with self.consumer._lock:
                self.consumer._s1_calls += 1
                self.consumer._s1_latencies_ms.append(max(0.0, drain_waited_s * 1000.0))
                if consumed.is_fresh:
                    self.consumer._hits_fresh += 1
                    self.consumer._fresh_consec += 1
                    self.consumer._stale_consec = 0
                else:
                    self.consumer._hits_contingency += 1
                    self.consumer._stale_consec += 1
                    self.consumer._fresh_consec = 0
                if consumed.branch_type in _DEPTH2_BRANCH_TYPES:
                    if (not allow_stale) and allow_depth2_stale_exempt:
                        self.consumer._d2_stale_cap_exempted += 1
                    self.consumer._d2_consec += 1
                else:
                    self.consumer._d2_consec = 0
                self.consumer._last_commit_hard_epoch = handle.hard_epoch
                if consumed.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES:
                    self.consumer._hits_deep_subgoal += 1
                tier_tok = _sanitize_effort_tier(getattr(consumed, "effort_tier", ""))
                if tier_tok in self.consumer._hits_by_effort_tier:
                    self.consumer._hits_by_effort_tier[tier_tok] += 1
                if bool(getattr(consumed, "mid_motion_dispatched", False)):
                    self.consumer._hits_mid_motion_fresh += 1
                if zero_progress_now:
                    self.consumer._zero_progress_consec += 1
                else:
                    self.consumer._zero_progress_consec = 0
                if cur_tcp_tuple is not None:
                    self.consumer._last_commit_tcp = cur_tcp_tuple
                if isinstance(cur_holding, bool):
                    self.consumer._last_holding = cur_holding
                # guard: Credit strictly honest overlap (zero inflation, zero double-counting)!
                self.consumer._wall_saved_s += overlap_saved_s

            self.timeline.append(
                {
                    "lane": "s1",
                    "event": "inmotion_pre_s1_hit",
                    "turn_seq": int(turn_seq),
                    "obs_epoch": int(cur_snap.obs_epoch),
                    "hard_epoch": int(handle.hard_epoch),
                    "motion_seq": int(handle.motion_seq),
                    "t_start": self.timeline.rel_t(s1_start_ts),
                    "t_end": self.timeline.rel_t(max(s1_end_ts, s1_start_ts)),
                    "latency_ms": round(max(0.0, s1_elapsed_s * 1000.0), 2),
                    "post_arrival_wait_ms": round(max(0.0, drain_waited_s * 1000.0), 2),
                    "wall_saved_s": round(overlap_saved_s, 4),
                    "backend": backend_name,
                    "pool_size_raw": pool_sz_raw,
                    "candidate_ids": [c.req_id for c in shown_cands],
                    "chosen_id": consumed.req_id,
                    "decision": decision,
                    "pre_arrival_hit": True,
                    "conf": round(conf, 4),
                    "margin": round(margin, 4),
                }
            )
            return CAGSelectionResult(
                hit=True,
                chosen=consumed,
                decision=decision,
                conf=conf,
                margin=margin,
                s1_latency_ms=round(max(0.0, drain_waited_s * 1000.0), 3),
                wait_join_s=drain_waited_s,
                wall_saved_s=overlap_saved_s,
                source="cag_inmotion_pre_s1",
            )
        finally:
            try:
                handle.stop_event.set()
            except Exception:
                pass
            with self._inmotion_lock:
                if self._pre_s1_consuming is handle:
                    self._pre_s1_consuming = None

    def submit_inmotion_visual_check(
        self,
        rgb_b64: Any,
        task_hint: str = "",
        arm_state: Optional[Mapping[str, Any]] = None,
        motion_seq: int = 0,
        *,
        wrist_rgb_b64: Any = None,
        proprio_confirm: bool = False,
    ) -> bool:
        """CAG A2: Non-blocking O(1) dispatch of Local-S1 single-token logprobs visual anomaly check.

        - guard: Reserves `_watchdog_inflight` BEFORE any image decode/copy (caller thread stays strictly O(1)!).
        - guard: Strictly binds submit, writeback, and poll to active `(hard_epoch, active_motion_seq)`.
        - guard: Strict `proprio_confirm is True` (rejects `"False"` / `NaN` / truthy non-bools!).
        - guard: Resets streak on invalid RGB or dispatch failure.
        """
        if not self.inmotion_visual_preempt_enabled:
            return False
        if type(motion_seq) is not int or motion_seq <= 0:
            return False
        if self._extract_base_local_s1() is None:
            return False

        # guard & NEW guard: Capture `_watchdog_gen` BEFORE reading motion meta WITHOUT early-returning on
        # `_watchdog_inflight`, so an invalid RGB observation while busy still resets `_watchdog_streak = 0`!
        with self._visual_lock:
            if self._visual_closed:
                return False
            launch_wd_gen = self._watchdog_gen

        # guard & guard: Uncontended O(1) active `(hard_epoch, active_motion_seq)` check!
        launched_he, active_mseq = self.scheduler.fast_motion_meta()
        if active_mseq <= 0 or motion_seq != active_mseq:
            return False

        # NEW guard & NEW guard: O(1) immutable RGB lookup/pre-check BEFORE checking `_watchdog_inflight`!
        # Scheduler-published `np.ndarray` is resolved in O(1) to its C-immutable `(bytes, shape)` snapshot so ZERO
        # `np.ndarray` crosses to the worker thread (immune even to `arr.setflags(write=True)`!).
        # Invalid RGB resets `_watchdog_streak = 0` AND invalidates any earlier pre-invalid in-flight check!
        primary_payload: Any = (
            self.scheduler.lookup_owned_frozen_rgb_bytes(rgb_b64) if isinstance(rgb_b64, np.ndarray) else rgb_b64
        )
        if not _is_plausible_watchdog_rgb_fast(primary_payload):
            with self._visual_lock:
                if (
                    self._watchdog_gen == launch_wd_gen
                    and self._watchdog_motion_seq == motion_seq
                    and self._watchdog_hard_epoch == launched_he
                ):
                    self._watchdog_streak = 0
                    if self._watchdog_inflight:
                        self._watchdog_gen += 1
            return False
        wrist_payload: Any = None
        if wrist_rgb_b64 is not None:
            wrist_payload = (
                self.scheduler.lookup_owned_frozen_rgb_bytes(wrist_rgb_b64)
                if isinstance(wrist_rgb_b64, np.ndarray)
                else wrist_rgb_b64
            )
            if not _is_plausible_watchdog_rgb_fast(wrist_payload):
                with self._visual_lock:
                    if (
                        self._watchdog_gen == launch_wd_gen
                        and self._watchdog_motion_seq == motion_seq
                        and self._watchdog_hard_epoch == launched_he
                    ):
                        self._watchdog_streak = 0
                        if self._watchdog_inflight:
                            self._watchdog_gen += 1
                return False

        # Build bounded sanitized arm_state summary BEFORE reserving `_watchdog_inflight`
        state_parts: List[str] = []
        if isinstance(arm_state, Mapping):
            a_val = arm_state.get("arm")
            if type(a_val) is str and a_val.strip().lower() in ("left", "right"):
                state_parts.append(f"arm={a_val.strip().lower()}")
            h_val = arm_state.get("holding")
            if type(h_val) is bool:
                state_parts.append(f"holding={h_val}")
            t_val = arm_state.get("tcp_xyz")
            if _is_finite_xyz(t_val):
                state_parts.append(f"tcp=({float(t_val[0]):.3f},{float(t_val[1]):.3f},{float(t_val[2]):.3f})")
            el_val = _strict_finite_float(arm_state.get("elapsed_s"))
            if el_val is not None and el_val >= 0.0:
                state_parts.append(f"elapsed={el_val:.2f}s")
            eta_val = _strict_finite_float(arm_state.get("eta_rem_s"))
            if eta_val is not None and eta_val >= 0.0:
                state_parts.append(f"eta={eta_val:.2f}s")
        arm_summary = ", ".join(state_parts) if state_parts else "in motion"
        safe_task = str(task_hint or "")[:240]
        eff_to = float(self._inmotion_preempt_timeout_s)
        # guard: Strict exact `bool` True ONLY!
        eff_proprio = (proprio_confirm is True)

        # guard, guard, guard, guard: Reserve `_watchdog_inflight` INSIDE `try/except BaseException` without any
        # separate `reserved` flag — `my_wd_gen` is assigned BEFORE `_watchdog_inflight = True`, so ANY `BaseException`
        # before dispatch ALWAYS rolls back `_watchdog_inflight` and resets streak cleanly!
        my_wd_gen: Optional[int] = None
        dispatched = False
        fut: Optional[concurrent.futures.Future[Any]] = None
        try:
            with self._visual_lock:
                if self._visual_closed or self._watchdog_inflight or self._watchdog_gen != launch_wd_gen:
                    return False
                if self._watchdog_motion_seq != motion_seq or self._watchdog_hard_epoch != launched_he:
                    self._watchdog_gen += 1
                    self._watchdog_motion_seq = motion_seq
                    self._watchdog_hard_epoch = launched_he
                    self._watchdog_streak = 0
                    self._watchdog_armed = False
                    self._watchdog_reason = ""
                    self._watchdog_conf = 0.0
                if self._watchdog_armed:
                    return False
                my_wd_gen = self._watchdog_gen
                self._watchdog_inflight_gen = my_wd_gen
                self._watchdog_inflight = True

            # NEW guard: Payloads are strictly C-level immutable (`bytes`, `str`, or `(bytes, shape)` tuple) -> ZERO copy!
            raw_primary_ref = primary_payload
            raw_wrist_ref = wrist_payload

            def _make_watchdog_coro(for_own_loop: bool) -> Any:
                async def _run_watchdog() -> None:
                    newly_armed_log: Optional[Tuple[str, float, int, int]] = None
                    wd_dl = time.monotonic() + eff_to
                    local_s1: Optional[LocalVLMDecisionClient] = None
                    must_close = False
                    try:
                        # guard & guard & NEW guard: Strict worker-thread RGB decode over C-immutable inputs!
                        norm_primary = _normalize_inmotion_watchdog_rgb(raw_primary_ref)
                        if norm_primary is None:
                            with self._visual_lock:
                                self._inmotion_visual_errors += 1
                                if self._watchdog_gen == my_wd_gen and self._watchdog_motion_seq == motion_seq and self._watchdog_hard_epoch == launched_he:
                                    self._watchdog_streak = 0
                            return
                        overlay: Dict[str, Any] = {"primary": norm_primary}
                        if raw_wrist_ref is not None:
                            norm_wrist = _normalize_inmotion_watchdog_rgb(raw_wrist_ref)
                            if norm_wrist is None:
                                with self._visual_lock:
                                    self._inmotion_visual_errors += 1
                                    if self._watchdog_gen == my_wd_gen and self._watchdog_motion_seq == motion_seq and self._watchdog_hard_epoch == launched_he:
                                        self._watchdog_streak = 0
                                return
                            overlay["wrist"] = norm_wrist

                        local_s1, must_close = self._resolve_inmotion_local_s1(for_own_loop=for_own_loop)
                        if local_s1 is None:
                            with self._visual_lock:
                                self._inmotion_visual_errors += 1
                                if self._watchdog_gen == my_wd_gen and self._watchdog_motion_seq == motion_seq and self._watchdog_hard_epoch == launched_he:
                                    self._watchdog_streak = 0
                            return

                        rem_w = wd_dl - time.monotonic()
                        if rem_w <= 0.02:
                            with self._visual_lock:
                                self._inmotion_visual_timeouts += 1
                                if self._watchdog_gen == my_wd_gen and self._watchdog_motion_seq == motion_seq and self._watchdog_hard_epoch == launched_he:
                                    self._watchdog_streak = 0
                            return

                        # guard: Strictly await async LocalVLMDecisionClient coroutine (zero un-cancellable to_thread workers!)
                        verdict = await asyncio.wait_for(
                            local_s1.check_in_motion_anomaly(safe_task, arm_summary, overlay, timeout_s=rem_w),
                            timeout=rem_w,
                        )
                        is_high_conf_anomaly = False
                        anom_conf = 0.0
                        wd_outcome = "error"
                        wd_p_anom: Optional[float] = None
                        if verdict is None:
                            wd_outcome = "error"
                        elif bool(getattr(verdict, "timed_out", False)) or time.monotonic() > wd_dl + 0.05:
                            wd_outcome = "timeout"
                        else:
                            v_choice = str(getattr(verdict, "choice", "") or "").strip().lower()
                            v_reason = str(getattr(verdict, "reason", "") or "").strip()
                            raw_probs = getattr(verdict, "probs", None)
                            if isinstance(raw_probs, Mapping):
                                norm_p: Dict[str, float] = {}
                                probs_ok = True
                                for k, v in raw_probs.items():
                                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                                        probs_ok = False
                                        break
                                    fv = float(v)
                                    if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
                                        probs_ok = False
                                        break
                                    nk = str(k).strip().lower()
                                    if nk in norm_p:
                                        probs_ok = False
                                        break
                                    norm_p[nk] = fv
                                if (
                                    probs_ok
                                    and set(norm_p.keys()) == {"ok", "anomaly"}
                                    and abs((norm_p["ok"] + norm_p["anomaly"]) - 1.0) <= 0.05
                                ):
                                    p_anom_v = float(norm_p["anomaly"])
                                    # Keep CAG preemption predicate 100% unchanged (independent of `v_reason`!)
                                    if v_choice == "anomaly" and p_anom_v >= self._inmotion_preempt_conf:
                                        is_high_conf_anomaly = True
                                        anom_conf = p_anom_v
                                    # Decoupled calibration telemetry: classify known fail-safe error fallbacks as errors
                                    is_failsafe_err = v_choice == "ok" and (
                                        v_reason in ("missing_required_logprobs", "no_rgb_images", "no_local_client", "invalid_timeout")
                                        or v_reason.endswith(("Error", "Exception"))
                                    )
                                    if v_choice in ("ok", "anomaly") and not is_failsafe_err:
                                        wd_outcome = "ok"
                                        wd_p_anom = p_anom_v
                        # guard & guard & CAG: Update O(1) calibration metrics and re-verify active `(hard_epoch, motion_seq, gen)`!
                        cur_he_now, cur_ms_now = self.scheduler.fast_motion_meta()
                        with self._visual_lock:
                            if wd_outcome == "ok" and wd_p_anom is not None:
                                self._inmotion_visual_ok += 1
                                if wd_p_anom > self._inmotion_visual_max_p_anom:
                                    self._inmotion_visual_max_p_anom = wd_p_anom
                                if wd_p_anom >= 0.50:
                                    self._inmotion_visual_p_anom_ge_50 += 1
                            elif wd_outcome == "timeout":
                                self._inmotion_visual_timeouts += 1
                            else:
                                self._inmotion_visual_errors += 1
                            if (
                                not self._visual_closed
                                and self._watchdog_gen == my_wd_gen
                                and cur_he_now == launched_he
                                and cur_ms_now == motion_seq
                                and self._watchdog_motion_seq == motion_seq
                                and self._watchdog_hard_epoch == launched_he
                            ):
                                if is_high_conf_anomaly:
                                    self._watchdog_streak += 1
                                    if self._watchdog_streak >= self._inmotion_preempt_streak or (
                                        self._watchdog_streak >= 1 and eff_proprio
                                    ):
                                        if not self._watchdog_armed:
                                            reason_lbl = (
                                                "visual_anomaly_proprio"
                                                if (eff_proprio and self._watchdog_streak < self._inmotion_preempt_streak)
                                                else "visual_anomaly_streak"
                                            )
                                            self._watchdog_armed = True
                                            self._watchdog_reason = reason_lbl
                                            self._watchdog_conf = round(anom_conf, 4)
                                            self._inmotion_visual_preempts += 1
                                            newly_armed_log = (reason_lbl, round(anom_conf, 4), int(self._last_turn_seq), motion_seq)
                                else:
                                    self._watchdog_streak = 0
                    except (asyncio.TimeoutError, httpx.TimeoutException):
                        with self._visual_lock:
                            self._inmotion_visual_timeouts += 1
                            if self._watchdog_gen == my_wd_gen and self._watchdog_motion_seq == motion_seq and self._watchdog_hard_epoch == launched_he:
                                self._watchdog_streak = 0
                    except Exception:
                        with self._visual_lock:
                            self._inmotion_visual_errors += 1
                            if self._watchdog_gen == my_wd_gen and self._watchdog_motion_seq == motion_seq and self._watchdog_hard_epoch == launched_he:
                                self._watchdog_streak = 0
                    finally:
                        # guard: Nested try/finally guarantees `_watchdog_inflight` clears even if `local_s1.close` raises CancelledError!
                        try:
                            if must_close and local_s1 is not None:
                                await local_s1.close()
                        except Exception:
                            pass
                        finally:
                            with self._visual_lock:
                                if self._watchdog_inflight_gen == my_wd_gen:
                                    self._watchdog_inflight = False
                                    self._watchdog_inflight_gen = 0

                    if newly_armed_log is not None:
                        r_lbl, r_conf, t_seq_l, m_seq_l = newly_armed_log
                        t_now = time.monotonic()
                        with self._meta_lock:
                            c_idx = self._cell_idx
                        self.timeline.append(
                            {
                                "lane": "s0",
                                "event": "inmotion_visual_preempt",
                                "cell_idx": int(c_idx),
                                "turn_seq": int(t_seq_l),
                                "motion_seq": int(m_seq_l),
                                "op": r_lbl,
                                "conf": r_conf,
                                "t_start": self.timeline.rel_t(t_now),
                                "t_end": self.timeline.rel_t(t_now),
                                "dur_s": 0.0,
                                "steps": 0,
                                "source": "cag_inmotion_visual_preempt",
                            }
                        )

                return _run_watchdog()

            fut = self._submit_inmotion_task(_make_watchdog_coro)
            dispatched = (fut is not None)
        except BaseException:
            if (not dispatched) and (my_wd_gen is not None):
                with self._visual_lock:
                    if self._watchdog_gen == my_wd_gen:
                        if self._watchdog_motion_seq == motion_seq and self._watchdog_hard_epoch == launched_he:
                            self._watchdog_streak = 0
                        self._watchdog_gen += 1
                    if self._watchdog_inflight and self._watchdog_inflight_gen == my_wd_gen:
                        self._watchdog_inflight = False
                        self._watchdog_inflight_gen = 0
                if fut is not None:
                    try:
                        fut.cancel()
                    except Exception:
                        pass
            raise
        if fut is None:
            with self._visual_lock:
                if self._watchdog_inflight and self._watchdog_inflight_gen == my_wd_gen:
                    self._watchdog_inflight = False
                    self._watchdog_inflight_gen = 0
                if (
                    self._watchdog_gen == my_wd_gen
                    and self._watchdog_motion_seq == motion_seq
                    and self._watchdog_hard_epoch == launched_he
                ):
                    self._watchdog_streak = 0
            return False
        # guard: Never call `fut.cancel` while holding `_visual_lock`!
        fut_to_cancel: Optional[concurrent.futures.Future[Any]] = None
        with self._visual_lock:
            if self._watchdog_gen == my_wd_gen:
                self._watchdog_future = fut
                self._inmotion_visual_checks += 1
            else:
                fut_to_cancel = fut
        if fut_to_cancel is not None:
            try:
                fut_to_cancel.cancel()
            except Exception:
                pass
            return False
        return True

    def poll_inmotion_visual_preempt(
        self,
        motion_seq: int,
        *,
        consume: bool = True,
    ) -> Tuple[bool, str, float]:
        """CAG A2 (guard & guard): Strict O(1) uncontended read (`<5us`, touches ONLY leaf `_meta_mirror_lock` & `_visual_lock`)."""
        if not self.inmotion_visual_preempt_enabled:
            return False, "", 0.0
        if type(motion_seq) is not int or motion_seq <= 0:
            return False, "", 0.0
        cur_he, active_mseq = self.scheduler.fast_motion_meta()
        if active_mseq <= 0 or motion_seq != active_mseq:
            return False, "", 0.0
        with self._visual_lock:
            if (
                self._watchdog_armed
                and self._watchdog_motion_seq == motion_seq
                and self._watchdog_hard_epoch == cur_he
            ):
                reason = str(self._watchdog_reason or "visual_anomaly")
                conf = float(self._watchdog_conf)
                if consume:
                    self._watchdog_armed = False
                    self._watchdog_streak = 0
                return True, reason, conf
            return False, "", 0.0

    def record_mid_preempt(self, *, reason: str, turn_seq: int) -> None:
        """Record a mid-motion fail-fast abort (`CAG_MID_PREEMPT=1`), preserving fresh/recovery pool candidates."""
        self.cancel_pre_arrival_s1("cancel_mid_preempt")
        self.drop_depth2("parent_mid_preempt")
        self._reset_inmotion_watchdog("mid_preempt")
        safe_r = _sanitize_status_reason(reason)
        with self._meta_lock:
            self._mid_preempt_aborts += 1
            self._mid_preempt_pending = True
            self._mid_preempt_reason = safe_r
            c_idx = self._cell_idx
            m_seq = self._motion_seq
        t_now = time.monotonic()
        self.timeline.log_s0(
            event="mid_preempt",
            cell_idx=c_idx,
            turn_seq=int(turn_seq),
            motion_seq=m_seq,
            op=safe_r,
            t_start=t_now,
            t_end=t_now,
            steps=0,
            source="cag_mid_preempt",
        )

    def record_mid_preempt_tail_skip(self) -> None:
        with self._meta_lock:
            self._mid_preempt_tail_skipped += 1

    def consume_mid_preempt_flag(self) -> Tuple[bool, str]:
        with self._meta_lock:
            flag = self._mid_preempt_pending
            reason = self._mid_preempt_reason
            self._mid_preempt_pending = False
            self._mid_preempt_reason = ""
            return flag, reason

    def on_non_motion_op(self, op: str) -> None:
        norm = str(op or "").strip().lower()
        if norm in _HARD_INVALID_PERC_OPS:
            self.cancel_pre_arrival_s1("cancel_non_motion")
            self.drop_depth2("parent_non_motion")
            self._reset_inmotion_watchdog(f"non_motion:{norm}")
            self.scheduler.invalidate_perception_soft(f"perception_op:{norm}")
            self.consumer.reset_consec()

    def on_motion_exception(self, reason: str = "motion_exception") -> None:
        self.cancel_pre_arrival_s1("cancel_exception")
        self.drop_depth2("parent_exception")
        self._reset_inmotion_watchdog("motion_exception")
        self.scheduler.invalidate_hard(_sanitize_status_reason(reason))
        self.consumer.reset_consec()

    def on_partial_move(self) -> None:
        """Recoverable partial move (short_of_target / blocked): cancel speculative pre-S1/watchdog while keeping pool."""
        self.cancel_pre_arrival_s1("cancel_other")
        self.drop_depth2("parent_partial_move")
        self._reset_inmotion_watchdog("partial_move")
        return None

    # ------------------------------------------------------------------
    # CAG Track B: Opt-in Depth-2 `planned_end` Speculative Chaining
    # ------------------------------------------------------------------
    def _record_d2_drop_locked(self, reason: str, count: int = 1) -> None:
        key = reason if reason in _D2_DROP_REASONS else "parent_epoch_or_turn"
        n = max(1, int(count))
        self._d2_dropped_reasons[key] = self._d2_dropped_reasons.get(key, 0) + n

    def _record_d2_executed_parent_locked(
        self, wm: Tuple[int, int], req_id: str, code: str = "", committed_seq: int = -1
    ) -> None:
        """CAG safety guard: Bounded FIFO per-turn authenticated executed parent
        `(req_id, code, committed_seq)` registry (under `_d2_lock`)."""
        self._d2_executed_parent_by_turn.pop(wm, None)
        self._d2_executed_parent_by_turn[wm] = (str(req_id or ""), str(code or "").strip(), int(committed_seq))
        if int(committed_seq) < 0:
            self._d2_reserved_cver.pop(wm, None)
        while len(self._d2_executed_parent_by_turn) > 64:
            oldest_k = next(iter(self._d2_executed_parent_by_turn))
            if oldest_k == wm:
                break
            self._d2_executed_parent_by_turn.pop(oldest_k, None)
            self._d2_reserved_cver.pop(oldest_k, None)

    @staticmethod
    def _cancel_d2_handles(
        futs: Sequence[concurrent.futures.Future[Any]],
        tasks: Sequence[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]],
    ) -> None:
        """CAG safety guard: Cancel both submitted futures AND running asyncio worker tasks outside all locks!"""
        for fut in futs:
            try:
                fut.cancel()
            except Exception:
                pass
        for lp, tsk in tasks:
            try:
                if (not tsk.done()) and (not lp.is_closed()):
                    lp.call_soon_threadsafe(tsk.cancel)
            except Exception:
                pass

    def _cand_turn_provenance_ok(
        self, cand: Any, target_turn_seq: int, *, is_d2_override: bool = False
    ) -> bool:
        """CAG safety guard: Authenticate candidate `turn_seq` provenance against `target_turn_seq`
        (strictly enforcing `c_ts == target_turn_seq - 1` for Depth-2 even if mutable `branch_type` was altered!)."""
        c_ts = _strict_int(getattr(cand, "turn_seq", None))
        if c_ts is None or c_ts <= 0 or c_ts > target_turn_seq:
            return False
        raw_bt = getattr(cand, "branch_type", "")
        c_bt = raw_bt if (type(raw_bt) is str) else ""
        # CAG safety guard: Promoted `depth2_chained` entries originate at parent turn `T` and target STRICTLY `T+1`!
        if is_d2_override or (c_bt in _DEPTH2_BRANCH_TYPES):
            return c_ts == (target_turn_seq - 1)
        if c_bt in _DEEP_SUBGOAL_BRANCH_TYPES and self.config.dual_speed_enabled:
            max_age = max(0, int(self.config.deep_max_turn_age))
            return (target_turn_seq - c_ts) <= (1 + max_age)
        return c_ts in (target_turn_seq - 1, target_turn_seq)

    def _retire_if_empty_locked(self, d2_gen: int) -> None:
        """CAG safety: Centralized empty-wave retirement advancing per-turn `_d2_terminal_watermark` when retiring
        a committed parent (blocks same-turn resurrection without ever blocking strictly newer turns!)."""
        if (
            self._d2_gen == d2_gen
            and not self._d2_inflight_stops
            and not self._d2_inflight_futures
            and not self._d2_inflight_tasks
            and not self._d2_quarantine
            and self._d2_active_parent is not None
        ):
            if self._d2_active_parent.parent_committed:
                p_wm = (
                    int(self._d2_active_parent.expected_parent_hard_epoch),
                    int(self._d2_active_parent.expected_parent_turn_seq),
                )
                self._d2_terminal_watermark = max(self._d2_terminal_watermark, p_wm)
            self._d2_active_parent = None
            self._d2_gen += 1

    def _mark_d2_slot_failed_locked(self, req_id: str, d2_gen: int) -> None:
        # CAG safety guard & safety guard & safety guard: Count failure ONLY if still owned, then retire if empty!
        if self._d2_gen == d2_gen and req_id in self._d2_inflight_stops:
            self._d2_inflight_stops.pop(req_id, None)
            self._d2_inflight_futures.pop(req_id, None)
            self._d2_inflight_tasks.pop(req_id, None)
            self._d2_inflight_spawn_ts.pop(req_id, None)
            self._d2_failed += 1
            self._retire_if_empty_locked(d2_gen)

    def depth2_quarantine_size(self, parent_req_id: Optional[str] = None) -> int:
        with self._d2_lock:
            if parent_req_id is not None:
                return len(self._d2_quarantine.get(str(parent_req_id), ()))
            return sum(len(v) for v in self._d2_quarantine.values())

    def drop_depth2(
        self,
        reason: str = "parent_epoch_or_turn",
        *,
        expected_gen: Optional[int] = None,
        expected_rev: Optional[int] = None,
        require_uncommitted: bool = False,
        bump_cancel_ver: bool = True,
    ) -> int:
        """O(1) `replace_from` drop: bump `_d2_cancel_ver` & terminally fence the authenticated live turn (for external
        invalidations), advance `_d2_gen`, clear quarantined Depth-2 records, and cancel futures."""
        # CAG safety guard: Zero-overhead default-OFF early return (ZERO lock acquisitions or state mutations when OFF!)
        if not self.config.depth2_chain_enabled:
            return 0
        futs_to_cancel: List[concurrent.futures.Future[Any]] = []
        tasks_to_cancel: List[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []
        pool_evicted: List[_PoolEntry] = []
        dropped_n = 0

        def _drop_under_d2_lock(live_drop_wm: Optional[Tuple[int, int]], *, drain_pool_locked: bool = False) -> int:
            nonlocal futs_to_cancel, tasks_to_cancel, pool_evicted
            if expected_gen is not None and self._d2_gen != expected_gen:
                return 0
            # CAG safety guard & guard: Scope stale rejections to exact `parent_rev` and `require_uncommitted`!
            if (
                expected_rev is not None
                and self._d2_active_parent is not None
                and self._d2_active_parent.parent_rev != expected_rev
            ):
                return 0
            if require_uncommitted and self._d2_active_parent is not None and self._d2_active_parent.parent_committed:
                return 0
            # CAG safety guard: External invalidations (`bump_cancel_ver=True`) advance `_d2_cancel_ver`,
            # terminally fence the authenticated live `(hard_epoch, turn_seq)`, AND atomically drain any
            # already-promoted `depth2_chained` entries `<= live_drop_wm` from `self.pool` (preserving non-Depth-2
            # pool entries for partial move / mid-preempt recovery!).
            if bump_cancel_ver:
                self._d2_cancel_ver += 1
                if live_drop_wm is not None:
                    self._d2_terminal_watermark = max(self._d2_terminal_watermark, live_drop_wm)
            if drain_pool_locked:
                purge_wm = (live_drop_wm[0], live_drop_wm[1] + 1) if live_drop_wm is not None else None
                self._purge_promoted_ids_locked(max_wm=purge_wm)
                pool_evicted = self.pool.drain_depth2_locked(max_wm=live_drop_wm)
            # CAG safety guard & safety guard: Count actual slot IDs only (never synthesize a fake drop after all slots failed!)
            distinct_ids: Set[str] = (
                {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                | set(self._d2_inflight_futures.keys())
                | set(self._d2_inflight_tasks.keys())
                | set(self._d2_inflight_stops.keys())
            )
            had_parent = self._d2_active_parent is not None
            had_committed_wm: Optional[Tuple[int, int]] = (
                (
                    int(self._d2_active_parent.expected_parent_hard_epoch),
                    int(self._d2_active_parent.expected_parent_turn_seq),
                )
                if (self._d2_active_parent is not None and self._d2_active_parent.parent_committed)
                else None
            )
            if not distinct_ids and not had_parent:
                if pool_evicted:
                    self._record_d2_drop_locked(reason, len(pool_evicted))
                return len(pool_evicted)
            self._d2_gen += 1
            if had_committed_wm is not None:
                self._d2_terminal_watermark = max(self._d2_terminal_watermark, had_committed_wm)
            self._d2_active_parent = None
            self._d2_quarantine.clear()
            for ev in self._d2_inflight_stops.values():
                try:
                    ev.set()
                except Exception:
                    pass
            self._d2_inflight_stops.clear()
            self._d2_inflight_spawn_ts.clear()
            futs_to_cancel = list(self._d2_inflight_futures.values())
            self._d2_inflight_futures.clear()
            tasks_to_cancel = list(self._d2_inflight_tasks.values())
            self._d2_inflight_tasks.clear()
            n_drop = len(distinct_ids) + len(pool_evicted)
            if n_drop > 0:
                self._record_d2_drop_locked(reason, n_drop)
            return n_drop

        if bump_cancel_ver:
            # Strict 1-way DAG `_state_lock -> pool._lock -> _d2_lock` to atomically authenticate live turn,
            # fence external invalidation, AND evict any already-promoted `depth2_chained` entries from pool!
            with self.scheduler._state_lock:
                live_s = self.scheduler._live_snap
                live_wm = (
                    (int(live_s.hard_epoch), int(live_s.turn_seq))
                    if (live_s is not None and int(live_s.turn_seq) > 0)
                    else None
                )
                with self.pool._lock:
                    with self._d2_lock:
                        dropped_n = _drop_under_d2_lock(live_wm, drain_pool_locked=True)
        else:
            with self._d2_lock:
                dropped_n = _drop_under_d2_lock(None, drain_pool_locked=False)
        for ev_p in pool_evicted:
            self.pool._record_evict(ev_p, reason)
        self._cancel_d2_handles(futs_to_cancel, tasks_to_cancel)
        return dropped_n

    def _retire_d2_wave_for_committed_turn(
        self,
        *,
        hard_epoch: int,
        turn_seq: int,
        expected_cancel_ver: int,
        reason: str = "parent_not_committed",
        replacing_req_id: Optional[str] = None,
        replacing_code: Optional[str] = None,
        replacing_committed_seq: Optional[int] = None,
    ) -> int:
        """CAG safety guard: Authenticate `(hard_epoch, turn_seq, committed_seq)` under
        strict 1-way DAG (`scheduler._state_lock -> pool._lock -> _d2_lock`), advance `_d2_terminal_watermark` +
        `_d2_gen`, evict any promoted `depth2_chained` entries `<= wm` from `self.pool`, and revoke same-turn parent!"""
        futs_to_cancel: List[concurrent.futures.Future[Any]] = []
        tasks_to_cancel: List[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []
        pool_evicted: List[_PoolEntry] = []
        dropped_n = 0
        rep_pair: Optional[Tuple[str, str]] = (
            (str(replacing_req_id), str(replacing_code or "").strip())
            if replacing_req_id is not None
            else None
        )
        rep_cseq = _strict_int(replacing_committed_seq) if replacing_committed_seq is not None else None
        if replacing_committed_seq is not None and rep_cseq is None:
            return 0
        with self.scheduler._state_lock:
            if (
                self.scheduler._closed
                or self.scheduler._context_invalidated
                or self.scheduler._live_snap is None
                or self.scheduler._live_snap.hard_epoch != hard_epoch
                or self.scheduler._live_snap.turn_seq != turn_seq
                or (rep_cseq is not None and int(self.scheduler._live_snap.committed_seq) != rep_cseq)
            ):
                return 0
            live_cseq_ret = int(self.scheduler._live_snap.committed_seq)
            with self.pool._lock:
                with self._d2_lock:
                    if self._d2_closed or self._d2_cancel_ver != expected_cancel_ver:
                        return 0
                    wm = (hard_epoch, turn_seq)
                    prev_exec_rec = self._d2_executed_parent_by_turn.get(wm)
                    # CAG safety guard: Require exact matching `(req_id, code, committed_seq)` reservation!
                    rep_triple: Optional[Tuple[str, str, int]] = (
                        (rep_pair[0], rep_pair[1], rep_cseq if rep_cseq is not None else live_cseq_ret)
                        if rep_pair is not None
                        else None
                    )
                    if rep_triple is not None and prev_exec_rec != rep_triple:
                        return 0
                    same_turn_conflict = (rep_triple is None) and (
                        wm == self._d2_committed_watermark or prev_exec_rec is not None
                    )
                    same_parent_ineligible = (
                        rep_triple is not None
                        and prev_exec_rec == rep_triple
                        and wm > self._d2_committed_watermark
                        and wm > self._d2_terminal_watermark
                    )
                    # CAG safety guard: Keep `_d2_revoked_commits` STRICTLY for completed authoritative revocations
                    # (which bump `_d2_cancel_ver` and cancel `(H, T+1)` descendants!). Record retired ineligible
                    # parent identities separately in `_d2_ineligible_retired` so replaying the SAME ineligible parent
                    # is idempotent WITHOUT suppressing a subsequent authoritative revocation for `(H, T)`!
                    def _mark_ineligible_retired_locked() -> None:
                        if rep_triple is not None:
                            ik = (wm[0], wm[1], rep_triple[0], rep_triple[1], rep_triple[2])
                            if ik not in self._d2_ineligible_retired:
                                self._d2_ineligible_retired_q.append(ik)
                                self._d2_ineligible_retired.add(ik)
                                while len(self._d2_ineligible_retired_q) > 512:
                                    old_ik = self._d2_ineligible_retired_q.popleft()
                                    self._d2_ineligible_retired.discard(old_ik)

                    if same_turn_conflict or same_parent_ineligible:
                        self._record_d2_executed_parent_locked(wm, "", "", -1)
                        _mark_ineligible_retired_locked()
                        self._d2_terminal_watermark = max(self._d2_terminal_watermark, wm)
                        self._purge_promoted_ids_locked(
                            max_wm=(wm[0], wm[1] + 1),
                            retain_for_revocation=bool(same_parent_ineligible),
                        )
                        pool_evicted = self.pool.drain_depth2_locked(max_wm=wm)
                    elif wm <= self._d2_terminal_watermark or wm <= self._d2_committed_watermark:
                        return 0
                    keep_cur_parent = False
                    cur_p = self._d2_active_parent
                    if cur_p is not None:
                        cur_wm = (cur_p.expected_parent_hard_epoch, cur_p.expected_parent_turn_seq)
                        if cur_wm > wm:
                            self._d2_terminal_watermark = max(self._d2_terminal_watermark, wm)
                            self._record_d2_executed_parent_locked(wm, "", "", -1)
                            _mark_ineligible_retired_locked()
                            keep_cur_parent = True
                        elif (not same_turn_conflict) and cur_p.parent_committed and cur_wm == wm:
                            keep_cur_parent = True
                    if keep_cur_parent:
                        if pool_evicted:
                            self._record_d2_drop_locked(reason, len(pool_evicted))
                        dropped_n = len(pool_evicted)
                    else:
                        self._d2_terminal_watermark = max(self._d2_terminal_watermark, wm)
                        self._record_d2_executed_parent_locked(wm, "", "", -1)
                        _mark_ineligible_retired_locked()
                        if not pool_evicted:
                            self._purge_promoted_ids_locked(
                                max_wm=(wm[0], wm[1] + 1),
                                retain_for_revocation=bool(same_parent_ineligible),
                            )
                            pool_evicted = self.pool.drain_depth2_locked(max_wm=wm)
                        distinct_ids: Set[str] = (
                            {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                            | set(self._d2_inflight_futures.keys())
                            | set(self._d2_inflight_tasks.keys())
                            | set(self._d2_inflight_stops.keys())
                        )
                        if cur_p is None and not distinct_ids:
                            if pool_evicted:
                                self._record_d2_drop_locked(reason, len(pool_evicted))
                            dropped_n = len(pool_evicted)
                        else:
                            self._d2_gen += 1
                            self._d2_active_parent = None
                            self._d2_quarantine.clear()
                            for ev in self._d2_inflight_stops.values():
                                try:
                                    ev.set()
                                except Exception:
                                    pass
                            self._d2_inflight_stops.clear()
                            self._d2_inflight_spawn_ts.clear()
                            futs_to_cancel = list(self._d2_inflight_futures.values())
                            self._d2_inflight_futures.clear()
                            tasks_to_cancel = list(self._d2_inflight_tasks.values())
                            self._d2_inflight_tasks.clear()
                            dropped_n = len(distinct_ids) + len(pool_evicted)
                            if dropped_n > 0:
                                self._record_d2_drop_locked(reason, dropped_n)
        for ev_p in pool_evicted:
            self.pool._record_evict(ev_p, reason)
        self._cancel_d2_handles(futs_to_cancel, tasks_to_cancel)
        return dropped_n

    def _is_eligible_depth2_parent(self, cand: Any) -> bool:
        if not (self.enabled and self.config.depth2_chain_enabled):
            return False
        if not isinstance(cand, CAGCandidate):
            return False
        if type(cand.req_id) is not str or not cand.req_id.strip():
            return False
        if type(cand.code) is not str or not cand.code.strip():
            return False
        if cand.kind != "action":
            return False
        if _classify_code_kind(cand.code) != "action":
            return False
        if not cand.actions:
            return False
        if bool(getattr(cand, "has_relative_goto", False)):
            return False
        return True

    def _build_depth2_virtual_snapshot(
        self,
        snap: LiveObsSnapshot,
        parent: _Depth2ParentContext,
        *,
        slot_idx: int,
    ) -> LiveObsSnapshot:
        """Build virtual `planned_end` snapshot appending `C1` + predicted post-`C1` state while preserving `conv_wire` prefix."""
        msgs: List[Dict[str, Any]] = [copy.deepcopy(dict(m)) for m in snap.conv_wire]
        tool_name = _extract_primary_tool_name(snap.tools)

        # CAG safety guard: Inspect trailing assistant/tool group (handling fully resolved, partially
        # resolved multi-call tails, and per-call code matching without replaying completed cells!).
        def _tc_code(tc_obj: Mapping[str, Any]) -> str:
            return str(_extract_code_from_tool_call(tc_obj) or "").strip()

        def _inspect_tail_assistant(
            seq: Sequence[Mapping[str, Any]],
        ) -> Tuple[Optional[Mapping[str, Any]], List[Mapping[str, Any]], List[Mapping[str, Any]], Dict[str, int]]:
            resolved_ids: Set[str] = set()
            tool_idx_by_id: Dict[str, int] = {}
            idx_m = len(seq) - 1
            while idx_m >= 0:
                role_m = str(seq[idx_m].get("role") or "").strip().lower()
                if role_m == "tool":
                    tid = str(seq[idx_m].get("tool_call_id") or "")
                    if tid:
                        resolved_ids.add(tid)
                        tool_idx_by_id.setdefault(tid, idx_m)
                    idx_m -= 1
                    continue
                if role_m == "assistant":
                    tcs_m = seq[idx_m].get("tool_calls")
                    if isinstance(tcs_m, list) and tcs_m:
                        pend_m: List[Mapping[str, Any]] = []
                        res_m: List[Mapping[str, Any]] = []
                        for tc in tcs_m:
                            if not isinstance(tc, Mapping):
                                continue
                            if str(tc.get("id") or "") in resolved_ids:
                                res_m.append(tc)
                            else:
                                pend_m.append(tc)
                        return seq[idx_m], pend_m, res_m, tool_idx_by_id
                break
            return None, [], [], {}

        is_preceding_turn_snap = int(snap.turn_seq) < int(parent.expected_parent_turn_seq)

        # CAG safety: For preceding-turn snapshots (`snap.turn_seq < expected_parent_turn_seq`), ALWAYS resolve
        # any pending preceding-turn calls independently of `raw_cur` so a preceding-turn call is NEVER mistaken for
        # the target parent! Only synthesize `cag_d2_cur` when uncommitted, `raw_cur` is non-empty, and not yet represented.
        if is_preceding_turn_snap and msgs:
            raw_cur = str(snap.active_code or "").strip()
            _asst_c, pend_c, res_c, _tidx_c = _inspect_tail_assistant(msgs)
            cur_nom_content = (
                f"Hypothetical nominal completion of current cell: "
                f"{snap.active_summary or _extract_code_summary(raw_cur)}."
                if raw_cur
                else "Completed."
            )
            cur_represented = bool(raw_cur) and any(_tc_code(tc) == raw_cur for tc in res_c)
            if pend_c:
                for idx_tc, tc_cur in enumerate(pend_c):
                    tc_id = str(tc_cur.get("id") or f"cag_d2_cur_{idx_tc}")
                    if raw_cur and _tc_code(tc_cur) == raw_cur:
                        cur_represented = True
                        msgs.append({"role": "tool", "tool_call_id": tc_id, "content": cur_nom_content})
                    else:
                        msgs.append({"role": "tool", "tool_call_id": tc_id, "content": "Completed."})
            if (not parent.parent_committed) and raw_cur and (not cur_represented):
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "cag_d2_cur",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps({"code": raw_cur}, ensure_ascii=False),
                                },
                            }
                        ],
                    }
                )
                msgs.append({"role": "tool", "tool_call_id": "cag_d2_cur", "content": cur_nom_content})

        # CAG safety: Attach `[DEPTH-2 PLANNED_END]` matching individual pending tool calls, resolving any
        # unrelated pending calls cleanly, and preserving planned-end guidance without replaying an already-resolved
        # target-turn `p_code`!
        p_code = parent.parent_code.strip()
        if p_code and msgs:
            p_steps, n_p_steps = _format_active_steps_summary(
                parent.parent_actions,
                parent.parent_expected_holding,
                parent.parent_expected_arms_holding,
            )
            p_tcp_txt = ""
            if parent.parent_expected_arms_tcp:
                bits = [
                    f"{k}=({v[0]:.3f},{v[1]:.3f},{v[2]:.3f})"
                    for k, v in sorted(parent.parent_expected_arms_tcp.items())
                ]
                p_tcp_txt = " | Predicted arms TCP: " + ", ".join(bits)
            elif parent.parent_expected_tcp is not None:
                pt = parent.parent_expected_tcp
                p_tcp_txt = f" | Predicted TCP: ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})"
            p_hold_txt = ""
            if parent.parent_expected_holding is not None:
                p_hold_txt = f" | Predicted holding: {parent.parent_expected_holding}"
            elif parent.parent_holding_at_trigger is not None:
                p_hold_txt = f" | Predicted holding: {parent.parent_holding_at_trigger}"
            planned_end_content = (
                f"[DEPTH-2 PLANNED_END | parent={parent.parent_req_id} | epoch={parent.expected_parent_hard_epoch}] "
                f"Assume the queued next cell ({n_p_steps} step(s): {p_steps or _extract_code_summary(p_code)}) "
                f"completes cleanly{p_tcp_txt}{p_hold_txt}. "
                f"Do NOT repeat ANY step above and do NOT call find/measure/to_world/to_pixel/look/state/finish. "
                f"Emit ONLY the NEXT distinct physical motion step after this queued cell completes."
            )
            _asst_p, pend_p, res_p, tidx_p = _inspect_tail_assistant(msgs)
            matched_pend = False
            if pend_p:
                for idx_p, tc_p in enumerate(pend_p):
                    orig_id = str(tc_p.get("id") or f"cag_d2_p_{slot_idx}_{idx_p}")
                    # CAG safety guard: Only reuse existing pending parent call on target-turn snapshots!
                    if (not is_preceding_turn_snap) and _tc_code(tc_p) == p_code:
                        matched_pend = True
                        msgs.append({"role": "tool", "tool_call_id": orig_id, "content": planned_end_content})
                    else:
                        msgs.append({"role": "tool", "tool_call_id": orig_id, "content": "Completed."})
            if not matched_pend:
                # Check if target-turn trailing group ALREADY resolved `p_code` -> attach planned-end guidance
                # directly to that copied tool result without replaying `assistant(p_code)`!
                resolved_target_tid: Optional[str] = None
                if not is_preceding_turn_snap:
                    for tc_r in reversed(res_p):
                        if _tc_code(tc_r) == p_code:
                            resolved_target_tid = str(tc_r.get("id") or "")
                            break
                if resolved_target_tid and resolved_target_tid in tidx_p:
                    t_pos = tidx_p[resolved_target_tid]
                    old_raw = msgs[t_pos].get("content")
                    if isinstance(old_raw, list):
                        msgs[t_pos]["content"] = list(old_raw) + [{"type": "text", "text": planned_end_content}]
                    elif old_raw is None or isinstance(old_raw, str):
                        old_c = old_raw or ""
                        msgs[t_pos]["content"] = (old_c + "\n" + planned_end_content) if old_c else planned_end_content
                    else:
                        msgs.append({"role": "user", "content": planned_end_content})
                else:
                    msgs.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"cag_d2_p_{slot_idx}",
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": json.dumps({"code": p_code}, ensure_ascii=False),
                                    },
                                }
                            ],
                        }
                    )
                    msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": f"cag_d2_p_{slot_idx}",
                            "content": planned_end_content,
                        }
                    )

        pred_arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
        if snap.arms_tcp or parent.parent_expected_arms_tcp:
            pred_arms_tcp = dict(snap.arms_tcp or {})
            if parent.parent_expected_arms_tcp:
                pred_arms_tcp.update(parent.parent_expected_arms_tcp)
        pred_arms_hold: Optional[Dict[str, Optional[bool]]] = None
        if parent.parent_expected_arms_holding is not None:
            pred_arms_hold = dict(snap.arms_holding or {})
            pred_arms_hold.update(parent.parent_expected_arms_holding)
        elif snap.arms_holding is not None:
            pred_arms_hold = dict(snap.arms_holding)

        return LiveObsSnapshot(
            obs_epoch=snap.obs_epoch,
            hard_epoch=parent.expected_parent_hard_epoch,
            turn_seq=parent.expected_parent_turn_seq,
            motion_seq=snap.motion_seq,
            committed_seq=snap.committed_seq,
            obs_ts=snap.obs_ts,
            rgb_ts=snap.rgb_ts,
            primary_rgb_ts=snap.primary_rgb_ts,
            wrist_rgb_ts=snap.wrist_rgb_ts,
            left_wrist_rgb_ts=snap.left_wrist_rgb_ts,
            primary_rgb=snap.primary_rgb,
            wrist_rgb=snap.wrist_rgb,
            left_wrist_rgb=snap.left_wrist_rgb,
            projectors=snap.projectors,
            tcp_xyz=(parent.parent_expected_tcp if parent.parent_expected_tcp is not None else snap.tcp_xyz),
            arms_tcp=pred_arms_tcp,
            holding=(
                parent.parent_expected_holding
                if parent.parent_expected_holding is not None
                else snap.holding
            ),
            arms_holding=pred_arms_hold,
            active_summary="",
            active_code="",
            active_actions=(),
            conv_wire=tuple(msgs),
            tools=snap.tools,
            task_description=snap.task_description,
            is_in_motion=snap.is_in_motion,
            progress_ledger=snap.progress_ledger,
        )

    def _can_reuse_uncommitted_d2_parent(
        self,
        cur_p: _Depth2ParentContext,
        snap: LiveObsSnapshot,
        cur_soft_ep: int,
        new_pred_hold: Optional[bool],
        new_pred_arms_hold: Optional[Dict[str, bool]],
        *,
        canon_actions: Tuple[Dict[str, Any], ...],
        pred_tcp: Optional[Tuple[float, float, float]],
        pred_arms_tcp_targeted: Optional[Mapping[str, Tuple[float, float, float]]],
        targeted_arms_fs: frozenset[str],
        parent_committed: bool = False,
        expired_futs_out: Optional[List[concurrent.futures.Future[Any]]] = None,
        expired_tasks_out: Optional[List[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]]] = None,
    ) -> bool:
        """CAG safety: Verify wave has viable work (atomically pruning expired quarantine AND expired in-flight
        slots) AND matches canonical planned motion, holding predictions, topology, and ALL untargeted/gripper-only
        baselines before reuse!"""
        # CAG safety guard: Prune TTL-expired quarantine records BEFORE checking viability so expired records
        # never suppress regeneration!
        now_reuse = time.monotonic()
        max_ttl = float(self.config.depth2_max_ttl_s)
        eff_done_ttl = min(float(self.config.ttl_s), max_ttl)
        q_list = self._d2_quarantine.get(cur_p.parent_req_id)
        if q_list:
            exp_n = 0
            for q_rec in q_list:
                qc = q_rec.cand
                if not (
                    math.isfinite(qc.done_ts)
                    and 0.0 < qc.done_ts <= now_reuse
                    and (now_reuse - qc.done_ts) <= eff_done_ttl
                    and math.isfinite(qc.spawn_ts)
                    and 0.0 < qc.spawn_ts <= now_reuse
                    and (now_reuse - qc.spawn_ts) <= max_ttl
                ):
                    exp_n += 1
            if exp_n > 0:
                # CAG safety guard: Strict all-or-nothing wave abort — if ANY quarantined sibling expired,
                # cancel ALL remaining in-flight slots of this wave too so `_retire_if_empty_locked` always retires
                # the wave cleanly (zero partial committed-wave promotion!).
                self._record_d2_drop_locked("ttl_expired", len(q_list))
                self._d2_quarantine.pop(cur_p.parent_req_id, None)
                rem_inf_ids = (
                    set(self._d2_inflight_futures.keys())
                    | set(self._d2_inflight_tasks.keys())
                    | set(self._d2_inflight_stops.keys())
                )
                for ev_r in self._d2_inflight_stops.values():
                    try:
                        ev_r.set()
                    except Exception:
                        pass
                self._d2_inflight_stops.clear()
                self._d2_inflight_spawn_ts.clear()
                if expired_futs_out is not None:
                    expired_futs_out.extend(self._d2_inflight_futures.values())
                self._d2_inflight_futures.clear()
                if expired_tasks_out is not None:
                    expired_tasks_out.extend(self._d2_inflight_tasks.values())
                self._d2_inflight_tasks.clear()
                if rem_inf_ids:
                    self._record_d2_drop_locked("ttl_expired", len(rem_inf_ids))
                return False
        # CAG safety guard: Atomically prune TTL-expired in-flight reservations from ALL tracking dicts,
        # signal their stop events, and collect futures & tasks for post-lock cancellation so empty committed waves retire cleanly!
        inflight_ids = list(
            set(self._d2_inflight_futures.keys())
            | set(self._d2_inflight_tasks.keys())
            | set(self._d2_inflight_stops.keys())
        )
        exp_inf_n = 0
        for rid in inflight_ids:
            ts_s = float(self._d2_inflight_spawn_ts.get(rid, cur_p.created_ts))
            if not (math.isfinite(ts_s) and 0.0 < ts_s <= now_reuse and (now_reuse - ts_s) <= max_ttl):
                ev_exp = self._d2_inflight_stops.pop(rid, None)
                if ev_exp is not None:
                    try:
                        ev_exp.set()
                    except Exception:
                        pass
                fut_exp = self._d2_inflight_futures.pop(rid, None)
                if fut_exp is not None and expired_futs_out is not None:
                    expired_futs_out.append(fut_exp)
                tsk_exp = self._d2_inflight_tasks.pop(rid, None)
                if tsk_exp is not None and expired_tasks_out is not None:
                    expired_tasks_out.append(tsk_exp)
                self._d2_inflight_spawn_ts.pop(rid, None)
                exp_inf_n += 1
        if exp_inf_n > 0:
            self._record_d2_drop_locked("ttl_expired", exp_inf_n)
            # CAG safety guard: Abort any remaining quarantined or in-flight siblings of the expired wave!
            rem_q = self._d2_quarantine.pop(cur_p.parent_req_id, None)
            if rem_q:
                self._record_d2_drop_locked("ttl_expired", len(rem_q))
            rem_inf_ids2 = (
                set(self._d2_inflight_futures.keys())
                | set(self._d2_inflight_tasks.keys())
                | set(self._d2_inflight_stops.keys())
            )
            for ev_r2 in self._d2_inflight_stops.values():
                try:
                    ev_r2.set()
                except Exception:
                    pass
            self._d2_inflight_stops.clear()
            self._d2_inflight_spawn_ts.clear()
            if expired_futs_out is not None:
                expired_futs_out.extend(self._d2_inflight_futures.values())
            self._d2_inflight_futures.clear()
            if expired_tasks_out is not None:
                expired_tasks_out.extend(self._d2_inflight_tasks.values())
            self._d2_inflight_tasks.clear()
            if rem_inf_ids2:
                self._record_d2_drop_locked("ttl_expired", len(rem_inf_ids2))
            return False
        has_viable_work = bool(
            self._d2_quarantine.get(cur_p.parent_req_id)
            or self._d2_inflight_futures
            or self._d2_inflight_tasks
            or self._d2_inflight_stops
        )
        if not has_viable_work:
            return False
        if cur_p.expected_parent_soft_epoch != cur_soft_ep:
            return False
        # CAG safety guard: Validate committed_seq provenance across speculative registration & commit upgrade so an
        # intervening commit changing conversation context can NEVER upgrade/reuse stale speculative work!
        snap_ts_r = int(snap.turn_seq)
        snap_cseq_r = int(snap.committed_seq)
        if cur_p.parent_committed:
            if cur_p.expected_parent_committed_seq != snap_cseq_r:
                return False
        elif parent_committed:
            if not (
                (cur_p.trigger_turn_seq == (snap_ts_r - 1) and snap_cseq_r == (cur_p.trigger_committed_seq + 1))
                or (cur_p.trigger_turn_seq == snap_ts_r and snap_cseq_r == cur_p.trigger_committed_seq)
            ):
                return False
        else:
            if cur_p.trigger_turn_seq != snap_ts_r or cur_p.trigger_committed_seq != snap_cseq_r:
                return False
        # CAG safety guard: Exact canonical motion-plan & target-endpoint equality!
        if cur_p.parent_actions != canon_actions:
            return False
        if cur_p.parent_expected_tcp != pred_tcp:
            return False
        if cur_p.parent_targeted_arms != targeted_arms_fs:
            return False
        if targeted_arms_fs:
            if not cur_p.parent_expected_arms_tcp or not pred_arms_tcp_targeted:
                return False
            for ak in targeted_arms_fs:
                if cur_p.parent_expected_arms_tcp.get(ak) != pred_arms_tcp_targeted.get(ak):
                    return False
        if cur_p.parent_holding_at_trigger != snap.holding:
            return False
        if (cur_p.parent_arms_holding_at_trigger or None) != (snap.arms_holding or None):
            return False
        if cur_p.parent_expected_holding != new_pred_hold:
            return False
        if (cur_p.parent_expected_arms_holding or None) != (new_pred_arms_hold or None):
            return False
        tol_m = min(0.015, float(self.config.depth2_max_drift_m) * 0.25)
        # CAG safety guard: Validate arm topology AND every untargeted arm (not just gripper-only parents!)
        if cur_p.parent_arms_tcp_at_trigger:
            if not snap.arms_tcp or set(snap.arms_tcp.keys()) != set(cur_p.parent_arms_tcp_at_trigger.keys()):
                return False
            for ak, base_pt in cur_p.parent_arms_tcp_at_trigger.items():
                if ak in cur_p.parent_targeted_arms:
                    continue
                d = _d2_xyz_dist(snap.arms_tcp.get(ak), base_pt)
                if d is None or d > tol_m:
                    return False
        elif snap.arms_tcp:
            # Arm topology changed unexpectedly from single-arm to multi-arm -> regenerate!
            return False
        # Gripper-only single-arm parent (no planned goto target): require scalar TCP stayed within tight tolerance!
        if cur_p.parent_expected_tcp is None and not cur_p.parent_expected_arms_tcp:
            if cur_p.parent_tcp_at_trigger is None:
                return False
            d = _d2_xyz_dist(snap.tcp_xyz, cur_p.parent_tcp_at_trigger)
            if d is None or d > tol_m:
                return False
        return True

    def trigger_depth2_for_parent(
        self,
        parent_cand: CAGCandidate,
        *,
        parent_committed: bool,
        expected_hard_epoch: int,
        expected_turn_seq: int,
        expected_pre_s1_gen: Optional[int] = None,
        pre_s1_stop_event: Optional[threading.Event] = None,
        parent_min_motion_seq: Optional[int] = None,
        expected_cancel_ver: Optional[int] = None,
        supersede_reason: str = "superseded_parent",
        expected_committed_seq: Optional[int] = None,
        expected_origin_turn_seq: Optional[int] = None,
        expected_origin_committed_seq: Optional[int] = None,
    ) -> int:
        """Spawn up to `CAG_DEPTH2_SLOTS` (1..2) quarantined Depth-2 (`t+2`) BG S2 requests for `parent_cand` (`t+1`)."""
        # CAG safety: Capture cancellation version as VERY FIRST sync op!
        with self._d2_lock:
            if self._d2_closed:
                return 0
            if expected_cancel_ver is not None:
                exp_cver = _strict_int(expected_cancel_ver)
                if exp_cver is None or self._d2_cancel_ver != exp_cver:
                    return 0
                start_cver = exp_cver
            else:
                start_cver = int(self._d2_cancel_ver)
        he_i = _strict_int(expected_hard_epoch)
        ts_i = _strict_int(expected_turn_seq)
        exp_cseq_i = _strict_int(expected_committed_seq) if expected_committed_seq is not None else None
        exp_orig_ts_i = _strict_int(expected_origin_turn_seq) if expected_origin_turn_seq is not None else None
        exp_orig_cseq_i = _strict_int(expected_origin_committed_seq) if expected_origin_committed_seq is not None else None
        if he_i is None or he_i < 0 or ts_i is None or ts_i <= 0:
            return 0
        if expected_committed_seq is not None and exp_cseq_i is None:
            return 0
        if expected_origin_turn_seq is not None and exp_orig_ts_i is None:
            return 0
        if expected_origin_committed_seq is not None and exp_orig_cseq_i is None:
            return 0
        # guard: Reject cancelled/stale Pre-Arrival S1 worker triggers before touching Depth-2 state!
        if pre_s1_stop_event is not None and pre_s1_stop_event.is_set():
            return 0
        if expected_pre_s1_gen is not None:
            with self._inmotion_lock:
                if self._inmotion_closed or self._pre_s1_gen != expected_pre_s1_gen:
                    return 0
        # CAG safety guard: Separate candidate hard-epoch & turn-seq provenance mismatch (ZERO state mutation —
        # reject stale/foreign candidate cleanly!) from authenticated ineligible-parent retirement!
        cand_he = _strict_int(getattr(parent_cand, "hard_epoch", None))
        if cand_he != he_i or not self._cand_turn_provenance_ok(parent_cand, ts_i):
            return 0
        # CAG safety guard: Snapshot mutable `parent_cand` attributes ONCE into immutable locals before ANY checks,
        # canonical extraction, or registration so concurrent candidate mutation can NEVER split code vs endpoints!
        if not isinstance(parent_cand, CAGCandidate):
            return 0
        raw_p_rid = getattr(parent_cand, "req_id", None)
        raw_p_code = getattr(parent_cand, "code", None)
        raw_p_kind = getattr(parent_cand, "kind", None)
        raw_p_has_rel = bool(getattr(parent_cand, "has_relative_goto", False))
        raw_p_has_acts = bool(getattr(parent_cand, "actions", None))
        pre_parent_req_id = raw_p_rid if (type(raw_p_rid) is str) else ""
        pre_parent_code = raw_p_code if (type(raw_p_code) is str) else ""
        code_chk = pre_parent_code.strip()
        if parent_committed:
            with self._d2_lock:
                prev_exec_pre = self._d2_executed_parent_by_turn.get((he_i, ts_i))
                if (
                    self._d2_closed
                    or not pre_parent_req_id
                    or prev_exec_pre is None
                    or prev_exec_pre[:2] != (pre_parent_req_id, code_chk)
                    or (exp_cseq_i is not None and prev_exec_pre[2] != exp_cseq_i)
                ):
                    return 0
        elig_ok = bool(
            self.enabled
            and self.config.depth2_chain_enabled
            and pre_parent_req_id.strip()
            and code_chk
            and raw_p_kind == "action"
            and _classify_code_kind(pre_parent_code) == "action"
            and raw_p_has_acts
            and (not raw_p_has_rel)
        )
        if not elig_ok:
            if parent_committed:
                self._retire_d2_wave_for_committed_turn(
                    hard_epoch=he_i,
                    turn_seq=ts_i,
                    expected_cancel_ver=start_cver,
                    reason=supersede_reason,
                    replacing_req_id=pre_parent_req_id or None,
                    replacing_code=code_chk,
                    replacing_committed_seq=exp_cseq_i,
                )
            return 0
        # CAG safety guard: Derive canonical actions STRICTLY from single-read `pre_parent_code`!
        canon_actions = tuple(copy.deepcopy(dict(a)) for a in extract_structured_actions(pre_parent_code))
        if (not canon_actions) or _has_relative_goto(canon_actions) or bool(_extract_ast_relative_goto_arms(pre_parent_code)):
            if parent_committed:
                self._retire_d2_wave_for_committed_turn(
                    hard_epoch=he_i,
                    turn_seq=ts_i,
                    expected_cancel_ver=start_cver,
                    reason=supersede_reason,
                    replacing_req_id=pre_parent_req_id,
                    replacing_code=code_chk,
                    replacing_committed_seq=exp_cseq_i,
                )
            return 0

        pred_tcp = _extract_last_goto_xyz(canon_actions)
        pred_arms_tcp_targeted = _extract_last_goto_xyz_by_arm(canon_actions)
        targeted_arms_fs = frozenset(pred_arms_tcp_targeted.keys()) if pred_arms_tcp_targeted else frozenset()
        n_slots = max(1, min(2, int(self.config.depth2_slots)))
        # CAG safety guard: Pre-allocate ALL slot stop events BEFORE entering `_d2_lock`!
        pre_stop_events: List[threading.Event] = [threading.Event() for _ in range(n_slots)]

        futs_to_cancel: List[concurrent.futures.Future[Any]] = []
        tasks_to_cancel: List[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []
        expired_futs_to_cancel: List[concurrent.futures.Future[Any]] = []
        expired_tasks_to_cancel: List[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []
        jobs_to_launch: List[Tuple[str, int, threading.Event, _Depth2ParentContext]] = []
        unlaunched: Dict[str, threading.Event] = {}
        my_gen = 0
        wave_reg_ts = 0.0
        snap: Optional[LiveObsSnapshot] = None
        cur_soft_ep = 0
        reg_installed = False

        # CAG safety: Authenticate scheduler turn for BOTH committed (`live_ts == ts_i`) and speculative
        # (`live_ts in (ts_i - 1, ts_i)`) registrations, retrying up to 3 times on benign snapshot refreshes, and always
        # cancelling any TTL-pruned in-flight futures outside both locks via `finally`!
        def _turn_ok_for(live_ts_v: int, is_comm: bool) -> bool:
            return (live_ts_v == ts_i) if is_comm else (live_ts_v in (ts_i - 1, ts_i))

        try:
            for _reg_attempt in range(3):
                with self.scheduler._state_lock:
                    if self.scheduler._closed or self.scheduler._context_invalidated:
                        return 0
                    snap = self.scheduler._live_snap
                    cur_soft_ep = int(self.scheduler._soft_epoch)
                if (
                    snap is None
                    or snap.hard_epoch != he_i
                    or not _turn_ok_for(int(snap.turn_seq), parent_committed)
                    or (exp_cseq_i is not None and int(snap.committed_seq) != exp_cseq_i)
                    or ((not parent_committed) and exp_orig_ts_i is not None and int(snap.turn_seq) != exp_orig_ts_i)
                    or ((not parent_committed) and exp_orig_cseq_i is not None and int(snap.committed_seq) != exp_orig_cseq_i)
                ):
                    return 0
                if (not snap.conv_wire) or (not snap.tools):
                    if parent_committed:
                        self._retire_d2_wave_for_committed_turn(
                            hard_epoch=he_i,
                            turn_seq=ts_i,
                            expected_cancel_ver=start_cver,
                            reason=supersede_reason,
                            replacing_req_id=pre_parent_req_id,
                            replacing_code=pre_parent_code,
                            replacing_committed_seq=exp_cseq_i,
                        )
                    return 0
                # CAG safety guard: Never let caller lower the motion authentication floor below authoritative `snap.motion_seq`!
                supplied_min_ms = (
                    _strict_int(parent_min_motion_seq) if parent_min_motion_seq is not None else int(snap.motion_seq)
                )
                if supplied_min_ms is None or supplied_min_ms < 0:
                    if parent_committed:
                        self._retire_d2_wave_for_committed_turn(
                            hard_epoch=he_i,
                            turn_seq=ts_i,
                            expected_cancel_ver=start_cver,
                            reason=supersede_reason,
                            replacing_req_id=pre_parent_req_id,
                            replacing_code=pre_parent_code,
                            replacing_committed_seq=exp_cseq_i,
                        )
                    return 0
                raw_min_ms = max(int(snap.motion_seq), supplied_min_ms)

                # CAG safety guard: Reconcile planned arm targets with authenticated `snap.arms_tcp`:
                # - Reject if targeted arms expand beyond `snap.arms_tcp`.
                # - For an unqualified absolute `goto` (`pred_tcp is not None`, `not pred_arms_tcp_targeted`) when
                #   `snap.arms_tcp` has 1 arm, map `pred_tcp` onto that sole arm so promotion validates the moved endpoint;
                #   when `snap.arms_tcp` has >=2 arms, fail closed (ambiguous target arm on multi-arm robot!).
                full_pred_arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
                eff_targeted_arms_fs = targeted_arms_fs
                if snap.arms_tcp:
                    if pred_arms_tcp_targeted and not set(pred_arms_tcp_targeted.keys()).issubset(set(snap.arms_tcp.keys())):
                        if parent_committed:
                            self._retire_d2_wave_for_committed_turn(
                                hard_epoch=he_i,
                                turn_seq=ts_i,
                                expected_cancel_ver=start_cver,
                                reason=supersede_reason,
                                replacing_req_id=pre_parent_req_id,
                                replacing_code=pre_parent_code,
                                replacing_committed_seq=exp_cseq_i,
                            )
                        return 0
                    if (not pred_arms_tcp_targeted) and pred_tcp is not None:
                        if len(snap.arms_tcp) == 1:
                            sole_arm = next(iter(snap.arms_tcp.keys()))
                            full_pred_arms_tcp = {sole_arm: pred_tcp}
                            eff_targeted_arms_fs = frozenset({sole_arm})
                        else:
                            if parent_committed:
                                self._retire_d2_wave_for_committed_turn(
                                    hard_epoch=he_i,
                                    turn_seq=ts_i,
                                    expected_cancel_ver=start_cver,
                                    reason=supersede_reason,
                                    replacing_req_id=pre_parent_req_id,
                                    replacing_code=pre_parent_code,
                                    replacing_committed_seq=exp_cseq_i,
                                )
                            return 0
                    else:
                        full_pred_arms_tcp = dict(snap.arms_tcp)
                        if pred_arms_tcp_targeted:
                            full_pred_arms_tcp.update(pred_arms_tcp_targeted)
                elif pred_arms_tcp_targeted:
                    if parent_committed:
                        self._retire_d2_wave_for_committed_turn(
                            hard_epoch=he_i,
                            turn_seq=ts_i,
                            expected_cancel_ver=start_cver,
                            reason=supersede_reason,
                            replacing_req_id=pre_parent_req_id,
                            replacing_code=pre_parent_code,
                            replacing_committed_seq=exp_cseq_i,
                        )
                    return 0
                pred_hold, pred_arms_hold = _derive_expected_holding(
                    canon_actions,
                    snap.arms_holding,
                    holding_at_spawn=snap.holding,
                    branch_type="depth2_chained",
                    active_code=pre_parent_code,
                    allow_planned_release=bool(self.config.allow_planned_release_handoff),
                    single_arm_topology=bool(self.config.single_arm_topology),
                    allow_depth2=True,
                )

                pre_exp_arms_tcp = dict(full_pred_arms_tcp) if full_pred_arms_tcp else None
                pre_arms_tcp_trig = dict(snap.arms_tcp) if snap.arms_tcp else None
                pre_arms_hold_trig = dict(snap.arms_holding) if snap.arms_holding else None
                pre_exp_arms_hold = dict(pred_arms_hold) if pred_arms_hold else None

                # CAG safety guard: Strict 1-way DAG `_state_lock -> _d2_lock`; accept benign camera-frame
                # refreshes when all semantic snapshot fields (epoch/turn/committed_seq/soft_epoch/holding/TCP/code)
                # match `snap`, and never terminally tombstone on snapshot-refresh contention!
                retry_on_refresh = False
                with self.scheduler._state_lock:
                    live_now = self.scheduler._live_snap
                    if (
                        self.scheduler._closed
                        or self.scheduler._context_invalidated
                        or live_now is None
                        or live_now.hard_epoch != he_i
                        or not _turn_ok_for(int(live_now.turn_seq), parent_committed)
                        or (exp_cseq_i is not None and int(live_now.committed_seq) != exp_cseq_i)
                        or ((not parent_committed) and exp_orig_ts_i is not None and int(live_now.turn_seq) != exp_orig_ts_i)
                        or ((not parent_committed) and exp_orig_cseq_i is not None and int(live_now.committed_seq) != exp_orig_cseq_i)
                    ):
                        return 0
                    benign_refresh_ok = (
                        (live_now is snap)
                        or (
                            int(live_now.committed_seq) == int(snap.committed_seq)
                            and int(live_now.turn_seq) == int(snap.turn_seq)
                            and int(live_now.motion_seq) == int(snap.motion_seq)
                            and live_now.holding == snap.holding
                            and live_now.arms_holding == snap.arms_holding
                            and live_now.tcp_xyz == snap.tcp_xyz
                            and live_now.arms_tcp == snap.arms_tcp
                            and live_now.active_code == snap.active_code
                        )
                    )
                    if (not benign_refresh_ok) or (int(self.scheduler._soft_epoch) != cur_soft_ep):
                        retry_on_refresh = True
                    else:
                        snap = live_now
                        raw_min_ms = max(int(live_now.motion_seq), supplied_min_ms)
                        with self._d2_lock:
                            if self._d2_closed or self._d2_cancel_ver != start_cver:
                                return 0
                            if pre_s1_stop_event is not None and pre_s1_stop_event.is_set():
                                return 0
                            req_wm = (he_i, ts_i)
                            # CAG safety guard: Committed registrations strictly require an exact
                            # matching `(req_id, code, committed_seq)` authenticated reservation from `on_cag_turn_committed`!
                            pre_exec_triple = (pre_parent_req_id, pre_parent_code.strip(), int(live_now.committed_seq))
                            if parent_committed:
                                raw_live_ac_reg = getattr(live_now, "active_code", "")
                                live_ac_reg = raw_live_ac_reg.strip() if (type(raw_live_ac_reg) is str) else ""
                                if (
                                    (not live_ac_reg)
                                    or live_ac_reg != pre_parent_code.strip()
                                    or self._d2_executed_parent_by_turn.get(req_wm) != pre_exec_triple
                                ):
                                    return 0
                                # CAG safety guard: For committed registrations (incl. speculative upgrades), require
                                # `live_now.motion_seq` to still equal the authenticated commit motion floor; if motion
                                # already advanced, retire the unfinished reservation atomically instead of installing
                                # an inflated `parent_min_motion_seq`!
                                res_meta_reg = self._d2_reserved_cver.get(req_wm)
                                eff_auth_mseq = int(res_meta_reg[1]) if res_meta_reg is not None else supplied_min_ms
                                if int(live_now.motion_seq) != supplied_min_ms or int(live_now.motion_seq) != eff_auth_mseq:
                                    if req_wm > self._d2_committed_watermark:
                                        self._d2_reserved_cver.pop(req_wm, None)
                                        self._d2_terminal_watermark = max(self._d2_terminal_watermark, req_wm)
                                        cur_adv = self._d2_active_parent
                                        if (
                                            cur_adv is not None
                                            and (
                                                int(cur_adv.expected_parent_hard_epoch),
                                                int(cur_adv.expected_parent_turn_seq),
                                            )
                                            == req_wm
                                            and not cur_adv.parent_committed
                                        ):
                                            distinct_adv: Set[str] = (
                                                {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                                                | set(self._d2_inflight_futures.keys())
                                                | set(self._d2_inflight_tasks.keys())
                                                | set(self._d2_inflight_stops.keys())
                                            )
                                            self._d2_gen += 1
                                            self._d2_active_parent = None
                                            self._d2_quarantine.clear()
                                            for ev_adv in self._d2_inflight_stops.values():
                                                try:
                                                    ev_adv.set()
                                                except Exception:
                                                    pass
                                            self._d2_inflight_stops.clear()
                                            self._d2_inflight_spawn_ts.clear()
                                            expired_futs_to_cancel.extend(self._d2_inflight_futures.values())
                                            self._d2_inflight_futures.clear()
                                            expired_tasks_to_cancel.extend(self._d2_inflight_tasks.values())
                                            self._d2_inflight_tasks.clear()
                                            if distinct_adv:
                                                self._record_d2_drop_locked(supersede_reason, len(distinct_adv))
                                    return 0
                            # CAG safety guard: Per-turn terminal watermark blocks ALL same/older-turn registrations
                            # after retirement, drop, empty-wave failure, or promotion detachment — WITHOUT blocking newer turns!
                            if req_wm <= self._d2_terminal_watermark:
                                return 0
                            if parent_committed:
                                if req_wm < self._d2_committed_watermark:
                                    return 0
                            else:
                                if req_wm <= self._d2_committed_watermark:
                                    return 0
                            cur_p = self._d2_active_parent
                            # CAG safety: Scope active-parent protection to watermarks!
                            # 1) Never supersede a strictly newer active parent (committed OR uncommitted), and
                            #    terminally fence a rejected committed turn.
                            # 2) Never let an uncommitted speculative registration supersede a same-turn committed parent,
                            #    while allowing strictly newer speculative registrations to supersede an older committed parent!
                            # CAG safety guard: Retire epoch-, soft-epoch-, turn-, or committed_seq-stale active waves
                            # BEFORE applying committed-parent protection so an obsolete committed wave can NEVER block
                            # subsequent speculative registrations!
                            if cur_p is not None and (
                                cur_p.expected_parent_hard_epoch < he_i
                                or (
                                    cur_p.expected_parent_hard_epoch == he_i
                                    and cur_p.expected_parent_soft_epoch != cur_soft_ep
                                )
                                or (
                                    cur_p.parent_committed
                                    and (
                                        cur_p.expected_parent_turn_seq != int(live_now.turn_seq)
                                        or cur_p.expected_parent_committed_seq != int(live_now.committed_seq)
                                    )
                                )
                            ):
                                stale_ep_ids: Set[str] = (
                                    {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                                    | set(self._d2_inflight_futures.keys())
                                    | set(self._d2_inflight_tasks.keys())
                                    | set(self._d2_inflight_stops.keys())
                                )
                                self._d2_gen += 1
                                self._d2_active_parent = None
                                self._d2_quarantine.clear()
                                for ev_se in self._d2_inflight_stops.values():
                                    try:
                                        ev_se.set()
                                    except Exception:
                                        pass
                                self._d2_inflight_stops.clear()
                                self._d2_inflight_spawn_ts.clear()
                                expired_futs_to_cancel.extend(self._d2_inflight_futures.values())
                                self._d2_inflight_futures.clear()
                                expired_tasks_to_cancel.extend(self._d2_inflight_tasks.values())
                                self._d2_inflight_tasks.clear()
                                if stale_ep_ids:
                                    self._record_d2_drop_locked("parent_epoch_or_turn", len(stale_ep_ids))
                                cur_p = None
                            # CAG safety guard: Prune/retire TTL-expired committed waves BEFORE committed-parent
                            # protection so an expired committed wave can never block newer speculative registrations!
                            if cur_p is not None and cur_p.parent_committed:
                                now_pr = time.monotonic()
                                max_ttl_pr = float(self.config.depth2_max_ttl_s)
                                eff_done_ttl_pr = min(float(self.config.ttl_s), max_ttl_pr)
                                q_pr = self._d2_quarantine.get(cur_p.parent_req_id)
                                q_any_exp = False
                                if q_pr:
                                    for qr_p in q_pr:
                                        qc_p = qr_p.cand
                                        if not (
                                            math.isfinite(qc_p.done_ts)
                                            and 0.0 < qc_p.done_ts <= now_pr
                                            and (now_pr - qc_p.done_ts) <= eff_done_ttl_pr
                                            and math.isfinite(qc_p.spawn_ts)
                                            and 0.0 < qc_p.spawn_ts <= now_pr
                                            and (now_pr - qc_p.spawn_ts) <= max_ttl_pr
                                        ):
                                            q_any_exp = True
                                            break
                                if q_any_exp:
                                    rem_pr_ids: Set[str] = (
                                        {r.cand.req_id for r in (q_pr or ())}
                                        | set(self._d2_inflight_futures.keys())
                                        | set(self._d2_inflight_tasks.keys())
                                        | set(self._d2_inflight_stops.keys())
                                    )
                                    self._d2_quarantine.pop(cur_p.parent_req_id, None)
                                    for ev_pr in self._d2_inflight_stops.values():
                                        try:
                                            ev_pr.set()
                                        except Exception:
                                            pass
                                    self._d2_inflight_stops.clear()
                                    self._d2_inflight_spawn_ts.clear()
                                    expired_futs_to_cancel.extend(self._d2_inflight_futures.values())
                                    self._d2_inflight_futures.clear()
                                    expired_tasks_to_cancel.extend(self._d2_inflight_tasks.values())
                                    self._d2_inflight_tasks.clear()
                                    if rem_pr_ids:
                                        self._record_d2_drop_locked("ttl_expired", len(rem_pr_ids))
                                    self._retire_if_empty_locked(cur_p.d2_gen)
                                    cur_p = self._d2_active_parent
                                else:
                                    inf_pr_ids = list(
                                        set(self._d2_inflight_futures.keys())
                                        | set(self._d2_inflight_tasks.keys())
                                        | set(self._d2_inflight_stops.keys())
                                    )
                                    exp_inf_n = 0
                                    for iid_p in inf_pr_ids:
                                        sp_p = self._d2_inflight_spawn_ts.get(iid_p, cur_p.created_ts)
                                        if (
                                            (not math.isfinite(sp_p))
                                            or sp_p <= 0.0
                                            or sp_p > now_pr
                                            or (now_pr - sp_p) > max_ttl_pr
                                        ):
                                            ev_ip = self._d2_inflight_stops.pop(iid_p, None)
                                            if ev_ip is not None:
                                                try:
                                                    ev_ip.set()
                                                except Exception:
                                                    pass
                                            self._d2_inflight_spawn_ts.pop(iid_p, None)
                                            f_ip = self._d2_inflight_futures.pop(iid_p, None)
                                            if f_ip is not None:
                                                expired_futs_to_cancel.append(f_ip)
                                            t_ip = self._d2_inflight_tasks.pop(iid_p, None)
                                            if t_ip is not None:
                                                expired_tasks_to_cancel.append(t_ip)
                                            exp_inf_n += 1
                                    if exp_inf_n > 0:
                                        self._record_d2_drop_locked("ttl_expired", exp_inf_n)
                                    self._retire_if_empty_locked(cur_p.d2_gen)
                                    cur_p = self._d2_active_parent
                            if cur_p is not None:
                                cur_wm_reg = (cur_p.expected_parent_hard_epoch, cur_p.expected_parent_turn_seq)
                                if cur_wm_reg > req_wm:
                                    if parent_committed:
                                        self._d2_terminal_watermark = max(self._d2_terminal_watermark, req_wm)
                                    return 0
                                # CAG safety guard: An uncommitted speculative registration MUST NEVER supersede ANY active
                                # committed parent (regardless of turn) — never destroy committed quarantined work before
                                # the speculative prediction actually commits!
                                if (not parent_committed) and cur_p.parent_committed:
                                    return 0
                            # CAG safety guard: Apply the EXACT same comprehensive plan/holding/topology/baseline reuse predicate
                            # to BOTH committed and uncommitted waves!
                            if (
                                cur_p is not None
                                and cur_p.parent_req_id == pre_parent_req_id
                                and cur_p.parent_code == pre_parent_code
                                and cur_p.expected_parent_hard_epoch == he_i
                                and cur_p.expected_parent_turn_seq == ts_i
                                and cur_p.expected_parent_soft_epoch == cur_soft_ep
                            ):
                                reuse_ok = self._can_reuse_uncommitted_d2_parent(
                                    cur_p,
                                    snap,
                                    cur_soft_ep,
                                    pred_hold,
                                    pred_arms_hold,
                                    canon_actions=canon_actions,
                                    pred_tcp=pred_tcp,
                                    pred_arms_tcp_targeted=full_pred_arms_tcp,
                                    targeted_arms_fs=eff_targeted_arms_fs,
                                    parent_committed=bool(parent_committed),
                                    expired_futs_out=expired_futs_to_cancel,
                                    expired_tasks_out=expired_tasks_to_cancel,
                                )
                                if (not reuse_ok) and cur_p.parent_committed:
                                    # CAG safety guard: Retire an already-committed parent immediately if TTL pruning emptied it!
                                    self._retire_if_empty_locked(cur_p.d2_gen)
                                if parent_committed:
                                    if reuse_ok:
                                        # CAG safety guard: Duplicate same-turn commit on an already-committed parent is strictly
                                        # idempotent (preserve original `parent_min_motion_seq` and `parent_rev`!).
                                        if cur_p.parent_committed:
                                            return 0
                                        self._d2_committed_watermark = max(self._d2_committed_watermark, req_wm)
                                        self._d2_reserved_cver.pop(req_wm, None)
                                        self._record_d2_executed_parent_locked(
                                            req_wm, pre_parent_req_id, pre_parent_code, int(snap.committed_seq)
                                        )
                                        cur_p.parent_committed = True
                                        cur_p.parent_min_motion_seq = eff_auth_mseq
                                        cur_p.parent_commit_tcp = snap.tcp_xyz
                                        cur_p.parent_commit_arms_tcp = pre_arms_tcp_trig
                                        cur_p.expected_parent_committed_seq = int(snap.committed_seq)
                                        cur_p.parent_rev += 1
                                        return 0
                                elif reuse_ok:
                                    return 0
                            # CAG safety guard: Once a committed wave has been installed for `req_wm`, NEVER clobber!
                            if parent_committed and req_wm == self._d2_committed_watermark:
                                if self._d2_executed_parent_by_turn.get(req_wm) != pre_exec_triple:
                                    self._record_d2_executed_parent_locked(req_wm, "", "", -1)
                                    self._d2_terminal_watermark = max(self._d2_terminal_watermark, req_wm)
                                    if cur_p is not None and (
                                        int(cur_p.expected_parent_hard_epoch),
                                        int(cur_p.expected_parent_turn_seq),
                                    ) == req_wm:
                                        distinct_conf: Set[str] = (
                                            {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                                            | set(self._d2_inflight_futures.keys())
                                            | set(self._d2_inflight_tasks.keys())
                                            | set(self._d2_inflight_stops.keys())
                                        )
                                        self._d2_gen += 1
                                        self._d2_active_parent = None
                                        self._d2_quarantine.clear()
                                        for ev in self._d2_inflight_stops.values():
                                            try:
                                                ev.set()
                                            except Exception:
                                                pass
                                        self._d2_inflight_stops.clear()
                                        self._d2_inflight_spawn_ts.clear()
                                        expired_futs_to_cancel.extend(self._d2_inflight_futures.values())
                                        self._d2_inflight_futures.clear()
                                        expired_tasks_to_cancel.extend(self._d2_inflight_tasks.values())
                                        self._d2_inflight_tasks.clear()
                                        if distinct_conf:
                                            self._record_d2_drop_locked(supersede_reason, len(distinct_conf))
                                return 0

                            p_ctx = _Depth2ParentContext(
                                parent_req_id=pre_parent_req_id,
                                parent_code=pre_parent_code,
                                parent_actions=canon_actions,
                                parent_expected_tcp=pred_tcp,
                                parent_expected_arms_tcp=pre_exp_arms_tcp,
                                parent_tcp_at_trigger=snap.tcp_xyz,
                                parent_arms_tcp_at_trigger=pre_arms_tcp_trig,
                                parent_holding_at_trigger=snap.holding,
                                parent_arms_holding_at_trigger=pre_arms_hold_trig,
                                parent_expected_holding=pred_hold,
                                parent_expected_arms_holding=pre_exp_arms_hold,
                                expected_parent_hard_epoch=he_i,
                                expected_parent_turn_seq=ts_i,
                                parent_committed=bool(parent_committed),
                                d2_gen=self._d2_gen + 1,
                                expected_parent_soft_epoch=cur_soft_ep,
                                parent_min_motion_seq=raw_min_ms,
                                parent_rev=0,
                                parent_targeted_arms=eff_targeted_arms_fs,
                                expected_parent_committed_seq=(int(snap.committed_seq) if parent_committed else None),
                                trigger_turn_seq=int(snap.turn_seq),
                                trigger_committed_seq=int(snap.committed_seq),
                            )
                            p_prompt_ctx = _Depth2ParentContext(
                                parent_req_id=pre_parent_req_id,
                                parent_code=pre_parent_code,
                                parent_actions=canon_actions,
                                parent_expected_tcp=pred_tcp,
                                parent_expected_arms_tcp=(dict(pre_exp_arms_tcp) if pre_exp_arms_tcp else None),
                                parent_tcp_at_trigger=snap.tcp_xyz,
                                parent_arms_tcp_at_trigger=(dict(pre_arms_tcp_trig) if pre_arms_tcp_trig else None),
                                parent_holding_at_trigger=snap.holding,
                                parent_arms_holding_at_trigger=(dict(pre_arms_hold_trig) if pre_arms_hold_trig else None),
                                parent_expected_holding=pred_hold,
                                parent_expected_arms_holding=(dict(pre_exp_arms_hold) if pre_exp_arms_hold else None),
                                expected_parent_hard_epoch=he_i,
                                expected_parent_turn_seq=ts_i,
                                parent_committed=bool(parent_committed),
                                d2_gen=self._d2_gen + 1,
                                expected_parent_soft_epoch=cur_soft_ep,
                                parent_min_motion_seq=raw_min_ms,
                                parent_rev=0,
                                parent_targeted_arms=eff_targeted_arms_fs,
                                expected_parent_committed_seq=(int(snap.committed_seq) if parent_committed else None),
                                trigger_turn_seq=int(snap.turn_seq),
                                trigger_committed_seq=int(snap.committed_seq),
                            )
                            new_stops: Dict[str, threading.Event] = {}
                            new_spawn_ts: Dict[str, float] = {}
                            reg_spawn_ts = time.monotonic()
                            wave_reg_ts = reg_spawn_ts
                            seq_base = self._d2_seq
                            for si, stop_ev in enumerate(pre_stop_events):
                                req_id = f"d2-{seq_base + si + 1:04d}-s{si}"
                                new_stops[req_id] = stop_ev
                                new_spawn_ts[req_id] = reg_spawn_ts
                                jobs_to_launch.append((req_id, si, stop_ev, p_prompt_ctx))
                            # CAG safety guard: Pre-build `unlaunched` BEFORE mutating shared engine state (zero post-install alloc!)
                            unlaunched = dict(new_stops)

                            # Commit supersession & atomic new-wave installation in one exception-free dict swap!
                            if (
                                cur_p is not None
                                or self._d2_quarantine
                                or self._d2_inflight_futures
                                or self._d2_inflight_tasks
                                or self._d2_inflight_stops
                            ):
                                if cur_p is not None and cur_p.parent_committed:
                                    # CAG safety guard: Atomically advance terminal watermark when superseding an older committed parent!
                                    self._d2_terminal_watermark = max(
                                        self._d2_terminal_watermark,
                                        (int(cur_p.expected_parent_hard_epoch), int(cur_p.expected_parent_turn_seq)),
                                    )
                                distinct_sup: Set[str] = (
                                    {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                                    | set(self._d2_inflight_futures.keys())
                                    | set(self._d2_inflight_tasks.keys())
                                    | set(self._d2_inflight_stops.keys())
                                )
                                self._d2_quarantine.clear()
                                for ev in self._d2_inflight_stops.values():
                                    try:
                                        ev.set()
                                    except Exception:
                                        pass
                                self._d2_inflight_stops.clear()
                                self._d2_inflight_spawn_ts.clear()
                                futs_to_cancel = list(self._d2_inflight_futures.values())
                                self._d2_inflight_futures.clear()
                                tasks_to_cancel = list(self._d2_inflight_tasks.values())
                                self._d2_inflight_tasks.clear()
                                if distinct_sup:
                                    self._record_d2_drop_locked(supersede_reason, len(distinct_sup))

                            if parent_committed:
                                self._d2_committed_watermark = max(self._d2_committed_watermark, req_wm)
                                self._d2_reserved_cver.pop(req_wm, None)
                                self._record_d2_executed_parent_locked(
                                    req_wm, pre_parent_req_id, pre_parent_code, int(snap.committed_seq)
                                )
                            self._d2_gen += 1
                            my_gen = self._d2_gen
                            self._d2_seq = seq_base + n_slots
                            self._d2_active_parent = p_ctx
                            self._d2_inflight_stops.update(new_stops)
                            self._d2_inflight_spawn_ts.update(new_spawn_ts)
                            self._d2_spawned += n_slots
                            reg_installed = True
                if not retry_on_refresh:
                    break
        finally:
            self._cancel_d2_handles(expired_futs_to_cancel, expired_tasks_to_cancel)

        if not reg_installed or snap is None:
            # CAG safety guard: Never terminally tombstone a valid committed chain solely because rapid benign
            # frame-refresh contention exhausted the 3-attempt registration loop!
            if parent_committed and (not retry_on_refresh):
                self._retire_d2_wave_for_committed_turn(
                    hard_epoch=he_i,
                    turn_seq=ts_i,
                    expected_cancel_ver=start_cver,
                    reason=supersede_reason,
                    replacing_req_id=pre_parent_req_id,
                    replacing_code=pre_parent_code,
                    replacing_committed_seq=exp_cseq_i,
                )
            return 0

        # CAG safety guard: Enter cleanup-protected `try:` immediately with ZERO intervening allocations!
        launched = 0
        try:
            self._cancel_d2_handles(futs_to_cancel, tasks_to_cancel)
            # guard & safety guard & safety guard: Post-registration Pre-S1 staleness check (`bump_cancel_ver=False`!)
            if expected_pre_s1_gen is not None or pre_s1_stop_event is not None:
                pre_s1_stale = bool(pre_s1_stop_event is not None and pre_s1_stop_event.is_set())
                if (not pre_s1_stale) and expected_pre_s1_gen is not None:
                    with self._inmotion_lock:
                        if self._inmotion_closed or self._pre_s1_gen != expected_pre_s1_gen:
                            pre_s1_stale = True
                if pre_s1_stale:
                    self.drop_depth2(
                        "parent_not_committed",
                        expected_gen=my_gen,
                        require_uncommitted=True,
                        bump_cancel_ver=False,
                    )
                    with self._d2_lock:
                        upgraded_to_committed = bool(
                            (not self._d2_closed)
                            and self._d2_gen == my_gen
                            and self._d2_active_parent is not None
                            and self._d2_active_parent.parent_committed
                        )
                    if not upgraded_to_committed:
                        unlaunched.clear()
                        return 0

            # CAG safety guard: Verify scheduler soft/hard epoch, authoritative turn freshness, AND
            # exact committed_seq once committed (reading active parent so speculative upgrades remain supported)!
            with self.scheduler._state_lock:
                with self._d2_lock:
                    ap_post = (
                        self._d2_active_parent
                        if (self._d2_gen == my_gen and self._d2_active_parent is not None)
                        else None
                    )
                    cur_comm_post = bool(parent_committed or (ap_post is not None and ap_post.parent_committed))
                    exp_cseq_post = (
                        ap_post.expected_parent_committed_seq
                        if (ap_post is not None and ap_post.parent_committed)
                        else (int(snap.committed_seq) if parent_committed else None)
                    )
                live_ts_post = int(self.scheduler._live_snap.turn_seq)
                live_cseq_post = int(self.scheduler._live_snap.committed_seq)
                turn_ok_post = (live_ts_post == ts_i) if cur_comm_post else (live_ts_post in (ts_i - 1, ts_i))
                cseq_ok_post = (not cur_comm_post) or (exp_cseq_post is not None and live_cseq_post == exp_cseq_post)
                sched_stale_post = (
                    self.scheduler._closed
                    or self.scheduler._context_invalidated
                    or self.scheduler._live_snap.hard_epoch != he_i
                    or int(self.scheduler._soft_epoch) != cur_soft_ep
                    or (not turn_ok_post)
                    or (not cseq_ok_post)
                )
            if sched_stale_post:
                self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, bump_cancel_ver=False)
                unlaunched.clear()
                return 0

            for req_id, si, stop_ev, p_ctx in jobs_to_launch:
                # CAG safety guard: Preserve authoritative reservation TTL origin (`wave_reg_ts`); abort before
                # submission if reservation has already exceeded `depth2_max_ttl_s`!
                if (time.monotonic() - wave_reg_ts) > float(self.config.depth2_max_ttl_s):
                    stop_ev.set()
                    with self._d2_lock:
                        if self._d2_gen == p_ctx.d2_gen and req_id in self._d2_inflight_stops:
                            self._d2_inflight_stops.pop(req_id, None)
                            self._d2_inflight_futures.pop(req_id, None)
                            self._d2_inflight_spawn_ts.pop(req_id, None)
                            self._record_d2_drop_locked("ttl_expired", 1)
                            self._retire_if_empty_locked(p_ctx.d2_gen)
                    unlaunched.pop(req_id, None)
                    continue
                eff_d2_max_tok = (
                    int(self.config.depth2_max_tokens)
                    if int(getattr(self.config, "depth2_max_tokens", 0) or 0) > 0
                    else int(self.config.bg_max_tokens)
                )
                d2_slot = SlotSpec(
                    slot_id=100 + si,
                    branch_type="depth2_chained",
                    enable_thinking=False,
                    reasoning_effort=None,
                    max_tokens=eff_d2_max_tok,
                    allow_fast_nominal_override=True,
                    allow_perception_relocalize=False,
                    scenario_label="nominal_success",
                    scenario_prompt="Depth-2 speculative continuation after queued action completes cleanly.",
                    temperature=(0.2 if si == 0 else 0.4),
                )
                ep_url, model_name, api_key = self.scheduler._pick_endpoint(d2_slot)
                if not ep_url or not model_name:
                    stop_ev.set()
                    with self._d2_lock:
                        self._mark_d2_slot_failed_locked(req_id, p_ctx.d2_gen)
                    unlaunched.pop(req_id, None)
                    continue

                d2_snap = self._build_depth2_virtual_snapshot(snap, p_ctx, slot_idx=si)
                tool_name = _extract_primary_tool_name(d2_snap.tools)
                allowed_tools = _extract_allowed_tool_names(d2_snap.tools)
                # CAG safety guard: Re-verify ownership, reservation TTL (fresh monotonic clock INSIDE lock!),
                # and full scheduler/turn freshness atomically under `_state_lock -> _d2_lock` right before submission!
                slot_abort_reason: Optional[str] = None
                with self.scheduler._state_lock:
                    with self._d2_lock:
                        still_own_pre = (
                            (not self._d2_closed)
                            and (not stop_ev.is_set())
                            and self._d2_gen == p_ctx.d2_gen
                            and req_id in self._d2_inflight_stops
                            and self._d2_active_parent is not None
                            and self._d2_active_parent.parent_req_id == p_ctx.parent_req_id
                        )
                        if not still_own_pre:
                            slot_abort_reason = "__not_owned__"
                        else:
                            now_pre = time.monotonic()
                            if (now_pre - wave_reg_ts) > float(self.config.depth2_max_ttl_s):
                                self._d2_inflight_stops.pop(req_id, None)
                                self._d2_inflight_futures.pop(req_id, None)
                                self._d2_inflight_spawn_ts.pop(req_id, None)
                                self._record_d2_drop_locked("ttl_expired", 1)
                                self._retire_if_empty_locked(p_ctx.d2_gen)
                                slot_abort_reason = "__dropped__"
                            else:
                                cur_comm_pre = bool(parent_committed or self._d2_active_parent.parent_committed)
                                live_ts_pre = int(self.scheduler._live_snap.turn_seq)
                                live_cseq_pre = int(self.scheduler._live_snap.committed_seq)
                                exp_cseq_pre = (
                                    self._d2_active_parent.expected_parent_committed_seq
                                    if self._d2_active_parent.parent_committed
                                    else (int(snap.committed_seq) if parent_committed else None)
                                )
                                cseq_ok_pre = (not cur_comm_pre) or (
                                    exp_cseq_pre is not None and live_cseq_pre == exp_cseq_pre
                                )
                                if (
                                    self.scheduler._closed
                                    or self.scheduler._context_invalidated
                                    or self.scheduler._live_snap.hard_epoch != he_i
                                    or int(self.scheduler._soft_epoch) != cur_soft_ep
                                    or not _turn_ok_for(live_ts_pre, cur_comm_pre)
                                    or (not cseq_ok_pre)
                                ):
                                    self._d2_inflight_stops.pop(req_id, None)
                                    self._d2_inflight_futures.pop(req_id, None)
                                    self._d2_inflight_spawn_ts.pop(req_id, None)
                                    self._record_d2_drop_locked("parent_epoch_or_turn", 1)
                                    self._retire_if_empty_locked(p_ctx.d2_gen)
                                    slot_abort_reason = "__dropped__"
                if slot_abort_reason is not None:
                    stop_ev.set()
                    unlaunched.pop(req_id, None)
                    continue
                rec = _InFlightRecord(
                    req_id=req_id,
                    slot_id=d2_slot.slot_id,
                    branch_type="depth2_chained",
                    obs_epoch=d2_snap.obs_epoch,
                    hard_epoch=p_ctx.expected_parent_hard_epoch,
                    spawn_ts=wave_reg_ts,
                    turn_seq=p_ctx.expected_parent_turn_seq,
                    soft_epoch=p_ctx.expected_parent_soft_epoch,
                    enable_thinking=False,
                    effort_tier="nothink",
                )

                def _make_d2_coro(
                    for_own_loop: bool,
                    *,
                    _req_id: str = req_id,
                    _stop_ev: threading.Event = stop_ev,
                    _p_ctx: _Depth2ParentContext = p_ctx,
                    _d2_slot: SlotSpec = d2_slot,
                    _d2_snap: LiveObsSnapshot = d2_snap,
                    _rec: _InFlightRecord = rec,
                    _ep_url: str = ep_url,
                    _model_name: str = model_name,
                    _api_key: str = api_key,
                    _tool_name: str = tool_name,
                    _allowed_tools: Tuple[str, ...] = allowed_tools,
                ) -> Any:
                    async def _run_d2() -> None:
                        acquired = False
                        own_client: Optional[httpx.AsyncClient] = None
                        try:
                            if _stop_ev.is_set():
                                return
                            # CAG safety guard: Worker-entry freshness & TTL check BEFORE acquiring admission or HTTP!
                            with self.scheduler._state_lock:
                                with self._d2_lock:
                                    own_entry = (
                                        (not self._d2_closed)
                                        and (not _stop_ev.is_set())
                                        and self._d2_gen == _p_ctx.d2_gen
                                        and _req_id in self._d2_inflight_stops
                                        and self._d2_active_parent is not None
                                        and self._d2_active_parent.parent_req_id == _p_ctx.parent_req_id
                                    )
                                    if not own_entry:
                                        return
                                    cur_comm_e = bool(self._d2_active_parent.parent_committed)
                                    live_ts_e = int(self.scheduler._live_snap.turn_seq)
                                    live_cseq_e = int(self.scheduler._live_snap.committed_seq)
                                    exp_cseq_e = self._d2_active_parent.expected_parent_committed_seq
                                    turn_ok_e = (
                                        (live_ts_e == _p_ctx.expected_parent_turn_seq)
                                        if cur_comm_e
                                        else (live_ts_e in (_p_ctx.expected_parent_turn_seq - 1, _p_ctx.expected_parent_turn_seq))
                                    )
                                    cseq_ok_e = (not cur_comm_e) or (
                                        exp_cseq_e is not None and live_cseq_e == exp_cseq_e
                                    )
                                    sched_ok_e = (
                                        (not self.scheduler._closed)
                                        and (not self.scheduler._context_invalidated)
                                        and self.scheduler._live_snap.hard_epoch == _p_ctx.expected_parent_hard_epoch
                                        and int(self.scheduler._soft_epoch) == _p_ctx.expected_parent_soft_epoch
                                        and turn_ok_e
                                        and cseq_ok_e
                                    )
                                    now_e = time.monotonic()
                                    ttl_ok_e = (
                                        math.isfinite(_rec.spawn_ts)
                                        and 0.0 < _rec.spawn_ts <= now_e
                                        and (now_e - _rec.spawn_ts) <= float(self.config.depth2_max_ttl_s)
                                    )
                                    if not sched_ok_e:
                                        self._d2_inflight_futures.pop(_req_id, None)
                                        self._d2_inflight_tasks.pop(_req_id, None)
                                        self._d2_inflight_stops.pop(_req_id, None)
                                        self._d2_inflight_spawn_ts.pop(_req_id, None)
                                        self._record_d2_drop_locked("parent_epoch_or_turn", 1)
                                        self._retire_if_empty_locked(_p_ctx.d2_gen)
                                        return
                                    if not ttl_ok_e:
                                        self._d2_inflight_futures.pop(_req_id, None)
                                        self._d2_inflight_tasks.pop(_req_id, None)
                                        self._d2_inflight_stops.pop(_req_id, None)
                                        self._d2_inflight_spawn_ts.pop(_req_id, None)
                                        self._record_d2_drop_locked("ttl_expired", 1)
                                        self._retire_if_empty_locked(_p_ctx.d2_gen)
                                        return
                                    # CAG safety guard: Register running `(loop, task)` BEFORE admission/HTTP so
                                    # `drop_depth2` can immediately cancel an active HTTP stream even if it races
                                    # before `_submit_inmotion_task` registers the outer future!
                                    cur_task_e = asyncio.current_task()
                                    if cur_task_e is not None:
                                        self._d2_inflight_tasks[_req_id] = (asyncio.get_running_loop(), cur_task_e)
                            _adm_obj = self.scheduler._admission
                            _try_acq = getattr(_adm_obj, "try_acquire", None) if _adm_obj is not None else None
                            if callable(_try_acq):
                                try:
                                    acquired = bool(_try_acq(_ep_url, "bg"))
                                except Exception:
                                    acquired = False
                                if not acquired:
                                    with self._d2_lock:
                                        self._mark_d2_slot_failed_locked(_req_id, _p_ctx.d2_gen)
                                    return
                            if _stop_ev.is_set():
                                return
                            client: Optional[httpx.AsyncClient] = None
                            if not for_own_loop:
                                client = getattr(self.scheduler, "_async_client", None)
                            if client is None:
                                # guard: NEVER wrap/close scheduler's `_async_transport` in a temporary `own_client`!
                                if self.scheduler._async_transport is not None:
                                    with self._d2_lock:
                                        self._mark_d2_slot_failed_locked(_req_id, _p_ctx.d2_gen)
                                    return
                                ckw: Dict[str, Any] = {
                                    "timeout": None,
                                    "trust_env": False,
                                    "follow_redirects": False,
                                    "verify": (
                                        ssl.create_default_context(cafile=str(Path(self.scheduler._ca_file).expanduser()))
                                        if self.scheduler._ca_file
                                        else True
                                    ),
                                }
                                own_client = httpx.AsyncClient(**ckw)
                                client = own_client

                            # CAG safety guard: Bound HTTP stream timeout strictly by remaining `depth2_max_ttl_s` so
                            # expired Depth-2 requests never occupy vLLM GPU slots until full `request_timeout_s`!
                            rem_d2_ttl = float(self.config.depth2_max_ttl_s) - max(0.0, time.monotonic() - _rec.spawn_ts)
                            if rem_d2_ttl <= 0.05:
                                with self._d2_lock:
                                    if self._d2_gen == _p_ctx.d2_gen and _req_id in self._d2_inflight_stops:
                                        self._d2_inflight_futures.pop(_req_id, None)
                                        self._d2_inflight_tasks.pop(_req_id, None)
                                        self._d2_inflight_stops.pop(_req_id, None)
                                        self._d2_inflight_spawn_ts.pop(_req_id, None)
                                        self._record_d2_drop_locked("ttl_expired", 1)
                                        self._retire_if_empty_locked(_p_ctx.d2_gen)
                                return
                            eff_d2_http_to = min(float(self.config.request_timeout_s), rem_d2_ttl)
                            try:
                                (
                                    t_first_tok,
                                    content_parts,
                                    reasoning_parts,
                                    tc_acc,
                                    finish_reason,
                                    raw_usage,
                                    saw_done,
                                    used_rgb_ts,
                                    used_syn_no_rgb,
                                ) = await asyncio.wait_for(
                                    self.scheduler._stream_slot_http(
                                        client,
                                        _rec,
                                        _d2_slot,
                                        _d2_snap,
                                        _ep_url,
                                        _model_name,
                                        _api_key,
                                        _tool_name,
                                        skip_synthetic_turn=True,
                                    ),
                                    timeout=eff_d2_http_to,
                                )
                            except asyncio.TimeoutError:
                                if (time.monotonic() - _rec.spawn_ts) >= (float(self.config.depth2_max_ttl_s) - 0.05):
                                    with self._d2_lock:
                                        if self._d2_gen == _p_ctx.d2_gen and _req_id in self._d2_inflight_stops:
                                            self._d2_inflight_futures.pop(_req_id, None)
                                            self._d2_inflight_tasks.pop(_req_id, None)
                                            self._d2_inflight_stops.pop(_req_id, None)
                                            self._d2_inflight_spawn_ts.pop(_req_id, None)
                                            self._record_d2_drop_locked("ttl_expired", 1)
                                            self._retire_if_empty_locked(_p_ctx.d2_gen)
                                    return
                                raise
                            if _stop_ev.is_set():
                                return
                            if not saw_done or finish_reason not in ("stop", "tool_calls"):
                                raise RuntimeError("incomplete_or_truncated_stream")
                            done_ts = time.monotonic()
                            parsed_calls: List[Dict[str, Any]] = []
                            for ti in sorted(tc_acc.keys()):
                                ent = tc_acc[ti]
                                nm = str(ent["name"] or "").strip()
                                if not nm or nm not in _allowed_tools:
                                    raise RuntimeError("disallowed_tool_name")
                                raw_args = ent["arguments"]
                                arg_obj = json.loads(raw_args) if raw_args.strip() else None
                                if (
                                    not isinstance(arg_obj, dict)
                                    or not isinstance(arg_obj.get("code"), str)
                                    or not arg_obj["code"].strip()
                                ):
                                    raise RuntimeError("invalid_tool_call_args")
                                parsed_calls.append(
                                    {
                                        "id": ent["id"] or f"{_req_id}_tc{ti}",
                                        "type": "function",
                                        "function": {"name": nm, "arguments": json.dumps(arg_obj, ensure_ascii=False)},
                                    }
                                )
                            full_text = "".join(content_parts)
                            full_reas = "".join(reasoning_parts)
                            usage = read_usage(raw_usage) if raw_usage else {}
                            prompt_tok = int(usage.get("prompt", 0) or raw_usage.get("prompt_tokens", 0) or 0)
                            comp_tok = int(usage.get("completion", 0) or raw_usage.get("completion_tokens", 0) or 0)
                            det = raw_usage.get("completion_tokens_details") or {}
                            reas_tok = int(
                                (det.get("reasoning_tokens") if isinstance(det, dict) else 0)
                                or usage.get("reasoning", 0)
                                or 0
                            )
                            norm_usage = {"prompt": prompt_tok, "completion": comp_tok, "reasoning": reas_tok}
                            raw_msg: Dict[str, Any] = {"role": "assistant", "content": full_text}
                            if full_reas:
                                raw_msg["reasoning_content"] = full_reas
                            if parsed_calls:
                                raw_msg["tool_calls"] = parsed_calls
                            reply = Reply(
                                text=full_text,
                                calls=parsed_calls,
                                finish_reason=finish_reason,
                                usage=norm_usage,
                                reasoning=(full_reas or None),
                                attempts=1,
                                seconds=max(0.0, done_ts - _rec.spawn_ts),
                                raw_message=raw_msg,
                            )
                            code = _extract_code_from_reply(reply, allowed_tool_names=_allowed_tools)
                            if not reply.calls and code:
                                if _tool_name not in _allowed_tools:
                                    raise RuntimeError("disallowed_tool_name")
                                syn_args = json.dumps({"code": code}, ensure_ascii=False)
                                if len(syn_args.encode("utf-8", "replace")) > _MAX_TOOL_CALL_ARGS_BYTES:
                                    raise RuntimeError("tool_call_args_too_large")
                                syn_call = {
                                    "id": f"{_req_id}_tc0",
                                    "type": "function",
                                    "function": {"name": _tool_name, "arguments": syn_args},
                                }
                                reply.calls = [syn_call]
                                reply.raw_message["tool_calls"] = [syn_call]
                            if not code or _classify_code_kind(code) != "action":
                                raise RuntimeError("d2_non_action")
                            trigger, _has_trig = _extract_visual_trigger(code)
                            actions = list(extract_structured_actions(code))
                            if not actions:
                                raise RuntimeError("d2_empty_actions")
                            cand = CAGCandidate(
                                req_id=_req_id,
                                slot_id=_d2_slot.slot_id,
                                model=_model_name,
                                endpoint=_sanitize_url(_ep_url),
                                branch_type="depth2_chained",
                                scenario_label="nominal_success",
                                obs_epoch=_d2_snap.obs_epoch,
                                hard_epoch=_p_ctx.expected_parent_hard_epoch,
                                motion_seq=_d2_snap.motion_seq,
                                turn_seq=_p_ctx.expected_parent_turn_seq,
                                spawn_ts=_rec.spawn_ts,
                                first_tok_ts=t_first_tok,
                                done_ts=done_ts,
                                obs_ts=_d2_snap.obs_ts,
                                rgb_ts=used_rgb_ts,
                                used_synthetic_no_rgb=bool(used_syn_no_rgb),
                                expected_tcp=_extract_first_goto_xyz(actions),
                                tcp_at_spawn=_d2_snap.tcp_xyz,
                                arms_tcp_at_spawn=(dict(_d2_snap.arms_tcp) if _d2_snap.arms_tcp else None),
                                holding_at_spawn=_d2_snap.holding,
                                arms_holding_at_spawn=(dict(_d2_snap.arms_holding) if _d2_snap.arms_holding else None),
                                expected_holding=None,
                                expected_arms_holding=None,
                                trigger=trigger,
                                code=code,
                                reply=reply,
                                kind="action",
                                actions=actions,
                                prompt_tokens=prompt_tok,
                                completion_tokens=comp_tok,
                                reasoning_tokens=reas_tok,
                                effort_tier="nothink",
                                parent_req_id=_p_ctx.parent_req_id,
                            )
                            q_rec = _Depth2Record(
                                parent_req_id=_p_ctx.parent_req_id,
                                d2_gen=_p_ctx.d2_gen,
                                cand=cand,
                                allowed_tool_names=_allowed_tools,
                                soft_epoch=_p_ctx.expected_parent_soft_epoch,
                            )
                            # CAG safety guard & safety guard: Strict 1-way DAG `_state_lock -> _d2_lock`; atomically record
                            # scheduler-invalidated drop if this slot is still owned!
                            with self.scheduler._state_lock:
                                with self._d2_lock:
                                    cur_comm_q = bool(
                                        self._d2_active_parent is not None and self._d2_active_parent.parent_committed
                                    )
                                    live_ts_q = int(self.scheduler._live_snap.turn_seq)
                                    live_cseq_q = int(self.scheduler._live_snap.committed_seq)
                                    exp_cseq_q = (
                                        self._d2_active_parent.expected_parent_committed_seq
                                        if self._d2_active_parent is not None
                                        else None
                                    )
                                    turn_ok_q = (
                                        (live_ts_q == _p_ctx.expected_parent_turn_seq)
                                        if cur_comm_q
                                        else (live_ts_q in (_p_ctx.expected_parent_turn_seq - 1, _p_ctx.expected_parent_turn_seq))
                                    )
                                    cseq_ok_q = (not cur_comm_q) or (
                                        exp_cseq_q is not None and live_cseq_q == exp_cseq_q
                                    )
                                    sched_ok_q = (
                                        (not self.scheduler._closed)
                                        and (not self.scheduler._context_invalidated)
                                        and self.scheduler._live_snap.hard_epoch == _p_ctx.expected_parent_hard_epoch
                                        and int(self.scheduler._soft_epoch) == _p_ctx.expected_parent_soft_epoch
                                        and turn_ok_q
                                        and cseq_ok_q
                                    )
                                    slot_still_owned = (
                                        (not self._d2_closed)
                                        and (not _stop_ev.is_set())
                                        and self._d2_gen == _p_ctx.d2_gen
                                        and _req_id in self._d2_inflight_stops
                                        and self._d2_active_parent is not None
                                        and self._d2_active_parent.parent_req_id == _p_ctx.parent_req_id
                                    )
                                    if slot_still_owned:
                                        self._d2_inflight_futures.pop(_req_id, None)
                                        self._d2_inflight_tasks.pop(_req_id, None)
                                        self._d2_inflight_stops.pop(_req_id, None)
                                        self._d2_inflight_spawn_ts.pop(_req_id, None)
                                        now_q = time.monotonic()
                                        max_ttl_q = float(self.config.depth2_max_ttl_s)
                                        eff_done_ttl_q = min(float(self.config.ttl_s), max_ttl_q)
                                        ttl_ok_q = (
                                            math.isfinite(_rec.spawn_ts)
                                            and 0.0 < _rec.spawn_ts <= now_q
                                            and (now_q - _rec.spawn_ts) <= max_ttl_q
                                            and math.isfinite(done_ts)
                                            and 0.0 < done_ts <= now_q
                                            and (now_q - done_ts) <= eff_done_ttl_q
                                        )
                                        if not sched_ok_q:
                                            self._record_d2_drop_locked("parent_epoch_or_turn", 1)
                                            # CAG safety guard: Retire empty parent after scheduler-invalidated drop!
                                            self._retire_if_empty_locked(_p_ctx.d2_gen)
                                        elif not ttl_ok_q:
                                            # CAG safety guard: Never admit already-expired candidates into quarantine!
                                            self._record_d2_drop_locked("ttl_expired", 1)
                                            self._retire_if_empty_locked(_p_ctx.d2_gen)
                                        else:
                                            self._d2_quarantine.setdefault(_p_ctx.parent_req_id, []).append(q_rec)
                        except asyncio.CancelledError:
                            # CAG safety guard: Account for independent cancellation while this slot is still owned!
                            with self._d2_lock:
                                self._mark_d2_slot_failed_locked(_req_id, _p_ctx.d2_gen)
                            raise
                        except Exception:
                            with self._d2_lock:
                                if not _stop_ev.is_set():
                                    self._mark_d2_slot_failed_locked(_req_id, _p_ctx.d2_gen)
                        finally:
                            try:
                                if own_client is not None:
                                    try:
                                        await own_client.aclose()
                                    except Exception:
                                        pass
                            finally:
                                if acquired and _adm_obj is not None:
                                    _rel_adm = getattr(_adm_obj, "release", None)
                                    if callable(_rel_adm):
                                        try:
                                            _rel_adm(_ep_url, "bg")
                                        except Exception:
                                            pass
                                with self._d2_lock:
                                    if self._d2_gen == _p_ctx.d2_gen and _req_id in self._d2_inflight_stops:
                                        self._mark_d2_slot_failed_locked(_req_id, _p_ctx.d2_gen)
                                    else:
                                        self._d2_inflight_futures.pop(_req_id, None)
                                        self._d2_inflight_tasks.pop(_req_id, None)
                                        self._d2_inflight_stops.pop(_req_id, None)
                                        self._d2_inflight_spawn_ts.pop(_req_id, None)

                    return _run_d2()

                fut = self._submit_inmotion_task(_make_d2_coro)
                if fut is None:
                    stop_ev.set()
                    with self._d2_lock:
                        self._mark_d2_slot_failed_locked(req_id, p_ctx.d2_gen)
                    unlaunched.pop(req_id, None)
                    continue

                def _on_d2_fut_done(
                    _f: Any, *, _rid: str = req_id, _gen: int = p_ctx.d2_gen
                ) -> None:
                    # CAG safety guard: Reclaim reservation if future was cancelled/failed before coroutine entry!
                    with self._d2_lock:
                        if self._d2_gen == _gen and _rid in self._d2_inflight_stops:
                            self._mark_d2_slot_failed_locked(_rid, _gen)

                try:
                    fut.add_done_callback(_on_d2_fut_done)
                except Exception:
                    pass
                stale_cancel = False
                stale_task_c: Optional[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = None
                with self._d2_lock:
                    if self._d2_closed or self._d2_gen != p_ctx.d2_gen or stop_ev.is_set():
                        stale_cancel = True
                        self._d2_inflight_stops.pop(req_id, None)
                        self._d2_inflight_spawn_ts.pop(req_id, None)
                        stale_task_c = self._d2_inflight_tasks.pop(req_id, None)
                    else:
                        if (not fut.done()) and (req_id in self._d2_inflight_stops):
                            self._d2_inflight_futures[req_id] = fut
                        launched += 1
                unlaunched.pop(req_id, None)
                if stale_cancel:
                    stop_ev.set()
                    self._cancel_d2_handles([fut], ([stale_task_c] if stale_task_c is not None else []))
            return launched
        finally:
            if unlaunched:
                with self._d2_lock:
                    for rem_id, rem_ev in unlaunched.items():
                        try:
                            rem_ev.set()
                        except Exception:
                            pass
                        self._mark_d2_slot_failed_locked(rem_id, my_gen)
            if launched == 0 and my_gen > 0:
                with self._d2_lock:
                    self._retire_if_empty_locked(my_gen)

    def on_cag_turn_committed(
        self,
        cand: Optional[CAGCandidate],
        *,
        turn_seq: int,
        wall_saved_s: float = 0.0,
        expected_hard_epoch: Optional[int] = None,
        expected_committed_seq: Optional[int] = None,
    ) -> int:
        """Called when a CAG hit commits at `turn_seq`; records `d2_hits` and launches/commits Depth-2 for `cand`."""
        if not (self.enabled and self.config.depth2_chain_enabled):
            return 0
        # CAG safety: Capture cancellation version at entry!
        with self._d2_lock:
            commit_cver = int(self._d2_cancel_ver)
            d2_closed = bool(self._d2_closed)
        if d2_closed:
            return 0
        ts_i = _strict_int(turn_seq)
        if ts_i is None or ts_i <= 0:
            return 0
        exp_he_oc: Optional[int] = _strict_int(expected_hard_epoch) if expected_hard_epoch is not None else None
        if expected_hard_epoch is not None and exp_he_oc is None:
            return 0
        exp_cseq_oc: Optional[int] = _strict_int(expected_committed_seq) if expected_committed_seq is not None else None
        if expected_committed_seq is not None and exp_cseq_oc is None:
            return 0
        # CAG safety guard: Require explicit `expected_hard_epoch` on `cand=None` revocations AND explicit
        # `expected_committed_seq >= 0` on ALL calls (both `cand is not None` and `cand is None`) so no delayed callback
        # can ever borrow or revoke a later same-turn commit!
        if cand is None and exp_he_oc is None:
            return 0
        if exp_cseq_oc is None or exp_cseq_oc < 0:
            return 0
        early_futs_to_cancel: List[concurrent.futures.Future[Any]] = []
        early_tasks_to_cancel: List[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []
        early_pool_evicted: List[_PoolEntry] = []
        early_revoked = False
        invalid_d2_id = False
        invalid_prov = False
        skip_d2_trigger = False
        commit_min_mseq = 0
        with self.scheduler._state_lock:
            if self.scheduler._closed or self.scheduler._context_invalidated:
                return 0
            snap = self.scheduler._live_snap
            if snap is None or snap.turn_seq != ts_i:
                return 0
            if exp_he_oc is not None and int(snap.hard_epoch) != exp_he_oc:
                return 0
            if int(snap.committed_seq) != exp_cseq_oc:
                return 0
            wm_commit = (int(snap.hard_epoch), ts_i)
            c_cseq_commit = int(snap.committed_seq)
            rev_key_commit = (int(snap.hard_epoch), ts_i, c_cseq_commit)
            auth_commit_mseq = self.scheduler._commit_motion_floor_by_key.get(rev_key_commit)
            commit_floor_missing = auth_commit_mseq is None
            commit_min_mseq = int(auth_commit_mseq) if auth_commit_mseq is not None else -1
            motion_advanced_since_commit = bool(
                auth_commit_mseq is not None and int(snap.motion_seq) != int(auth_commit_mseq)
            )
            c_rid_commit = _plain_str(getattr(cand, "req_id", "")) if cand is not None else ""
            raw_code_commit = getattr(cand, "code", "") if cand is not None else ""
            c_code_commit = raw_code_commit.strip() if (type(raw_code_commit) is str) else ""
            raw_snap_ac_commit = getattr(snap, "active_code", "")
            snap_ac_commit = raw_snap_ac_commit.strip() if (type(raw_snap_ac_commit) is str) else ""
            code_matches_snap_commit = bool(c_code_commit and snap_ac_commit and c_code_commit == snap_ac_commit)
            c_exec_triple = (c_rid_commit, c_code_commit, c_cseq_commit)
            with self.pool._lock:
                with self._d2_lock:
                    if self._d2_closed or self._d2_cancel_ver != commit_cver:
                        return 0
                    # CAG safety guard: Detect Depth-2 identity safely (type-checked `branch_type`
                    # so unhashable values NEVER raise TypeError!) BEFORE evaluating candidate turn provenance so a
                    # mutated `branch_type` can NEVER bypass strict Depth-2 `c_ts == ts_i - 1` provenance!
                    raw_bt_commit = getattr(cand, "branch_type", "") if cand is not None else ""
                    is_d2_cand_commit = bool(
                        cand is not None
                        and (
                            (type(raw_bt_commit) is str and raw_bt_commit in _DEPTH2_BRANCH_TYPES)
                            or c_rid_commit.startswith("d2-")
                            or c_rid_commit in self._d2_ever_promoted_rids
                        )
                    )
                    cand_prov_ok = True
                    if cand is not None:
                        c_he_chk = _strict_int(getattr(cand, "hard_epoch", None))
                        cand_prov_ok = bool(
                            c_he_chk == snap.hard_epoch
                            and self._cand_turn_provenance_ok(cand, ts_i, is_d2_override=is_d2_cand_commit)
                        )
                    prev_exec_c = self._d2_executed_parent_by_turn.get(wm_commit)
                    # CAG safety guard: Reject provenance-invalid callbacks FIRST, then handle exact-replay
                    # idempotence, then authenticate Depth-2 promoted identity BEFORE `is_conflict_commit` can bump
                    # `_d2_cancel_ver`/tombstone/drain/cancel active workers (so an unauthenticated/revoked Depth-2
                    # callback can NEVER revoke a valid committed parent!).
                    is_exact_replay_c = (
                        cand is not None
                        and cand_prov_ok
                        and prev_exec_c is not None
                        and prev_exec_c == c_exec_triple
                    )
                    inelig_replay_c = (
                        cand is not None
                        and cand_prov_ok
                        and (wm_commit[0], wm_commit[1], c_rid_commit, c_code_commit, c_cseq_commit)
                        in self._d2_ineligible_retired
                    )
                    # CAG safety guard: Distinguish an unfinished authenticated reservation (e.g. after 3-attempt
                    # `retry_on_refresh` exhaustion) from a completed/terminal/revoked/cancelled registration, AND store
                    # the original commit's motion floor so retries retire if `snap.motion_seq` already advanced!
                    res_meta_c = self._d2_reserved_cver.get(wm_commit)
                    res_base_ok_c = (
                        is_exact_replay_c
                        and code_matches_snap_commit
                        and (not inelig_replay_c)
                        and (rev_key_commit not in self._d2_revoked_commits)
                        and wm_commit > self._d2_committed_watermark
                        and wm_commit > self._d2_terminal_watermark
                        and res_meta_c is not None
                        and res_meta_c[0] == commit_cver
                    )
                    is_pending_retry_c = False
                    if res_base_ok_c and res_meta_c is not None:
                        orig_res_mseq = int(res_meta_c[1])
                        if int(snap.motion_seq) == orig_res_mseq:
                            is_pending_retry_c = True
                            commit_min_mseq = orig_res_mseq
                        else:
                            # CAG safety guard: Motion already advanced past original reservation floor — retire
                            # reservation AND clean up any matching uncommitted wave/quarantine/workers!
                            self._d2_reserved_cver.pop(wm_commit, None)
                            self._d2_terminal_watermark = max(self._d2_terminal_watermark, wm_commit)
                            cur_adv_c = self._d2_active_parent
                            if (
                                cur_adv_c is not None
                                and (
                                    int(cur_adv_c.expected_parent_hard_epoch),
                                    int(cur_adv_c.expected_parent_turn_seq),
                                )
                                == wm_commit
                                and not cur_adv_c.parent_committed
                            ):
                                distinct_adv_c: Set[str] = (
                                    {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                                    | set(self._d2_inflight_futures.keys())
                                    | set(self._d2_inflight_tasks.keys())
                                    | set(self._d2_inflight_stops.keys())
                                )
                                self._d2_gen += 1
                                self._d2_active_parent = None
                                self._d2_quarantine.clear()
                                for ev_adv_c in self._d2_inflight_stops.values():
                                    try:
                                        ev_adv_c.set()
                                    except Exception:
                                        pass
                                self._d2_inflight_stops.clear()
                                self._d2_inflight_spawn_ts.clear()
                                early_futs_to_cancel.extend(self._d2_inflight_futures.values())
                                self._d2_inflight_futures.clear()
                                early_tasks_to_cancel.extend(self._d2_inflight_tasks.values())
                                self._d2_inflight_tasks.clear()
                                if distinct_adv_c:
                                    self._record_d2_drop_locked("parent_not_committed", len(distinct_adv_c))
                    d2_hit_key_commit: Optional[Tuple[str, str, int, int, int]] = None
                    if cand is not None and not cand_prov_ok:
                        invalid_prov = True
                    elif inelig_replay_c or (is_exact_replay_c and not is_pending_retry_c):
                        invalid_prov = True
                    elif rev_key_commit in self._d2_revoked_commits:
                        # CAG safety guard: Normalized 3-tuple `(hard_epoch, turn_seq, committed_seq)`
                        # revocation idempotence so duplicate pre-/post-commit callbacks never re-bump `_d2_cancel_ver`
                        # while a genuinely newer same-turn commit `(H, T, C+1)` still triggers full revocation!
                        invalid_prov = True
                    elif is_pending_retry_c:
                        pass
                    else:
                        d2_revoke_only_conflict = False
                        if cand is not None and is_d2_cand_commit:
                            c_he_d2 = _strict_int(getattr(cand, "hard_epoch", None))
                            # CAG safety guard: Require exact 5-tuple `(req_id, code, hard_epoch, target_turn_seq,
                            # expected_exec_committed_seq)` continuity with promotion. If a sibling was purged by
                            # ineligible retirement, recognize its revocation-only auth record strictly for authoritative
                            # revocation (never allowing execution, hit accounting, or registration!).
                            cand_pk_d2 = (c_rid_commit, c_code_commit, int(snap.hard_epoch), ts_i, c_cseq_commit)
                            if (not c_rid_commit) or (not c_code_commit) or c_he_d2 != snap.hard_epoch:
                                invalid_d2_id = True
                            elif cand_pk_d2 in self._d2_promoted_id_set:
                                d2_hit_key_commit = cand_pk_d2
                            elif cand_pk_d2 in self._d2_revoke_only_promoted_id_set:
                                self._d2_revoke_only_promoted_id_set.discard(cand_pk_d2)
                                d2_revoke_only_conflict = True
                            else:
                                invalid_d2_id = True
                        if not invalid_d2_id:
                            is_conflict_commit = (
                                (cand is None)
                                or d2_revoke_only_conflict
                                or (prev_exec_c is not None and prev_exec_c != c_exec_triple)
                                or (wm_commit == self._d2_committed_watermark and prev_exec_c != c_exec_triple)
                            )
                            if is_conflict_commit:
                                # CAG safety guard: Full atomic revocation — record
                                # `(hard_epoch, turn_seq)` revocation key, bump `_d2_cancel_ver`, tombstone `(H, T)`,
                                # advance terminal watermark, purge promoted keys up to `(H, T+1)`, drain pool Depth-2,
                                # AND cancel BOTH same-turn waves AND any speculative descendant wave at `(H, T+1)`!
                                if rev_key_commit not in self._d2_revoked_commits:
                                    self._d2_revoked_commits_q.append(rev_key_commit)
                                    self._d2_revoked_commits.add(rev_key_commit)
                                    while len(self._d2_revoked_commits_q) > 512:
                                        old_rk = self._d2_revoked_commits_q.popleft()
                                        self._d2_revoked_commits.discard(old_rk)
                                self._d2_cancel_ver += 1
                                self._record_d2_executed_parent_locked(wm_commit, "", "", -1)
                                self._d2_terminal_watermark = max(self._d2_terminal_watermark, wm_commit)
                                self._purge_promoted_ids_locked(max_wm=(wm_commit[0], wm_commit[1] + 1))
                                early_pool_evicted = self.pool.drain_depth2_locked(max_wm=(wm_commit[0], wm_commit[1] + 1))
                                if early_pool_evicted:
                                    self._record_d2_drop_locked("parent_not_committed", len(early_pool_evicted))
                                cur_c = self._d2_active_parent
                                if cur_c is not None and (
                                    (
                                        int(cur_c.expected_parent_hard_epoch),
                                        int(cur_c.expected_parent_turn_seq),
                                    )
                                    <= (wm_commit[0], wm_commit[1] + 1)
                                    or (
                                        (not cur_c.parent_committed)
                                        and int(cur_c.expected_parent_hard_epoch) == wm_commit[0]
                                    )
                                ):
                                    distinct_c: Set[str] = (
                                        {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                                        | set(self._d2_inflight_futures.keys())
                                        | set(self._d2_inflight_tasks.keys())
                                        | set(self._d2_inflight_stops.keys())
                                    )
                                    self._d2_gen += 1
                                    self._d2_active_parent = None
                                    self._d2_quarantine.clear()
                                    for ev in self._d2_inflight_stops.values():
                                        try:
                                            ev.set()
                                        except Exception:
                                            pass
                                    self._d2_inflight_stops.clear()
                                    self._d2_inflight_spawn_ts.clear()
                                    early_futs_to_cancel = list(self._d2_inflight_futures.values())
                                    self._d2_inflight_futures.clear()
                                    early_tasks_to_cancel = list(self._d2_inflight_tasks.values())
                                    self._d2_inflight_tasks.clear()
                                    if distinct_c:
                                        self._record_d2_drop_locked("parent_not_committed", len(distinct_c))
                                early_revoked = True
                            else:
                                if (
                                    prev_exec_c is None
                                    and cand is not None
                                    and c_rid_commit
                                    and wm_commit > self._d2_terminal_watermark
                                    and wm_commit > self._d2_committed_watermark
                                ):
                                    # CAG safety guard: Require BOTH an
                                    # authenticated `update_conversation_context(committed=True)` motion floor AND exact
                                    # normalized code equality with `snap.active_code` before reserving or upgrading a
                                    # committed parent (keeping authoritative revocations independent)!
                                    if commit_floor_missing or (not code_matches_snap_commit):
                                        skip_d2_trigger = True
                                    elif motion_advanced_since_commit:
                                        self._record_d2_executed_parent_locked(wm_commit, c_rid_commit, c_code_commit, c_cseq_commit)
                                        self._d2_reserved_cver.pop(wm_commit, None)
                                        self._d2_terminal_watermark = max(self._d2_terminal_watermark, wm_commit)
                                        cur_adv_init = self._d2_active_parent
                                        if (
                                            cur_adv_init is not None
                                            and (
                                                int(cur_adv_init.expected_parent_hard_epoch),
                                                int(cur_adv_init.expected_parent_turn_seq),
                                            )
                                            == wm_commit
                                            and not cur_adv_init.parent_committed
                                        ):
                                            distinct_ai: Set[str] = (
                                                {r.cand.req_id for recs in self._d2_quarantine.values() for r in recs}
                                                | set(self._d2_inflight_futures.keys())
                                                | set(self._d2_inflight_tasks.keys())
                                                | set(self._d2_inflight_stops.keys())
                                            )
                                            self._d2_gen += 1
                                            self._d2_active_parent = None
                                            self._d2_quarantine.clear()
                                            for ev_ai in self._d2_inflight_stops.values():
                                                try:
                                                    ev_ai.set()
                                                except Exception:
                                                    pass
                                            self._d2_inflight_stops.clear()
                                            self._d2_inflight_spawn_ts.clear()
                                            early_futs_to_cancel.extend(self._d2_inflight_futures.values())
                                            self._d2_inflight_futures.clear()
                                            early_tasks_to_cancel.extend(self._d2_inflight_tasks.values())
                                            self._d2_inflight_tasks.clear()
                                            if distinct_ai:
                                                self._record_d2_drop_locked("parent_not_committed", len(distinct_ai))
                                        skip_d2_trigger = True
                                    else:
                                        self._record_d2_executed_parent_locked(wm_commit, c_rid_commit, c_code_commit, c_cseq_commit)
                                        self._d2_reserved_cver[wm_commit] = (commit_cver, commit_min_mseq)
                                elif commit_floor_missing or motion_advanced_since_commit or (cand is not None and not code_matches_snap_commit):
                                    skip_d2_trigger = True
                                if (
                                    not (commit_floor_missing or (cand is not None and not code_matches_snap_commit))
                                    and d2_hit_key_commit is not None
                                    and d2_hit_key_commit in self._d2_promoted_id_set
                                ):
                                    ws_f = _strict_finite_float(wall_saved_s)
                                    self._d2_promoted_id_set.discard(d2_hit_key_commit)
                                    self._d2_hits += 1
                                    if ws_f is not None and ws_f > 0.0:
                                        self._d2_wall_saved_s += ws_f
        for ev_p in early_pool_evicted:
            self.pool._record_evict(ev_p, "parent_not_committed")
        if early_futs_to_cancel or early_tasks_to_cancel:
            self._cancel_d2_handles(early_futs_to_cancel, early_tasks_to_cancel)
        if early_revoked or invalid_prov or invalid_d2_id or skip_d2_trigger or cand is None:
            return 0
        return self.trigger_depth2_for_parent(
            cand,
            parent_committed=True,
            expected_hard_epoch=snap.hard_epoch,
            expected_turn_seq=ts_i,
            parent_min_motion_seq=commit_min_mseq,
            expected_cancel_ver=commit_cver,
            supersede_reason="parent_not_committed",
            expected_committed_seq=c_cseq_commit,
        )

    def _has_ready_pre_s1_for_arrival(self, hard_epoch: int, motion_seq: int) -> bool:
        """CAG (spec Tip 1): Leaf-lock check (acquires ONLY `_inmotion_lock`) for an already-completed
        Pre-Arrival S1 hit matching `(hard_epoch, motion_seq)` so `depth2_promote_join_s` never stalls 0ms Pre-S1 hits."""
        with self._inmotion_lock:
            h = self._pre_s1_handle
            return bool(
                h is not None
                and (not h.stop_event.is_set())
                and int(h.hard_epoch) == int(hard_epoch)
                and int(h.motion_seq) == int(motion_seq)
                and h.done_event.is_set()
                and h.selected_cand is not None
            )

    def promote_depth2_if_clean(
        self,
        *,
        live_snap: Optional[LiveObsSnapshot],
        active_code: str = "",
        active_actions: Sequence[Mapping[str, Any]] = (),
        post_state_info: Optional[Mapping[str, Any]] = None,
        tool_completion_ok: Optional[bool] = None,
        prefer_recovery: bool = False,
        executed_parent_req_id: Optional[str] = None,
        deadline: Optional[float] = None,
        stop: Optional[Callable[[], bool]] = None,
    ) -> int:
        """Transactionally promote ready quarantined Depth-2 (`t+2`) candidates into `self.pool` ONLY if parent `C1` completed cleanly.

        Design contract (latency-optimal, atomic across ready batch):
        - Any still-in-flight slower Depth-2 slots are cancelled immediately (`promotion_pending_cancelled`) with zero extra wait.
        - All already-quarantined ready Depth-2 entries are staged and committed atomically (all-or-nothing across the ready batch).
        - Caller MUST affirmatively supply `executed_parent_req_id` matching the executed parent (fail-closed on `None`/empty).
        - Still requires full live RGB Visual S1 verification before serving `t+2`.
        - On ANY divergence (epoch/turn/tool/outcome/drift/holding/concurrent invalidation), executes O(1) `replace_from` drop.
        """
        if not (self.enabled and self.config.depth2_chain_enabled):
            return 0
        # CAG safety guard: Require originating `live_snap` to establish invocation-to-parent ownership BEFORE any
        # destructive `drop_depth2`! Capture `(auth_snap, parent)` atomically in strict 1-way DAG (`_state_lock -> _d2_lock`).
        if live_snap is None:
            return 0
        inv_wm = (int(live_snap.hard_epoch), int(live_snap.turn_seq))
        with self.scheduler._state_lock:
            sched_closed = bool(self.scheduler._closed)
            sched_inv = bool(self.scheduler._context_invalidated)
            auth_snap = self.scheduler._live_snap
            cur_soft_ep = int(self.scheduler._soft_epoch)
            with self._d2_lock:
                if self._d2_closed or self._d2_active_parent is None:
                    return 0
                # CAG safety guard: Snapshot an immutable copy of parent + its `parent_rev` under `_d2_lock`!
                parent = copy.deepcopy(self._d2_active_parent)
                my_gen = parent.d2_gen
                my_rev = int(parent.parent_rev)
                start_cancel_ver = self._d2_cancel_ver
                p_req_id = parent.parent_req_id
                p_committed = bool(parent.parent_committed)
                p_code = parent.parent_code
                p_he = parent.expected_parent_hard_epoch
                p_ts = parent.expected_parent_turn_seq
                p_soft_ep = int(parent.expected_parent_soft_epoch)
                p_min_mseq = int(parent.parent_min_motion_seq)
                auth_exec_parent_id = self._d2_executed_parent_by_turn.get((p_he, p_ts))

        def _snap_semantically_matches_ref(newer_s: Any, older_s: Any) -> bool:
            if newer_s is older_s:
                return newer_s is not None and (newer_s.is_in_motion is False)
            if newer_s is None or older_s is None:
                return False
            if (newer_s.is_in_motion is not False) or (older_s.is_in_motion is not False):
                return False
            n_ac = newer_s.active_code.strip() if type(newer_s.active_code) is str else ""
            o_ac = older_s.active_code.strip() if type(older_s.active_code) is str else ""
            return (
                int(newer_s.hard_epoch) == int(older_s.hard_epoch)
                and int(newer_s.turn_seq) == int(older_s.turn_seq)
                and int(newer_s.committed_seq) == int(older_s.committed_seq)
                and int(newer_s.motion_seq) == int(older_s.motion_seq)
                and int(newer_s.obs_epoch) >= int(older_s.obs_epoch)
                and int(newer_s.last_motion_outcome_seq) == int(older_s.last_motion_outcome_seq)
                and newer_s.last_motion_reached == older_s.last_motion_reached
                and newer_s.last_motion_blocked == older_s.last_motion_blocked
                and n_ac == o_ac
                and newer_s.holding == older_s.holding
                and newer_s.arms_holding == older_s.arms_holding
                and newer_s.tcp_xyz == older_s.tcp_xyz
                and newer_s.arms_tcp == older_s.arms_tcp
            )

        # CAG safety guard: Evaluate authoritative committed-parent invalidation FIRST (before
        # `(p_he, p_ts) > inv_wm`) so even a delayed caller from `T-1` retires an already-invalidated committed parent
        # `(my_gen, my_rev)` cleanly outside `_state_lock`, while keeping a pure no-op for valid newer parents!
        committed_parent_invalidated = bool(
            p_committed
            and (
                sched_closed
                or sched_inv
                or auth_snap is None
                or auth_snap.hard_epoch != p_he
                or auth_snap.turn_seq != p_ts
                or cur_soft_ep != p_soft_ep
                or parent.expected_parent_committed_seq is None
                or int(auth_snap.committed_seq) != int(parent.expected_parent_committed_seq)
            )
        )
        if committed_parent_invalidated:
            self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        if (p_he, p_ts) > inv_wm:
            return 0
        if auth_snap is None or auth_snap.is_in_motion is not False or (not _snap_semantically_matches_ref(auth_snap, live_snap)):
            return 0

        if prefer_recovery:
            self.drop_depth2("parent_mid_preempt", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        if not p_committed:
            # CAG safety guard & safety guard: Never let a stale uncommitted observation destroy a newly committed wave
            # OR bump `_d2_cancel_ver` against an in-progress authoritative commit!
            self.drop_depth2(
                "parent_not_committed",
                expected_gen=my_gen,
                expected_rev=my_rev,
                require_uncommitted=True,
                bump_cancel_ver=False,
            )
            return 0
        # CAG safety guard: Authenticate exact executed `(parent_req_id, parent_code, committed_seq)`!
        if parent.expected_parent_committed_seq is None:
            self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        p_exec_triple = (p_req_id, p_code.strip(), int(parent.expected_parent_committed_seq))
        if auth_exec_parent_id != p_exec_triple:
            self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        # CAG safety guard: Caller MUST affirmatively supply the actually executed `executed_parent_req_id`
        # (fail closed whenever `None`, non-str, empty, or mismatched!).
        if (
            type(executed_parent_req_id) is not str
            or (not executed_parent_req_id)
            or executed_parent_req_id != p_req_id
        ):
            self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        if tool_completion_ok is not True:
            self.drop_depth2("parent_tool_incomplete", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0

        if (
            sched_closed
            or sched_inv
            or auth_snap.hard_epoch != p_he
            or auth_snap.turn_seq != p_ts
            or cur_soft_ep != p_soft_ep
            or parent.expected_parent_committed_seq is None
            or int(auth_snap.committed_seq) != int(parent.expected_parent_committed_seq)
        ):
            self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        auth_ac_s = auth_snap.active_code.strip() if type(auth_snap.active_code) is str else ""
        p_code_s = p_code.strip() if type(p_code) is str else ""
        if auth_ac_s != p_code_s:
            self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        if type(active_code) is str and active_code.strip() != "" and active_code.strip() != auth_ac_s:
            self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0

        # guard & guard: Unconditionally require a NEW authenticated completed motion (`motion_seq > max(0, p_min_mseq)`)!
        if (
            auth_snap.motion_seq <= 0
            or auth_snap.motion_seq <= p_min_mseq
            or auth_snap.last_motion_outcome_seq != auth_snap.motion_seq
        ):
            self.drop_depth2("parent_motion_outcome", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        m_blk, m_rch, orig_he, orig_ms = _unpack_authenticated_motion_outcome(
            self.scheduler.latest_motion_outcome(auth_snap.hard_epoch, auth_snap.motion_seq)
        )
        if (
            orig_he != auth_snap.hard_epoch
            or orig_ms != auth_snap.motion_seq
            or m_blk is not False
            or m_rch is not True
        ):
            self.drop_depth2("parent_motion_outcome", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0

        # guard & safety guard: Strict fail-closed TCP drift gate across COMPLETE per-arm map (targeted AND untargeted arms!)
        max_drift = float(self.config.depth2_max_drift_m)
        live_tcp = auth_snap.tcp_xyz
        live_arms_tcp = auth_snap.arms_tcp
        if parent.parent_expected_arms_tcp:
            if not live_arms_tcp or set(live_arms_tcp.keys()) != set(parent.parent_expected_arms_tcp.keys()):
                self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                return 0
            for ak, exp_pt in parent.parent_expected_arms_tcp.items():
                cur_pt = live_arms_tcp.get(ak)
                dist = _d2_xyz_dist(cur_pt, exp_pt)
                if dist is None or dist > max_drift:
                    self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                    return 0
        elif live_arms_tcp:
            self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0
        elif parent.parent_expected_tcp is not None:
            dist = _d2_xyz_dist(live_tcp, parent.parent_expected_tcp)
            if dist is None or dist > max_drift:
                self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                return 0
        elif parent.parent_arms_tcp_at_trigger:
            if not live_arms_tcp or set(live_arms_tcp.keys()) != set(parent.parent_arms_tcp_at_trigger.keys()):
                self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                return 0
            for ak, base_pt in parent.parent_arms_tcp_at_trigger.items():
                cur_pt = live_arms_tcp.get(ak)
                dist = _d2_xyz_dist(cur_pt, base_pt)
                if dist is None or dist > max_drift:
                    self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                    return 0
        elif parent.parent_tcp_at_trigger is not None:
            dist = _d2_xyz_dist(live_tcp, parent.parent_tcp_at_trigger)
            if dist is None or dist > max_drift:
                self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                return 0
        else:
            self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0

        # CAG safety guard: Also enforce commit-time baseline (in addition to immutable prompt-time endpoints above)
        # for untargeted arms & gripper-only parents reused across speculative Pre-S1 -> commit!
        if parent.parent_commit_arms_tcp:
            if not live_arms_tcp or set(live_arms_tcp.keys()) != set(parent.parent_commit_arms_tcp.keys()):
                self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                return 0
            for ak, c_pt in parent.parent_commit_arms_tcp.items():
                if ak in parent.parent_targeted_arms:
                    continue
                dist_c = _d2_xyz_dist(live_arms_tcp.get(ak), c_pt)
                if dist_c is None or dist_c > max_drift:
                    self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                    return 0
        if (
            parent.parent_expected_tcp is None
            and not parent.parent_expected_arms_tcp
            and parent.parent_commit_tcp is not None
        ):
            dist_ct = _d2_xyz_dist(live_tcp, parent.parent_commit_tcp)
            if dist_ct is None or dist_ct > max_drift:
                self.drop_depth2("parent_tcp_drift", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
                return 0

        # Holding consistency gate on C1 (reuses exact fail-closed `_holding_flipped` + AST planned-release verifier!)
        single_arm_topo = bool(self.config.single_arm_topology)
        planned_rel: Optional[frozenset[str]] = None
        if self.config.allow_planned_release_handoff and type(p_code) is str:
            planned_rel = _extract_planned_release_arms_from_ast(p_code, allow_single_arm=single_arm_topo)
        proxy_parent = CAGCandidate(
            req_id=p_req_id,
            slot_id=0,
            model="",
            endpoint="",
            branch_type="depth2_chained",
            scenario_label="nominal_success",
            obs_epoch=auth_snap.obs_epoch,
            hard_epoch=p_he,
            motion_seq=auth_snap.motion_seq,
            turn_seq=p_ts,
            spawn_ts=parent.created_ts,
            first_tok_ts=None,
            done_ts=parent.created_ts,
            obs_ts=auth_snap.obs_ts,
            expected_tcp=parent.parent_expected_tcp,
            tcp_at_spawn=parent.parent_tcp_at_trigger,
            holding_at_spawn=parent.parent_holding_at_trigger,
            arms_holding_at_spawn=(
                dict(parent.parent_arms_holding_at_trigger)
                if parent.parent_arms_holding_at_trigger is not None
                else None
            ),
            expected_holding=parent.parent_expected_holding,
            expected_arms_holding=(
                dict(parent.parent_expected_arms_holding)
                if parent.parent_expected_arms_holding is not None
                else None
            ),
            trigger="",
            code=p_code,
            reply=Reply(text="", calls=[], finish_reason="tool_calls", usage={}),
            kind="action",
        )
        if CandidatePool._holding_flipped(
            proxy_parent,
            auth_snap.holding,
            auth_snap.arms_holding,
            planned_release_arms=planned_rel,
            single_arm_topology=single_arm_topo,
            allow_depth2=True,
        ):
            self.drop_depth2("parent_holding_mismatch", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0

        def _snap_semantically_matches_auth(cur_s: Any) -> bool:
            return _snap_semantically_matches_ref(cur_s, auth_snap)

        # CAG: Optional bounded post-validation join wait (`CAG_DEPTH2_PROMOTE_JOIN_S`, default 0.0) strictly
        # AFTER all clean-arrival checks pass, strictly when quarantine is empty and at least 1 Depth-2 future is
        # still in-flight, and skipping immediately when a 0ms Pre-S1 or Depth-1 candidate is already ready!
        did_promote_wait = False
        join_cfg_s = float(getattr(self.config, "depth2_promote_join_s", 0.0) or 0.0)
        if join_cfg_s > 0.0 and not (stop is not None and stop()):
            eff_join_s = join_cfg_s
            if deadline is not None:
                dl_f = _strict_finite_float(deadline)
                eff_join_s = 0.0 if dl_f is None else min(eff_join_s, max(0.0, dl_f - time.monotonic() - 0.5))
            if eff_join_s > 0.01:
                has_ready_d1_or_pres1 = self._has_ready_pre_s1_for_arrival(p_he, auth_snap.motion_seq)
                if not has_ready_d1_or_pres1:
                    try:
                        has_ready_d1_or_pres1 = int(self.pool.count_healthy_ready(auth_snap).get("ready_total", 0)) > 0
                    except Exception:
                        has_ready_d1_or_pres1 = False
                if not has_ready_d1_or_pres1:
                    pending_to_wait: List[concurrent.futures.Future[Any]] = []
                    with self._d2_lock:
                        if (
                            (not self._d2_closed)
                            and self._d2_gen == my_gen
                            and self._d2_cancel_ver == start_cancel_ver
                            and self._d2_active_parent is not None
                            and self._d2_active_parent.parent_req_id == p_req_id
                            and self._d2_active_parent.parent_rev == my_rev
                            and not self._d2_quarantine.get(p_req_id)
                        ):
                            pending_to_wait = [f for f in self._d2_inflight_futures.values() if not f.done()]
                    if pending_to_wait:
                        t_pw0 = time.monotonic()
                        t_pw_end = t_pw0 + eff_join_s
                        while True:
                            if (stop is not None and stop()) or self._d2_closed or self.scheduler._closed:
                                break
                            with self._d2_lock:
                                if (
                                    self._d2_closed
                                    or self._d2_gen != my_gen
                                    or self._d2_cancel_ver != start_cancel_ver
                                    or bool(self._d2_quarantine.get(p_req_id))
                                ):
                                    break
                                cur_pf = [f for f in self._d2_inflight_futures.values() if not f.done()]
                                if not cur_pf:
                                    break
                            rem_pw = t_pw_end - time.monotonic()
                            if rem_pw <= 0.0:
                                break
                            concurrent.futures.wait(
                                cur_pf,
                                timeout=min(0.05, rem_pw),
                                return_when=concurrent.futures.FIRST_COMPLETED,
                            )
                        waited_s = max(0.0, time.monotonic() - t_pw0)
                        did_promote_wait = True
                        with self._d2_lock:
                            self._d2_promote_wait_count += 1
                            self._d2_promote_wait_total_s += waited_s

        # Atomically detach quarantined records for this exact `(p_req_id, my_gen, my_rev, start_cancel_ver)` and retire parent wave
        futs_to_cancel: List[concurrent.futures.Future[Any]] = []
        tasks_to_cancel: List[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []
        ready_recs: List[_Depth2Record] = []
        reval_failed_det = False
        stopped_before_det = bool(stop is not None and stop())
        with self.scheduler._state_lock:
            if (
                stopped_before_det
                or self.scheduler._closed
                or self.scheduler._context_invalidated
                or (not _snap_semantically_matches_auth(self.scheduler._live_snap))
                or int(self.scheduler._soft_epoch) != p_soft_ep
            ):
                reval_failed_det = True
            else:
                with self._d2_lock:
                    if (
                        self._d2_closed
                        or self._d2_gen != my_gen
                        or self._d2_cancel_ver != start_cancel_ver
                        or self._d2_active_parent is None
                        or self._d2_active_parent.parent_req_id != p_req_id
                        or self._d2_active_parent.parent_rev != my_rev
                        or self._d2_executed_parent_by_turn.get((p_he, p_ts)) != p_exec_triple
                    ):
                        return 0
                    ready_recs = list(self._d2_quarantine.pop(p_req_id, ()))
                    # CAG safety guard: Account for any unfinished pending slots cancelled on promotion!
                    ready_ids = {r.cand.req_id for r in ready_recs}
                    pending_ids = (
                        set(self._d2_inflight_futures.keys())
                        | set(self._d2_inflight_tasks.keys())
                        | set(self._d2_inflight_stops.keys())
                    ) - ready_ids
                    if pending_ids:
                        self._record_d2_drop_locked("promotion_pending_cancelled", len(pending_ids))
                    self._d2_gen += 1
                    # CAG safety guard: Advance per-turn `_d2_terminal_watermark` atomically with promotion detachment so NO
                    # pre- or post-detachment duplicate same-turn registration can resurrect this wave, while allowing concurrent
                    # speculative registration for `(H, T+1)` (which only bumps `_d2_gen`, not `_d2_cancel_ver`) without discarding
                    # this valid ready `t+2` batch!
                    p_wm_det = (int(p_he), int(p_ts))
                    self._d2_terminal_watermark = max(self._d2_terminal_watermark, p_wm_det)
                    self._d2_active_parent = None
                    self._d2_quarantine.clear()
                    for ev in self._d2_inflight_stops.values():
                        try:
                            ev.set()
                        except Exception:
                            pass
                    self._d2_inflight_stops.clear()
                    self._d2_inflight_spawn_ts.clear()
                    futs_to_cancel = list(self._d2_inflight_futures.values())
                    self._d2_inflight_futures.clear()
                    tasks_to_cancel = list(self._d2_inflight_tasks.values())
                    self._d2_inflight_tasks.clear()

        if reval_failed_det:
            # CAG safety guard: Retire captured generation cleanly outside `_state_lock` so stale committed parent
            # never remains active and blocks subsequent speculative registration!
            self.drop_depth2("parent_epoch_or_turn", expected_gen=my_gen, expected_rev=my_rev, bump_cancel_ver=False)
            return 0

        self._cancel_d2_handles(futs_to_cancel, tasks_to_cancel)

        if not ready_recs:
            return 0

        # CAG safety guard & safety guard: Stage ALL candidates invisibly BEFORE acquiring locks
        # (ZERO visibility window!), enforcing `eff_done_ttl = min(ttl_s, depth2_max_ttl_s)` on completion age
        # consistently with `_can_reuse_uncommitted_d2_parent`!
        max_ttl = float(self.config.depth2_max_ttl_s)
        eff_done_ttl = min(float(self.config.ttl_s), max_ttl)
        staged_prepared: List[Tuple[Dict[str, Any], float, float]] = []
        ttl_drops = 0
        soft_drops = 0
        prep_drops = 0
        for rec in ready_recs:
            if int(rec.soft_epoch) != p_soft_ep:
                soft_drops += 1
                continue
            c = rec.cand
            now_stage = time.monotonic()
            if (
                (not math.isfinite(c.done_ts))
                or c.done_ts <= 0.0
                or c.done_ts > now_stage
                or (now_stage - c.done_ts) > eff_done_ttl
                or (not math.isfinite(c.spawn_ts))
                or c.spawn_ts <= 0.0
                or c.spawn_ts > now_stage
                or (now_stage - c.spawn_ts) > max_ttl
            ):
                ttl_drops += 1
                continue
            # Preserve original `obs_ts`, `rgb_ts`, and `used_synthetic_no_rgb` provenance (guard & guard)!
            promoted_cand = CAGCandidate(
                req_id=c.req_id,
                slot_id=c.slot_id,
                model=c.model,
                endpoint=c.endpoint,
                branch_type="depth2_chained",
                scenario_label=c.scenario_label,
                obs_epoch=auth_snap.obs_epoch,
                hard_epoch=auth_snap.hard_epoch,
                motion_seq=auth_snap.motion_seq,
                turn_seq=auth_snap.turn_seq,
                spawn_ts=c.spawn_ts,
                first_tok_ts=c.first_tok_ts,
                done_ts=c.done_ts,
                obs_ts=c.obs_ts,
                rgb_ts=c.rgb_ts,
                used_synthetic_no_rgb=bool(c.used_synthetic_no_rgb),
                expected_tcp=c.expected_tcp,
                tcp_at_spawn=auth_snap.tcp_xyz,
                arms_tcp_at_spawn=(dict(auth_snap.arms_tcp) if auth_snap.arms_tcp else None),
                holding_at_spawn=auth_snap.holding,
                arms_holding_at_spawn=(dict(auth_snap.arms_holding) if auth_snap.arms_holding else None),
                expected_holding=None,
                expected_arms_holding=None,
                trigger=c.trigger,
                code=c.code,
                reply=c.reply,
                kind="action",
                prompt_tokens=c.prompt_tokens,
                completion_tokens=c.completion_tokens,
                reasoning_tokens=c.reasoning_tokens,
                effort_tier=c.effort_tier,
                parent_req_id=p_req_id,
            )
            base_kw, _prep_reason = self.pool._prepare_admit_entry(
                promoted_cand,
                allowed_tool_names=set(rec.allowed_tool_names) if rec.allowed_tool_names else None,
                allow_depth2_promotion=True,
            )
            if base_kw is None:
                prep_drops += 1
            else:
                staged_prepared.append((base_kw, float(c.done_ts), float(c.spawn_ts)))

        if ttl_drops or soft_drops or prep_drops:
            # CAG safety guard: Atomic all-or-nothing across the ready quarantined batch (slower in-flight
            # siblings were already cancelled above by design) — if ANY ready entry fails soft-epoch, TTL, or
            # admission staging, abort the ENTIRE ready batch (zero partial publication!).
            aborted_staged = len(staged_prepared)
            staged_prepared.clear()
            with self._d2_lock:
                if ttl_drops:
                    self._record_d2_drop_locked("ttl_expired", ttl_drops)
                if soft_drops:
                    self._record_d2_drop_locked("parent_epoch_or_turn", soft_drops)
                if prep_drops:
                    self._record_d2_drop_locked("admit_rejected", prep_drops)
                if aborted_staged > 0:
                    abort_reason = (
                        "parent_epoch_or_turn"
                        if soft_drops
                        else ("ttl_expired" if ttl_drops else "admit_rejected")
                    )
                    self._record_d2_drop_locked(abort_reason, aborted_staged)
            return 0

        if not staged_prepared:
            return 0

        # Transactional all-or-nothing publication of the ready batch in strict 1-way DAG: `scheduler._state_lock -> pool._lock -> _d2_lock`!
        promoted = 0
        evicted_cap: List[_PoolEntry] = []
        with self.scheduler._state_lock:
            with self.pool._lock:
                with self._d2_lock:
                    pub_ok = (
                        (stop is None or not stop())
                        and (not self._d2_closed)
                        and self._d2_cancel_ver == start_cancel_ver
                        and self._d2_terminal_watermark == (p_he, p_ts)
                        and self._d2_executed_parent_by_turn.get((p_he, p_ts)) == p_exec_triple
                        and (not self.scheduler._closed)
                        and (not self.scheduler._context_invalidated)
                        and int(self.scheduler._soft_epoch) == p_soft_ep
                        and _snap_semantically_matches_auth(self.scheduler._live_snap)
                    )
                    if not pub_ok:
                        self._record_d2_drop_locked("parent_epoch_or_turn", len(staged_prepared))
                    else:
                        now_pub = time.monotonic()
                        final_batch: List[Dict[str, Any]] = []
                        pub_ttl_drops = 0
                        for base_kw, d_ts, s_ts in staged_prepared:
                            if (
                                d_ts > now_pub
                                or (now_pub - d_ts) > eff_done_ttl
                                or s_ts > now_pub
                                or (now_pub - s_ts) > max_ttl
                            ):
                                pub_ttl_drops += 1
                            else:
                                final_batch.append(base_kw)
                        if pub_ttl_drops:
                            # CAG safety guard: Strict all-or-nothing batch publication — abort entire batch if any member expired!
                            self._record_d2_drop_locked("ttl_expired", len(staged_prepared))
                            final_batch.clear()
                        if final_batch:
                            ins_n, rej_n, evicted_cap = self.pool._commit_prepared_entries_locked(
                                final_batch, protect_batch=True
                            )
                            if ins_n > 0:
                                self._d2_promoted += ins_n
                                if did_promote_wait:
                                    self._d2_promote_wait_hits += 1
                                promoted = ins_n
                                # CAG safety guard: Track bounded FIFO promoted 5-tuple
                                # `(req_id, code, hard_epoch, target_turn_seq, expected_exec_committed_seq)` ONLY for
                                # entries actually admitted!
                                target_t2 = int(auth_snap.turn_seq) + 1
                                expected_exec_cseq = int(auth_snap.committed_seq) + 1
                                for b_kw in final_batch:
                                    b_rid = str(b_kw["req_id"])
                                    if b_rid not in self.pool._entries:
                                        continue
                                    if b_rid not in self._d2_ever_promoted_rids:
                                        self._d2_ever_promoted_rids_q.append(b_rid)
                                        self._d2_ever_promoted_rids.add(b_rid)
                                        while len(self._d2_ever_promoted_rids_q) > 1024:
                                            old_erid = self._d2_ever_promoted_rids_q.popleft()
                                            self._d2_ever_promoted_rids.discard(old_erid)
                                    b_code_p = str(b_kw.get("code", "") or "").strip()
                                    pk = (b_rid, b_code_p, int(auth_snap.hard_epoch), target_t2, expected_exec_cseq)
                                    if pk not in self._d2_promoted_id_set:
                                        self._d2_promoted_ids.append(pk)
                                        self._d2_promoted_id_set.add(pk)
                                        while len(self._d2_promoted_ids) > 512:
                                            old_pk = self._d2_promoted_ids.popleft()
                                            self._d2_promoted_id_set.discard(old_pk)
                            if rej_n > 0:
                                self._record_d2_drop_locked("admit_rejected", rej_n)
        for ev in evicted_cap:
            self.pool._record_evict(ev, "pool_cap")
        return promoted

    def write_timeline(self, ep_dir: Path) -> Path:
        return self.timeline.write_jsonl(ep_dir)

    def close(self) -> None:
        self.cancel_pre_arrival_s1("cancel_close")
        # CAG safety guard: Preserve 100% default-OFF parity (zero `_d2_lock` acquisition/mutation when Depth-2 OFF!)
        if self.config.depth2_chain_enabled:
            with self._d2_lock:
                self._d2_closed = True
                self._d2_cancel_ver += 1
            self.drop_depth2("engine_closed")
        self._reset_inmotion_watchdog("close")
        bg_to_close: Any = None
        fb_exec: Optional[concurrent.futures.ThreadPoolExecutor] = None
        with self._inmotion_lock:
            self._inmotion_closed = True
            if self._bg_local_s1_forked and self._bg_local_s1 is not None:
                bg_to_close = self._bg_local_s1
            fb_exec = self._inmotion_fallback_exec
            self._inmotion_fallback_exec = None
        with self._visual_lock:
            self._visual_closed = True
            self._watchdog_gen += 1
            self._watchdog_armed = False
            self._watchdog_streak = 0
            self._watchdog_inflight = False
            self._watchdog_inflight_gen = 0
        # guard: Close forked bg Local-S1 client BEFORE clearing reference and BEFORE stopping scheduler loop!
        # Runs fallback ONLY when `submit_background_coro` returned None or raised before scheduling (NEVER starts
        # a second concurrent `close` if a scheduled close timed out!), and clears `_bg_local_s1` ONLY on success!
        if bg_to_close is not None and hasattr(bg_to_close, "close"):
            bg_closed_ok = False
            scheduled_on_sched = False
            try:
                sched_loop = getattr(self.scheduler, "_loop", None)
                if sched_loop is not None and sched_loop.is_running():
                    close_coro = bg_to_close.close()
                    cfut: Optional[concurrent.futures.Future[Any]] = None
                    try:
                        cfut = self.scheduler.submit_background_coro(close_coro)
                    except Exception as exc_sub:
                        try:
                            close_coro.close()
                        except Exception:
                            pass
                        logging.getLogger(__name__).warning(
                            "CAGEngine.close(): submit_background_coro(bg_local_s1.close) failed (%s); trying fallback",
                            type(exc_sub).__name__,
                        )
                    else:
                        if cfut is None:
                            try:
                                close_coro.close()
                            except Exception:
                                pass
                        else:
                            scheduled_on_sched = True
                            try:
                                cfut.result(timeout=2.0)
                                bg_closed_ok = True
                            except Exception as exc_wait:
                                try:
                                    cfut.cancel()
                                except Exception:
                                    pass
                                logging.getLogger(__name__).warning(
                                    "CAGEngine.close(): scheduled bg_local_s1.close() failed/timed out (%s)",
                                    type(exc_wait).__name__,
                                )
                if not scheduled_on_sched:
                    try:
                        asyncio.get_running_loop()
                        has_running_loop = True
                    except RuntimeError:
                        has_running_loop = False
                    if not has_running_loop:
                        asyncio.run(asyncio.wait_for(bg_to_close.close(), timeout=2.0))
                        bg_closed_ok = True
                    else:
                        th_err: List[BaseException] = []

                        def _close_in_helper_thread() -> None:
                            try:
                                asyncio.run(asyncio.wait_for(bg_to_close.close(), timeout=2.0))
                            except BaseException as exc_th:
                                th_err.append(exc_th)

                        helper_th = threading.Thread(
                            target=_close_in_helper_thread,
                            name="cag-bg-s1-close",
                            daemon=True,
                        )
                        helper_th.start()
                        helper_th.join(timeout=2.2)
                        if helper_th.is_alive():
                            logging.getLogger(__name__).warning(
                                "CAGEngine.close(): fallback helper thread timed out closing bg_local_s1"
                            )
                        elif th_err:
                            logging.getLogger(__name__).warning(
                                "CAGEngine.close(): fallback bg_local_s1.close() failed (%s)",
                                type(th_err[0]).__name__,
                            )
                        else:
                            bg_closed_ok = True
            except Exception as exc_bg:
                logging.getLogger(__name__).warning(
                    "CAGEngine.close(): bg_local_s1.close() failed (%s)", type(exc_bg).__name__
                )
            if bg_closed_ok:
                with self._inmotion_lock:
                    if self._bg_local_s1 is bg_to_close:
                        self._bg_local_s1 = None
                        self._bg_local_s1_forked = False
        else:
            with self._inmotion_lock:
                self._bg_local_s1 = None
                self._bg_local_s1_forked = False
        if fb_exec is not None:
            try:
                fb_exec.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        self.scheduler.close()

    def telemetry(self) -> Dict[str, Any]:
        with self._meta_lock:
            mp_aborts = self._mid_preempt_aborts
            mp_skips = self._mid_preempt_tail_skipped
            sw_cnt = self._in_motion_switch_count
        with self._inmotion_lock:
            pre_s1_launches = self._inmotion_pre_s1_launches
            pre_s1_hits = self._inmotion_pre_s1_hits
            pre_s1_ws = self._inmotion_pre_s1_wall_saved_s
            pre_s1_rej = dict(self._inmotion_pre_s1_reject_hist)
        with self._visual_lock:
            vis_checks = self._inmotion_visual_checks
            vis_preempts = self._inmotion_visual_preempts
            vis_ok = self._inmotion_visual_ok
            vis_timeouts = self._inmotion_visual_timeouts
            vis_errors = self._inmotion_visual_errors
            vis_max_p_anom = self._inmotion_visual_max_p_anom
            vis_p_anom_ge_50 = self._inmotion_visual_p_anom_ge_50
        out: Dict[str, Any] = {
            "cag_enabled": bool(self.enabled),
            "cag_unified_inmotion_bridge": bool(self.config.unified_inmotion_bridge),
            "cag_phase_diverse_slots": bool(self.config.phase_diverse_slots),
            "cag_concurrency": int(self.config.concurrency),
            "cag_stagger_s": float(self.config.stagger_s),
            "cag_macro_chunk": bool(self.config.macro_chunk),
            "cag_macro_chunk_libero": bool(self.config.macro_chunk_libero),
            "cag_safe_macro_chunk_v2": bool(self.config.safe_macro_chunk_v2),
            "cag_safe_macro_tiebreak_margin": float(self.config.safe_macro_chunk_tiebreak_margin),
            "cag_bg_effort_mix_enabled": bool(self.config.bg_effort_mix_enabled),
            "cag_mid_motion_dispatch_s": float(self.config.mid_motion_dispatch_s),
            "cag_rolling_live_fresh": bool(self.config.rolling_live_fresh),
            "cag_dual_speed_enabled": bool(self.config.dual_speed_enabled),
            "cag_deep_reasoning_effort": str(self.config.deep_reasoning_effort),
            "cag_deep_max_tokens": int(self.config.deep_max_tokens),
            "cag_deep_max_turn_age": int(self.config.deep_max_turn_age if self.config.dual_speed_enabled else 0),
            "cag_multi_gather_ms": float(self.config.multi_gather_ms),
            "cag_mid_preempt_enabled": bool(self.config.mid_preempt_enabled),
            "cag_phase_matrix_enabled": bool(self.config.phase_matrix_enabled),
            "cag_bg_max_tokens": int(self.config.bg_max_tokens),
            "cag_adaptive_join_enabled": bool(self.config.adaptive_join_enabled),
            "cag_adaptive_join_max_s": float(self.config.adaptive_join_max_s),
            "cag_nothink_lat_p75_s": (
                round(float(nt_p75), 3) if (nt_p75 := self.scheduler.nothink_latency_p75_s()) is not None else 0.0
            ),
            "cag_mid_preempt_aborts": mp_aborts,
            "cag_mid_preempt_tail_skipped": mp_skips,
            "inmotion_pre_s1_enabled": bool(self.inmotion_pre_s1_enabled),
            "inmotion_pre_s1_lead_s": float(self._inmotion_pre_s1_lead_s),
            "inmotion_pre_s1_max_drift_m": float(self._inmotion_pre_s1_max_drift_m),
            "inmotion_pre_s1_launches": int(pre_s1_launches),
            "inmotion_pre_s1_hits": int(pre_s1_hits),
            "inmotion_pre_s1_wall_saved_s": round(float(pre_s1_ws), 3),
            "inmotion_pre_s1_reject_hist": pre_s1_rej,
            "inmotion_visual_preempt_enabled": bool(self.inmotion_visual_preempt_enabled),
            "inmotion_visual_checks": int(vis_checks),
            "inmotion_visual_preempts": int(vis_preempts),
            "inmotion_visual_ok": int(vis_ok),
            "inmotion_visual_timeouts": int(vis_timeouts),
            "inmotion_visual_errors": int(vis_errors),
            "inmotion_visual_max_p_anom": round(float(vis_max_p_anom), 4),
            "inmotion_visual_p_anom_ge_50": int(vis_p_anom_ge_50),
        }
        # CAG safety guard: Expose Depth-2 telemetry & acquire `_d2_lock` ONLY when Depth-2 is enabled (100% default-OFF parity!)
        if self.config.depth2_chain_enabled:
            with self._d2_lock:
                d2_spawned = self._d2_spawned
                d2_promoted = self._d2_promoted
                d2_dropped_reasons = dict(self._d2_dropped_reasons)
                d2_hits = self._d2_hits
                d2_wall_saved_s = self._d2_wall_saved_s
                d2_failed = self._d2_failed
                d2_pw_count = self._d2_promote_wait_count
                d2_pw_hits = self._d2_promote_wait_hits
                d2_pw_total_s = self._d2_promote_wait_total_s
            out.update(
                {
                    "cag_depth2_chain_enabled": True,
                    "cag_depth2_slots": int(self.config.depth2_slots),
                    "cag_depth2_promote_join_s": round(float(self.config.depth2_promote_join_s), 3),
                    "cag_depth2_max_tokens": int(self.config.depth2_max_tokens),
                    "d2_spawned": int(d2_spawned),
                    "d2_promoted": int(d2_promoted),
                    "d2_dropped_reasons": d2_dropped_reasons,
                    "d2_hits": int(d2_hits),
                    "d2_wall_saved_s": round(float(d2_wall_saved_s), 3),
                    "d2_failed": int(d2_failed),
                    "d2_promote_wait_count": int(d2_pw_count),
                    "d2_promote_wait_hits": int(d2_pw_hits),
                    "d2_promote_wait_total_s": round(float(d2_pw_total_s), 3),
                }
            )
        out.update(self.scheduler.stats())
        out.update(self.pool.stats())
        out.update(self.consumer.stats())
        tl_metrics = self.timeline.continuity_metrics()
        tl_metrics["in_motion_switch_count"] = max(int(tl_metrics.get("in_motion_switch_count", 0)), int(sw_cnt))
        out.update(tl_metrics)
        return out


_register_authoritative_scheduler_cls(ContinuousS2Scheduler)
