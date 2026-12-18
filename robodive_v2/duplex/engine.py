"""RoboDive v2 System-2 Full-Duplex Episode Runner & Mode Switch (`sync_baseline` vs `robodive_v2`).

Zero-intrusion integration with upstream HexaShell:
- `mode="sync_baseline"`: executes `hexashell.runtime.episode.Episode` verbatim, adding only
  passive wall-clock telemetry (`robodive_latency.json`).
- `mode="robodive_v2"`: runs full-duplex System-2 streaming loop combining:
  1. Incremental JSON + Python AST statement-level streaming dispatch to persistent `Kernel` REPL
     with PyRUA-Duplex `ExecutedStatementLedger`.
  2. Mid-stream speculative SAM 3 perception prefetch (`find`/`measure`) with post-motion
     stale-frame suppression.
  3. `K=2` Cell rolling double-buffering overlapping cloud thinking + `sys0.dry_run_cell(...)`
     with `async_cruise` physical motion (append-only conversation snapshot preserves KV-cache).
  4. Tiered safety boundary (`async_cruise` / `commit_lock` / `sync_settle_barrier`) + dynamic
     `DisturbanceEvent` handling.
  5. Full-chain conservation-verified `LatencyBreakdownTracker` + strict zero-sim-depth guard
     + optional isolated `realtime_20hz_stress` hold-still ticker (NEVER mixed with `official_step`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import json
from pathlib import Path
import queue
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .contracts import (
    ComplianceError,
    DisturbanceEvent,
    DuplexConfig,
    EpisodeLatencyBreakdown,
    FrameObsSnapshot,
    JevVerdict,
    PrefetchRequest,
    PreemptReceipt,
    Sys0MotionProtocol,
    Sys1PerceptionProtocol,
    Sys1VerifierProtocol,
    mono_now,
)
import os
import subprocess

from .async_compaction import AsyncBackgroundCompactor
from .double_buffer import DoubleBufferCoordinator, LateBoundContext, LateBoundThing, StandbyCandidate
from .effort_router import (
    AdaptiveEffortRouter,
    EffortDecision,
    EffortRoutingContext,
    classify_stdout_unlocalized,
)
from .latency_tracker import LatencyBreakdownTracker
from .stuck_detector import EmbodiedStuckDetector
from .safety_boundary import (
    ExecutedStatementLedger,
    ExecutedStatementRecord,
    SafetyBoundaryController,
    classify_call_safety,
)
from .stream_ast import (
    IncrementalASTStreamSplitter,
    IncrementalJsonCodeExtractor,
    SpeculativePerceptionIntent,
    SpeculativePerceptionScanner,
    StreamedStatement,
    _PARTIAL_MEASURE_OR_FIND_RE,
    code_has_irreversible_release,
    code_has_leading_look_without_motion,
    code_has_partial_irreversible_release,
    code_has_post_motion_barrier,
    code_has_post_motion_measure_or_find,
    count_non_dry_run_gotos,
    encode_point_query,
    estimate_cell_goto_travel_m,
    estimate_cell_terminal_fk,
    PureVarSnapshotTracker,
    extract_cell_motion_ops,
)
from .streaming_gateway import (
    CascadingStreamingGateway,
    StreamingGatewayAdapter,
    StreamingReply,
    sanitize_messages_for_model_switch,
)
from .vision_window import HysteresisVisionWindow

_CACHED_GPU_SKU: Optional[str] = None


def detect_gpu_sku() -> str:
    """Detect physical GPU SKU once per process for `#15/#20` hardware-parity telemetry."""
    global _CACHED_GPU_SKU
    env_sku = os.environ.get("ROBODIVE_GPU_SKU", "").strip()
    if env_sku:
        return env_sku
    if _CACHED_GPU_SKU is not None:
        return _CACHED_GPU_SKU
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode("utf-8", "replace").strip()
        first = out.splitlines()[0].strip() if out else ""
        if first:
            _CACHED_GPU_SKU = first
            return first
    except Exception:
        pass
    _CACHED_GPU_SKU = "unknown"
    return _CACHED_GPU_SKU

# Sentinel marking end of statement stream queue
_STREAM_EOF = object()

# Static, immutable, 100% task/object/benchmark/disturbance-agnostic system-prompt addenda.
# Appended ONCE at episode setup ONLY when `mode == "robodive_v2"` (never in `sync_baseline`)
# to preserve prefix KV-cache stability and zero upstream `hexashell/` modification.
ROBODIVE_V2_PROMPT_W9G_GOLD_INLINE = """

# Full-Duplex Streaming Execution Runtime (Balanced Move-First + Inline Dry-Run)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Move-First with unobstructed destination view**: Place `robot.measure(...)` calls near the top of the cell so they prefetch while streaming. Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Chain `approach -> descend -> gripper close -> if g.holding: lift` (and transit above the destination only when the destination is also cleanly localized: `dest.found and not dest.warning`) in the SAME concise cell (~5–12 lines) when the pick target is cleanly localized (`t.found and not t.warning`); if the destination has `dest.warning`, grasp and lift cleanly first before verifying the destination; if the destination is `not found`, move empty-handed above the destination region to localize it with an unobstructed wrist view BEFORE closing the gripper (a held object can occlude the wrist camera).
2. **Inline `dry_run=True` & precision on tight contacts/releases**: Never spend an entire reply solely on `dry_run=True` — when checking reachability with `dry_run=True`, execute the real move inline in the SAME cell (`if robot.goto(p, dry_run=True).ok: robot.goto(p)`). For tight/articulated contact alignment, uncertain targets (`not t.found` or `t.warning`), or before an unverified release, call `robot.look()` before committing. Keep wrist orientation consistent across consecutive moves to conserve step budget.
3. **Skip redundant confirmation turns & follow motion notes**: Never spend a reply solely to call `robot.look()` or `print(robot.state())` after a clean free-space move (`m.ok` / `g.holding`). If a motion returns `BLOCKED`, `short of target`, or `NotExecuted`, read its `notes` and adjust clearance or approach angle rather than repeating the identical move.
"""

ROBODIVE_V2_PROMPT_W9C_TWO_PHASE = """

# Full-Duplex Streaming Execution Runtime (Two-Phase Concise Execution)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Phase 1 — Pick, Lift & Transit Above Destination (NEVER release in the same pick cell)**: Place `robot.measure(...)` calls at the top of the cell (~5–8 concise lines, zero boilerplate). Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). First check destination visibility: if `not dest.found`, move empty-handed above the destination region in the SAME cell to localize it with an unobstructed wrist view BEFORE closing the gripper. Otherwise, whenever `t.found and not t.warning and dest.found` (even if `dest` has a 1-view `dest.warning` — NEVER fly empty-handed to `dest` when `dest.found` is already True), chain `approach -> descend -> gripper('close') -> if g.holding: lift -> transit above dest -> robot.look('all', tile=True)` in the SAME cell, and **STOP above the destination without descending to release in the pick cell** so you always inspect one fresh overhead frame before releasing.
2. **Phase 2 — Direct Single-Cell Release & Inline `dry_run=True`**: Never spend a reply solely on `dry_run=True`, `robot.look()`, or `print(robot.state())` — run `if robot.goto(p, dry_run=True).ok: robot.goto(p)` inline. Once `holding=True` hovering above the destination with a fresh overhead view from Phase 1, apply any needed XY/Z adjustment and chain `descend -> gripper('open')` directly in ONE concise cell (without spending another turn just to look). Keep wrist orientation consistent across hops.
3. **Stop cleanly on slip/anomaly & verify before finishing**: If a move reports `slipped out`, `BLOCKED`, `short of target`, or `NotExecuted`, stop blind chaining, read `notes`, and call `robot.look()` to recover cleanly. Before calling `finish()`, confirm all required objects are in their goal state.
"""

ROBODIVE_V2_PROMPT_W9B_CONCISE_FAST = """

# Full-Duplex Streaming Execution Runtime (Concise Fast-Safe Execution)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Concise Move-First with `dest.found` gate (~4–8 lines, zero boilerplate)**: Place `robot.measure(...)` calls at the top of the cell; check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). First check destination visibility: if `not dest.found`, move empty-handed above the destination region in the SAME cell to localize it with an unobstructed wrist view BEFORE closing the gripper. Otherwise, whenever `t.found and not t.warning and dest.found` (even if `dest` has a 1-view `dest.warning` — NEVER fly empty-handed to `dest` when `dest.found` is already True), immediately chain `approach -> descend -> gripper('close') -> if g.holding: lift -> transit above dest` in the SAME concise cell.
2. **Inline `dry_run=True` & inline destination re-measure (zero wasted `look()` turns)**: Never spend a reply solely on `dry_run=True`, `robot.look()`, or `print(robot.state())` — run `if robot.goto(p, dry_run=True).ok: robot.goto(p)` inline. Once `holding=True` above the destination: if `not dest.warning`, chain `descend -> gripper('open')` directly in the SAME cell; if `dest` had `dest.warning`, refine inline in the SAME cell (`d2 = robot.measure(dest); if d2.found and not d2.warning: ... descend -> gripper('open')`), and ONLY stop to call `robot.look()` when `d2` is still `not found` or still has `d2.warning` (or requires tight slot alignment). Keep wrist orientation consistent across hops.
3. **Verify only on slip or anomalies**: Stop blind chaining and call `robot.look()` only on `slipped out`, `BLOCKED`, `short of target`, `NotExecuted`, or unresolved `warning`; read `notes` and adjust clearance or approach angle rather than retrying identically.
"""

ROBODIVE_V2_PROMPT_W9_CONCISE_SAFE = """

# Full-Duplex Streaming Execution Runtime (Concise Step-Safe Execution)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Concise Move-First (zero empty-handed detours on `dest.found`)**: Place `robot.measure(...)` calls at the top of the cell and write compact direct calls (~5–10 lines, avoid verbose wrapper functions). Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Whenever the pick target is cleanly localized (`t.found and not t.warning`), immediately chain `approach -> descend -> gripper('close') -> if g.holding: lift` in the SAME cell—even if `dest` has a 1-view `dest.warning` (NEVER fly empty-handed to `dest` when `dest.found` is already True; refine `dest` after lifting when arriving above it). Only fly empty-handed to inspect the destination first when `not dest.found`.
2. **Inline `dry_run=True` & safe release gating**: Never spend an entire reply solely on `dry_run=True` or `print(robot.state())`—if checking reachability with `dry_run=True`, execute the real move inline (`if robot.goto(p, dry_run=True).ok: robot.goto(p)`). Once `holding=True`: if the destination is cleanly localized (`dest.found and not dest.warning`) with an open, unobstructed landing zone, chain `transit -> descend -> gripper('open')` in one concise cell; if `dest.warning` remains or placement requires tight slot/compartment alignment, transit above the destination and call `robot.look()` first before descending to release. Keep wrist orientation consistent across hops to conserve step budget.
3. **Stop cleanly on slip/anomaly & verify before finishing**: If a move reports `slipped out`, `BLOCKED`, `short of target`, or `NotExecuted`, stop blind chaining, read `notes`, and call `robot.look()` to recover cleanly. Before calling `finish()`, ensure all required objects are confirmed in their goal state.
"""

ROBODIVE_V2_PROMPT_W8D_RD_CONCISE = """

# Full-Duplex Streaming Execution Runtime (Compact Coordinated Execution)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Coordinated parallel approach & inline perception (zero idle turns)**: Place `robot.measure(...)` calls at the top of the cell so they prefetch concurrently while streaming. Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Whenever both arms can approach, position, lift, transit, or retract collision-free in parallel, combine them into a single `robot.both(left=..., right=...)` call instead of serial `robot.goto(..., arm='left')` then `robot.goto(..., arm='right')` calls (whether in the same cell or across turns)—this cuts motion steps nearly in half.
2. **Inline `dry_run=True` & zero wasted confirmation turns**: Never spend an entire reply solely on `dry_run=True`, `robot.measure(...)`, `robot.look()`, or `print(robot.state())`. If you check reachability with `dry_run=True`, execute the real move inline in the SAME cell (`if robot.goto(..., dry_run=True).ok: robot.goto(...)`).
3. **Chain clean pick-and-lift; verify only tight contacts or anomalies**: Whenever an immediate target is cleanly localized (`t.found and not t.warning`), chain `approach -> descend -> gripper close -> if g.holding: lift` in the SAME concise cell. Keep wrist orientation consistent across hops, and call `robot.look()` only before tight/articulated contact or an unverified release (`t.warning` or `not t.found`), or to recover from `BLOCKED` / `short of target` / `NotExecuted` by reading its `notes`—prefer a small local lift (`by=(0,0,+0.10)`) or pitch/approach adjustment over `robot.home()`.
"""

ROBODIVE_V2_PROMPT_W8D_CONCISE = """

# Full-Duplex Streaming Execution Runtime (Concise Zero-Waste Execution)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Concise Move-First (zero boilerplate)**: Place `robot.measure(...)` calls at the top of the cell and write compact direct calls (~4–8 lines, avoid verbose wrapper functions). Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). When `t.found and not t.warning`, chain `approach -> descend -> gripper('close') -> if g.holding: lift` (and transit above the destination when `dest.found and not dest.warning`) in the SAME cell; if `dest` is `not found`, move empty-handed above the destination region first to localize it with an unobstructed wrist view BEFORE closing the gripper.
2. **Never waste a turn on `dry_run=True` or `look()` alone**: If you check reachability with `dry_run=True`, execute the real move inline in the SAME cell (`if robot.goto(p, dry_run=True).ok: robot.goto(p)`). Once `holding=True` and the destination is cleanly localized (`dest.found and not dest.warning`), chain `transit -> descend -> gripper('open')` directly in one concise cell rather than stopping to look first.
3. **Verify only on uncertainty or anomalies**: Only spend a verification turn when `not t.found`, `t.warning`, `dest.warning`, `BLOCKED`, or `NotExecuted` — read `notes` and adjust clearance or approach angle rather than retrying identically.
"""

ROBODIVE_V2_PROMPT_W8_FAST = """

# Full-Duplex Streaming Execution Runtime (Phase-2 Zero-Waste Move-First)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Move-First on Turn 1 (zero idle first turns)**: Place `robot.measure(...)` calls at the top of the cell so they prefetch while streaming. Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Whenever the pick target is cleanly localized (`t.found and not t.warning`) and the destination is also cleanly localized (`dest.found and not dest.warning`), chain `approach -> descend -> gripper close -> if g.holding: lift -> transit above destination` in the SAME concise cell (~6–12 lines). If the destination has `dest.warning` (rough localization), grasp and lift cleanly first before verifying the destination. If the destination is `not found`, move empty-handed above the destination region in the SAME Turn-1 cell to localize it with an unobstructed wrist view BEFORE closing the gripper (a held object can occlude the wrist camera).
2. **Preserve precision on tight contacts & releases**: For tight/articulated contact alignment, uncertain targets (`not t.found` or `t.warning`), or before an unverified release, use `dry_run=True` to verify reachability and call `robot.look()` before committing. Keep wrist orientation consistent across consecutive moves to conserve step budget.
3. **Skip redundant confirmation turns & follow motion notes**: Never spend a reply solely to call `robot.look()` or `print(robot.state())` after a clean free-space move (`m.ok` / `g.holding`)—the runtime already appends post-motion state. If a motion returns `BLOCKED`, `short of target`, or `NotExecuted`, read its `notes` and adjust clearance or approach angle rather than repeating the identical move.
"""

ROBODIVE_V2_PROMPT_W6B_GOLD = """

# Full-Duplex Streaming Execution Runtime (Balanced Move-First + Unobstructed View)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Move-First with unobstructed destination view**: Place `robot.measure(...)` calls near the top of the cell so they prefetch while streaming. Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Chain `approach -> descend -> gripper close -> if g.holding: lift` (and transit above the destination only when the destination is also cleanly localized: `dest.found and not dest.warning`) in the SAME concise cell (~5–12 lines) when the pick target is cleanly localized (`t.found and not t.warning`); if the destination has `dest.warning`, grasp and lift cleanly first before verifying the destination; if the destination is `not found`, move empty-handed above the destination region to localize it with an unobstructed wrist view BEFORE closing the gripper (a held object can occlude the wrist camera).
2. **Preserve precision on tight contacts & releases**: For tight/articulated contact alignment, uncertain targets (`not t.found` or `t.warning`), or before an unverified release, use `dry_run=True` to verify reachability and call `robot.look()` before committing. Keep wrist orientation consistent across consecutive moves to conserve step budget.
3. **Skip redundant confirmation turns & follow motion notes**: Never spend a reply solely to call `robot.look()` or `print(robot.state())` after a clean free-space move (`m.ok` / `g.holding`). If a motion returns `BLOCKED`, `short of target`, or `NotExecuted`, read its `notes` and adjust clearance or approach angle rather than repeating the identical move.
"""

ROBODIVE_V2_PROMPT_W5B_SWEET = """

# Full-Duplex Streaming Execution Runtime (Balanced Move-First)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Move-First pick-and-lift on localized targets**: Place `robot.measure(...)` calls near the top of the cell so they prefetch while streaming. Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Whenever your immediate pick target has `t.found` (without `t.warning`), chain `approach -> descend -> gripper close -> if g.holding: lift` (and move above the destination if its coordinates also have `t.found`) in the SAME concise cell (~5–12 lines) instead of ending Turn 1 with zero motion.
2. **Preserve precision on tight contacts & releases**: For tight/articulated contact alignment, uncertain targets (`not t.found` or `t.warning`), or before an unverified release, use `dry_run=True` to verify reachability and call `robot.look()` before committing. Keep wrist orientation consistent across consecutive moves to conserve step budget.
3. **Skip redundant confirmation turns & follow motion notes**: Never spend a reply solely to call `robot.look()` or `print(robot.state())` after a clean free-space move (`m.ok` / `g.holding`). If a motion returns `BLOCKED`, `short of target`, or `NotExecuted`, read its `notes` and adjust clearance or approach angle rather than repeating the identical move.
"""

ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE = """

# Full-Duplex Streaming Execution Runtime (Light Move-First + Inline Dry-Run)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Move-First on localized targets**: Place `robot.measure(...)` calls near the top of the cell so they prefetch while streaming. Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Rather than ending Turn 1 with zero motion, gate your initial approach on `if t.found and dest.found:` (or `if t.found:` when there is no separate destination) to execute at least the safe approach `robot.goto(...)` to the pick target in the same cell—whenever `dest.found` is True (even with a 1-view `dest.warning`), NEVER detour empty-handed to the destination; only when `not dest.found`, move empty-handed to an unobstructed vantage above the destination region first before approaching or grasping the pick target.
2. **Inline `dry_run=True` & preserve precision on tight contacts/releases**: Never spend an entire reply solely on `dry_run=True`—when verifying reachability with `dry_run=True`, execute the real move inline in the same cell (`if robot.goto(p, dry_run=True).ok: robot.goto(p)`). Never chain `gripper('close')`, transit, and `gripper('open')` in the same cell—confirm the grasp and observe the destination before releasing. Call `robot.look()` before tight/articulated contact or an unverified release (`t.warning` or `not t.found`), and avoid standalone `look()`-only turns when target geometry is already clear. Keep wrist orientation consistent across consecutive moves to conserve step budget.
3. **Avoid redundant confirmation turns**: Skip `look()`-only turns after clean, proprioceptively verified free-space moves (`m.ok` / `g.holding`). If a motion returns `BLOCKED`, `short of target`, or `NotExecuted`, read its `notes` and adjust clearance or approach angle rather than repeating the identical move—prefer a small local lift (`by=(0,0,+0.10)`) or pitch/approach change over `robot.home()`, which burns step budget.
"""

ROBODIVE_V2_PROMPT_W5_LIGHT = """

# Full-Duplex Streaming Execution Runtime (Light Move-First)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming:

1. **Move-First on localized targets**: Place `robot.measure(...)` calls near the top of the cell so they prefetch while streaming. Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Whenever your immediate pick target has `t.found`, execute at least the safe approach `robot.goto(...)` in the same cell rather than ending Turn 1 with zero motion.
2. **Preserve precision on tight contacts & releases**: Use `dry_run=True` to verify reachability and call `robot.look()` before tight/articulated contact or an unverified release (`t.warning` or `not t.found`). Keep wrist orientation consistent across consecutive moves to conserve step budget.
3. **Avoid redundant confirmation turns**: Skip `look()`-only turns after clean, proprioceptively verified free-space moves (`m.ok` / `g.holding`). If a motion returns `BLOCKED`, `short of target`, or `NotExecuted`, read its `notes` and adjust clearance or approach angle rather than repeating the identical move.
"""

ROBODIVE_V2_PROMPT_ARM_A = """

# Full-Duplex Streaming Execution Runtime

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming. Use these general execution practices to minimize round-trips while maintaining high precision:

1. **Move-First with per-stage checks (avoid zero-action turns)**: Place `robot.measure(...)` calls near the top of the cell so they prefetch concurrently while streaming. Check `Thing` validity with `t.found` (never access `t.ok` — `Thing` has `.found`, `.warning`, `.views`, `.center`, `.top`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). Decouple pick and place checks: as soon as your immediate pick target has `t.found`, execute the safe approach/pick/lift in the SAME cell—even if the destination still needs a closer `robot.look()` afterward.
2. **One cohesive sub-goal per concise cell**: Keep cells concise (~5–15 lines) and focused on one deterministic sub-goal guarded by proprioceptive checks (`m = robot.goto(...); if m.ok: ...; g = robot.gripper(...); if g.holding: ...`), rather than writing oversized 30-line multi-stage scripts or splitting single hops into separate turns. Prefer concise top-level statements (`;` or newlines) so earlier statements execute while later ones stream.
3. **Verify tight or constrained contacts before committing**: Before engaging a tight/articulated contact or an unverified release, use `dry_run=True` to verify reachability and call `robot.look()` when geometry is uncertain (`t.warning` or `not t.found`). Keep approach orientation consistent across consecutive moves to conserve step budget and avoid costly unnecessary wrist flips.
4. **Skip reflexive `look()`-only turns & follow runtime motion notes**: Call `robot.look()` intentionally (before unverified precision contact/release, on `not m.ok` / `not g.holding`, or to locate an unfound target)—not after clean, proprioceptively verified free-space moves. If a motion returns `BLOCKED` or `short of target`, inspect its `notes` and adjust clearance or approach angle rather than repeating the identical segment.
"""

ROBODIVE_V2_PROMPT_ARM_B = """

# Full-Duplex Streaming Execution Runtime (Fast Move-First Policy)

This runtime executes top-level Python statements incrementally as you stream them and prefetches perception queries concurrently with streaming. Every extra reply adds several seconds of cloud latency, so keep each cell concise and productive:

1. **Move-First on Turn 1**: Place initial `robot.measure(...)` calls at the top of Turn 1 so they prefetch concurrently. Check `Thing` validity with `t.found` (never `t.ok`; only `Move` has `.ok`/`.reached` and `Grip` has `.holding`). As soon as the pick target has `t.found`, immediately chain `approach -> descend -> gripper close -> if g.holding: lift` (and transit above the destination if its coordinates are also `found` without warning) in the SAME cell—do not end Turn 1 after only printing coordinates.
2. **Concise 1-subgoal cells with proprioceptive guards**: Keep cells concise (~5–15 lines) using top-level statements (`;` or newlines) guarded by `if m.ok:` and `if g.holding:`. If any check fails (`not m.ok` / `not g.holding`), stop immediately and call `robot.look()` to recover.
3. **Protect tight contacts and releases**: For tight/articulated contact alignment or uncertain geometry (`not t.found` or strong `t.warning`), check reachability with `dry_run=True` and call `robot.look()` at a pre-contact vantage before descending or releasing. Keep wrist orientation consistent across hops to conserve step budget.
4. **Skip redundant confirmation turns & read motion notes**: Never spend a reply solely to call `robot.look()` or `print(robot.state())` after a clean move. If a motion returns `BLOCKED` or `short of target`, read its `notes` and change clearance or approach geometry rather than retrying the identical segment.
"""

ROBODIVE_V2_PROMPT_W12_LEAN = """

# Concise Execution & Dual-Arm Note

- Keep each `python` cell concise and focused on one clear sub-goal (avoid oversized multi-stage scripts).
- When both arms can move collision-free in parallel, use `robot.both(left=dict(...), right=dict(...), together=False)` (`left`/`right` are `robot.goto` kwargs without `dry_run`, or `dict(grip='open'|'close')`; returns `.left`, `.right`, `.steps`).
- Place `robot.measure(...)` near the top of a cell; check `Thing` validity with `t.found` (only `Move` has `.ok`, `Grip` has `.holding`).
- Skip pure `robot.look()` or `robot.state()` confirmation turns after clean moves (verify only tight contact or anomalies).
"""

ROBODIVE_V2_PROMPT_W12_CHAIN_LEAN = """

# Concise Chained Execution

- Chain clear sub-steps in one concise cell (`measure -> approach -> descend -> close -> if holding: lift`) and inline `if goto(..., dry_run=True).ok: goto(...)` (max 2–3 `dry_run` probes/cell—read the returned reachable hint instead of grid-search loops; skip probe/look-only turns when clear).
- Use `robot.both(left=dict(...), right=dict(...))` when two arms can act collision-free in parallel.
- Check `Thing` with `t.found`; keep code compact and stop to `robot.look()` on tight contact, `BLOCKED`, or slip.
"""

ROBODIVE_V2_TWO_HANDS_API_NOTE = """

## Coordinated Dual-Arm API (`two_hands=True`)

- `robot.both(left=None, right=None, together=False)`: Moves both arms concurrently in the same simulation steps (costing `max(steps_left, steps_right)` rather than their sum).
  - `left` and `right` are dicts of `robot.goto` keyword arguments (without `dry_run`), e.g. `dict(xyz=(x, y, z), pitch=90)` or `dict(by=(0, 0, 0.1))`, or `dict(grip='close')` / `dict(grip='open')` for gripper-only actuation; omit either side to move one arm.
  - Set `together=True` when both arms should start and finish on the same step (synchronized bimanual motion); leave `together=False` for independent parallel motions.
  - Returns `Both` with `.left`, `.right` (`Move` or `Grip`), and `.steps`.
  - Prefer `robot.both(...)` whenever two arms can approach, grasp, lift, transit, or retract independently and collision-free in parallel, instead of executing serial single-arm moves across separate turns.
  - Pure kinematic envelope note: at elevated `z >= 0.98m` or far forward reach, steep downward `pitch=90` often hits wrist/elbow limits (prefer `pitch=45..65` or lower `z` and verify boundary poses with `dry_run=True`); maximum jaw opening is `~88mm` (grip across the narrower axis).
  - Workspace hygiene: retract an idle arm cleanly when it obstructs the active arm's transit or camera view, and avoid releasing while the gripper is still moving.
"""


def build_robodive_v2_harness_addendum(
    *,
    prompt_profile: str,
    enable_compound_cell_prompt: bool,
    two_hands: bool,
) -> str:
    """Build the static, immutable RoboDive v2 system-prompt addendum (empty when disabled)."""
    if not enable_compound_cell_prompt:
        return ""
    prof = str(prompt_profile or "arm_a").strip().lower()
    if prof == "off":
        return ""
    parts: List[str] = []
    if prof == "w5_light":
        parts.append(ROBODIVE_V2_PROMPT_W5_LIGHT)
    elif prof == "w5_light_inline":
        parts.append(ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE)
    elif prof == "w9g_gold_inline":
        parts.append(ROBODIVE_V2_PROMPT_W9G_GOLD_INLINE)
    elif prof == "w9c_two_phase":
        parts.append(ROBODIVE_V2_PROMPT_W9C_TWO_PHASE)
    elif prof == "w9b_concise_fast":
        parts.append(ROBODIVE_V2_PROMPT_W9B_CONCISE_FAST)
    elif prof == "w9_concise_safe":
        parts.append(ROBODIVE_V2_PROMPT_W9_CONCISE_SAFE)
    elif prof == "w12_chain_lean":
        # Wave 12.4 (#233/#241): 3-line ~440-char chaining prompt preserving -40% turn compression
        # without 2,939-char w8d_rd_concise thinking bloat (returns early without TWO_HANDS_API_NOTE).
        return ROBODIVE_V2_PROMPT_W12_CHAIN_LEAN
    elif prof == "w12_lean":
        # Ultra-lean anti-bloat prompt (#141/#142): already embeds the 1-line `robot.both(...)` API
        # so we intentionally return early without appending the 10-line TWO_HANDS_API_NOTE!
        return ROBODIVE_V2_PROMPT_W12_LEAN
    elif prof == "w8d_rd_concise":
        parts.append(ROBODIVE_V2_PROMPT_W8D_RD_CONCISE)
    elif prof == "w8d_concise":
        parts.append(ROBODIVE_V2_PROMPT_W8D_CONCISE)
    elif prof == "w8_fast":
        parts.append(ROBODIVE_V2_PROMPT_W8_FAST)
    elif prof == "w6b_gold":
        parts.append(ROBODIVE_V2_PROMPT_W6B_GOLD)
    elif prof in ("w5b_sweet", "w5b_gold"):
        parts.append(ROBODIVE_V2_PROMPT_W5B_SWEET)
    elif prof in ("arm_b", "arm_c", "w4b_fast", "w5_fast"):
        parts.append(ROBODIVE_V2_PROMPT_ARM_B)
    else:
        parts.append(ROBODIVE_V2_PROMPT_ARM_A)
    if two_hands:
        parts.append(ROBODIVE_V2_TWO_HANDS_API_NOTE)
    return "".join(parts)


def _compact_cell_error(error_text: Optional[str]) -> str:
    """Strip internal framework stack frames from REPL tracebacks (keeps cell line + exception)."""
    raw = str(error_text or "").strip()
    if not raw or "Traceback (most recent call last):" not in raw:
        return raw
    lines = raw.splitlines()
    out: List[str] = []
    skip_next_code_line = False
    for ln in lines:
        if ln.lstrip().startswith('File "') and (
            "/hexashell/" in ln or "/robodive_v2/" in ln or "/site-packages/" in ln
        ):
            skip_next_code_line = True
            continue
        if skip_next_code_line and ln.startswith("    "):
            skip_next_code_line = False
            continue
        skip_next_code_line = False
        out.append(ln)
    return "\n".join(out).strip() or raw


def _format_compact_post_motion_state(fk: Optional[Mapping[str, Any]]) -> str:
    """Deterministic 1-line post-motion EE pose + holding footer (~18 tokens, append-only)."""
    if not isinstance(fk, Mapping) or not fk:
        return ""
    arms = fk.get("arms")
    if isinstance(arms, Mapping) and arms:
        parts: List[str] = []
        for ak in sorted(arms.keys()):
            st = arms.get(ak)
            if not isinstance(st, Mapping):
                continue
            at = st.get("at")
            if isinstance(at, (list, tuple)) and len(at) >= 3:
                h = st.get("holding")
                hs = f" hold={bool(h)}" if h is not None else ""
                parts.append(f"{ak}=({float(at[0]):.3f},{float(at[1]):.3f},{float(at[2]):.3f}){hs}")
        return ("state: " + " | ".join(parts)) if parts else ""
    at = fk.get("at")
    if isinstance(at, (list, tuple)) and len(at) >= 3:
        h = fk.get("holding")
        hs = f" holding={bool(h)}" if h is not None else ""
        return f"state: at=({float(at[0]):.3f},{float(at[1]):.3f},{float(at[2]):.3f}){hs}"
    return ""


def validate_openai_message_sequence(messages: Sequence[Mapping[str, Any]]) -> None:
    """Strictly validate OpenAI Chat Completions tool_call -> tool message pairing.

    Raises `ValueError` if any `assistant(tool_calls)` is followed by a non-`tool`
    message before all of its `tool_call_id`s are answered, or if an orphan `tool`
    message appears.
    """
    pending_ids: List[str] = []
    for i, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        if role == "tool":
            tcid = str(msg.get("tool_call_id") or "")
            if not pending_ids or tcid not in pending_ids:
                raise ValueError(
                    f"Invalid OpenAI sequence at index {i}: unexpected tool_call_id={tcid!r} "
                    f"(pending={pending_ids!r})"
                )
            pending_ids.remove(tcid)
            continue

        if pending_ids:
            raise ValueError(
                f"Invalid OpenAI sequence at index {i}: role={role!r} appeared while "
                f"tool_calls {pending_ids!r} remained unanswered"
            )

        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                pending_ids = [str(tc.get("id") or "") for tc in tcs]

    if pending_ids:
        raise ValueError(
            f"Invalid OpenAI sequence: trailing assistant tool_calls {pending_ids!r} have no tool responses"
        )


def build_k2_standby_messages_snapshot(
    base_wire: Sequence[Mapping[str, Any]],
    *,
    inflight_call_id: str,
    inflight_code: str,
    motion_name: str,
    pred_fk: Mapping[str, Any],
    partial_stdout: str = "",
) -> List[Dict[str, Any]]:
    """Build a 100% OpenAI-legal deep-copied snapshot for K=2 standby planning.

    Never mutates `base_wire` or the live `Conversation` (preserves append-only KV-cache).
    Handles BOTH:
    - Case A (non-streaming / committed standby execution): trailing `assistant(tool_calls)`
      already exists in `base_wire` with unanswered `tool_call_id`s -> completes every
      unanswered `tool_call_id` with a synthetic in-flight `role: "tool"` result.
    - Case B (streaming AST execution before `conv.assistant(...)` is appended): appends a
      complete `assistant(tool_calls) -> tool` pair reflecting the active in-flight cell so
      K=2 standby sees the exact motion currently executing.
    """
    snap: List[Dict[str, Any]] = copy.deepcopy(list(base_wire))
    out_snip = str(partial_stdout or "").strip()
    if len(out_snip) > 1200:
        out_snip = out_snip[-1200:]
    out_prefix = f"Completed pre-motion output from this cell:\n{out_snip}\n" if out_snip else ""
    placeholder = (
        f"{out_prefix}"
        f"[In-flight async_cruise motion {motion_name} -> predicted terminal pose {dict(pred_fk)}; "
        "assuming this cell completes cleanly (reached target and holding securely if grasping), "
        "write the next executable Python cell directly using your known measured 3D coordinates "
        "without redundant look()-only confirmation turns. Do not include irreversible gripper "
        "open/release calls in this speculative cell; focus on safe transit, approach, hover, or grasp prep.]"
    )

    # Check if there is a trailing assistant(tool_calls) with unanswered tool_call_ids
    unanswered: List[str] = []
    last_assistant_idx: Optional[int] = None
    for idx in range(len(snap) - 1, -1, -1):
        role = str(snap[idx].get("role") or "")
        if role == "tool":
            continue
        if role == "assistant" and (snap[idx].get("tool_calls") or []):
            last_assistant_idx = idx
        break

    if last_assistant_idx is not None:
        all_ids = [str(tc.get("id") or "") for tc in (snap[last_assistant_idx].get("tool_calls") or [])]
        answered = {
            str(m.get("tool_call_id") or "")
            for m in snap[last_assistant_idx + 1 :]
            if str(m.get("role") or "") == "tool"
        }
        unanswered = [cid for cid in all_ids if cid not in answered]

    if unanswered:
        for cid in unanswered:
            snap.append({"role": "tool", "tool_call_id": cid, "content": placeholder})
    else:
        call_id = str(inflight_call_id or "call_inflight_k2")
        code_body = str(inflight_code or f"# in-flight {motion_name}")
        snap.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps({"code": code_body}, ensure_ascii=False),
                        },
                    }
                ],
            }
        )
        snap.append({"role": "tool", "tool_call_id": call_id, "content": placeholder})

    validate_openai_message_sequence(snap)
    return snap


class LatestFrameHub:
    """Doppio-inspired single-slot latest-frame & monotonic frame-sequence bus.

    Maintains ONE authoritative monotonic `frame_seq` across StreamedCellExecutor (speculative
    prefetch), DuplexDispatchInterceptor (`sync_settle_barrier` + `invalidate_before`), and
    System-1 monitoring. Heartbeat ticks never advance `real_change_seq`.
    """

    def __init__(self, *, clock: Optional[Callable[[], float]] = None) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._frame_seq: int = 1
        self._real_change_seq: int = 1
        self._latest: FrameObsSnapshot = FrameObsSnapshot(
            frame_id=1,
            mono_ts=mono_now(clock),
            sim_step=0,
            generation=0,
        )

    def current_seq(self) -> int:
        with self._lock:
            return self._frame_seq

    def latest_snapshot(self) -> FrameObsSnapshot:
        with self._lock:
            return self._latest

    def advance_after_motion(self, *, sim_step: int = 0, generation: int = 0) -> int:
        """Record motion end at the pre-advance `end_fid` and advance hub to `end_fid + 1`.

        Returns `end_fid` so callers can call:
          `safety.record_motion_completed(end_fid)`
          `sys1_perception.invalidate_before(end_fid + 1)`
        while all subsequent Turn-(t+1) prefetches immediately read `current_seq() == end_fid + 1`
        (preventing post-motion Turn 2+ prefetches from being silently dropped!).
        """
        now = mono_now(self._clock)
        with self._lock:
            end_fid = self._frame_seq
            next_fid = end_fid + 1
            self._frame_seq = next_fid
            self._real_change_seq = next_fid
            self._latest = FrameObsSnapshot(
                frame_id=next_fid,
                mono_ts=now,
                sim_step=int(sim_step),
                generation=int(generation),
            )
            return end_fid


@dataclass
class StatementExecOutcome:
    """Outcome of running one streamed statement against a persistent REPL kernel."""

    output: str = ""
    error: Optional[str] = None
    stopped: bool = False
    restarted: bool = False
    elapsed_s: float = 0.0
    calls: List[Dict[str, Any]] = field(default_factory=list)


class RealtimeHoldStillTicker:
    """Isolated 20 Hz hold-still ticker for `clock_mode='realtime_hold_still_20hz'` ONLY.

    Advances simulation physics during stationary cloud waits so sync baseline and
    RoboDive v2 can be compared head-to-head when targets move while System-2 thinks.
    Serializes every simulator step through `dispatch_lock` and supports synchronous
    `pause()` before any streamed REPL statement runs, guaranteeing ZERO concurrent
    simulator re-entry. NEVER activated in `official_stepped` mode.
    """

    def __init__(
        self,
        step_fn: Callable[[], None],
        *,
        hz: float = 20.0,
        stop_cond: Callable[[], bool] = lambda: False,
        is_busy: Callable[[], bool] = lambda: False,
        dispatch_lock: Optional[threading.RLock] = None,
    ) -> None:
        self._step_fn = step_fn
        self._hz = max(1.0, float(hz))
        self._dt = 1.0 / self._hz
        self._stop_cond = stop_cond
        self._is_busy = is_busy
        self._dispatch_lock = dispatch_lock or threading.RLock()
        self._stop_ev = threading.Event()
        self._paused_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.steps_ticked: int = 0
        self.expected_ticks: int = 0
        self.unpaused_wait_s: float = 0.0
        self.tick_errors: int = 0
        self.last_error: Optional[str] = None
        self.pause_count: int = 0
        self.pause_reasons: Dict[str, int] = {}

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_ev.clear()
        self._paused_ev.clear()

        def _loop() -> None:
            prev_t = time.monotonic()
            next_t = prev_t + self._dt
            consec_errors = 0
            while not self._stop_ev.is_set() and not self._stop_cond():
                wait_s = next_t - time.monotonic()
                if wait_s > 0:
                    if self._stop_ev.wait(wait_s):
                        now_end = time.monotonic()
                        if not self._paused_ev.is_set() and not self._is_busy():
                            self.unpaused_wait_s += max(0.0, now_end - prev_t)
                        break
                now_t = time.monotonic()
                elapsed_slice = max(0.0, now_t - prev_t)
                prev_t = now_t
                if self._stop_ev.is_set() or self._stop_cond():
                    break
                if self._paused_ev.is_set() or self._is_busy():
                    next_t = now_t + self._dt
                    continue
                self.unpaused_wait_s += elapsed_slice
                self.expected_ticks += 1
                with self._dispatch_lock:
                    if self._stop_ev.is_set() or self._paused_ev.is_set() or self._stop_cond() or self._is_busy():
                        next_t = time.monotonic() + self._dt
                        continue
                    try:
                        self._step_fn()
                        self.steps_ticked += 1
                        consec_errors = 0
                    except Exception as exc:
                        if type(exc).__name__ == "Stop" or self._stop_cond():
                            break
                        self.tick_errors += 1
                        self.last_error = f"{type(exc).__name__}: {exc}"
                        consec_errors += 1
                        if consec_errors >= 5:
                            break
                next_t += self._dt

        self._thread = threading.Thread(target=_loop, name="robodive-20hz-stress", daemon=True)
        self._thread.start()

    def pause(self, reason: str = "exec") -> None:
        """Synchronously pause hold-still ticking and wait for any in-flight step to finish."""
        self.pause_count += 1
        self.pause_reasons[reason] = self.pause_reasons.get(reason, 0) + 1
        self._paused_ev.set()
        with self._dispatch_lock:
            pass

    def telemetry_dict(self) -> Dict[str, Any]:
        wall_exp = int(round(self.unpaused_wait_s * self._hz))
        return {
            "hz": float(self._hz),
            "steps_ticked": int(self.steps_ticked),
            "expected_ticks": int(self.expected_ticks),
            "wall_expected_ticks": wall_exp,
            "unpaused_wait_s": round(float(self.unpaused_wait_s), 4),
            "delivery_ratio_wall": round(float(self.steps_ticked) / float(wall_exp), 4) if wall_exp > 0 else 1.0,
            "tick_errors": int(self.tick_errors),
            "pause_count": int(self.pause_count),
            "pause_reasons": dict(self.pause_reasons),
            "last_error": self.last_error,
        }

    def resume(self) -> None:
        self._paused_ev.clear()

    def stop(self) -> None:
        self._stop_ev.set()
        self._paused_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


class DuplexDispatchInterceptor:
    """Wraps `session.dispatch` to enforce zero-sim-depth, safety tiers, prefetch hits, and timing."""

    def __init__(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        *,
        config: DuplexConfig,
        safety: SafetyBoundaryController,
        tracker: LatencyBreakdownTracker,
        sys1_perception: Optional[Sys1PerceptionProtocol] = None,
        get_current_fk: Optional[Callable[[], Mapping[str, Any]]] = None,
        get_latest_frame: Optional[Callable[[], Optional[FrameObsSnapshot]]] = None,
        on_motion_completed_fid: Optional[Callable[[], int]] = None,
        settle_step_fn: Optional[Callable[[], Optional[FrameObsSnapshot]]] = None,
        on_async_cruise_enter: Optional[Callable[[str, tuple, dict], None]] = None,
        on_before_dispatch: Optional[Callable[[str, tuple, dict, bool], None]] = None,
        on_after_dispatch: Optional[Callable[[str, tuple, dict, Any, bool], None]] = None,
        on_runtime_state_mutation: Optional[Callable[[str, str], None]] = None,
        sys0_manages_gripper_commit_lock: bool = False,
        dispatch_lock: Optional[threading.RLock] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._raw_dispatch = raw_dispatch
        self.cfg = config
        self.safety = safety
        self.tracker = tracker
        self.sys1_perception = sys1_perception
        self._get_current_fk = get_current_fk
        self._get_latest_frame = get_latest_frame
        self._on_motion_completed_fid = on_motion_completed_fid
        self._settle_step_fn = settle_step_fn
        self._on_async_cruise_enter = on_async_cruise_enter
        self._on_before_dispatch = on_before_dispatch
        self._on_after_dispatch = on_after_dispatch
        self._on_runtime_state_mutation = on_runtime_state_mutation
        self._sys0_manages_gripper_commit_lock = bool(sys0_manages_gripper_commit_lock)
        self._dispatch_lock = dispatch_lock or threading.RLock()
        self._clock = clock
        self._frame_counter: int = 0
        self.saw_motion_in_cell: bool = False
        self.saw_settle_barrier_in_cell: bool = False
        self.saw_post_motion_barrier_in_cell: bool = False
        self.saw_post_motion_measure_in_cell: bool = False
        self.saw_any_measure_or_find_in_cell: bool = False
        self.last_motion_clean: bool = True
        self.last_turn_hard_anomaly: bool = False
        self.last_grasp_empty: bool = False
        self.last_frame_valid: bool = True
        self.last_motion_arm: Optional[str] = None
        self.motion_goto_count: int = 0
        self.motion_in_flight: bool = False
        # ER-11 (#380): online wall-clock motion speed calibration (`wall_s_per_m` EMA) so K=2
        # true-overlap admission works accurately across BOTH fast single-arm (~7 s/m) AND
        # slower dual-arm physics/rendering (~25 s/m) without benchmark hardcoding!
        self.wall_s_per_m_ema: float = 0.0
        # Wave-7b Bug 3 (#379): runtime irreversible release guard for K=2 speculative standby cells
        # (catches hidden helper-function `gripper('open')` / `goto(..., grip=...)` / `both(grip=...)` calls!).
        self.k2_block_irreversible_release: bool = False
        # Wave-8c Codex P0-1: per-arm runtime grasp/release/home/contact revision counters & cell flags
        # (immune to user-defined helper functions like `grip(R, 'open')` that hide from static AST!).
        self.grasp_rev_by_arm: Dict[str, int] = {}
        self.release_rev_by_arm: Dict[str, int] = {}
        # Wave-9d (#624/#625): track per-arm initial grasp width_m to distinguish thin-walled rims
        # (< 1.2 cm, where upstream armhost emits false "slipped out" notes while still pinched) from
        # solid thick objects (>= 1.2 cm) that require immediate P0-A carry-slip cell abort!
        self.last_grasp_width_m_by_arm: Dict[str, Optional[float]] = {}
        self.home_rev: int = 0
        self.contact_rev: int = 0
        self.saw_runtime_release_in_cell: bool = False
        self.saw_runtime_close_in_cell: bool = False
        self.saw_runtime_home_in_cell: bool = False
        self.saw_runtime_contact_in_cell: bool = False
        self.saw_runtime_slip_in_cell: bool = False
        self._slip_blind_block_active: bool = False
        self.last_slip_abort_reason: Optional[str] = None

    def reset_cell_flags(self) -> None:
        self.saw_motion_in_cell = False
        self.saw_settle_barrier_in_cell = False
        self.saw_post_motion_barrier_in_cell = False
        self.saw_post_motion_measure_in_cell = False
        self.saw_any_measure_or_find_in_cell = False
        self.last_motion_clean = True
        self.last_turn_hard_anomaly = False
        self.last_grasp_empty = False
        self.last_frame_valid = True
        self.last_motion_arm = None
        self.motion_goto_count = 0
        self.motion_in_flight = False
        self.saw_runtime_release_in_cell = False
        self.saw_runtime_close_in_cell = False
        self.saw_runtime_home_in_cell = False
        self.saw_runtime_contact_in_cell = False
        self.saw_runtime_slip_in_cell = False
        self._slip_blind_block_active = False
        self.last_slip_abort_reason = None

    @staticmethod
    def _classify_single_grip_val(val: Any) -> Tuple[bool, bool]:
        """Classify a single grip argument (matches HexaShell `armhost.py:589,898-909`: bool True -> open, >0.05 -> open)."""
        if isinstance(val, bool):
            return (True, False) if val else (False, True)
        if isinstance(val, str):
            s = val.strip().lower()
            if s in ("open", "opened"):
                return True, False
            if s in ("close", "closed", "light"):
                return False, True
            try:
                fval = float(s)
                return (True, False) if fval > 0.05 else (False, True)
            except ValueError:
                return False, False
        if isinstance(val, (int, float)):
            return (True, False) if float(val) > 0.05 else (False, True)
        return False, False

    @classmethod
    def _classify_runtime_grip_ops_by_arm(cls, op: str, args: tuple, kwargs: dict) -> Dict[str, Tuple[bool, bool]]:
        """Per-arm gripper open/close classification (Wave-10 Codex #4 P0-D: independent left/right state!)."""
        per_arm: Dict[str, Tuple[bool, bool]] = {}

        def _merge(arm_k: str, val: Any) -> None:
            o, c = cls._classify_single_grip_val(val)
            if o or c:
                po, pc = per_arm.get(arm_k, (False, False))
                per_arm[arm_k] = (po or o, pc or c)

        if op == "gripper":
            arm_k = "single"
            for a in args:
                if isinstance(a, str) and a.strip().lower() in ("left", "right"):
                    arm_k = a.strip().lower()
            if isinstance(kwargs.get("arm"), str) and kwargs["arm"].strip().lower() in ("left", "right"):
                arm_k = kwargs["arm"].strip().lower()
            for a in args:
                if not (isinstance(a, str) and a.strip().lower() in ("left", "right")):
                    _merge(arm_k, a)
            for kw_k in ("action", "cmd", "state", "width", "grip", "opening"):
                if kw_k in kwargs:
                    _merge(arm_k, kwargs.get(kw_k))
        elif op in ("goto", "arc"):
            arm_k = "single"
            if len(args) >= 1 and isinstance(args[0], str) and args[0].strip().lower() in ("left", "right"):
                arm_k = args[0].strip().lower()
            elif isinstance(kwargs.get("arm"), str) and kwargs["arm"].strip().lower() in ("left", "right"):
                arm_k = kwargs["arm"].strip().lower()
            for kw_k in ("grip", "gripper", "opening"):
                if kw_k in kwargs and kwargs.get(kw_k) is not None:
                    _merge(arm_k, kwargs.get(kw_k))
        elif op == "both":
            for idx_a, arm_k in enumerate(("left", "right")):
                sp = kwargs.get(arm_k) if arm_k in kwargs else (args[idx_a] if len(args) > idx_a else None)
                if isinstance(sp, Mapping):
                    for kw_k in ("grip", "gripper", "opening"):
                        if kw_k in sp and sp.get(kw_k) is not None:
                            _merge(arm_k, sp.get(kw_k))
        return per_arm

    @classmethod
    def _classify_runtime_grip_ops(cls, op: str, args: tuple, kwargs: dict) -> Tuple[bool, bool, str]:
        """Normalize gripper open/close across ALL motion APIs (`gripper`, `both`, `goto`, AND `arc`)."""
        per_arm = cls._classify_runtime_grip_ops_by_arm(op, args, kwargs)
        has_open = any(o for o, _ in per_arm.values())
        has_close = any(c for _, c in per_arm.values())
        if len(per_arm) == 1:
            arm = next(iter(per_arm.keys()))
        elif op == "both":
            arm = "bimanual"
        else:
            arm = "single"
            if args and isinstance(args[0], str) and args[0].strip().lower() in ("left", "right"):
                arm = args[0].strip().lower()
            elif isinstance(kwargs.get("arm"), str) and kwargs["arm"].strip().lower() in ("left", "right"):
                arm = kwargs["arm"].strip().lower()
        return has_open, has_close, arm

    @staticmethod
    def _detect_move_slip(
        op: str,
        res: Any,
        pre_fk: Optional[Mapping[str, Any]],
        post_fk: Optional[Mapping[str, Any]],
        *,
        intentional_release: bool = False,
        intentional_release_arms: Optional[set[str]] = None,
    ) -> Tuple[bool, str, Tuple[str, ...]]:
        """Wave-9/Wave-11 Codex #2/#5 P0-A/P0-D: detect live carry slip with exact per-arm attribution.

        Returns `(slipped, reason, slipped_arms)` so mixed left-open/right-drop NEVER attributes
        mutations to the wrong arm and left's thin grasp NEVER masks right's dropped solid grasp!
        """
        rel_arms: set[str] = set(intentional_release_arms or ())
        if intentional_release and not rel_arms and op != "both":
            rel_arms.add("single")
        slipped_arms: List[str] = []
        reasons: List[str] = []
        moves_to_check: List[Tuple[str, Any]] = []
        if res is not None:
            if op == "both":
                sub_l = getattr(res, "left", None)
                sub_r = getattr(res, "right", None)
                if sub_l is not None or sub_r is not None:
                    if sub_l is not None:
                        moves_to_check.append(("left", sub_l))
                    if sub_r is not None:
                        moves_to_check.append(("right", sub_r))
                else:
                    moves_to_check.append(("bimanual", res))
            else:
                res_arm = getattr(res, "arm", None)
                lbl = str(res_arm).strip().lower() if isinstance(res_arm, str) and res_arm.strip().lower() in ("left", "right") else "single"
                moves_to_check.append((lbl, res))
        for arm_lbl, mv in moves_to_check:
            if arm_lbl in rel_arms:
                continue
            if bool(getattr(mv, "dropped", False)):
                if arm_lbl not in slipped_arms:
                    slipped_arms.append(arm_lbl)
                reasons.append(f"move_dropped_flag:{arm_lbl}")
                continue
            for n_txt in (getattr(mv, "notes", None) or ()):
                nl = str(n_txt).lower()
                if (
                    "slipped out" in nl
                    or "lost grasp" in nl
                    or "no longer holding" in nl
                    or "object dropped" in nl
                    or "fell out" in nl
                ):
                    if arm_lbl not in slipped_arms:
                        slipped_arms.append(arm_lbl)
                    reasons.append(f"move_notes_slipped_out:{arm_lbl}")
                    break
        if isinstance(pre_fk, Mapping) and isinstance(post_fk, Mapping):
            pre_arms = pre_fk.get("arms") if isinstance(pre_fk.get("arms"), Mapping) else None
            post_arms = post_fk.get("arms") if isinstance(post_fk.get("arms"), Mapping) else None
            if pre_arms and post_arms:
                for ak, pv in pre_arms.items():
                    ak_low = str(ak).strip().lower()
                    if ak_low in rel_arms:
                        continue
                    av = post_arms.get(ak)
                    if (
                        isinstance(pv, Mapping)
                        and isinstance(av, Mapping)
                        and pv.get("holding") is True
                        and av.get("holding") is False
                    ):
                        if ak_low not in slipped_arms:
                            slipped_arms.append(ak_low)
                        reasons.append(f"holding_lost:{ak_low}")
            elif (not intentional_release) and ("single" not in rel_arms) and pre_fk.get("holding") is True and post_fk.get("holding") is False:
                if "single" not in slipped_arms:
                    slipped_arms.append("single")
                reasons.append("holding_lost:single")
        if slipped_arms:
            return True, ";".join(reasons), tuple(slipped_arms)
        return False, "", ()

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        op = str(name or "").strip().lower()

        # Hard zero-sim-depth redline guard
        if op == "depth":
            raise ComplianceError("Zero-sim-depth redline violation: robot.depth() is forbidden in RoboDive v2")

        cur_fk = self._get_current_fk() if self._get_current_fk is not None else None
        tier = classify_call_safety(op, args, kwargs, current_fk=cur_fk, config=self.cfg)

        # Perception calls: enforce sync_settle_barrier after motion + check speculative SAM 3 prefetch
        # (Wave-9e Codex #3 P0-A: sensing is permitted while slip latch is active, but does NOT clear
        # the intra-cell blind-motion block — only the next turn's replan boundary resets it!)
        if op in ("find", "measure"):
            self.saw_settle_barrier_in_cell = True
            self.saw_any_measure_or_find_in_cell = True
            if self.saw_motion_in_cell:
                self.saw_post_motion_barrier_in_cell = True
                self.saw_post_motion_measure_in_cell = True
            if self.saw_motion_in_cell and self._get_latest_frame is not None:
                self.safety.acquire_settle_barrier(
                    self._get_latest_frame,
                    settle_step_fn=self._settle_step_fn,
                )
            cached = self._try_consume_prefetch(op, args, kwargs)
            if cached is not None:
                if self._on_after_dispatch is not None:
                    self._on_after_dispatch(op, args, kwargs, cached, False)
                return cached
            with self.safety.guard_tier("sync_settle_barrier"):
                with self.tracker.span("perception_wait"):
                    with self._dispatch_lock:
                        result = self._raw_dispatch(name, args, kwargs)
            if self._on_after_dispatch is not None:
                self._on_after_dispatch(op, args, kwargs, result, False)
            return result

        # Render / camera image capture calls (permitted while slip latch is active; does NOT clear it!)
        if op in ("look", "look_from", "image"):
            self.saw_settle_barrier_in_cell = True
            if self.saw_motion_in_cell:
                self.saw_post_motion_barrier_in_cell = True
            if self.saw_motion_in_cell and self._get_latest_frame is not None:
                self.safety.acquire_settle_barrier(
                    self._get_latest_frame,
                    settle_step_fn=self._settle_step_fn,
                )
            with self.safety.guard_tier("sync_settle_barrier"):
                with self.tracker.span("render"):
                    with self._dispatch_lock:
                        return self._raw_dispatch(name, args, kwargs)

        # Dry-run planning check (zero motion, no sim steps)
        if kwargs.get("dry_run") is True:
            with self.tracker.span("sys0_plan"):
                with self._dispatch_lock:
                    return self._raw_dispatch(name, args, kwargs)

        # Motion calls
        if op in ("goto", "gripper", "home", "wait", "arc", "both"):
            # Wave-9d/9e Codex #2/#3 P0-A intra-statement slip guard: if a held solid object already
            # slipped out earlier in this cell, block ALL subsequent blind motions (`goto`, `gripper`,
            # `arc`, `both`, `home`) until System-2 replans on the next turn (sensing still allowed)!
            if self._slip_blind_block_active and op in ("goto", "gripper", "arc", "both", "home"):
                from hexashell.kernel.host import CallFailed

                raise CallFailed(
                    "RobotError",
                    "carry_slip_detected: the held object slipped out during the previous move; "
                    "subsequent blind motions in this cell were aborted — look() to locate it first.",
                )
            # Wave-7b Bug 3 + Wave-8c/10 Codex P0-1/P0-D: per-arm runtime grip classification
            # (covers `gripper`, `both`, `goto`, `arc`, bool `True`, float strings, independent left/right!)
            rt_by_arm = self._classify_runtime_grip_ops_by_arm(op, args, kwargs)
            rt_open, rt_close, rt_arm = self._classify_runtime_grip_ops(op, args, kwargs)
            rt_open_arms = {ak for ak, (o, _c) in rt_by_arm.items() if o}
            rt_contact = bool(kwargs.get("contact", False)) or (
                op == "both"
                and any(
                    isinstance(kwargs.get(ak) if ak in kwargs else (args[i] if len(args) > i else None), Mapping)
                    and bool((kwargs.get(ak) if ak in kwargs else args[i]).get("contact", False))
                    for i, ak in enumerate(("left", "right"))
                )
            )
            if self.k2_block_irreversible_release and rt_open:
                raise RuntimeError(
                    "K=2 speculative standby blocked at runtime from executing irreversible "
                    "gripper open/release; replan with a fresh visual observation."
                )
            # Track runtime foreground state mutations INDEPENDENTLY per arm (Wave-11 Codex #5 P0-D:
            # opening left NEVER clears right's grasp width or attributes mutations to right!)
            if rt_open:
                self.saw_runtime_release_in_cell = True
                for ak_o in sorted(rt_open_arms or {rt_arm}):
                    self.release_rev_by_arm[ak_o] = self.release_rev_by_arm.get(ak_o, 0) + 1
                    self.last_grasp_width_m_by_arm[ak_o] = None
                    if self._on_runtime_state_mutation is not None:
                        self._on_runtime_state_mutation("release", ak_o)
            if rt_close:
                self.saw_runtime_close_in_cell = True
                rt_close_arms = {ak for ak, (_o, c) in rt_by_arm.items() if c} or {rt_arm}
                for ak_c in sorted(rt_close_arms):
                    self.grasp_rev_by_arm[ak_c] = self.grasp_rev_by_arm.get(ak_c, 0) + 1
                    if self._on_runtime_state_mutation is not None:
                        self._on_runtime_state_mutation("close", ak_c)
            if op == "home":
                self.saw_runtime_home_in_cell = True
                self.home_rev += 1
                if self._on_runtime_state_mutation is not None:
                    self._on_runtime_state_mutation("home", "all")
            if rt_contact:
                self.saw_runtime_contact_in_cell = True
                self.contact_rev += 1
                if self._on_runtime_state_mutation is not None:
                    self._on_runtime_state_mutation("contact", rt_arm)
            self.saw_motion_in_cell = True
            if op in ("goto", "both"):
                self.motion_goto_count += 1
            commit_locked = tier == "commit_lock"
            if op == "gripper" and self._sys0_manages_gripper_commit_lock:
                # Sys0LiveMotionHook runs its Pre-Close/Pre-Open pure-RGB check BEFORE
                # entering commit_lock, then guarded_raw_dispatch locks commit_lock around
                # the actual gripper actuation.
                if self._on_before_dispatch is not None:
                    self._on_before_dispatch(op, args, kwargs, False)
                self.motion_in_flight = True
                try:
                    with self.tracker.span("sim_motion"):
                        with self._dispatch_lock:
                            result = self._raw_dispatch(name, args, kwargs)
                finally:
                    self.motion_in_flight = False
            else:
                with self.safety.guard_tier(tier):
                    if self._on_before_dispatch is not None:
                        self._on_before_dispatch(op, args, kwargs, commit_locked)
                    self.motion_in_flight = True
                    t_mot0 = mono_now(self._clock)
                    try:
                        if tier == "async_cruise" and self._on_async_cruise_enter is not None:
                            self._on_async_cruise_enter(name, args, kwargs)
                        with self.tracker.span("sim_motion"):
                            with self._dispatch_lock:
                                result = self._raw_dispatch(name, args, kwargs)
                    finally:
                        self.motion_in_flight = False
                    if op in ("goto", "both") and cur_fk is not None and self._get_current_fk is not None:
                        t_mot_dt = max(0.0, mono_now(self._clock) - t_mot0)
                        try:
                            after_fk = self._get_current_fk()
                            p0 = cur_fk.get("at")
                            p1 = after_fk.get("at") if isinstance(after_fk, Mapping) else None
                            if (
                                isinstance(p0, (list, tuple))
                                and len(p0) >= 3
                                and isinstance(p1, (list, tuple))
                                and len(p1) >= 3
                            ):
                                d_m = (
                                    (float(p1[0]) - float(p0[0])) ** 2
                                    + (float(p1[1]) - float(p0[1])) ** 2
                                    + (float(p1[2]) - float(p0[2])) ** 2
                                ) ** 0.5
                                if d_m >= 0.04 and t_mot_dt >= 0.25:
                                    sample_spm = max(4.0, min(60.0, t_mot_dt / d_m))
                                    if self.wall_s_per_m_ema <= 0.0:
                                        self.wall_s_per_m_ema = sample_spm
                                    else:
                                        self.wall_s_per_m_ema = 0.6 * self.wall_s_per_m_ema + 0.4 * sample_spm
                        except Exception:
                            pass
            self._frame_counter += 1
            if op in ("goto", "gripper", "home"):
                res_arm = getattr(result, "arm", None)
                if isinstance(res_arm, str) and res_arm.strip().lower() in ("left", "right"):
                    self.last_motion_arm = res_arm.strip().lower()
                elif args and isinstance(args[0], str) and args[0].strip().lower() in ("left", "right"):
                    self.last_motion_arm = args[0].strip().lower()
                elif isinstance(kwargs.get("arm"), str) and kwargs["arm"].strip().lower() in ("left", "right"):
                    self.last_motion_arm = kwargs["arm"].strip().lower()
            if result is not None and rt_close:
                if op == "both":
                    for ak_c in ("left", "right"):
                        if not rt_by_arm.get(ak_c, (False, False))[1]:
                            continue
                        sub_r = getattr(result, ak_c, None)
                        w_m = getattr(sub_r, "width_m", None) if sub_r is not None else None
                        if w_m is None and sub_r is not None:
                            w_m = getattr(sub_r, "width", None)
                        if isinstance(w_m, (int, float)) and float(w_m) >= 0.0:
                            self.last_grasp_width_m_by_arm[ak_c] = float(w_m)
                        else:
                            self.last_grasp_width_m_by_arm[ak_c] = None
                        if sub_r is not None and getattr(sub_r, "holding", None) is False:
                            self.last_grasp_empty = True
                elif op in ("gripper", "goto", "arc"):
                    w_m = getattr(result, "width_m", None)
                    if w_m is None:
                        w_m = getattr(result, "width", None)
                    if isinstance(w_m, (int, float)) and float(w_m) >= 0.0:
                        self.last_grasp_width_m_by_arm[rt_arm] = float(w_m)
                    else:
                        self.last_grasp_width_m_by_arm[rt_arm] = None
                    if getattr(result, "holding", None) is False:
                        self.last_grasp_empty = True
            post_fk: Optional[Mapping[str, Any]] = None
            if op in ("goto", "both", "home", "arc", "wait") and self._get_current_fk is not None:
                try:
                    post_fk = self._get_current_fk()
                except Exception:
                    post_fk = None
            if op in ("goto", "both", "home", "arc", "wait") and result is not None:
                slipped, slip_why, slipped_arms = self._detect_move_slip(
                    op,
                    result,
                    cur_fk,
                    post_fk,
                    intentional_release=rt_open,
                    intentional_release_arms=rt_open_arms,
                )
                if slipped:
                    self.last_motion_clean = False
                    # Wave-11 Codex #5 P0-D: attribute slip mutation & grasp-width check ONLY to the actual slipped arm(s)!
                    for s_arm in (slipped_arms or (rt_arm,)):
                        if self._on_runtime_state_mutation is not None:
                            self._on_runtime_state_mutation("slip", s_arm)
                    # Trigger hard-stop latch if ANY actually slipped arm was a solid grasp (`>= 0.012m` or unknown),
                    # so a 7mm thin-rim grasp on left NEVER suppresses a lost 29mm solid grasp on right!
                    any_solid_slip = False
                    for s_arm in (slipped_arms or (rt_arm,)):
                        grasp_w = self.last_grasp_width_m_by_arm.get(s_arm)
                        if not (isinstance(grasp_w, (int, float)) and float(grasp_w) < 0.012):
                            any_solid_slip = True
                            break
                    if any_solid_slip:
                        self.last_turn_hard_anomaly = True
                        self.saw_runtime_slip_in_cell = True
                        self._slip_blind_block_active = True
                        self.last_slip_abort_reason = f"carry_slip_detected:{slip_why}"
                moves_to_check = [result]
                if op == "both":
                    sub_l = getattr(result, "left", None)
                    sub_r = getattr(result, "right", None)
                    if sub_l is not None or sub_r is not None:
                        moves_to_check = [m for m in (sub_l, sub_r) if m is not None]
                for mv_r in moves_to_check:
                    mv_blocked = bool(getattr(mv_r, "blocked", False))
                    mv_dropped = bool(getattr(mv_r, "dropped", False))
                    mv_moved = getattr(mv_r, "moved", True) is not False
                    mv_reached = getattr(mv_r, "reached", True) is not False
                    mv_ok = getattr(mv_r, "ok", True) is not False
                    mv_err_raw = getattr(mv_r, "err_mm", None)
                    try:
                        mv_err_mm = float(mv_err_raw) if mv_err_raw is not None else 999.0
                    except (TypeError, ValueError):
                        mv_err_mm = 999.0
                    # Wave-12 (#885/#886): upstream Move.ok is `reached and not blocked and not dropped`,
                    # so mild `short of target` (<=25mm, moved=True, not blocked/dropped) must set ONLY
                    # `last_motion_clean=False`, while >25mm / blocked / dropped / not moved is hard_anomaly.
                    is_hard_fail = (
                        mv_blocked
                        or mv_dropped
                        or (not mv_moved)
                        or ((not mv_reached) and mv_err_mm > 25.0)
                        or ((not mv_ok) and mv_reached)
                    )
                    if is_hard_fail or (not mv_reached):
                        self.last_motion_clean = False
                        if is_hard_fail:
                            self.last_turn_hard_anomaly = True
                        break
                    notes_r = getattr(mv_r, "notes", None) or ()
                    for n_txt in notes_r:
                        nl = str(n_txt).lower()
                        if "blocked" in nl or "jammed" in nl or "notexecuted" in nl or "slipped out" in nl:
                            self.last_motion_clean = False
                            self.last_turn_hard_anomaly = True
                            break
                        if "short of target" in nl:
                            self.last_motion_clean = False
                            if mv_err_raw is not None and mv_err_mm > 25.0:
                                self.last_turn_hard_anomaly = True
                            break
            if self._on_motion_completed_fid is not None:
                end_fid = int(self._on_motion_completed_fid())
            else:
                latest = self._get_latest_frame() if self._get_latest_frame is not None else None
                end_fid = latest.frame_id if latest is not None else self._frame_counter
            self.safety.record_motion_completed(end_fid)
            if self.sys1_perception is not None:
                self.sys1_perception.invalidate_before(end_fid + 1)
            if self._on_after_dispatch is not None:
                self._on_after_dispatch(op, args, kwargs, result, commit_locked)
            return result

        # Metadata / pure read calls (`task`, `state`, `camera`, `things`, `to_pixel`, `to_world`)
        bucket = "perception_wait" if op == "to_world" else "overhead"
        with self.tracker.span(bucket):
            with self._dispatch_lock:
                return self._raw_dispatch(name, args, kwargs)

    def _try_consume_prefetch(self, op: str, args: tuple, kwargs: dict) -> Optional[Any]:
        if not self.cfg.enable_speculative_prefetch or self.sys1_perception is None:
            return None
        query: Optional[str] = None
        cam: Optional[str] = None
        if op == "measure" and args:
            a0 = args[0]
            if isinstance(a0, str):
                query = a0.strip()
            elif (
                isinstance(a0, (tuple, list))
                and len(a0) == 2
                and isinstance(a0[0], str)
                and isinstance(a0[1], (tuple, list))
                and len(a0[1]) == 2
                and isinstance(a0[1][0], (int, float))
                and isinstance(a0[1][1], (int, float))
            ):
                cam = a0[0].strip()
                query = encode_point_query(cam, float(a0[1][0]), float(a0[1][1]))
        elif op == "find":
            if len(args) >= 1 and isinstance(args[0], str):
                cam = args[0].strip()
            if len(args) >= 2 and isinstance(args[1], str):
                query = args[1].strip()
            if isinstance(kwargs.get("cam"), str):
                cam = kwargs["cam"].strip()
            if isinstance(kwargs.get("text"), str):
                query = kwargs["text"].strip()
            at_val = kwargs.get("at")
            if (
                query is None
                and cam
                and isinstance(at_val, (tuple, list))
                and len(at_val) == 2
                and isinstance(at_val[0], (int, float))
                and isinstance(at_val[1], (int, float))
            ):
                query = encode_point_query(cam, float(at_val[0]), float(at_val[1]))
        if not query:
            return None

        min_fid = self.safety.last_motion_end_frame_id + 1 if self.saw_motion_in_cell else 0
        hit = self.sys1_perception.consume_prefetched(
            query,
            op_kind="measure" if op == "measure" else "find",
            cam=cam,
            min_frame_id=min_fid,
        )
        if hit is not None and hit.ok:
            self.tracker.record_prefetch_hit(hit.latency_s)
            return hit.value
        self.tracker.record_prefetch_miss()
        return None


class StreamedCellExecutor:
    """Executes one streaming `python(code=...)` tool call statement-by-statement concurrently with SSE."""

    def __init__(
        self,
        *,
        cell_id: int,
        run_statement: Callable[[str], StatementExecOutcome],
        config: DuplexConfig,
        safety: SafetyBoundaryController,
        tracker: LatencyBreakdownTracker,
        sys1_perception: Optional[Sys1PerceptionProtocol] = None,
        get_frame_id: Callable[[], int] = lambda: 0,
        get_sim_step: Callable[[], Optional[int]] = lambda: None,
        on_before_exec: Optional[Callable[[], None]] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.cell_id = cell_id
        self._run_statement = run_statement
        self.cfg = config
        self.safety = safety
        self.tracker = tracker
        self.sys1_perception = sys1_perception
        self._get_frame_id = get_frame_id
        self._get_sim_step = get_sim_step
        self._on_before_exec = on_before_exec
        self._clock = clock

        self.json_extractor = IncrementalJsonCodeExtractor(target_key="code")
        self.splitter = IncrementalASTStreamSplitter(clock=clock)
        self.ledger = ExecutedStatementLedger(cell_id=cell_id)

        self._q: "queue.Queue[Any]" = queue.Queue()
        self._stop_on_error = threading.Event()
        # Wave-6 soft-freeze debounce gate (`hold(may_act=False)` pauses next AST statement
        # for 1–2 frames during disturbance debounce without aborting on false alarms).
        self._may_act = threading.Event()
        self._may_act.set()
        self._hold_deadline_mono: float = 0.0
        self._hold_acknowledged = threading.Event()
        self._preempted_reason: Optional[str] = None
        self._first_exec_start_mono: Optional[float] = None
        self._last_exec_end_mono: Optional[float] = None
        self._outputs: List[str] = []
        self._first_error: Optional[str] = None
        self._stopped: bool = False
        self._restarted: bool = False
        self._all_calls: List[Dict[str, Any]] = []
        self._prefetch_seq: int = 0
        self._worker_thread: Optional[threading.Thread] = None
        # Wave-10 Codex #4 P1-4: capture exact pre-execution sim step before any streamed statement runs!
        self.initial_sim_step: Optional[int] = self._get_sim_step()
        self.first_step_before: Optional[int] = None
        # Wave-11 Codex #5 P0-A: defer irreversible release statements (and any statements after them)
        # until stream completion + authoritative JSON arguments are verified!
        self._deferred_after_complete: List[StreamedStatement] = []
        self._defer_remaining: bool = False

    @property
    def current_output(self) -> str:
        """Snapshot of stdout produced so far by already-completed statements in this cell."""
        return "".join(list(self._outputs))

    def start(self) -> None:
        if not self.cfg.enable_stream_ast_dispatch:
            return
        self._worker_thread = threading.Thread(
            target=self._exec_loop,
            name=f"robodive-stmt-exec-{self.cell_id}",
            daemon=True,
        )
        self._worker_thread.start()

    def on_arg_delta(self, arg_delta: str) -> None:
        """Feed one live SSE JSON `arguments` delta."""
        code_delta = self.json_extractor.feed(arg_delta)
        if not code_delta:
            return
        stmts, intents = self.splitter.feed(code_delta)
        if self.cfg.enable_speculative_prefetch and intents:
            for intent in intents:
                self._fire_prefetch(intent)
        if self.cfg.enable_stream_ast_dispatch:
            for stmt in stmts:
                if (
                    self._defer_remaining
                    or code_has_irreversible_release(stmt.code)
                    or code_has_partial_irreversible_release(stmt.code)
                ):
                    self._defer_remaining = True
                    self._deferred_after_complete.append(stmt)
                else:
                    self._q.put(stmt)

    def hold(self, *, may_act: bool = False, timeout_s: float = 0.15) -> None:
        """Soft-freeze (`may_act=False`) with anchored monotonic deadline, or resume (`may_act=True`)."""
        if may_act:
            self._hold_deadline_mono = 0.0
            self._may_act.set()
        else:
            self._hold_acknowledged.clear()
            self._hold_deadline_mono = mono_now(self._clock) + max(0.01, float(timeout_s))
            self._may_act.clear()

    def acknowledge_hold(self, *, timeout_s: float = 0.15) -> bool:
        """Wait until the executor loop has acknowledged the soft-freeze boundary."""
        if self._may_act.is_set():
            return True
        return self._hold_acknowledged.wait(timeout=max(0.01, float(timeout_s)))

    def release_hold(self) -> None:
        """Resume statement dispatch after debounce clears."""
        self._hold_deadline_mono = 0.0
        self._may_act.set()

    def notify_preempted(self, reason: str) -> None:
        self._preempted_reason = reason
        self._stop_on_error.set()
        self._may_act.set()

    def finish_stream(
        self,
        stream_done_mono: float,
        *,
        allow_incomplete_tail: bool = False,
        authoritative_code: Optional[str] = None,
        stream_complete: Optional[bool] = None,
    ) -> Tuple[StatementExecOutcome, ExecutedStatementLedger]:
        """Flush final statements, join worker, compute exact `stream_ast_lead_s`, return merged outcome.

        Wave-10/11 Codex #4/#5 P0-A:
        - Irreversible release statements (`gripper('open')`, `grip='open'`, etc.) and any subsequent
          statements are held in `_deferred_after_complete` until stream completion + authoritative
          argument validation succeed.
        - If the stream ended incomplete (EOF / `response.incomplete` / deadline / cancelled) OR
          authoritative final JSON arguments contradict the streamed code (e.g. duplicate `"code"`
          key or modified final arguments), refuse to flush BOTH `_deferred_after_complete` and any
          trailing buffer!
        """
        contradicted = (
            authoritative_code is not None
            and authoritative_code != self.json_extractor.full_code
        )
        ok_to_commit = (
            (stream_complete is not False)
            and (not contradicted)
            and (allow_incomplete_tail or self.json_extractor.finished)
        )
        if not self.cfg.enable_stream_ast_dispatch:
            full_code = self.json_extractor.full_code
            if not ok_to_commit:
                why = "contradicted_stream_arguments" if contradicted else "incomplete_stream_arguments"
                self._preempted_reason = self._preempted_reason or why
                self.ledger.interrupted_reason = self._preempted_reason
                return StatementExecOutcome(
                    error=f"IncompleteStreamError: {why}; discarded without execution.",
                ), self.ledger
            if full_code.strip():
                t0 = mono_now(self._clock)
                sb = self._get_sim_step()
                if self.first_step_before is None:
                    self.first_step_before = sb
                out = self._run_statement(full_code)
                sa = self._get_sim_step()
                self.ledger.record(
                    ExecutedStatementRecord(
                        index=1,
                        code=full_code,
                        status="error" if out.error else "executed",
                        output=out.output,
                        error=out.error,
                        elapsed_s=max(0.0, mono_now(self._clock) - t0),
                        step_before=sb,
                        step_after=sa,
                    )
                )
                return out, self.ledger
            return StatementExecOutcome(), self.ledger

        tail_stmts: List[StreamedStatement] = []
        if not ok_to_commit:
            why = "contradicted_stream_arguments" if contradicted else "incomplete_stream_arguments"
            self._preempted_reason = self._preempted_reason or why
            self.ledger.interrupted_reason = self._preempted_reason
            self._stop_on_error.set()
            if self._first_error is None:
                self._first_error = (
                    f"IncompleteStreamError: {why}; deferred/trailing statements discarded without execution."
                )
            for dstmt in self._deferred_after_complete:
                self.ledger.record(
                    ExecutedStatementRecord(
                        index=dstmt.index,
                        code=dstmt.code,
                        status="skipped_after_preempt",
                        safety_tier=dstmt.safety_tier,
                    )
                )
            self._deferred_after_complete.clear()
        else:
            for dstmt in self._deferred_after_complete:
                self._q.put(dstmt)
            self._deferred_after_complete.clear()
            try:
                tail_stmts = self.splitter.finalize()
            except SyntaxError as exc:
                tail_stmts = []
                if self._first_error is None:
                    self._first_error = f"SyntaxError: {exc}"
                    self._stop_on_error.set()

        for stmt in tail_stmts:
            self._q.put(stmt)
        self._q.put(_STREAM_EOF)

        if self._worker_thread is not None:
            self._worker_thread.join()

        # Credit exact AST streaming head start saved BEFORE stream reached `[DONE]`!
        if self._first_exec_start_mono is not None and self._last_exec_end_mono is not None:
            lead_end = min(stream_done_mono, self._last_exec_end_mono)
            lead_s = max(0.0, lead_end - self._first_exec_start_mono)
            if lead_s > 0.0:
                self.tracker.record_stream_ast_lead(lead_s)

        merged = StatementExecOutcome(
            output="".join(self._outputs),
            error=self._first_error,
            stopped=self._stopped,
            restarted=self._restarted,
            elapsed_s=(
                max(0.0, self._last_exec_end_mono - self._first_exec_start_mono)
                if self._first_exec_start_mono is not None and self._last_exec_end_mono is not None
                else 0.0
            ),
            calls=self._all_calls,
        )
        return merged, self.ledger

    def _fire_prefetch(self, intent: SpeculativePerceptionIntent) -> None:
        if self.sys1_perception is None:
            return
        self._prefetch_seq += 1
        req = PrefetchRequest(
            request_id=f"c{self.cell_id}_p{self._prefetch_seq}",
            query=intent.query,
            op_kind=intent.op_kind,
            cam=intent.cam,
            frame_id=self._get_frame_id(),
            mono_ts=intent.discovered_mono,
            generation=self.safety.generation,
        )
        try:
            self.sys1_perception.prefetch_perception(req)
        except Exception:
            pass

    def _exec_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is _STREAM_EOF:
                break
            stmt: StreamedStatement = item
            # Wait briefly if soft-frozen during 1–2 frame disturbance debounce (anchored deadline)
            if not self._may_act.is_set() and not self._stop_on_error.is_set():
                self._hold_acknowledged.set()
                rem_hold = max(0.01, min(0.25, self._hold_deadline_mono - mono_now(self._clock))) if self._hold_deadline_mono > 0.0 else 0.15
                self._may_act.wait(timeout=rem_hold)
            if self._stop_on_error.is_set() or self._stopped:
                status = "skipped_after_preempt" if self._preempted_reason else "skipped_after_error"
                self.ledger.record(
                    ExecutedStatementRecord(
                        index=stmt.index,
                        code=stmt.code,
                        status=status,
                        safety_tier=stmt.safety_tier,
                    )
                )
                continue

            t0 = mono_now(self._clock)
            if self._first_exec_start_mono is None:
                self._first_exec_start_mono = t0
            if self._on_before_exec is not None:
                self._on_before_exec()
            sb = self._get_sim_step()
            if self.first_step_before is None:
                self.first_step_before = sb
            out = self._run_statement(stmt.code)
            t1 = mono_now(self._clock)
            sa = self._get_sim_step()
            self._last_exec_end_mono = t1

            if out.output:
                self._outputs.append(out.output)
            self._all_calls.extend(out.calls)
            if out.stopped:
                self._stopped = True
            if out.restarted:
                self._restarted = True

            if out.error:
                self._first_error = out.error
                self._stop_on_error.set()
                self.ledger.record(
                    ExecutedStatementRecord(
                        index=stmt.index,
                        code=stmt.code,
                        status="error",
                        output=out.output,
                        error=out.error,
                        elapsed_s=max(0.0, t1 - t0),
                        step_before=sb,
                        step_after=sa,
                        safety_tier=stmt.safety_tier,
                    )
                )
            elif self._preempted_reason:
                self.ledger.record(
                    ExecutedStatementRecord(
                        index=stmt.index,
                        code=stmt.code,
                        status="preempted",
                        output=out.output,
                        error=self._preempted_reason,
                        elapsed_s=max(0.0, t1 - t0),
                        step_before=sb,
                        step_after=sa,
                        safety_tier=stmt.safety_tier,
                    )
                )
            else:
                self.ledger.record(
                    ExecutedStatementRecord(
                        index=stmt.index,
                        code=stmt.code,
                        status="executed",
                        output=out.output,
                        elapsed_s=max(0.0, t1 - t0),
                        step_before=sb,
                        step_after=sa,
                        safety_tier=stmt.safety_tier,
                    )
                )


class DuplexEpisodeRunner:
    """Unified RoboDive v2 Episode Runner with zero-intrusion `sync_baseline` vs `robodive_v2` switch."""

    def __init__(
        self,
        config: DuplexConfig,
        *,
        sys1_perception: Optional[Sys1PerceptionProtocol] = None,
        sys1_verifier: Optional[Sys1VerifierProtocol] = None,
        sys0_motion: Optional[Sys0MotionProtocol] = None,
        live_sys1_hook: Optional[Any] = None,
        live_sys0_hook: Optional[Any] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        config = config.with_w12_env_overrides()
        self.cfg = config
        self.sys1_perception = sys1_perception
        self.sys1_verifier = sys1_verifier
        self.sys0_motion = sys0_motion
        self.live_sys1_hook = live_sys1_hook
        self.live_sys0_hook = live_sys0_hook
        self.active_session: Any = None
        self._active_frame_hub: Optional[LatestFrameHub] = None
        self._clock = clock
        self.safety = SafetyBoundaryController(config, clock=clock)
        self.last_record_dir: Optional[Path] = None
        self.effort_router: Optional[AdaptiveEffortRouter] = None
        self._stuck_detector: EmbodiedStuckDetector = EmbodiedStuckDetector()
        self._active_model_name: str = ""
        self._ep_max_turns: Optional[int] = None
        self._ep_skills: Optional[bool] = None
        self._ep_use_depth: Optional[bool] = None
        self._vision_window: Optional[HysteresisVisionWindow] = None
        self._async_compactor: Optional[AsyncBackgroundCompactor] = None
        self._cascade_gateway: Optional[CascadingStreamingGateway] = None
        self._primary_stream_adapter: Optional[StreamingGatewayAdapter] = None
        self.tracker = LatencyBreakdownTracker(
            mode=config.mode,
            clock_mode=config.clock_mode,
            clock=clock,
        )
        self.double_buffer = DoubleBufferCoordinator(
            config,
            self.safety,
            self.tracker,
            sys0=sys0_motion,
            clock=clock,
        )

    @property
    def current_frame_seq(self) -> int:
        hub = self._active_frame_hub
        return hub.current_seq() if hub is not None else 1

    def handle_disturbance(self, event: DisturbanceEvent) -> PreemptReceipt:
        """Route a pure-RGB `DisturbanceEvent` through `commit_lock` gate -> System-0 -> K=2 cancel."""
        t0 = mono_now(self._clock)
        gate = self.safety.evaluate_preempt(event)
        if gate.deferred_commit_lock:
            self.tracker.record_preempt(reaction_ms=0.0, deferred_commit_lock=True)
            return PreemptReceipt(
                accepted=False,
                action_taken="deferred_commit_lock",
                deferred_commit_lock=True,
                preempt_latency_ms=max(0.0, (mono_now(self._clock) - t0) * 1000.0),
                reason=gate.reason,
            )
        if not gate.allow_immediate:
            return PreemptReceipt(
                accepted=False,
                action_taken="ignored",
                deferred_commit_lock=False,
                preempt_latency_ms=max(0.0, (mono_now(self._clock) - t0) * 1000.0),
                reason=gate.reason,
            )

        if self.sys0_motion is not None:
            receipt = self.sys0_motion.request_preempt(event)
        else:
            action = "abort_replan" if event.kind in ("sudden_obstacle", "hard_stop") or event.displacement_m >= 0.12 else "hot_swap"
            receipt = PreemptReceipt(
                accepted=True,
                action_taken=action,
                deferred_commit_lock=False,
                preempt_latency_ms=max(0.0, (mono_now(self._clock) - t0) * 1000.0),
                fresh_frame_id=event.frame_id,
                reason=f"duplex_default_{action}",
            )

        if receipt.deferred_commit_lock:
            self.tracker.record_preempt(reaction_ms=receipt.preempt_latency_ms, deferred_commit_lock=True)
            return receipt

        if receipt.accepted:
            self.tracker.record_preempt(reaction_ms=receipt.preempt_latency_ms, deferred_commit_lock=False)
            if receipt.action_taken in ("abort_replan", "hot_swap"):
                # Both abort_replan AND hot_swap alter target/terminal pose -> invalidate stale K=2!
                self.double_buffer.invalidate_standby(f"preempt:{receipt.action_taken}:{event.kind}")
                if self._cascade_gateway is not None:
                    self._cascade_gateway.abort_active_streams()
                elif self._primary_stream_adapter is not None:
                    self._primary_stream_adapter.abort_active_streams()
                if self.live_sys1_hook is not None and hasattr(self.live_sys1_hook, "on_generation_change"):
                    try:
                        self.live_sys1_hook.on_generation_change(self.safety.generation)
                    except Exception:
                        pass
                if self.live_sys0_hook is not None and hasattr(self.live_sys0_hook, "on_generation_change"):
                    try:
                        self.live_sys0_hook.on_generation_change(self.safety.generation)
                    except Exception:
                        pass
                if self.sys1_verifier is not None and hasattr(self.sys1_verifier, "advance_generation"):
                    try:
                        self.sys1_verifier.advance_generation(self.safety.generation)
                    except Exception:
                        pass
        return receipt

    def run_hexashell_episode(
        self,
        session: Any,
        settings: Any,
        result_dir: Path,
    ) -> EpisodeLatencyBreakdown:
        """Run one HexaShell episode under either `sync_baseline` (verbatim) or `robodive_v2`."""
        from hexashell.runtime.episode import Episode

        # Unified startup protocol gate (identically enforced for sync_baseline and robodive_v2)
        if bool(getattr(settings, "depth", False)):
            raise ComplianceError("Zero-sim-depth protocol violation: settings.depth must be False")
        if bool(getattr(settings, "skills", False)):
            raise ComplianceError("Zero-task-skills protocol violation: settings.skills must be False")
        self.cfg.validate_compliance(
            active_model=str(getattr(settings, "model", "")),
            active_effort=getattr(settings, "reasoning_effort", None),
        )
        # Apply symmetric low-token budget caps identically across baseline and v2 if configured
        if self.cfg.max_turns_cap is not None and hasattr(settings, "max_turns"):
            settings.max_turns = min(int(settings.max_turns), int(self.cfg.max_turns_cap))
        if self.cfg.images_max_cap is not None and hasattr(settings, "images_max"):
            settings.images_max = min(int(settings.images_max), int(self.cfg.images_max_cap))
        if self.cfg.images_low_cap is not None and hasattr(settings, "images_low"):
            settings.images_low = min(int(settings.images_low), int(self.cfg.images_low_cap))

        out_dir = Path(result_dir)
        self.tracker.start_episode()
        self._last_stress_ticker_telemetry: Optional[Dict[str, Any]] = None
        dispatch_lock = threading.RLock()
        base_eff_str = str(
            getattr(settings, "reasoning_effort", None) or self.cfg.pinned_reasoning_effort or "high"
        ).strip().lower()
        self._active_model_name = str(getattr(settings, "model", "") or self.cfg.pinned_model or "").strip()
        self._ep_max_turns = int(getattr(settings, "max_turns", 50))
        self._ep_skills = bool(getattr(settings, "skills", False))
        self._ep_use_depth = bool(getattr(settings, "depth", False))
        eff_mode = "fixed" if self.cfg.mode == "sync_baseline" else self.cfg.effort_routing_mode
        self.effort_router = AdaptiveEffortRouter(
            mode=eff_mode,
            base_effort=base_eff_str,
            ceiling_model=self._active_model_name or "gpt-6.2-astra",
            cascade_fast_model=(self.cfg.cascade_fast_model if self.cfg.mode == "robodive_v2" else None),
            cascade_fast_effort=self.cfg.cascade_fast_effort,
            dev_proxy_only=self.cfg.dev_proxy_only,
            brace_lock_on_strike3=bool(getattr(self.cfg, "brace_lock_on_strike3", True)),
            brace_anomaly1_turns=int(getattr(self.cfg, "brace_anomaly1_turns", 2)),
            brace_anomaly2_turns=int(getattr(self.cfg, "brace_anomaly2_turns", 4)),
            brace_decay_clean_turns=int(getattr(self.cfg, "brace_decay_clean_turns", 2)),
            brace_turn0_base=bool(getattr(self.cfg, "brace_turn0_base", True)),
            brace_long_horizon_lock_turn=int(getattr(self.cfg, "brace_long_horizon_lock_turn", 0)),
            brace_cum_anomaly_lock=int(getattr(self.cfg, "brace_cum_anomaly_lock", 0)),
        )

        if self.cfg.mode == "sync_baseline":
            # 100% verbatim upstream HexaShell baseline path with passive wall-clock wrapper
            ep = Episode(session, settings, out_dir)
            orig_dispatch = session.dispatch

            def _passive_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
                op = str(name or "").strip().lower()
                if op == "depth":
                    raise ComplianceError("Zero-sim-depth violation in sync_baseline")
                if op in ("goto", "gripper", "home", "wait", "arc", "both") and not kwargs.get("dry_run"):
                    with self.tracker.span("sim_motion"):
                        with dispatch_lock:
                            return orig_dispatch(name, args, kwargs)
                if op in ("find", "measure", "to_world"):
                    with self.tracker.span("perception_wait"):
                        with dispatch_lock:
                            return orig_dispatch(name, args, kwargs)
                if op in ("look", "look_from", "image"):
                    with self.tracker.span("render"):
                        with dispatch_lock:
                            return orig_dispatch(name, args, kwargs)
                with dispatch_lock:
                    return orig_dispatch(name, args, kwargs)

            session.dispatch = _passive_dispatch
            try:
                ep._setup()
                self._maybe_wrap_responses_gateway(ep)
                orig_ask = ep.gateway.ask
                orig_rec_event = ep.rec.event
                sync_first_s_box: List[Optional[float]] = [None]

                def _passive_rec_event(ev: Any) -> Any:
                    if isinstance(ev, Mapping):
                        fs = ev.get("first_s")
                        if isinstance(fs, (int, float)) and fs >= 0:
                            sync_first_s_box[0] = float(fs)
                    return orig_rec_event(ev)

                ep.rec.event = _passive_rec_event
                if getattr(ep.gateway, "log", None) is orig_rec_event:
                    ep.gateway.log = _passive_rec_event
                sync_ticker_agg: Dict[str, Any] = {
                    "hz": float(self.cfg.realtime_stress_hz),
                    "steps_ticked": 0,
                    "expected_ticks": 0,
                    "wall_expected_ticks": 0,
                    "unpaused_wait_s": 0.0,
                    "delivery_ratio_wall": 1.0,
                    "tick_errors": 0,
                    "pause_count": 0,
                    "pause_reasons": [],
                    "last_error": None,
                    "windows": 0,
                }

                def _timed_ask(*a: Any, **kw: Any) -> Any:
                    ticker = None
                    sync_first_s_box[0] = None
                    if self.cfg.clock_mode == "realtime_hold_still_20hz":
                        ticker = RealtimeHoldStillTicker(
                            lambda: orig_dispatch("wait", (1,), {}),
                            hz=self.cfg.realtime_stress_hz,
                            stop_cond=lambda: bool(session.over),
                            dispatch_lock=dispatch_lock,
                        )
                        ticker.start()
                    try:
                        with self.tracker.span("cloud_wait"):
                            reply = orig_ask(*a, **kw)
                        if (
                            self.cfg.preserve_reasoning_output
                            and hasattr(ep.gateway, "record_assistant_output")
                            and isinstance(getattr(reply, "raw_message", None), Mapping)
                        ):
                            raw_items = reply.raw_message.get("_responses_output")
                            if isinstance(raw_items, list) and raw_items:
                                ep.gateway.record_assistant_output(ep.turns, raw_items, assistant_msg=reply.raw_message)
                        self.tracker.record_turn(1)
                        # Wave-11 Codex #5 P1-4: record true first-token TTFT (`first_s`) from reply / gateway / event!
                        sync_ttft = getattr(reply, "first_s", None)
                        if sync_ttft is None:
                            sync_ttft = getattr(ep.gateway, "last_first_s", None)
                        if sync_ttft is None:
                            sync_ttft = sync_first_s_box[0]
                        if sync_ttft is None:
                            sync_ttft = getattr(reply, "seconds", None)
                        self.tracker.record_first_turn_ttft(sync_ttft)
                        self.tracker.record_cloud_turn_timing(
                            ttft_s=sync_ttft,
                            total_s=getattr(reply, "seconds", None),
                        )
                        self.tracker.record_model_turn(
                            self._active_model_name or "unknown",
                            effort=base_eff_str,
                            usage=getattr(reply, "usage", None),
                        )
                        if self.effort_router is not None:
                            self.effort_router.record_model_call(
                                self._active_model_name or "unknown",
                                effort=base_eff_str,
                                latency_s=getattr(reply, "seconds", None),
                                usage=getattr(reply, "usage", None),
                                is_k2_standby=False,
                                escalated=False,
                            )
                        return reply
                    finally:
                        if ticker is not None:
                            ticker.stop()
                            td = ticker.telemetry_dict()
                            sync_ticker_agg["windows"] += 1
                            sync_ticker_agg["steps_ticked"] += int(td.get("steps_ticked", 0))
                            sync_ticker_agg["expected_ticks"] += int(td.get("expected_ticks", 0))
                            sync_ticker_agg["wall_expected_ticks"] += int(td.get("wall_expected_ticks", 0))
                            sync_ticker_agg["unpaused_wait_s"] = round(
                                float(sync_ticker_agg["unpaused_wait_s"]) + float(td.get("unpaused_wait_s", 0.0)),
                                4,
                            )
                            w_exp = int(sync_ticker_agg["wall_expected_ticks"])
                            sync_ticker_agg["delivery_ratio_wall"] = (
                                round(float(sync_ticker_agg["steps_ticked"]) / float(w_exp), 4) if w_exp > 0 else 1.0
                            )
                            sync_ticker_agg["tick_errors"] += int(td.get("tick_errors", 0))
                            sync_ticker_agg["pause_count"] += int(td.get("pause_count", 0))
                            if td.get("last_error"):
                                sync_ticker_agg["last_error"] = td["last_error"]
                            for pr in td.get("pause_reasons") or []:
                                if len(sync_ticker_agg["pause_reasons"]) < 16:
                                    sync_ticker_agg["pause_reasons"].append(pr)
                            self._last_stress_ticker_telemetry = dict(sync_ticker_agg)

                ep.gateway.ask = _timed_ask
                ep._loop()
            except ComplianceError:
                raise
            except Exception as exc:  # noqa: BLE001 - matches upstream Episode.run()
                ep.end = "error"
                ep.errors.append(f"{type(exc).__name__}: {exc}")
                ep.rec.event({"kind": "error", "traceback": traceback.format_exc()})
            finally:
                ep._wrap_up()
                session.dispatch = orig_dispatch
                if session.step is not None:
                    self.tracker.set_sim_steps(int(session.step))
                self._harvest_session_chunk_telemetry(session)
                breakdown = self.tracker.finalize()
                self.last_record_dir = ep.rec.dir
                self._write_breakdown(ep.rec.dir, breakdown)
            return breakdown

        # Full-duplex RoboDive v2 execution path
        ep = Episode(session, settings, out_dir)
        orig_dispatch = session.dispatch
        adapter = StreamingGatewayAdapter(None, config=self.cfg, clock=self._clock)
        frame_hub = LatestFrameHub(clock=self._clock)
        self._active_frame_hub = frame_hub
        var_tracker = PureVarSnapshotTracker()
        disturbance_seen_in_turn = [False]
        inflight_ctx: Dict[str, Any] = {
            "call_id": "call_inflight_k2",
            "code": "",
            "stream_done": True,
            "deferred_k2": None,
            "consecutive_k2_swaps": 0,
            "get_partial_stdout": lambda: "",
            "active_executor": None,
            "var_tracker": var_tracker,
        }

        def _get_tracked_3d_snapshot() -> Dict[str, Tuple[float, float, float]]:
            hook = self.live_sys1_hook
            if hook is None:
                return {}
            snap: Dict[str, Tuple[float, float, float]] = {}
            try:
                raw_targets = getattr(hook, "_measured_targets", None)
                if isinstance(raw_targets, Mapping):
                    for k, v in list(raw_targets.items()):
                        # Wave-7b Bug 2 (#379): live_hook writes `center_xyz` (not `center`)!
                        if isinstance(v, Mapping):
                            c = v.get("center_xyz") or v.get("center")
                        else:
                            c = getattr(v, "center_xyz", None) or getattr(v, "center", None)
                        if isinstance(c, (list, tuple)) and len(c) >= 3:
                            snap[str(k)] = (float(c[0]), float(c[1]), float(c[2]))
                # Overlay live tracked target world coordinate from PureRGBMotionMonitor if active
                mm = getattr(hook, "motion_monitor", None)
                tgt = getattr(mm, "_target", None) if mm is not None else None
                if tgt is not None:
                    aid = str(getattr(tgt, "anchor_id", "") or "")
                    live_c = getattr(tgt, "last_world_xyz", None) or getattr(tgt, "origin_world_xyz", None)
                    if aid and isinstance(live_c, (list, tuple)) and len(live_c) >= 3:
                        snap[aid] = (float(live_c[0]), float(live_c[1]), float(live_c[2]))
            except Exception:
                pass
            return snap

        interceptor_ref: List[Optional[DuplexDispatchInterceptor]] = [None]

        def _get_current_fk() -> Mapping[str, Any]:
            try:
                with dispatch_lock:
                    st = orig_dispatch("state", (), {})
                if isinstance(st, Mapping):
                    return st
                # RoboDojo bimanual `R.Status(arms={'left': ArmStatus(at, angles, holding), ...})`
                arms_map = getattr(st, "arms", None)
                if isinstance(arms_map, Mapping) and arms_map:
                    pref_arm = interceptor_ref[0].last_motion_arm if interceptor_ref[0] is not None else None
                    pick_arm = pref_arm if (pref_arm and pref_arm in arms_map) else next(iter(arms_map.keys()))
                    arm_st = arms_map[pick_arm]
                    at_a = getattr(arm_st, "at", None)
                    ang_a = getattr(arm_st, "angles", None)
                    hold_a = getattr(arm_st, "holding", None)
                    out_rd: Dict[str, Any] = {
                        "arm": str(pick_arm),
                        "arms": {
                            str(k): {
                                "at": tuple(getattr(v, "at", ())) if getattr(v, "at", None) is not None else (),
                                "angles": tuple(getattr(v, "angles", ())) if getattr(v, "angles", None) is not None else (),
                                "holding": getattr(v, "holding", None),
                            }
                            for k, v in arms_map.items()
                        },
                    }
                    if at_a is not None:
                        out_rd["at"] = tuple(at_a)
                    if ang_a is not None:
                        out_rd["angles"] = tuple(ang_a)
                    if hold_a is not None:
                        out_rd["holding"] = bool(hold_a)
                    return out_rd
                # LIBERO single-arm `State(at, angles, holding)`
                at = getattr(st, "at", None)
                angles = getattr(st, "angles", None)
                holding = getattr(st, "holding", None)
                if at is not None:
                    out_fk: Dict[str, Any] = {"at": tuple(at), "angles": tuple(angles) if angles is not None else ()}
                    if holding is not None:
                        out_fk["holding"] = bool(holding)
                    return out_fk
            except Exception:
                pass
            return {}

        def _k2_blocked_by_code(code_txt: str) -> bool:
            # ER-10 (#364) hard invariant (MUST run BEFORE barrier check!): NEVER chain back-to-back
            # blind K=2 swaps — even on non-barrier cells! After any K=2 swap, force at least one
            # full foreground turn with fresh visual observation before launching K=2 again.
            if int(inflight_ctx.get("consecutive_k2_swaps", 0)) >= 1:
                return True
            if not code_has_post_motion_barrier(code_txt):
                return False
            # Wave-3c Layer-0 Proprioceptive + Pure-RGB FrameValidityGate 0ms K=2 gate (#147/#148):
            # - Never launch optimistic K=2 on `C`-class cells (`measure`/`find` after motion)
            # - Never launch optimistic K=2 on `E-place` cells (`gripper('open')`; if episode didn't
            #   auto-end, Astra needs the fresh `look()` image to inspect placement)
            # - Allow optimistic K=2 on `D` (`motion_verify`) & `E-grasp` (`grasp_verify`) cells once
            #   >=2 objects have been 3D-measured in EpisodeThingCache!
            if code_has_post_motion_measure_or_find(code_txt):
                return True
            if code_has_irreversible_release(code_txt):
                return True
            if self.live_sys1_hook is None:
                return True
            recorded = 0
            if hasattr(self.live_sys1_hook, "measured_thing_count"):
                try:
                    recorded = int(self.live_sys1_hook.measured_thing_count())
                except Exception:
                    recorded = 0
            elif hasattr(self.live_sys1_hook, "telemetry_snapshot"):
                try:
                    recorded = int(self.live_sys1_hook.telemetry_snapshot().get("thing_cache_recorded", 0))
                except Exception:
                    recorded = 0
            return recorded < 2

        def _launch_k2_if_clear(name: str, args: tuple, kwargs: dict, pred_fk: Mapping[str, Any]) -> None:
            if (
                not self.cfg.enable_k2_double_buffer
                or ep.conv is None
                or int(inflight_ctx.get("consecutive_k2_swaps", 0)) >= 1
            ):
                return
            code_txt = str(inflight_ctx.get("code") or "")
            if _k2_blocked_by_code(code_txt):
                return
            # Wave-7 AEO visual-surprise skip (#343/#345): skip speculative K=2 on `gripper('close')`
            # or explicit `contact=True` cells that alter object geometry and trigger `scene_changed`.
            has_grip_close_c = "gripper(" in code_txt and ("'close'" in code_txt or '"close"' in code_txt)
            if has_grip_close_c or bool(kwargs.get("contact", False)):
                return
            # Use end-of-cell terminal FK so Commit-Time FK validation matches final pose
            term_fk = estimate_cell_terminal_fk(code_txt, dict(pred_fk))
            literal_fk_check = estimate_cell_terminal_fk(code_txt, {})
            if (
                ((not literal_fk_check or "at" not in literal_fk_check) and (
                    count_non_dry_run_gotos(code_txt) != 1 or interceptor.motion_goto_count > 1
                ))
                or count_non_dry_run_gotos(code_txt) > 1
            ):
                term_fk["approx_compound"] = True
            # Wave-8c Codex P0-1: never spawn K=2 after any runtime release/close/home/contact in this cell
            if (
                interceptor.saw_runtime_release_in_cell
                or interceptor.saw_runtime_close_in_cell
                or interceptor.saw_runtime_home_in_cell
                or interceptor.saw_runtime_contact_in_cell
            ):
                return
            # Wave-7 (#343 bug fix): compute HONEST remaining physical motion estimate without
            # upward clamping to `k2_min_remaining_s` so short 1.5-2.5s hops are properly gated!
            cur_fk_now = _get_current_fk()
            holding_now_k2 = bool(cur_fk_now.get("holding", False))
            # Preserve per-arm & top-level holding snapshot in `term_fk` so DoubleBuffer validates
            # ALL arms' holding state at commit time (even on approx_compound plans)!
            if "holding" in cur_fk_now and "holding" not in term_fk:
                term_fk["holding"] = bool(cur_fk_now["holding"])
            if isinstance(cur_fk_now.get("arms"), Mapping):
                term_arms = dict(term_fk.get("arms") or {}) if isinstance(term_fk.get("arms"), Mapping) else {}
                for ak_h, av_h in cur_fk_now["arms"].items():
                    if isinstance(av_h, Mapping) and "holding" in av_h:
                        sub_h = dict(term_arms.get(ak_h) or {})
                        sub_h.setdefault("holding", bool(av_h["holding"]))
                        term_arms[ak_h] = sub_h
                if term_arms:
                    term_fk["arms"] = term_arms
            est_rem_s = float(kwargs.get("_est_duration_s", 0.0) or 0.0)
            is_bimanual_now = isinstance(cur_fk_now.get("arms"), Mapping) and len(cur_fk_now["arms"]) >= 2
            if est_rem_s <= 0.0:
                cur_at = cur_fk_now.get("at")
                s_xyz = (
                    (float(cur_at[0]), float(cur_at[1]), float(cur_at[2]))
                    if isinstance(cur_at, (list, tuple)) and len(cur_at) >= 3
                    else None
                )
                trav = estimate_cell_goto_travel_m(code_txt, s_xyz)
                if trav is None and s_xyz is not None and not is_bimanual_now:
                    pa_k2 = pred_fk.get("at")
                    if isinstance(pa_k2, (list, tuple)) and len(pa_k2) >= 3:
                        try:
                            trav = (
                                (float(pa_k2[0]) - s_xyz[0]) ** 2
                                + (float(pa_k2[1]) - s_xyz[1]) ** 2
                                + (float(pa_k2[2]) - s_xyz[2]) ** 2
                            ) ** 0.5
                        except Exception:
                            trav = None
                # ER-11 (#380): use online observed `wall_s_per_m_ema` (falls back to pure hardware
                # capability prior: ~25 s/m when `two_hands` bimanual vs ~7.1 s/m single-arm)
                # instead of hardcoded LIBERO `0.14 m/s` that killed 100% of RoboDojo K=2 launches!
                eff_spm = (
                    interceptor.wall_s_per_m_ema
                    if interceptor.wall_s_per_m_ema > 0.0
                    else (25.0 if is_bimanual_now else (1.0 / 0.14))
                )
                est_rem_s = (trav * eff_spm) if (trav is not None and trav > 0.0) else 0.0
            # Wave-7 Five-Gate K=2 admission: checks holding-midstream, consecutive-reject breaker,
            # and true overlap (`est_rem_s >= p50(k2_eff) + 0.5s`) across ALL modes (including fixed!).
            if self.effort_router is not None:
                k2_ok, _k2_eff_gate, _k2_gate_why = self.effort_router.should_spawn_k2(
                    est_rem_s,
                    holding_now=holding_now_k2,
                    stream_done=bool(inflight_ctx.get("stream_done", True)),
                    is_bimanual=is_bimanual_now,
                )
                if not k2_ok:
                    return
            # Build 100% OpenAI-legal deep-copied snapshot (never mutates live ep.conv!)
            get_out_fn = inflight_ctx.get("get_partial_stdout")
            partial_out = str(get_out_fn() or "") if callable(get_out_fn) else ""
            snap_msgs = build_k2_standby_messages_snapshot(
                ep.conv.wire(),
                inflight_call_id=str(inflight_ctx.get("call_id") or f"call_k2_t{ep.turns + 1}"),
                inflight_code=code_txt or f"# in-flight {name}",
                motion_name=name,
                pred_fk=term_fk,
                partial_stdout=partial_out,
            )

            def _standby_planner(
                frozen_msgs: List[Dict[str, Any]],
                _fk: Mapping[str, Any],
                feedback: Optional[str],
                cancel_ev: threading.Event,
            ) -> Tuple[str, StreamingReply, List[Dict[str, Any]]]:
                msgs = copy.deepcopy(list(frozen_msgs))
                if feedback:
                    msgs.append({"role": "user", "content": feedback})
                validate_openai_message_sequence(msgs)
                k2_extractor = IncrementalJsonCodeExtractor(target_key="code")

                def _on_k2_delta(_idx: int, tname: str, adelta: str, _ts: float) -> None:
                    if tname != "python":
                        return
                    k2_extractor.feed(adelta)
                    cur_code = k2_extractor.full_code
                    if code_has_leading_look_without_motion(cur_code) or code_has_partial_irreversible_release(cur_code):
                        # Mid-stream early cancel of read-only OR irreversible-release K=2 standbys!
                        cancel_ev.set()

                k2_eff: Optional[str] = None
                k2_tier: str = "tier_h"
                if self.effort_router is not None:
                    k2_dec = self.effort_router.select_effort(
                        EffortRoutingContext(turn_index=ep.turns, is_k2_standby=True)
                    )
                    k2_eff = k2_dec.effort
                    k2_tier = k2_dec.tier

                if self._cascade_gateway is not None and k2_tier == "tier_f":
                    rep = self._cascade_gateway.ask_streaming(
                        msgs,
                        ep.tools,
                        deadline=min(ep.deadline, mono_now(self._clock) + self.cfg.cascade_fast_timeout_s),
                        stop=lambda: ep.session.over or cancel_ev.is_set(),
                        on_tool_arg_delta=_on_k2_delta,
                        cancel_event=cancel_ev,
                        tier="tier_f",
                        reasoning_effort_override=k2_eff,
                    )
                else:
                    rep = adapter.ask_streaming(
                        msgs,
                        ep.tools,
                        deadline=ep.deadline,
                        stop=lambda: ep.session.over or cancel_ev.is_set(),
                        on_tool_arg_delta=_on_k2_delta,
                        cancel_event=cancel_ev,
                        reasoning_effort_override=k2_eff,
                    )
                used_k2_model = str(getattr(rep, "model", None) or self._active_model_name or "unknown")
                used_k2_eff = str(rep.reasoning_effort or k2_eff or (self.effort_router.base_effort if self.effort_router else "xhigh"))
                self.tracker.record_model_turn(used_k2_model, effort=used_k2_eff, usage=rep.usage)
                if self.effort_router is not None:
                    self.effort_router.record_model_call(
                        used_k2_model,
                        effort=used_k2_eff,
                        latency_s=rep.seconds,
                        usage=rep.usage,
                        is_k2_standby=True,
                        escalated=False,
                    )
                code_str = ""
                for c in rep.calls:
                    fn = c.get("function") or {}
                    if fn.get("name") == "python":
                        try:
                            code_str = str(json.loads(fn.get("arguments") or "{}").get("code") or "")
                        except Exception:
                            code_str = ""
                        break
                parsed_ops = extract_cell_motion_ops(code_str, env_snapshot=var_tracker.snapshot())
                return code_str, rep, parsed_ops

            honest_progress = 0.25 if interceptor.motion_in_flight else (0.15 if interceptor.saw_motion_in_cell else 0.10)
            tracked_3d = _get_tracked_3d_snapshot()
            _same_model_fast_k2 = self.effort_router is not None and self.effort_router.mode in (
                "adaptive_same_low",
                "adaptive_same_med",
                "adaptive_same_high",
            )
            if self.cfg.enable_late_bound_k2 and (self._cascade_gateway is not None or _same_model_fast_k2):
                init_things = {
                    lbl: LateBoundThing(
                        label=lbl,
                        center=xyz,
                        frame_id=frame_hub.current_seq(),
                        provenance="pure_rgb_triangulation",
                    )
                    for lbl, xyz in tracked_3d.items()
                }
                lb_ctx = LateBoundContext(
                    initial_things=init_things,
                    initial_fk=term_fk,
                    frame_id=frame_hub.current_seq(),
                    generation=self.safety.generation,
                    clock=self._clock,
                )
                self.double_buffer.spawn_late_bound_standby(
                    planner_fn=_standby_planner,
                    messages_snapshot=snap_msgs,
                    predicted_start_fk=term_fk,
                    late_bound_ctx=lb_ctx,
                    remaining_est_s=est_rem_s,
                    progress_frac=honest_progress,
                    is_fast_companion=True,
                    fast_model_name=(
                        self._cascade_gateway.fast_model
                        if self._cascade_gateway is not None
                        else (self._active_model_name or "gpt-6.2-astra")
                    ),
                    tracked_3d_snapshot=tracked_3d,
                    has_pending_barrier=interceptor.saw_post_motion_barrier_in_cell,
                )
            else:
                self.double_buffer.spawn_standby(
                    planner_fn=_standby_planner,
                    messages_snapshot=snap_msgs,
                    predicted_start_fk=term_fk,
                    tracked_3d_snapshot=tracked_3d,
                    remaining_est_s=est_rem_s,
                    progress_frac=honest_progress,
                    has_pending_barrier=interceptor.saw_post_motion_barrier_in_cell,
                )

        def _is_non_idempotent_contact_impulse(
            kw: Mapping[str, Any],
            cur_fk_m: Mapping[str, Any],
            pred_fk_m: Mapping[str, Any],
            trav_m: Optional[float],
        ) -> bool:
            """Wave-6 P0-2 guard: skip early K=2 on non-idempotent contact impulses (contact/gentle,
            closed-gripper short push/pull <20cm, or pure in-place rotation >25 deg & <8cm travel).
            """
            if bool(kw.get("contact", False)) or bool(kw.get("gentle", False)):
                return True
            is_bimanual_ci = isinstance(cur_fk_m.get("arms"), Mapping) and len(cur_fk_m["arms"]) >= 2
            min_hold_trav = 0.08 if is_bimanual_ci else 0.20
            if bool(cur_fk_m.get("holding", False)) and (trav_m is None or trav_m < min_hold_trav):
                return True
            cur_ang = cur_fk_m.get("angles")
            pred_ang = pred_fk_m.get("angles")
            if (
                isinstance(cur_ang, (list, tuple))
                and len(cur_ang) >= 3
                and isinstance(pred_ang, (list, tuple))
                and len(pred_ang) >= 3
                and trav_m is not None
                and trav_m < 0.08
            ):
                max_rot = max(abs(float(a) - float(b)) for a, b in zip(cur_ang[:3], pred_ang[:3]))
                if max_rot > 25.0:
                    return True
            return False

        def _maybe_launch_cell_start_k2(code_txt: str) -> None:
            """Wave-4 early cell-start K=2 launch for eligible E-grasp & long D cells.

            Strict fail-closed guards (V-W4-1):
            1. Cell MUST contain real non-dry-run motion (`_find_first_motion_pos is not None`) —
               NEVER launches on Turn 1 pure perception / read-only cells!
            2. Cell MUST NOT contain ANY `measure`/`find` anywhere (so K=2 never runs blind to
               unseen 3D measurements from this cell).
            3. `EpisodeThingCache` MUST already have `>= 2` measured objects (independent of barrier).
            4. Cell MUST NOT be `E-place` (`gripper('open')`).
            """
            if (
                not self.cfg.enable_k2_double_buffer
                or ep.conv is None
                or self.double_buffer.has_standby_or_inflight
                or not code_txt
            ):
                return
            # Guard 1: Must have real non-dry-run motion in this cell!
            if SpeculativePerceptionScanner._find_first_motion_pos(code_txt) is None:
                return
            # Guard 2: Never launch cell-start K=2 if cell performs ANY `measure`/`find`
            if _PARTIAL_MEASURE_OR_FIND_RE.search(code_txt) is not None:
                return
            # Guard 3: Never launch on E-place (`gripper('open')` / `grip='open'`)
            if code_has_irreversible_release(code_txt):
                return
            # Guard 4: Independently require EpisodeThingCache >= 2 measured objects
            recorded = 0
            if self.live_sys1_hook is not None:
                if hasattr(self.live_sys1_hook, "measured_thing_count"):
                    try:
                        recorded = int(self.live_sys1_hook.measured_thing_count())
                    except Exception:
                        recorded = 0
                elif hasattr(self.live_sys1_hook, "telemetry_snapshot"):
                    try:
                        recorded = int(self.live_sys1_hook.telemetry_snapshot().get("thing_cache_recorded", 0))
                    except Exception:
                        recorded = 0
            if recorded < 2:
                return
            if _k2_blocked_by_code(code_txt):
                return
            has_grip_close = "gripper(" in code_txt and ("'close'" in code_txt or '"close"' in code_txt)
            cur_fk = _get_current_fk()
            cur_at = cur_fk.get("at")
            start_xyz = (
                (float(cur_at[0]), float(cur_at[1]), float(cur_at[2]))
                if isinstance(cur_at, (list, tuple)) and len(cur_at) >= 3
                else None
            )
            # Only launch at cell-start if AST actually extracted a concrete literal terminal pose;
            # variable-based compound cells (`go(dest)`) defer to `_on_async_cruise` on the final
            # `goto` so `pred_fk` receives the exact Python-evaluated target pose (eliminating FK drift!).
            literal_term_fk = estimate_cell_terminal_fk(code_txt, {})
            if not literal_term_fk or "at" not in literal_term_fk:
                return
            term_fk = estimate_cell_terminal_fk(code_txt, cur_fk)
            # Avoid negative-EV K=2 on tiny pre-grasp hops (<20cm / <1.8s RTC floor) AND eliminate
            # the K=2 Split-Turn Tax (#233): when already holding=True on a short carry move (<45cm),
            # K=2 cannot legally include `gripper('open')` and would split a 1-turn place into 2 turns!
            holding_now = bool(cur_fk.get("holding", False))
            travel_m = estimate_cell_goto_travel_m(code_txt, start_xyz)
            is_bimanual_cs = isinstance(cur_fk.get("arms"), Mapping) and len(cur_fk["arms"]) >= 2
            if holding_now and not has_grip_close and not is_bimanual_cs:
                if travel_m is None or travel_m < 0.35:
                    return
            if not has_grip_close and code_has_post_motion_barrier(code_txt):
                if travel_m is not None and travel_m < 0.14:
                    return
            eff_spm_cs = (
                interceptor.wall_s_per_m_ema
                if interceptor.wall_s_per_m_ema > 0.0
                else (25.0 if is_bimanual_cs else (1.0 / 0.14))
            )
            est_dur_cs = (travel_m * eff_spm_cs) if (travel_m is not None and travel_m > 0.0) else 0.0
            _launch_k2_if_clear("cell_start_motion", (), {"_est_duration_s": est_dur_cs}, term_fk)

        def _on_async_cruise(name: str, args: tuple, kwargs: dict) -> None:
            # Wave-8c Codex P1-1: wrap K=2 speculation estimator in try/except so estimator faults
            # ONLY suppress speculation and NEVER block or crash real physical robot dispatch!
            try:
                self._on_async_cruise_inner(
                    name,
                    args,
                    kwargs,
                    ep=ep,
                    inflight_ctx=inflight_ctx,
                    interceptor=interceptor,
                    get_current_fk=_get_current_fk,
                    k2_blocked_by_code=_k2_blocked_by_code,
                    is_non_idempotent_contact_impulse=_is_non_idempotent_contact_impulse,
                    launch_k2_if_clear=_launch_k2_if_clear,
                )
            except Exception:
                return

        inflight_ctx["launch_k2_if_clear"] = _launch_k2_if_clear
        inflight_ctx["maybe_launch_cell_start_k2"] = _maybe_launch_cell_start_k2
        inflight_ctx["k2_blocked_by_code"] = _k2_blocked_by_code

        def _on_before_disp(op: str, args: tuple, kwargs: dict, commit_locked: bool) -> None:
            if self.live_sys1_hook is None:
                return
            try:
                self.live_sys1_hook.on_before_dispatch(
                    op,
                    args,
                    kwargs,
                    host=getattr(session, "host", None),
                    commit_locked=commit_locked,
                )
            except Exception:
                pass

        def _on_after_disp(op: str, args: tuple, kwargs: dict, res: Any, commit_locked: bool) -> None:
            # Wave-6 P0-2: immediately cancel any in-flight/ready K=2 standby upon motion/grasp failure!
            if (not interceptor.last_motion_clean) or interceptor.last_grasp_empty:
                if self.double_buffer.has_standby_or_inflight:
                    self.double_buffer.invalidate_all("action_failed_in_cell")
            # Wave-9 Codex #2 P0-A: immediately halt remaining unsafe statements in the active streamed cell
            # when Duplex detects live carry slip (`Move.notes` "slipped out" or `holding: True->False`)!
            if interceptor.last_slip_abort_reason:
                slip_abort_why = interceptor.last_slip_abort_reason
                interceptor.last_slip_abort_reason = None
                self.double_buffer.invalidate_all(str(slip_abort_why))
                act_ex = inflight_ctx.get("active_executor")
                if act_ex is not None and hasattr(act_ex, "notify_preempted"):
                    act_ex.notify_preempted(str(slip_abort_why))
            # Wave-7 ReKep path-invariant abort (#365): if Sys0 detected carry drop (`Move.notes` / holding loss),
            # immediately halt remaining statements in the active streamed cell & cancel K=2!
            if self.live_sys0_hook is not None and hasattr(self.live_sys0_hook, "consume_cell_abort_reason"):
                try:
                    abort_why = self.live_sys0_hook.consume_cell_abort_reason()
                    if abort_why:
                        self.double_buffer.invalidate_all(str(abort_why))
                        act_ex = inflight_ctx.get("active_executor")
                        if act_ex is not None and hasattr(act_ex, "notify_preempted"):
                            act_ex.notify_preempted(str(abort_why))
                except Exception:
                    pass
            if self.live_sys1_hook is None:
                return
            try:
                val_rep, sig = self.live_sys1_hook.on_after_dispatch(
                    op,
                    args,
                    kwargs,
                    res,
                    host=getattr(session, "host", None),
                    sim_step=int(session.step or 0),
                    turn_id=ep.turns,
                    generation=self.safety.generation,
                    commit_locked=commit_locked,
                )
                if val_rep is not None and not getattr(val_rep, "valid", True):
                    interceptor.last_frame_valid = False
                if sig is not None:
                    disturbance_seen_in_turn[0] = True
            except Exception:
                pass

        effective_dispatch = orig_dispatch
        sys0_manages_gripper_lock = False
        if self.live_sys0_hook is not None and hasattr(self.live_sys0_hook, "wrap_dispatch"):
            def _guarded_raw_for_sys0(name: str, args: tuple, kwargs: dict) -> Any:
                if str(name or "").strip().lower() == "gripper":
                    with self.safety.guard_tier("commit_lock"):
                        return orig_dispatch(name, args, kwargs)
                return orig_dispatch(name, args, kwargs)

            effective_dispatch = self.live_sys0_hook.wrap_dispatch(_guarded_raw_for_sys0, dispatch_lock)
            sys0_manages_gripper_lock = True

        interceptor = DuplexDispatchInterceptor(
            effective_dispatch,
            config=self.cfg,
            safety=self.safety,
            tracker=self.tracker,
            sys1_perception=self.sys1_perception,
            get_current_fk=_get_current_fk,
            get_latest_frame=frame_hub.latest_snapshot,
            on_motion_completed_fid=lambda: frame_hub.advance_after_motion(
                sim_step=int(session.step or 0),
                generation=self.safety.generation,
            ),
            on_async_cruise_enter=_on_async_cruise,
            on_before_dispatch=_on_before_disp,
            on_after_dispatch=_on_after_disp,
            on_runtime_state_mutation=lambda kind, _arm: (
                self.double_buffer.invalidate_all(f"foreground_runtime_{kind}")
                if self.double_buffer.has_standby_or_inflight
                else None
            ),
            sys0_manages_gripper_commit_lock=sys0_manages_gripper_lock,
            dispatch_lock=dispatch_lock,
            clock=self._clock,
        )
        interceptor_ref[0] = interceptor
        self.active_session = session
        session.dispatch = interceptor.dispatch
        try:
            ep._setup()
            self._maybe_append_streaming_harness_note(ep)
            self._maybe_apply_hysteresis_vision_window(ep)
            self._maybe_wrap_responses_gateway(ep)
            adapter.gateway = ep.gateway
            ep_cache_id = uuid.uuid4().hex[:16]
            if self.cfg.enable_prompt_cache_key and not adapter._prompt_cache_key:
                adapter._prompt_cache_key = f"robodive-{ep_cache_id}:tierH"
            self._primary_stream_adapter = adapter
            self._cascade_gateway = None
            if (
                self.cfg.mode == "robodive_v2"
                and self.effort_router is not None
                and self.effort_router.mode == "adaptive_v3_cascade"
                and self.effort_router.cascade_fast_model
                and ep.gateway is not None
                and hasattr(ep.gateway, "_http")
                and not bool(getattr(ep.s, "script", ""))
            ):
                self._cascade_gateway = self._build_cascade_gateway(
                    ep,
                    primary_adapter=adapter,
                    fast_model=self.effort_router.cascade_fast_model,
                    base_effort=self.effort_router.base_effort,
                    fast_effort=self.effort_router.fast_effort,
                    ep_cache_id=ep_cache_id,
                )
            if ep.conv is not None:
                conv_max = int(getattr(ep.conv, "images_max", 90) or 90)
                conv_low = int(getattr(ep.conv, "images_low", 60) or 60)
                conv_bmax = int(getattr(ep.conv, "bytes_max", 10_000_000) or 10_000_000)
                is_sym = bool(self.cfg.vision_window_symmetric_parity and conv_max == 90 and conv_low == 60)
                self._vision_window = HysteresisVisionWindow(
                    images_max=conv_max,
                    images_low=conv_low,
                    bytes_max=conv_bmax,
                    head_messages=int(getattr(ep.conv, "head", 2) or 2),
                    symmetric_parity=is_sym,
                    baseline_images_max=90,
                    baseline_images_low=60,
                )
            else:
                self._vision_window = None
            if self.cfg.enable_async_compaction and int(getattr(ep, "compact_at", 0) or 0) > 0:
                self._async_compactor = AsyncBackgroundCompactor(
                    trigger_frac=self.cfg.async_compaction_trigger_frac,
                    clock=self._clock,
                )
            else:
                self._async_compactor = None
            # Bind live HexaShell dispatch to perception prefetcher once session.open() has run
            if self.sys1_perception is not None and hasattr(self.sys1_perception, "bind_dispatch"):
                self.sys1_perception.bind_dispatch(orig_dispatch, dispatch_lock)
            self._run_duplex_loop(
                ep,
                interceptor,
                orig_dispatch,
                adapter,
                _get_current_fk,
                disturbance_seen_in_turn,
                dispatch_lock,
                inflight_ctx,
                frame_hub=frame_hub,
                get_tracked_3d=_get_tracked_3d_snapshot,
            )
        except ComplianceError:
            raise
        except Exception as exc:  # noqa: BLE001 - matches upstream Episode.run()
            ep.end = "error"
            ep.errors.append(f"{type(exc).__name__}: {exc}")
            ep.rec.event({"kind": "error", "traceback": traceback.format_exc()})
        finally:
            self.active_session = None
            self._active_frame_hub = None
            if self._async_compactor is not None:
                self._async_compactor.close()
            self.double_buffer.close()
            ep._wrap_up()
            session.dispatch = orig_dispatch
            if session.step is not None:
                self.tracker.set_sim_steps(int(session.step))
            self._harvest_session_chunk_telemetry(session)
            breakdown = self.tracker.finalize()
            self.last_record_dir = ep.rec.dir
            self._write_breakdown(ep.rec.dir, breakdown)
        return breakdown

    def _maybe_append_streaming_harness_note(self, ep: Any) -> None:
        """Append the static, immutable RoboDive v2 streaming execution addendum ONCE after `_setup()`.

        Strictly restricted to `mode == "robodive_v2"` (never touches `sync_baseline` or upstream
        `hexashell/`). Appended ONCE to `conv.messages[0]` before Turn 1 so prefix KV-cache stays
        100% stable across all turns, and transparently recorded in `prompt.md` + `events.jsonl`.
        """
        if self.cfg.mode != "robodive_v2" or ep.conv is None or not getattr(ep.conv, "messages", None):
            return
        two_hands = bool(getattr(ep.s, "two_hands", False)) or (
            "both_proxy" in str(getattr(getattr(ep, "session", None), "proxy", ""))
        )
        addendum = build_robodive_v2_harness_addendum(
            prompt_profile=self.cfg.prompt_profile,
            enable_compound_cell_prompt=self.cfg.enable_compound_cell_prompt,
            two_hands=two_hands,
        )
        if not addendum:
            return
        sys_msg = ep.conv.messages[0]
        if str(sys_msg.get("role") or "") != "system":
            return
        base_sys = str(sys_msg.get("content") or "")
        sys_msg["content"] = base_sys + addendum
        try:
            prompt_file = Path(ep.rec.dir) / "prompt.md"
            if prompt_file.is_file():
                orig_txt = prompt_file.read_text(encoding="utf-8")
                if base_sys and orig_txt.startswith(base_sys):
                    prompt_file.write_text(base_sys + addendum + orig_txt[len(base_sys) :], encoding="utf-8")
                else:
                    prompt_file.write_text(orig_txt + addendum, encoding="utf-8")
            ep.rec.event(
                {
                    "kind": "robodive_v2_harness_note",
                    "prompt_profile": self.cfg.prompt_profile,
                    "two_hands_doc": two_hands,
                    "addendum_chars": len(addendum),
                }
            )
        except Exception:
            pass

    def _maybe_apply_hysteresis_vision_window(self, ep: Any) -> None:
        """Apply append-only HysteresisVisionWindow (pins Turn-0, trims in batches at high-water mark).

        Strictly `robodive_v2`-only when caller did not supply explicit `images_max_cap`/`images_low_cap`.
        Keyed solely on runtime `two_hands` capability (zero benchmark names):
        - single-arm: `14 -> 4`
        - dual-arm (`two_hands=True`): `36 -> 16`
        """
        if (
            self.cfg.mode != "robodive_v2"
            or not self.cfg.enable_hysteresis_vision_window
            or self.cfg.images_max_cap is not None
            or self.cfg.images_low_cap is not None
            or ep.conv is None
        ):
            return
        two_hands = bool(getattr(ep.s, "two_hands", False)) or (
            "both_proxy" in str(getattr(getattr(ep, "session", None), "proxy", ""))
        )
        hi, lo = (36, 16) if two_hands else (14, 4)
        ep.conv.images_max = min(int(getattr(ep.conv, "images_max", hi)), hi)
        ep.conv.images_low = min(int(getattr(ep.conv, "images_low", lo)), lo, ep.conv.images_max)
        try:
            ep.rec.event(
                {
                    "kind": "robodive_v2_hysteresis_vision_window",
                    "images_max": ep.conv.images_max,
                    "images_low": ep.conv.images_low,
                    "two_hands": two_hands,
                }
            )
        except Exception:
            pass

    @staticmethod
    def _recover_from_413_payload_too_large(ep: Any) -> int:
        """Wave-8b/Wave-9 reactive HTTP 413 recovery (ZERO premature trimming / ZERO KV-cache bust).

        Only invoked when a gateway actually rejects a request with 413 / `request_body_too_large`
        BEFORE any streamed delta or physical action occurred. Tightens `ep.conv.bytes_max`, calls
        HexaShell's native pinned-initial-picture `conv.trim()`, and verifies that actual serialized
        wire JSON byte size strictly shrunk before authorizing a retry.
        """
        conv = getattr(ep, "conv", None)
        if conv is None or not hasattr(conv, "trim") or not hasattr(conv, "wire"):
            return 0
        cur_max = getattr(conv, "bytes_max", None)
        if not isinstance(cur_max, (int, float)) or int(cur_max) <= 700_000:
            return 0
        # Wave-11 Codex #5 P0-5: measure the ACTUAL final request payload (via gateway.body when available,
        # falling back to conv.wire()) BEFORE and AFTER trim, failing closed on any serialization error!
        gw = getattr(ep, "gateway", None)
        tools_ref = getattr(ep, "tools", []) or []

        def _measure_payload_bytes() -> int:
            wire_msgs = conv.wire()
            obj = gw.body(wire_msgs, tools_ref) if (gw is not None and hasattr(gw, "body")) else wire_msgs
            return len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        try:
            wire_before_bytes = _measure_payload_bytes()
        except Exception:
            return 0
        if wire_before_bytes <= 0:
            return 0
        live_bytes = int(cur_max)
        if hasattr(conv, "live_counts"):
            try:
                live_bytes = int(conv.live_counts()[1])
            except Exception:
                live_bytes = int(cur_max)
        ref_bytes = min(int(cur_max), live_bytes) if live_bytes > 0 else int(cur_max)
        new_max = max(700_000, int(ref_bytes * 0.75))
        if new_max >= int(cur_max):
            new_max = max(700_000, int(int(cur_max) * 0.70))
        conv.bytes_max = new_max
        dropped = conv.trim()
        dropped_n = len(dropped) if dropped else 0
        if dropped_n <= 0:
            return 0
        try:
            wire_after_bytes = _measure_payload_bytes()
        except Exception:
            return 0
        if wire_after_bytes <= 0 or wire_after_bytes >= wire_before_bytes:
            return 0
        return dropped_n

    def _maybe_wrap_responses_gateway(self, ep: Any) -> None:
        """Swap HexaShell's Chat Completions Gateway to `/v1/responses` when explicitly configured."""
        if (
            self.cfg.api_protocol != "responses"
            or ep.gateway is None
            or not hasattr(ep.gateway, "_http")
            or bool(getattr(ep.s, "script", ""))
        ):
            return
        from .responses_gateway import ResponsesApiGateway

        old_gw = ep.gateway
        use_cache_key = bool(self.cfg.enable_prompt_cache_key)
        cache_key = f"robodive-{uuid.uuid4().hex[:20]}" if use_cache_key else None
        sys_input_role = (
            "developer"
            if (self.cfg.mode == "robodive_v2" and bool(getattr(self.cfg, "responses_dev_input", False)))
            else None
        )
        ep.gateway = ResponsesApiGateway.from_hexashell_gateway(
            old_gw,
            log=ep.rec.event,
            prompt_cache_key=cache_key,
            preserve_reasoning_output=bool(self.cfg.preserve_reasoning_output),
            system_as_input_role=sys_input_role,
        )
        try:
            old_gw.close()
        except Exception:
            pass

    def _build_cascade_gateway(
        self,
        ep: Any,
        *,
        primary_adapter: StreamingGatewayAdapter,
        fast_model: str,
        base_effort: str,
        fast_effort: str,
        ep_cache_id: str,
    ) -> Optional[CascadingStreamingGateway]:
        """Instantiate secondary fast companion gateway & wrap in `CascadingStreamingGateway`."""
        try:
            from hexashell.runtime.llm import Gateway as HexaGateway

            s = ep.s
            fast_base = str(
                self.cfg.cascade_fast_api_base
                or getattr(s, "api_base", "")
                or getattr(ep.gateway, "base_url", "")
                or ""
            ).strip()
            if not fast_base and getattr(ep.gateway, "url", None):
                u = str(ep.gateway.url)
                for suf in ("/chat/completions", "/responses"):
                    if u.endswith(suf):
                        u = u[: -len(suf)]
                fast_base = u.rstrip("/")

            fast_key = ""
            if self.cfg.cascade_fast_api_key:
                fast_key = str(self.cfg.cascade_fast_api_key).strip()
            if not fast_key:
                gw_k = getattr(ep.gateway, "_api_key", None)
                if callable(gw_k):
                    gw_k = gw_k()
                if isinstance(gw_k, str) and gw_k.strip():
                    fast_key = gw_k.strip()
            if not fast_key and getattr(ep.gateway, "_http", None) is not None:
                auth_h = str(ep.gateway._http.headers.get("authorization", "") or "")
                if auth_h.lower().startswith("bearer "):
                    fast_key = auth_h[7:].strip()
            if not fast_key:
                s_key = getattr(s, "api_key", None)
                if callable(s_key):
                    try:
                        s_key = s_key()
                    except Exception:
                        s_key = ""
                if isinstance(s_key, str) and s_key.strip():
                    fast_key = s_key.strip()
            if not fast_key:
                kf = str(getattr(s, "api_key_file", "") or "").strip()
                if kf:
                    kp = Path(kf).expanduser()
                    if kp.is_file():
                        fast_key = kp.read_text(encoding="utf-8").strip()
            if not fast_key:
                fast_key = str(os.environ.get("LLM_GATEWAY_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()

            from .effort_router import is_zero_thinking_fast_model
            from .responses_gateway import ResponsesApiGateway
            from .streaming_gateway import is_anthropic_claude_model

            eff_fast_effort = (
                "none"
                if (is_zero_thinking_fast_model(fast_model) and str(fast_effort or "low").strip().lower() == "low")
                else str(fast_effort or "low").strip().lower()
            )
            ca_f = str(getattr(s, "ca_file", "") or "").strip() or None
            tier_f_cache_key = f"robodive-{ep_cache_id}:tierF" if self.cfg.enable_prompt_cache_key else None
            use_responses_fast = (
                self.cfg.cascade_fast_api_protocol == "responses"
                or (
                    self.cfg.api_protocol == "responses"
                    and (not self.cfg.cascade_fast_api_base)
                    and (not is_anthropic_claude_model(fast_model))
                    and (not str(fast_model).strip().lower().startswith("qwen"))
                )
            )
            if use_responses_fast:
                fast_gw: Any = ResponsesApiGateway(
                    fast_base,
                    fast_key,
                    fast_model,
                    reasoning_effort=eff_fast_effort,
                    max_tokens=min(int(getattr(s, "max_tokens", 8192) or 8192), 8192),
                    stream=True,
                    log=ep.rec.event,
                    ca_file=ca_f,
                    prompt_cache_key=tier_f_cache_key,
                    preserve_reasoning_output=False,
                    system_as_input_role=(
                        "developer"
                        if (self.cfg.mode == "robodive_v2" and bool(getattr(self.cfg, "responses_dev_input", False)))
                        else None
                    ),
                )
            else:
                fast_gw = HexaGateway(
                    base_url=fast_base,
                    api_key=fast_key,
                    model=fast_model,
                    max_tokens=min(int(getattr(s, "max_tokens", 8192) or 8192), 8192),
                    stream=True,
                    reasoning_effort=eff_fast_effort,
                    ca_file=ca_f,
                    log=ep.rec.event,
                )
            fast_adapter = StreamingGatewayAdapter(
                fast_gw,
                config=self.cfg,
                clock=self._clock,
                prompt_cache_key=tier_f_cache_key,
                bypass_ceiling_pin=True,
            )
            cgw = CascadingStreamingGateway(
                primary=primary_adapter,
                fast=fast_adapter,
                ceiling_model=self._active_model_name or str(getattr(s, "model", "gpt-6.2-astra")),
                fast_model=fast_model,
                base_effort=base_effort,
                fast_effort=eff_fast_effort,
                fast_timeout_s=self.cfg.cascade_fast_timeout_s,
                dev_proxy_only=self.cfg.dev_proxy_only,
                clock=self._clock,
                on_fallback=(
                    lambda why, _rep: self.effort_router.record_cascade_fallback(why)
                    if self.effort_router is not None
                    else None
                ),
            )
            try:
                ep.rec.event(
                    {
                        "kind": "cascade_gateway_ready",
                        "ceiling_model": cgw.ceiling_model,
                        "fast_model": cgw.fast_model,
                        "base_url": fast_base,
                        "fast_protocol": ("responses" if use_responses_fast else "chat_completions"),
                        "fast_effort": eff_fast_effort,
                        "fast_timeout_s": cgw.fast_timeout_s,
                    }
                )
            except Exception:
                pass
            return cgw
        except Exception as exc:
            try:
                ep.rec.event(
                    {
                        "kind": "cascade_gateway_init_error",
                        "fast_model": fast_model,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            except Exception:
                pass
            return None

    def _harvest_session_chunk_telemetry(self, session: Any) -> None:
        """Harvest `chunk_k_mean`, `get_obs_calls`, `take_action_calls`, `ipc_poll_s` if exposed by bridge/driver."""
        objs = [
            session,
            getattr(session, "bridge", None),
            getattr(session, "chunked_driver", None),
            getattr(session, "host", None),
        ]
        host = getattr(session, "host", None)
        if host is not None:
            objs.extend([getattr(host, "bridge", None), getattr(host, "driver", None)])
        for obj in objs:
            if obj is None:
                continue
            stats = None
            if hasattr(obj, "chunk_telemetry") and callable(obj.chunk_telemetry):
                try:
                    stats = obj.chunk_telemetry()
                except Exception:
                    stats = None
            elif hasattr(obj, "telemetry_dict") and callable(obj.telemetry_dict):
                try:
                    stats = obj.telemetry_dict()
                except Exception:
                    stats = None
            if isinstance(stats, Mapping):
                self.tracker.record_action_chunk_stats(
                    chunk_k_mean=stats.get("chunk_k_mean"),
                    get_obs_calls=stats.get("get_obs_calls"),
                    take_action_calls=stats.get("take_action_calls"),
                )
                ipc_s = stats.get("ipc_poll_s")
                if isinstance(ipc_s, (int, float)) and ipc_s > 0:
                    self.tracker.record_ipc_poll(float(ipc_s))
            else:
                ck = getattr(obj, "chunk_k_mean", None)
                go = getattr(obj, "get_obs_calls", None)
                ta = getattr(obj, "take_action_calls", None)
                if ck is not None or go is not None or ta is not None:
                    self.tracker.record_action_chunk_stats(
                        chunk_k_mean=ck,
                        get_obs_calls=go,
                        take_action_calls=ta,
                    )

    @staticmethod
    def _vec3_safe(v: Any) -> Optional[Tuple[float, float, float]]:
        """Safely convert any 3-element list/tuple/ndarray to float 3-tuple (never evaluates ndarray truthiness)."""
        if v is None or isinstance(v, (str, bytes, Mapping)):
            return None
        try:
            if len(v) >= 3:
                return (float(v[0]), float(v[1]), float(v[2]))
        except Exception:
            return None
        return None

    def _on_async_cruise_inner(
        self,
        name: str,
        args: tuple,
        kwargs: dict,
        *,
        ep: Any,
        inflight_ctx: Dict[str, Any],
        interceptor: DuplexDispatchInterceptor,
        get_current_fk: Callable[[], Mapping[str, Any]],
        k2_blocked_by_code: Callable[[str], bool],
        is_non_idempotent_contact_impulse: Callable[..., bool],
        launch_k2_if_clear: Callable[[str, tuple, dict, Mapping[str, Any]], None],
    ) -> None:
        if (
            not self.cfg.enable_k2_double_buffer
            or ep.conv is None
            or int(inflight_ctx.get("consecutive_k2_swaps", 0)) >= 1
            or interceptor.saw_runtime_release_in_cell
            or interceptor.saw_runtime_close_in_cell
            or interceptor.saw_runtime_home_in_cell
            or interceptor.saw_runtime_contact_in_cell
        ):
            return
        pred_fk = self._estimate_target_fk(name, args, kwargs)
        if not pred_fk:
            return
        code_txt = str(inflight_ctx.get("code") or "")
        if k2_blocked_by_code(code_txt):
            return
        if self.double_buffer.has_standby_or_inflight:
            prev_fk = self.double_buffer.inflight_predicted_fk()
            if isinstance(prev_fk, Mapping) and prev_fk.get("approx_compound"):
                return
            prev_at = self._vec3_safe(prev_fk.get("at") if isinstance(prev_fk, Mapping) else None)
            new_at = self._vec3_safe(pred_fk.get("at"))
            if prev_at is not None and new_at is not None:
                drift = (
                    (prev_at[0] - new_at[0]) ** 2
                    + (prev_at[1] - new_at[1]) ** 2
                    + (prev_at[2] - new_at[2]) ** 2
                ) ** 0.5
                if drift > self.cfg.k2_fk_pos_tol_m:
                    self.double_buffer.invalidate_standby("superseded_by_later_goto")
                else:
                    return
            else:
                return

        has_grip_close = (
            "gripper(" in code_txt and ("'close'" in code_txt or '"close"' in code_txt)
        ) or bool(interceptor.saw_runtime_close_in_cell)
        cur_fk = get_current_fk()
        holding_now = bool(cur_fk.get("holding", False))
        arms_cur = cur_fk.get("arms") if isinstance(cur_fk.get("arms"), Mapping) else {}
        is_bimanual_ac = len(arms_cur) >= 2
        op_low = str(name or "").strip().lower()

        # Wave-8c Codex P1-1: compute matching per-arm travel FIRST (zero cross-arm left-vs-right mixing,
        # safe for np.ndarray via `is not None` and `_vec3_safe`)!
        travel_m: Optional[float] = None
        if op_low == "both":
            best_d = 0.0
            for idx_a, ak in enumerate(("left", "right")):
                sp = kwargs.get(ak) if ak in kwargs else (args[idx_a] if len(args) > idx_a else None)
                if not isinstance(sp, Mapping):
                    continue
                by_raw = sp.get("by") if sp.get("by") is not None else sp.get("hand_by")
                by_v = self._vec3_safe(by_raw)
                if by_v is not None:
                    best_d = max(best_d, (by_v[0] ** 2 + by_v[1] ** 2 + by_v[2] ** 2) ** 0.5)
                xyz_v = self._vec3_safe(sp.get("xyz"))
                arm_entry = arms_cur.get(ak)
                arm_at = self._vec3_safe(arm_entry.get("at") if isinstance(arm_entry, Mapping) else None)
                if xyz_v is not None and arm_at is not None:
                    best_d = max(
                        best_d,
                        (
                            (xyz_v[0] - arm_at[0]) ** 2
                            + (xyz_v[1] - arm_at[1]) ** 2
                            + (xyz_v[2] - arm_at[2]) ** 2
                        )
                        ** 0.5,
                    )
            if best_d > 0.0:
                travel_m = best_d
        elif is_bimanual_ac and op_low == "goto":
            tgt_arm = str(pred_fk.get("arm") or "").strip().lower()
            arm_entry = arms_cur.get(tgt_arm) if tgt_arm in arms_cur else None
            arm_at = self._vec3_safe(arm_entry.get("at") if isinstance(arm_entry, Mapping) else None)
            pa = self._vec3_safe(pred_fk.get("at"))
            if arm_at is not None and pa is not None:
                travel_m = ((pa[0] - arm_at[0]) ** 2 + (pa[1] - arm_at[1]) ** 2 + (pa[2] - arm_at[2]) ** 2) ** 0.5
            else:
                by_raw = kwargs.get("by") if kwargs.get("by") is not None else kwargs.get("hand_by")
                by_v = self._vec3_safe(by_raw)
                if by_v is not None:
                    travel_m = (by_v[0] ** 2 + by_v[1] ** 2 + by_v[2] ** 2) ** 0.5
        else:
            start_xyz = self._vec3_safe(cur_fk.get("at"))
            travel_m = estimate_cell_goto_travel_m(code_txt, start_xyz)
            if travel_m is None and start_xyz is not None:
                pa = self._vec3_safe(pred_fk.get("at"))
                if pa is not None:
                    travel_m = (
                        (pa[0] - start_xyz[0]) ** 2
                        + (pa[1] - start_xyz[1]) ** 2
                        + (pa[2] - start_xyz[2]) ** 2
                    ) ** 0.5

        if is_non_idempotent_contact_impulse(kwargs, cur_fk, pred_fk, travel_m):
            return
        if holding_now and not has_grip_close and not is_bimanual_ac:
            if travel_m is None or travel_m < 0.35:
                return
        if not has_grip_close and code_has_post_motion_barrier(code_txt):
            if travel_m is not None and travel_m < 0.14:
                return
        eff_spm_ac = (
            interceptor.wall_s_per_m_ema
            if interceptor.wall_s_per_m_ema > 0.0
            else (25.0 if is_bimanual_ac else (1.0 / 0.14))
        )
        k2_kwargs = dict(kwargs)
        if travel_m is not None and travel_m > 0.0 and "_est_duration_s" not in k2_kwargs:
            k2_kwargs["_est_duration_s"] = float(travel_m) * float(eff_spm_ac)
        launch_k2_if_clear(name, args, k2_kwargs, pred_fk)

    @staticmethod
    def _estimate_target_fk(name: str, args: tuple, kwargs: dict) -> Dict[str, Any]:
        op = str(name or "").strip().lower()
        if op == "both":
            arms_out: Dict[str, Dict[str, Any]] = {}
            first_at: Optional[Tuple[float, float, float]] = None
            first_arm: Optional[str] = None
            for arm_k in ("right", "left"):
                spec = kwargs.get(arm_k)
                if isinstance(spec, Mapping):
                    xyz = spec.get("xyz")
                    if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
                        pt = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
                        arms_out[arm_k] = {"at": pt}
                        if first_at is None:
                            first_at = pt
                            first_arm = arm_k
            if arms_out and first_at is not None and first_arm is not None:
                return {"at": first_at, "arm": first_arm, "arms": arms_out}
            # Relative `by=` / `hand_by=` bimanual move: allow Arrival Consistency Gate validation
            if any(isinstance(kwargs.get(ak), Mapping) for ak in ("left", "right")):
                return {"approx_compound": True, "arm": "bimanual"}
            return {}
        if op != "goto":
            return {}
        arm_name: Optional[str] = None
        xyz = kwargs.get("xyz")
        if len(args) >= 2 and isinstance(args[0], str):
            arm_name = args[0].strip().lower()
            if xyz is None and args[1] is not None:
                xyz = args[1]
        elif len(args) >= 1 and not isinstance(args[0], str) and args[0] is not None and xyz is None:
            xyz = args[0]
        if arm_name is None and isinstance(kwargs.get("arm"), str):
            arm_name = kwargs["arm"].strip().lower()
        if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
            out: Dict[str, Any] = {"at": (float(xyz[0]), float(xyz[1]), float(xyz[2]))}
            if arm_name in ("left", "right"):
                out["arm"] = arm_name
            if all(kwargs.get(k) is not None for k in ("pitch", "yaw", "roll")):
                out["angles"] = (float(kwargs["pitch"]), float(kwargs["yaw"]), float(kwargs["roll"]))
            return out
        return {}

    def _run_duplex_loop(
        self,
        ep: Any,
        interceptor: DuplexDispatchInterceptor,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        adapter: StreamingGatewayAdapter,
        get_current_fk: Callable[[], Mapping[str, Any]],
        disturbance_seen_in_turn: List[bool],
        dispatch_lock: threading.RLock,
        inflight_ctx: Dict[str, Any],
        frame_hub: Optional[LatestFrameHub] = None,
        get_tracked_3d: Optional[Callable[[], Dict[str, Tuple[float, float, float]]]] = None,
    ) -> None:
        """Full-duplex streaming loop preserving HexaShell's exact Conversation & Verdict semantics."""
        from hexashell.runtime.llm import GatewayError

        # Wave-7b Bug 4 (#379): unified episode-wide 20 Hz hold-still ticker for
        # `clock_mode == "realtime_hold_still_20hz"` covering ALL non-motion wait periods
        # (foreground cloud waits, K=2 tail waits, inter-statement waits, and recovery waits),
        # pausing cleanly during active REPL/motion execution so simulation steps NEVER freeze!
        ep_ticker: Optional[RealtimeHoldStillTicker] = None
        if self.cfg.clock_mode == "realtime_hold_still_20hz":
            ep_ticker = RealtimeHoldStillTicker(
                lambda: raw_dispatch("wait", (1,), {}),
                hz=self.cfg.realtime_stress_hz,
                stop_cond=lambda: bool(ep.session.over),
                is_busy=lambda: bool(self.tracker.is_in_motion),
                dispatch_lock=dispatch_lock,
            )
            ep_ticker.start()

        try:
            self._run_duplex_loop_body(
                ep,
                interceptor,
                raw_dispatch,
                adapter,
                get_current_fk,
                disturbance_seen_in_turn,
                dispatch_lock,
                inflight_ctx,
                frame_hub=frame_hub,
                get_tracked_3d=get_tracked_3d,
                ep_ticker=ep_ticker,
            )
        finally:
            if ep_ticker is not None:
                ep_ticker.stop()
                self._last_stress_ticker_telemetry = ep_ticker.telemetry_dict()

    def _run_duplex_loop_body(
        self,
        ep: Any,
        interceptor: DuplexDispatchInterceptor,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        adapter: StreamingGatewayAdapter,
        get_current_fk: Callable[[], Mapping[str, Any]],
        disturbance_seen_in_turn: List[bool],
        dispatch_lock: threading.RLock,
        inflight_ctx: Dict[str, Any],
        frame_hub: Optional[LatestFrameHub] = None,
        get_tracked_3d: Optional[Callable[[], Dict[str, Tuple[float, float, float]]]] = None,
        ep_ticker: Optional[RealtimeHoldStillTicker] = None,
    ) -> None:
        from hexashell.runtime.llm import GatewayError

        s = ep.s
        nudges = s.nudges
        pending_standby: Optional[StandbyCandidate] = None
        active_model = str(getattr(ep.gateway, "model", None) or getattr(s, "model", "") or self._active_model_name).strip()
        if active_model:
            self._active_model_name = active_model

        def _measured_thing_count_now() -> int:
            hook = self.live_sys1_hook
            if hook is None:
                return 0
            if hasattr(hook, "measured_thing_count"):
                try:
                    return int(hook.measured_thing_count())
                except Exception:
                    return 0
            if hasattr(hook, "telemetry_snapshot"):
                try:
                    return int(hook.telemetry_snapshot().get("thing_cache_recorded", 0))
                except Exception:
                    return 0
            return 0

        def _stdout_has_unlocalized_or_rough(out_txt: str) -> bool:
            return classify_stdout_unlocalized(out_txt)

        # Reset single-episode embodied loop/oscillation detector
        self._stuck_detector.reset_episode()

        # Cross-turn generic state for AdaptiveEffortRouter v2 (100% task/object-agnostic)
        prev_had_error = False
        prev_motion_not_clean = False
        prev_hard_anomaly = False
        prev_grasp_empty = False
        prev_disturbance = False
        prev_instruction_changed = False
        prev_had_contact_zoom = False
        prev_had_unlocalized_or_rough = False
        prev_code_len = 0
        prev_motion_calls = 0
        prev_reply_text = ""
        prev_stdout = ""
        verify_finish_pending = False
        verify_finish_used_once = False
        last_413_retry_turn = -1

        while True:
            if ep.session.over:
                ep.end = "episode_over"
                return
            if ep.turns >= s.max_turns:
                ep.end = "turn_limit"
                return
            if ep._agent_seconds() >= s.budget_s or time.monotonic() >= ep.deadline:
                ep.end = "time_limit"
                return
            if self._async_compactor is not None:
                swap_res = self._async_compactor.try_swap_into_conversation(
                    ep.conv,
                    current_turn=ep.turns,
                    gateway=ep.gateway,
                )
                if swap_res.swapped:
                    ep.compactions += 1
                    ep._counted = None
                    self.tracker.record_compaction(swap_res.bg_duration_s, is_async_bg=True)
                    self.tracker.record_compaction(swap_res.foreground_pause_s, is_async_bg=False)
                    ep.rec.event(
                        {
                            "kind": "async_compaction_swap",
                            "turn": ep.turns,
                            "foreground_pause_s": round(swap_res.foreground_pause_s, 6),
                            "bg_duration_s": round(swap_res.bg_duration_s, 4),
                            "delta_messages_preserved": swap_res.delta_messages_preserved,
                            "messages_before": swap_res.messages_before,
                            "messages_after": swap_res.messages_after,
                        }
                    )
            if self._vision_window is not None:
                vw_res = self._vision_window.apply_to_conversation(ep.conv)
                if vw_res.trimmed:
                    ep.rec.event(
                        {
                            "kind": "pictures_dropped",
                            "dropped_count": vw_res.dropped_count,
                            "epoch_id": vw_res.epoch_id,
                            "total": ep.conv.dropped,
                            "thinking_cleared": ep.conv.thinking_cleared,
                        }
                    )
            else:
                dropped = ep.conv.trim()
                if dropped:
                    ep.rec.event(
                        {
                            "kind": "pictures_dropped",
                            "numbers": dropped,
                            "total": ep.conv.dropped,
                            "thinking_cleared": ep.conv.thinking_cleared,
                        }
                    )
            if ep._compaction_due():
                t_cmp0 = mono_now(self._clock)
                ok_cmp = ep._compact("context_limit")
                self.tracker.record_compaction(max(0.0, mono_now(self._clock) - t_cmp0), is_async_bg=False)
                if not ok_cmp:
                    return
                continue

            ep.turn_pictures = []
            interceptor.reset_cell_flags()
            disturbance_seen_in_turn[0] = False
            turn_had_error = False
            turn_note_changed = False
            turn_had_contact_zoom = False
            turn_had_unlocalized_or_rough = False
            turn_no_effect = False
            turn_not_executed = False
            turn_call_names: List[str] = []
            turn_stdout_parts: List[str] = []
            turn_code_len = 0
            turn_reply_text = ""
            if self.live_sys1_hook is not None and hasattr(self.live_sys1_hook, "on_generation_change"):
                try:
                    self.live_sys1_hook.on_generation_change(self.safety.generation, turn_id=ep.turns)
                except Exception:
                    pass
            if self.live_sys0_hook is not None and hasattr(self.live_sys0_hook, "on_generation_change"):
                try:
                    self.live_sys0_hook.on_generation_change(self.safety.generation)
                except Exception:
                    pass
            if self.sys1_verifier is not None and hasattr(self.sys1_verifier, "advance_generation"):
                try:
                    self.sys1_verifier.advance_generation(self.safety.generation, turn_id=ep.turns)
                except Exception:
                    pass
            if (
                self.live_sys1_hook is not None
                and hasattr(self.live_sys1_hook, "capture_cell_before_frame")
            ):
                try:
                    self.live_sys1_hook.capture_cell_before_frame(
                        getattr(ep.session, "host", None),
                        sim_step=int(ep.session.step or 0),
                        turn_id=ep.turns,
                        generation=self.safety.generation,
                    )
                except Exception:
                    pass

            # Use pre-validated K=2 standby candidate if available (0 ms cloud wait!)
            if pending_standby is not None:
                cand_used = pending_standby
                reply = cand_used.reply
                pending_standby = None
                inflight_ctx["consecutive_k2_swaps"] = int(inflight_ctx.get("consecutive_k2_swaps", 0)) + 1
                ep.turns += 1
                self.tracker.record_turn(1)
                if (
                    self.cfg.preserve_reasoning_output
                    and hasattr(ep.gateway, "record_assistant_output")
                    and isinstance(getattr(reply, "raw_message", None), Mapping)
                ):
                    raw_items = reply.raw_message.get("_responses_output")
                    if isinstance(raw_items, list) and raw_items:
                        ep.gateway.record_assistant_output(ep.turns - 1, raw_items, assistant_msg=reply.raw_message)
                for k in ep.tokens:
                    ep.tokens[k] += reply.usage.get(k, 0)
                calls = [ep._normalise(c, i) for i, c in enumerate(reply.calls)]
                inflight_ctx["code"] = cand_used.code
                inflight_ctx["stream_done"] = True
                inflight_ctx["deferred_k2"] = None
                inflight_ctx["call_id"] = calls[0]["id"] if calls else f"call_k2_t{ep.turns}"
                inflight_ctx["get_partial_stdout"] = lambda: ""
                ep.conv.assistant(reply.text, calls, reply.raw_message.get("_blocks"))
                ep._count(reply)
                ep.rec.event(
                    {
                        "kind": "reply",
                        "turn": ep.turns,
                        "text": reply.text,
                        "reasoning": reply.reasoning,
                        "calls": [c["function"]["name"] for c in calls],
                        "finish_reason": reply.finish_reason,
                        "usage": reply.usage,
                        "seconds": round(reply.seconds, 2),
                        "attempts": reply.attempts,
                        "k2_standby_hit": True,
                        "model": active_model,
                        "reasoning_effort": (
                            getattr(reply, "reasoning_effort", None)
                            or (self.effort_router.base_effort if self.effort_router is not None else None)
                        ),
                        "effort_reason": "k2_speculative_low" if (self.effort_router is not None and self.effort_router.mode != "fixed") else "fixed_mode",
                    }
                )
                # Wave-4: launch next K=2 at Cell Start (before descend/close/lift begins!)
                cell_start_fn = inflight_ctx.get("maybe_launch_cell_start_k2")
                if callable(cell_start_fn):
                    cell_start_fn(cand_used.code)
                for call in calls:
                    fn = call.get("function") or {}
                    if fn.get("name") == "python":
                        # Wave-5 (Doppio V3 fix): execute K=2 committed standby through
                        # StreamedCellExecutor so ExecutedStatementLedger tracks every statement
                        # cleanly if interrupted mid-cell!
                        try:
                            k2_code = str(json.loads(fn.get("arguments") or "{}").get("code") or "")
                        except Exception:
                            k2_code = cand_used.code
                        ep.cells += 1
                        cid = ep.cells
                        ex_k2 = StreamedCellExecutor(
                            cell_id=cid,
                            run_statement=lambda code: self._run_kernel_stmt(ep.kernel, code),
                            config=self.cfg,
                            safety=self.safety,
                            tracker=self.tracker,
                            sys1_perception=self.sys1_perception,
                            get_frame_id=(frame_hub.current_seq if frame_hub is not None else (lambda: 1)),
                            get_sim_step=lambda: ep.session.step,
                            clock=self._clock,
                        )
                        ex_k2.start()
                        inflight_ctx["active_executor"] = ex_k2
                        inflight_ctx["get_partial_stdout"] = lambda _ex=ex_k2: _ex.current_output
                        before_step = ep.session.step
                        if ep_ticker is not None:
                            ep_ticker.pause()
                        interceptor.k2_block_irreversible_release = True
                        try:
                            ex_k2.on_arg_delta(json.dumps({"code": k2_code}, ensure_ascii=False))
                            outcome, ledger = ex_k2.finish_stream(mono_now(self._clock))
                        finally:
                            interceptor.k2_block_irreversible_release = False
                            if ep_ticker is not None:
                                ep_ticker.resume()
                        for c_rec in outcome.calls:
                            ep.robot_calls[c_rec["name"]] = ep.robot_calls.get(c_rec["name"], 0) + 1
                        text = outcome.output
                        if outcome.error:
                            turn_had_error = True
                            text = (text.rstrip("\n") + "\n" if text.strip() else "") + _compact_cell_error(outcome.error)
                        if ledger.interrupted_reason:
                            text = (text.rstrip("\n") + "\n" if text.strip() else "") + ledger.format_for_system2()
                        text = text.strip("\n") or "(no output)"
                        after = ep.session.step
                        status = [
                            f"step {after} of {ep.session.step_limit}" if after is not None else "",
                            f"reply {ep.turns} of {s.max_turns}",
                        ]
                        text += "\n— " + " · ".join(x for x in status if x)
                        if interceptor.saw_motion_in_cell and not ep.session.over:
                            st_line = _format_compact_post_motion_state(get_current_fk())
                            if st_line:
                                text += "\n" + st_line
                        note = ep.session.cell_note()
                        if note:
                            turn_note_changed = True
                            text += "\n" + note
                            ep.rec.event({"kind": "cell_note", "cell": cid, "text": note})
                            self.double_buffer.invalidate_standby("dynamic_instruction_changed")
                        if outcome.stopped or ep.session.over:
                            text += "\n" + ep._over_text()
                        elif (
                            interceptor.motion_goto_count > 0
                            and not outcome.error
                            and self.live_sys1_hook is not None
                            and hasattr(self.live_sys1_hook, "check_single_step_no_effect")
                        ):
                            try:
                                ne_flag, ne_note = self.live_sys1_hook.check_single_step_no_effect(
                                    getattr(ep.session, "host", None)
                                )
                                if ne_flag and ne_note:
                                    text += "\n" + ne_note
                                    interceptor.last_motion_clean = False
                                    interceptor.last_turn_hard_anomaly = True
                                    turn_no_effect = True
                            except Exception:
                                pass
                        if "notexecuted" in text.lower():
                            turn_not_executed = True
                        if _stdout_has_unlocalized_or_rough(text):
                            turn_had_unlocalized_or_rough = True
                        turn_stdout_parts.append(text)
                        turn_code_len += len(k2_code or "")
                        vt_k2 = inflight_ctx.get("var_tracker")
                        if vt_k2 is not None and k2_code and not outcome.error:
                            mt_raw2 = getattr(self.live_sys1_hook, "_measured_targets", None) if self.live_sys1_hook is not None else None
                            vt_k2.update_from_code(
                                k2_code,
                                measured_targets=(mt_raw2 if isinstance(mt_raw2, Mapping) else None),
                            )
                        turn_call_names.extend(str(c_rec.get("name") or "") for c_rec in outcome.calls)
                        ep.rec.cell(
                            cid,
                            k2_code,
                            {
                                "output": outcome.output,
                                "error": outcome.error,
                                "stopped": outcome.stopped,
                                "restarted": outcome.restarted,
                                "seconds": round(outcome.elapsed_s, 2),
                                "calls": outcome.calls,
                                "step_before": before_step,
                                "step_after": after,
                                "turn": ep.turns,
                                "streamed_ast": True,
                                "k2_standby_exec": True,
                            },
                        )
                        ep.conv.tool(call["id"], text)
                    else:
                        # Wave-11 Codex #5 P0-A: NEVER execute additional tool calls (idx >= 1) on an incomplete turn!
                        if not reply_is_complete:
                            inc_why = getattr(reply, "incomplete_reason", None) or "incomplete_turn"
                            turn_had_error = True
                            ep.conv.tool(
                                call["id"],
                                f"IncompleteStreamError: turn did not complete cleanly ({inc_why}); tool call skipped without execution.",
                            )
                        else:
                            ep.conv.tool(call["id"], ep._answer(call))
            else:
                # Stream live SSE turn with statement-level AST dispatch & speculative SAM 3 prefetch
                inflight_ctx["consecutive_k2_swaps"] = 0
                exec_by_idx: Dict[int, StreamedCellExecutor] = {}
                exec_lock = threading.Lock()
                any_tool_delta_seen = [False]
                def _pause_ticker_before_exec() -> None:
                    if ep_ticker is not None:
                        ep_ticker.pause("streamed_stmt_exec")

                def _on_delta(call_idx: int, tool_name: str, arg_delta: str, _ts: float) -> None:
                    any_tool_delta_seen[0] = True
                    # Wave-10 Codex #4 P0-A: serialize multi-tool-call turns on the single shared kernel!
                    # Stream ONLY call_idx == 0; any additional python tool call (call_idx > 0) runs
                    # sequentially after call_idx == 0 completes in the main reply loop.
                    if tool_name != "python" or int(call_idx) != 0:
                        return
                    with exec_lock:
                        ex = exec_by_idx.get(call_idx)
                        if ex is None:
                            ep.cells += 1
                            cid = ep.cells
                            inflight_ctx["call_id"] = f"call_{ep.turns + 1}_{call_idx}"
                            inflight_ctx["code"] = ""
                            inflight_ctx["stream_done"] = False
                            inflight_ctx["deferred_k2"] = None
                            ex = StreamedCellExecutor(
                                cell_id=cid,
                                run_statement=lambda code: self._run_kernel_stmt(ep.kernel, code),
                                config=self.cfg,
                                safety=self.safety,
                                tracker=self.tracker,
                                sys1_perception=self.sys1_perception,
                                get_frame_id=(frame_hub.current_seq if frame_hub is not None else (lambda: 1)),
                                get_sim_step=lambda: ep.session.step,
                                on_before_exec=_pause_ticker_before_exec,
                                clock=self._clock,
                            )
                            ex.start()
                            exec_by_idx[call_idx] = ex
                            inflight_ctx["active_executor"] = ex
                            inflight_ctx["get_partial_stdout"] = lambda _ex=ex: _ex.current_output
                    ex.on_arg_delta(arg_delta)
                    inflight_ctx["code"] = ex.json_extractor.full_code
                    if ex.json_extractor.finished:
                        inflight_ctx["stream_done"] = True
                        full_c = inflight_ctx["code"]
                        blocked_fn = inflight_ctx.get("k2_blocked_by_code") or code_has_post_motion_barrier
                        # If K=2 launched early mid-stream and trailing code added a blocked barrier
                        # (`gripper('open')` or post-motion `measure`/`find`), cancel immediately!
                        if self.double_buffer.has_standby_or_inflight and blocked_fn(full_c):
                            self.double_buffer.invalidate_all("trailing_barrier_in_stream")
                            if self.effort_router is not None:
                                self.effort_router.record_k2_outcome(accepted=False)
                        deferred = inflight_ctx.get("deferred_k2")
                        if deferred is not None:
                            inflight_ctx["deferred_k2"] = None
                            if interceptor.motion_in_flight and not blocked_fn(full_c):
                                launch_fn = inflight_ctx.get("launch_k2_if_clear")
                                if callable(launch_fn):
                                    launch_fn(*deferred)
                        elif interceptor.motion_in_flight or (not interceptor.saw_motion_in_cell):
                            # Early cell-start K=2 only if motion is actively running or hasn't started yet!
                            cell_start_fn = inflight_ctx.get("maybe_launch_cell_start_k2")
                            if callable(cell_start_fn):
                                cell_start_fn(full_c)

                if ep_ticker is not None:
                    ep_ticker.resume()

                vis_anom = ""
                if self.live_sys1_hook is not None and hasattr(self.live_sys1_hook, "consume_turn_visual_anomaly"):
                    try:
                        vis_anom = str(self.live_sys1_hook.consume_turn_visual_anomaly() or "")
                    except Exception:
                        vis_anom = ""
                cur_fk_pre = get_current_fk()
                step_now = ep.session.step
                step_lim = getattr(ep.session, "step_limit", None)
                rem_steps = (
                    (int(step_lim) - int(step_now))
                    if (isinstance(step_now, int) and isinstance(step_lim, int) and step_lim > 0)
                    else None
                )
                late_frac = max(0.35, min(0.95, float(getattr(self.cfg, "effort_late_turn_frac", 0.50))))
                late_turn_thresh = max(8, int(getattr(s, "max_turns", 20) * late_frac))
                low_budget_urg = bool(
                    (rem_steps is not None and rem_steps < 90) or (ep.turns >= late_turn_thresh)
                )
                eff_dec: Optional[EffortDecision] = None
                if self.effort_router is not None:
                    eff_dec = self.effort_router.select_effort(
                        EffortRoutingContext(
                            turn_index=ep.turns,
                            is_k2_standby=False,
                            prev_had_error=prev_had_error,
                            prev_motion_not_clean=prev_motion_not_clean,
                            prev_hard_anomaly=prev_hard_anomaly,
                            prev_grasp_empty=prev_grasp_empty,
                            prev_disturbance=bool(prev_disturbance or vis_anom),
                            prev_instruction_changed=prev_instruction_changed,
                            prev_had_contact_zoom=prev_had_contact_zoom,
                            prev_had_unlocalized_or_rough=prev_had_unlocalized_or_rough,
                            measured_thing_count=_measured_thing_count_now(),
                            holding_now=bool(cur_fk_pre.get("holding", False)),
                            is_bimanual=bool(
                                getattr(s, "two_hands", False)
                                or (isinstance(cur_fk_pre.get("arms"), Mapping) and len(cur_fk_pre["arms"]) >= 2)
                            ),
                            low_budget_urgency=low_budget_urg,
                            verify_finish_escalation=verify_finish_pending,
                            prev_code_len=prev_code_len,
                            prev_motion_calls=prev_motion_calls,
                            prev_reply_text=prev_reply_text,
                            prev_stdout=prev_stdout,
                            prev_stuck=bool(self._stuck_detector.hard_stuck_triggered),
                            context_usage_frac=(
                                min(1.0, float(ep._context_tokens()) / float(ep.compact_at))
                                if int(getattr(ep, "compact_at", 0) or 0) > 0
                                else 0.0
                            ),
                            remaining_turns_frac=(
                                max(0.0, float(int(getattr(s, "max_turns", 50)) - int(ep.turns)) / float(max(1, int(getattr(s, "max_turns", 50)))))
                            ),
                        )
                    )
                verify_finish_pending = False

                # Wave-7 ephemeral wrap-up reminder (Agent-S4 pattern, #335): appended ONLY to outgoing
                # wire copy when <=2 turns or <=40 sim steps remain — NEVER persisted to ep.conv.messages!
                wire_msgs = ep.conv.wire()
                rem_turns = int(getattr(s, "max_turns", 20)) - int(ep.turns)
                if ep.turns > 0 and (rem_turns <= 2 or (rem_steps is not None and rem_steps <= 40)):
                    wire_msgs = list(wire_msgs)
                    wire_msgs.append(
                        {
                            "role": "user",
                            "content": (
                                f"[budget_notice] Only {rem_turns} reply(s)"
                                + (f" and {rem_steps} sim steps" if rem_steps is not None else "")
                                + " remaining; avoid extra look()-only turns and complete the final action cleanly."
                            ),
                        }
                    )

                try:
                    with self.tracker.span("cloud_wait"):
                        if self._cascade_gateway is not None and eff_dec is not None:
                            reply = self._cascade_gateway.ask_streaming(
                                wire_msgs,
                                ep.tools,
                                deadline=ep.deadline,
                                stop=lambda: ep.session.over,
                                on_tool_arg_delta=_on_delta if self.cfg.enable_stream_ast_dispatch else None,
                                tier=eff_dec.tier,
                                reasoning_effort_override=eff_dec.effort,
                            )
                        else:
                            reply = adapter.ask_streaming(
                                wire_msgs,
                                ep.tools,
                                deadline=ep.deadline,
                                stop=lambda: ep.session.over,
                                on_tool_arg_delta=_on_delta if self.cfg.enable_stream_ast_dispatch else None,
                                reasoning_effort_override=(eff_dec.effort if eff_dec is not None else None),
                            )
                    used_model_now = str(getattr(reply, "model", None) or self._active_model_name or "unknown")
                    used_eff_now = str(
                        reply.reasoning_effort
                        or (eff_dec.effort if eff_dec is not None else self.cfg.pinned_reasoning_effort)
                    )
                    self.tracker.record_first_turn_ttft(reply.ttft_s)
                    self.tracker.record_cloud_turn_timing(ttft_s=reply.ttft_s, total_s=reply.seconds)
                    self.tracker.record_model_turn(
                        used_model_now,
                        effort=used_eff_now,
                        usage=reply.usage,
                    )
                    if self.effort_router is not None and eff_dec is not None:
                        self.effort_router.record_model_call(
                            used_model_now,
                            effort=used_eff_now,
                            latency_s=reply.seconds,
                            usage=reply.usage,
                            is_k2_standby=False,
                            escalated=bool(eff_dec.escalated or getattr(reply, "fallback_triggered", False)),
                        )
                except GatewayError as exc:
                    # Cleanly shut down any partially spawned statement executors on gateway error
                    had_streamed_exec = bool(exec_by_idx) or bool(interceptor.saw_motion_in_cell) or bool(any_tool_delta_seen[0])
                    for ex in exec_by_idx.values():
                        ex.notify_preempted(f"gateway_error:{exc.kind}")
                        ex.finish_stream(mono_now(self._clock), allow_incomplete_tail=False)
                    if exc.kind == "context" and ep._can_compact():
                        if ep._compact("context_refused"):
                            continue
                        return
                    exc_low = str(exc).lower()
                    # Wave-9 Codex #2 P0-5: strictly max 1 reactive 413 retry per turn, ONLY when
                    # zero streamed statements or physical actions executed, and ONLY if wire JSON shrunk!
                    if (
                        (not had_streamed_exec)
                        and last_413_retry_turn != ep.turns
                        and (
                            "413" in exc_low
                            or "request_body_too_large" in exc_low
                            or "too large" in exc_low
                            or "请求体过大" in exc_low
                        )
                    ):
                        dropped_n = self._recover_from_413_payload_too_large(ep)
                        if dropped_n > 0:
                            last_413_retry_turn = ep.turns
                            ep.rec.event(
                                {
                                    "kind": "robodive_v2_413_trim_retry",
                                    "new_bytes_max": int(getattr(ep.conv, "bytes_max", 0) or 0),
                                    "dropped": dropped_n,
                                }
                            )
                            continue
                    ep.end = {"time": "time_limit", "stopped": "episode_over"}.get(exc.kind, "gateway_error")
                    if exc.kind in ("refused", "context", "failing"):
                        ep.errors.append(str(exc))
                    ep.rec.event({"kind": "gateway_error", "error_kind": exc.kind, "error": str(exc)})
                    return
                finally:
                    pass

                stream_done_mono = mono_now(self._clock)
                inflight_ctx["stream_done"] = True
                full_c_done = str(inflight_ctx.get("code") or "")
                blocked_fn = inflight_ctx.get("k2_blocked_by_code") or code_has_post_motion_barrier
                if self.double_buffer.has_standby_or_inflight and blocked_fn(full_c_done):
                    self.double_buffer.invalidate_all("trailing_barrier_in_stream")
                    if self.effort_router is not None:
                        self.effort_router.record_k2_outcome(accepted=False)
                deferred = inflight_ctx.get("deferred_k2")
                if deferred is not None:
                    inflight_ctx["deferred_k2"] = None
                    if interceptor.motion_in_flight and not blocked_fn(full_c_done):
                        launch_fn = inflight_ctx.get("launch_k2_if_clear")
                        if callable(launch_fn):
                            launch_fn(*deferred)
                else:
                    # Never launch cell-start K=2 AFTER motion already finished during streaming
                    # (eliminates 0.00s-overlap dead-wait launches!).
                    if interceptor.motion_in_flight or (not interceptor.saw_motion_in_cell):
                        cell_start_fn = inflight_ctx.get("maybe_launch_cell_start_k2")
                        if callable(cell_start_fn):
                            cell_start_fn(full_c_done)
                ep.turns += 1
                self.tracker.record_turn(1)
                if (
                    self.cfg.preserve_reasoning_output
                    and hasattr(ep.gateway, "record_assistant_output")
                    and isinstance(getattr(reply, "raw_message", None), Mapping)
                ):
                    raw_items = reply.raw_message.get("_responses_output")
                    if isinstance(raw_items, list) and raw_items:
                        ep.gateway.record_assistant_output(ep.turns - 1, raw_items, assistant_msg=reply.raw_message)
                for k in ep.tokens:
                    ep.tokens[k] += reply.usage.get(k, 0)
                calls = [ep._normalise(c, i) for i, c in enumerate(reply.calls)]
                ep.conv.assistant(
                    reply.text,
                    calls,
                    reply.raw_message.get("_blocks"),
                    reply.reasoning if s.history_reasoning and s.api == "openai" else None,
                )
                ep._count(reply)
                ep.rec.event(
                    {
                        "kind": "reply",
                        "turn": ep.turns,
                        "text": reply.text,
                        "reasoning": reply.reasoning,
                        "calls": [c["function"]["name"] for c in calls],
                        "finish_reason": reply.finish_reason,
                        "usage": reply.usage,
                        "seconds": round(reply.seconds, 2),
                        "attempts": reply.attempts,
                        "first_s": round(reply.ttft_s, 2) if reply.ttft_s is not None else None,
                        "model": used_model_now,
                        "cascade_tier": getattr(reply, "tier", None),
                        "cascade_fallback": bool(getattr(reply, "fallback_triggered", False)),
                        "reasoning_effort": (
                            reply.reasoning_effort
                            or (eff_dec.effort if eff_dec is not None else None)
                        ),
                        "effort_reason": (eff_dec.reason if eff_dec is not None else "fixed_mode"),
                    }
                )

                turn_reply_text = str(reply.text or "")
                if not calls:
                    # Wave-7 response 4-class handling (OpenHands SDK #335): distinguish token-limit
                    # reasoning truncation (`finish_reason == "length"`) from voluntary early finish.
                    if reply.finish_reason == "length" and not ep.session.over and nudges > 0:
                        nudges -= 1
                        ep.conv.user(
                            "Your previous reply hit the output token limit before emitting a python tool call. "
                            "Emit a concise executable python cell directly now."
                        )
                        ep.rec.event({"kind": "nudge", "left": nudges, "reason": "reasoning_only_length_truncation"})
                        continue
                    # VERIFY_FINISH_HIGH_EFFORT (#291): 0ms tax on true successes (sim ends automatically).
                    # If model tries to stop with zero tool calls on a downshifted low/medium turn while
                    # the episode is still not over, intercept once and escalate to full base_effort!
                    if (
                        (not ep.session.over)
                        and self.effort_router is not None
                        and self.effort_router.mode != "fixed"
                        and eff_dec is not None
                        and eff_dec.effort != self.effort_router.base_effort
                        and (not verify_finish_used_once)
                    ):
                        verify_finish_used_once = True
                        verify_finish_pending = True
                        self.effort_router.record_verify_finish_intercept()
                        ep.conv.user(ep.session.nudge_text())
                        ep.rec.event(
                            {
                                "kind": "verify_finish_escalate",
                                "turn": ep.turns,
                                "from_effort": eff_dec.effort,
                                "to_effort": self.effort_router.base_effort,
                            }
                        )
                        continue
                    if nudges <= 0:
                        ep.end = "no_tool_call"
                        return
                    nudges -= 1
                    ep.conv.user(ep.session.nudge_text())
                    ep.rec.event({"kind": "nudge", "left": nudges})
                    continue

                reply_is_complete = bool(getattr(reply, "completed", True)) and (not bool(getattr(reply, "cancelled", False)))
                for idx, call in enumerate(calls):
                    if idx in exec_by_idx:
                        ex = exec_by_idx[idx]
                        # Wave-10/11 Codex #4/#5 P0-A: strictly validate complete stream, zero duplicate `"code"` keys,
                        # and exact match between streamed code and authoritative final JSON arguments!
                        call_args_str = str((call.get("function") or {}).get("arguments") or "")
                        call_args_json_ok = False
                        dup_code_key = False
                        auth_code: Optional[str] = None
                        try:
                            code_key_hits = [0]

                            def _check_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
                                d: Dict[str, Any] = {}
                                for k, v in pairs:
                                    if k == "code":
                                        code_key_hits[0] += 1
                                    d[k] = v
                                return d

                            parsed_a = json.loads(call_args_str, object_pairs_hook=_check_dup_pairs)
                            dup_code_key = code_key_hits[0] > 1
                            if isinstance(parsed_a, dict) and not dup_code_key:
                                call_args_json_ok = True
                                raw_c = parsed_a.get("code")
                                if isinstance(raw_c, str):
                                    auth_code = raw_c
                        except Exception:
                            call_args_json_ok = False
                        stream_is_complete = (
                            reply_is_complete
                            and ex.json_extractor.finished
                            and call_args_json_ok
                            and (not dup_code_key)
                            and (auth_code is None or auth_code == ex.json_extractor.full_code)
                        )
                        if not stream_is_complete:
                            inc_why = (
                                "duplicate_code_key"
                                if dup_code_key
                                else (
                                    "contradicted_stream_arguments"
                                    if (auth_code is not None and auth_code != ex.json_extractor.full_code)
                                    else (getattr(reply, "incomplete_reason", None) or "incomplete_tool_arguments")
                                )
                            )
                            ex.notify_preempted(f"incomplete_stream:{inc_why}")
                        try:
                            outcome, ledger = ex.finish_stream(
                                stream_done_mono,
                                allow_incomplete_tail=False,
                                authoritative_code=auth_code,
                                stream_complete=stream_is_complete,
                            )
                        finally:
                            if ep_ticker is not None:
                                ep_ticker.resume()
                        # Wave-10 Codex #4 P1-4: use exact pre-execution step of the cell (eliminates inter-cell step gaps!)
                        before_step = (
                            ex.first_step_before
                            if ex.first_step_before is not None
                            else ex.initial_sim_step
                        )
                        for c in outcome.calls:
                            ep.robot_calls[c["name"]] = ep.robot_calls.get(c["name"], 0) + 1
                        text = outcome.output
                        if outcome.error:
                            turn_had_error = True
                            text = (text.rstrip("\n") + "\n" if text.strip() else "") + _compact_cell_error(outcome.error)
                        if ledger.interrupted_reason:
                            text = (text.rstrip("\n") + "\n" if text.strip() else "") + ledger.format_for_system2()
                        text = text.strip("\n") or "(no output)"
                        after = ep.session.step
                        status = [
                            f"step {after} of {ep.session.step_limit}" if after is not None else "",
                            f"reply {ep.turns} of {s.max_turns}",
                        ]
                        text += "\n— " + " · ".join(x for x in status if x)
                        if interceptor.saw_motion_in_cell and not ep.session.over:
                            st_line = _format_compact_post_motion_state(get_current_fk())
                            if st_line:
                                text += "\n" + st_line
                        note = ep.session.cell_note()
                        if note:
                            turn_note_changed = True
                            text += "\n" + note
                            ep.rec.event({"kind": "cell_note", "cell": ex.cell_id, "text": note})
                            self.double_buffer.invalidate_standby("dynamic_instruction_changed")
                        if outcome.stopped or ep.session.over:
                            text += "\n" + ep._over_text()
                        elif (
                            interceptor.motion_goto_count > 0
                            and not outcome.error
                            and self.live_sys1_hook is not None
                            and hasattr(self.live_sys1_hook, "check_single_step_no_effect")
                        ):
                            try:
                                ne_flag, ne_note = self.live_sys1_hook.check_single_step_no_effect(
                                    getattr(ep.session, "host", None)
                                )
                                if ne_flag and ne_note:
                                    text += "\n" + ne_note
                                    interceptor.last_motion_clean = False
                                    interceptor.last_turn_hard_anomaly = True
                                    turn_no_effect = True
                            except Exception:
                                pass
                        if "notexecuted" in text.lower():
                            turn_not_executed = True
                        if _stdout_has_unlocalized_or_rough(text):
                            turn_had_unlocalized_or_rough = True
                        turn_stdout_parts.append(text)
                        cell_full_code = ex.json_extractor.full_code or ""
                        turn_code_len += len(cell_full_code)
                        vt_ep = inflight_ctx.get("var_tracker")
                        if vt_ep is not None and cell_full_code and not outcome.error:
                            mt_raw = getattr(self.live_sys1_hook, "_measured_targets", None) if self.live_sys1_hook is not None else None
                            vt_ep.update_from_code(
                                cell_full_code,
                                measured_targets=(mt_raw if isinstance(mt_raw, Mapping) else None),
                            )
                        turn_call_names.extend(str(c.get("name") or "") for c in outcome.calls)
                        ep.rec.cell(
                            ex.cell_id,
                            ex.json_extractor.full_code,
                            {
                                "output": outcome.output,
                                "error": outcome.error,
                                "stopped": outcome.stopped,
                                "restarted": outcome.restarted,
                                "seconds": round(outcome.elapsed_s, 2),
                                "calls": outcome.calls,
                                "step_before": before_step,
                                "step_after": after,
                                "turn": ep.turns,
                                "streamed_ast": True,
                            },
                        )
                        ep.conv.tool(call["id"], text)
                    else:
                        # Wave-11 Codex #5 P0-A: NEVER execute additional tool calls (idx >= 1) on an incomplete turn!
                        if not reply_is_complete:
                            inc_why = getattr(reply, "incomplete_reason", None) or "incomplete_turn"
                            turn_had_error = True
                            ep.conv.tool(
                                call["id"],
                                f"IncompleteStreamError: turn did not complete cleanly ({inc_why}); tool call skipped without execution.",
                            )
                        else:
                            call_fn_name = str((call.get("function") or {}).get("name") or "").strip().lower()
                            if (
                                call_fn_name == "finish"
                                and (not ep.session.over)
                                and self.effort_router is not None
                                and self.effort_router.mode != "fixed"
                                and eff_dec is not None
                                and eff_dec.effort != self.effort_router.base_effort
                                and (not verify_finish_used_once)
                                and ep.turns < int(getattr(s, "max_turns", 50)) - 1
                                and (rem_steps is None or rem_steps >= 15)
                            ):
                                verify_finish_used_once = True
                                verify_finish_pending = True
                                self.effort_router.record_verify_finish_intercept()
                                ep.rec.event(
                                    {
                                        "kind": "verify_finish_escalate",
                                        "turn": ep.turns,
                                        "source": "finish_tool",
                                        "from_effort": eff_dec.effort,
                                        "to_effort": self.effort_router.base_effort,
                                    }
                                )
                                ep.conv.tool(
                                    call["id"],
                                    "Finish deferred for high-effort verification: the environment has not yet confirmed task completion. "
                                    "Inspect the current scene and either complete any remaining steps cleanly or call finish() again if truly done/impossible.",
                                )
                            else:
                                ep.conv.tool(call["id"], ep._answer(call))

            # Wave-6/6b P0-1 (#290-3/#292-2): ONLY on hard failed/blocked/NO-EFFECT/empty-grasp turns
            # (excludes benign 5mm `short of target`; <=3/ep + 1.5cm pose cooldown in live_sys1_hook;
            # 0 bytes / 0ms on smooth turns!), attach 1 raw 2.5x pure-RGB FK contact macro crop
            # (backs off ONLY if a reactive 413 already tightened bytes_max near current live_bytes).
            live_img_bytes = 0
            cur_bytes_cap = 10_000_000
            if ep.conv is not None and hasattr(ep.conv, "live_counts"):
                try:
                    live_img_bytes = int(ep.conv.live_counts()[1])
                    cur_bytes_cap = int(getattr(ep.conv, "bytes_max", 10_000_000) or 10_000_000)
                except Exception:
                    live_img_bytes = 0
            if (
                (turn_had_error or interceptor.last_turn_hard_anomaly or interceptor.last_grasp_empty)
                and (not ep.session.over)
                and live_img_bytes < max(500_000, cur_bytes_cap - 200_000)
                and self.live_sys1_hook is not None
                and hasattr(self.live_sys1_hook, "render_contact_zoom_for_host")
            ):
                try:
                    cz_cam, cz_rgb = self.live_sys1_hook.render_contact_zoom_for_host(
                        getattr(ep.session, "host", None),
                        zoom_factor=2.5,
                        out_size=320,
                        as_jpeg=False,
                    )
                    if cz_cam is not None and cz_rgb is not None:
                        ep._attach("contact_zoom", cz_rgb, f"{cz_cam} contact zoom (2.5x pure RGB)")
                        turn_had_contact_zoom = True
                except Exception:
                    pass

            # Wave-7 Embodied 4-Mode Stuck & A-B Oscillation Detector (0ms / 0-tok on clean turns!)
            if turn_note_changed or disturbance_seen_in_turn[0]:
                self._stuck_detector.mark_resumed()
            elif not ep.session.over:
                sv = self._stuck_detector.observe(
                    turn_idx=ep.turns,
                    call_names=tuple(turn_call_names),
                    fk_after=get_current_fk(),
                    had_motion=bool(interceptor.saw_motion_in_cell),
                    had_error=bool(turn_had_error),
                    hard_anomaly=bool(interceptor.last_turn_hard_anomaly),
                    grasp_empty=bool(interceptor.last_grasp_empty),
                    no_effect=bool(turn_no_effect),
                    not_executed=bool(turn_not_executed),
                )
                if sv.notice:
                    self.double_buffer.invalidate_all(f"stuck:{sv.pattern}")
                    ep.conv.user(sv.notice)
                    ep.rec.event(
                        {
                            "kind": "stuck_notice",
                            "turn": ep.turns,
                            "stage": sv.stage,
                            "pattern": sv.pattern,
                            "notice": sv.notice,
                        }
                    )

            # Persist generic runtime flags for next turn's AdaptiveEffortRouter v2 decision
            prev_had_error = bool(turn_had_error)
            prev_motion_not_clean = bool(not interceptor.last_motion_clean)
            prev_hard_anomaly = bool(interceptor.last_turn_hard_anomaly)
            prev_grasp_empty = bool(interceptor.last_grasp_empty)
            prev_disturbance = bool(disturbance_seen_in_turn[0])
            prev_instruction_changed = bool(turn_note_changed)
            prev_had_contact_zoom = bool(turn_had_contact_zoom)
            prev_had_unlocalized_or_rough = bool(turn_had_unlocalized_or_rough)
            prev_code_len = int(turn_code_len)
            prev_motion_calls = int(interceptor.motion_goto_count)
            prev_reply_text = turn_reply_text
            prev_stdout = "\n".join(turn_stdout_parts)

            if ep.turn_pictures:
                from hexashell.runtime.episode import PICTURES_PER_TURN

                pics = ep.turn_pictures[-PICTURES_PER_TURN:]
                skipped = len(ep.turn_pictures) - len(pics)
                intro = "Pictures from robot.look() in this turn" + (
                    f" (the first {skipped} were left out: at most {PICTURES_PER_TURN} per turn)" if skipped else ""
                )
                ep.conv.user(intro + ":", pics)
            ep.session.pictures_shown()
            if ep.finish is not None:
                ep.end = "finish"
                return
            if self.double_buffer.has_standby_or_inflight and not ep.session.over:
                # Hard fail-closed floor (V-W4-1 + Wave-4b + Wave-9 Codex #2 P0-1/P0-A):
                # NEVER commit a K=2 standby if this turn executed zero physical motion, ran any
                # post-motion `measure`/`find`, failed FrameValidityGate (`not last_frame_valid`),
                # or saw a carry slip (`saw_runtime_slip_in_cell`).
                effective_barrier = (
                    interceptor.saw_post_motion_barrier_in_cell
                    or (not interceptor.saw_motion_in_cell)
                    or interceptor.saw_post_motion_measure_in_cell
                    or (not interceptor.last_frame_valid)
                    or interceptor.saw_runtime_slip_in_cell
                )
                cur_fk_now = get_current_fk()
                if (
                    effective_barrier
                    and interceptor.saw_motion_in_cell
                    and not interceptor.saw_post_motion_measure_in_cell
                    and not turn_had_error
                    and not turn_note_changed
                    and not disturbance_seen_in_turn[0]
                ):
                    cell_code = str(inflight_ctx.get("code") or "")
                    has_grip_open = code_has_irreversible_release(cell_code) or bool(
                        interceptor.saw_runtime_release_in_cell
                    )
                    has_grip_close = (
                        "gripper(" in cell_code and ("'close'" in cell_code or '"close"' in cell_code)
                    ) or bool(interceptor.saw_runtime_close_in_cell)
                    holding_now = bool(cur_fk_now["holding"]) if "holding" in cur_fk_now else None
                    v_mode = (
                        "placement_verify"
                        if has_grip_open
                        else ("grasp_verify" if has_grip_close else "motion_verify")
                    )

                    # Wave-4 (<1ms CPU) pure-RGB non-robot tabletop abrupt-change guard:
                    # rejects K=2 swap on sudden non-robot scene changes (e.g. teleported container/obstacle)
                    # while ignoring D09 global exposure jumps.
                    scene_changed_outside_robot = False
                    scene_change_reason = "skipped"
                    if (
                        self.live_sys1_hook is not None
                        and hasattr(self.live_sys1_hook, "check_scene_changed_outside_robot")
                    ):
                        try:
                            sc_flag, sc_why = self.live_sys1_hook.check_scene_changed_outside_robot(
                                getattr(ep.session, "host", None),
                                consume_before=not self.cfg.enable_sys1_jev_verify,
                            )
                            scene_changed_outside_robot = bool(sc_flag)
                            scene_change_reason = str(sc_why or "")
                        except Exception:
                            scene_changed_outside_robot = False
                            scene_change_reason = "error"

                    # Wave-5 Doppio asymmetric JEV aim-advisory check (0ms non-blocking poll when --enable-jev):
                    # NEVER overrides proprioceptive success or halts motion; only cancels optimistic K=2
                    # if calibrated target_detail (0% FPR @ <=0.10) flagged aim mismatch.
                    aim_diverged = False
                    if (
                        self.cfg.enable_sys1_jev_verify
                        and self.live_sys1_hook is not None
                        and hasattr(self.live_sys1_hook, "poll_async_aim_advisory")
                    ):
                        try:
                            aim_diverged, _aim_v = self.live_sys1_hook.poll_async_aim_advisory(timeout_s=0.0)
                        except Exception:
                            aim_diverged = False

                    # Wave-5 Deterministic Arrival Consistency + Pure-RGB FrameValidity + SceneChange Gate (0–1ms!):
                    # - Type E-place (`gripper('open')` / `grip='open'`): NEVER optimistic swap.
                    # - Type E-grasp (`gripper('close')`): requires `holding_now is True` + clean motion + valid RGB + no scene change.
                    # - Type D (`motion_verify`): requires clean motion (`reached`, `!blocked`, `!dropped`) + valid RGB + no scene change.
                    proprio_ok = False
                    proprio_reason = "ok"
                    if has_grip_open or interceptor.saw_runtime_release_in_cell:
                        proprio_reason = "placement_requires_fresh_look"
                    elif interceptor.saw_runtime_home_in_cell:
                        proprio_reason = "foreground_home_requires_fresh_look"
                    elif interceptor.saw_runtime_contact_in_cell:
                        proprio_reason = "foreground_contact_requires_fresh_look"
                    elif not interceptor.last_motion_clean:
                        proprio_reason = "motion_not_clean_blocked_or_short"
                    elif not interceptor.last_frame_valid:
                        proprio_reason = "frame_validity_gate_failed"
                    elif scene_changed_outside_robot:
                        proprio_reason = scene_change_reason or "scene_changed_outside_robot"
                    elif aim_diverged:
                        proprio_reason = "sys1_aim_advisory_diverged"
                    elif has_grip_close and holding_now is not True:
                        proprio_reason = f"grasp_not_holding(holding={holding_now})"
                    else:
                        proprio_ok = True

                    # Optional JEV safety backstop when `--enable-jev` is explicitly enabled:
                    # Only rejects on extreme visual disaster (`p_subgoal < 0.15` & `choice_conf >= 0.90`).
                    jev_disaster_block = False
                    if (
                        proprio_ok
                        and self.cfg.enable_sys1_jev_verify
                        and self.live_sys1_hook is not None
                        and hasattr(self.live_sys1_hook, "verify_k2_standby_with_jev")
                    ):
                        try:
                            sg_desc = (
                                "Confirm the robot executed its grasp and lift motion cleanly "
                                "without collision, tip-over, or unexpected scene disturbance."
                                if has_grip_close
                                else "Confirm the robot arm smoothly moved to its commanded intermediate waypoint "
                                "without collision or unexpected displacement of scene objects."
                            )
                            approved, verdict = self.live_sys1_hook.verify_k2_standby_with_jev(
                                getattr(ep.session, "host", None),
                                subgoal_desc=sg_desc,
                                holding_now=holding_now,
                                verify_mode=v_mode,
                                sim_step=int(ep.session.step or 0),
                                turn_id=ep.turns,
                                generation=self.safety.generation,
                            )
                            raw_sig = getattr(verdict, "raw_signals", None) or {}
                            p_sub = float(raw_sig.get("p_subgoal_achieved", 0.5))
                            ch_c = float(raw_sig.get("choice_conf", 0.0))
                            ch_v = str(raw_sig.get("choice", ""))
                            if not approved and ch_v == "FAIL" and p_sub < 0.15 and ch_c >= 0.90:
                                jev_disaster_block = True
                                proprio_ok = False
                                proprio_reason = f"jev_disaster_backstop(p={p_sub:.2f},conf={ch_c:.2f})"
                            ep.rec.event(
                                {
                                    "kind": "jev_k2_gate",
                                    "turn": ep.turns,
                                    "approved": bool(proprio_ok),
                                    "jev_disaster_block": jev_disaster_block,
                                    "verify_mode": v_mode,
                                    "status": getattr(verdict, "status", None),
                                    "confidence": getattr(verdict, "confidence", None),
                                    "latency_s": getattr(verdict, "latency_s", None),
                                    "reason": getattr(verdict, "reason", None),
                                    "raw_signals": raw_sig,
                                }
                            )
                        except Exception:
                            pass

                    ep.rec.event(
                        {
                            "kind": "k2_proprio_gate",
                            "turn": ep.turns,
                            "verify_mode": v_mode,
                            "approved": bool(proprio_ok),
                            "reason": proprio_reason,
                            "holding_now": holding_now,
                            "motion_clean": bool(interceptor.last_motion_clean),
                            "frame_valid": bool(interceptor.last_frame_valid),
                            "scene_changed_outside_robot": bool(scene_changed_outside_robot),
                            "scene_change_reason": scene_change_reason,
                        }
                    )
                    if proprio_ok:
                        effective_barrier = False

                # Wave-5 Arrival Consistency Gate (#221/#223): when proprioceptive Arrival Consistency
                # passed cleanly (0 errors, every motion reached=True & !blocked & !dropped, valid RGB,
                # no scene change, holding confirmed) on a multi-goto / variable / relative compound cell,
                # pass `arrival_consistency_ok=True` so wrapper helpers (`def go(p): ...`) and `both(by=...)`
                # are not falsely rejected by static-AST FK drift!
                arrival_ok = (
                    (not turn_had_error)
                    and (not turn_note_changed)
                    and (not disturbance_seen_in_turn[0])
                    and interceptor.saw_motion_in_cell
                    and (not interceptor.saw_post_motion_measure_in_cell)
                    and interceptor.last_motion_clean
                    and interceptor.last_frame_valid
                    and (not effective_barrier)
                )
                swap = self.double_buffer.await_and_validate_swap(
                    cur_fk_now,
                    cell_ok=not turn_had_error,
                    instruction_changed=turn_note_changed,
                    tracked_3d_now=(get_tracked_3d() if callable(get_tracked_3d) else None),
                    has_disturbance=disturbance_seen_in_turn[0],
                    has_settle_barrier=effective_barrier,
                    arrival_consistency_ok=arrival_ok,
                )
                ep.rec.event(
                    {
                        "kind": "k2_swap",
                        "turn": ep.turns,
                        "accepted": bool(swap.accepted),
                        "reason": swap.reason,
                        "tail_wait_s": round(float(swap.tail_wait_s), 4),
                        "overlap_saved_s": round(float(swap.overlap_saved_s), 4),
                    }
                )
                if self.effort_router is not None:
                    self.effort_router.record_k2_outcome(accepted=bool(swap.accepted))
                if swap.accepted and swap.candidate is not None:
                    pending_standby = swap.candidate

    @staticmethod
    def _run_kernel_stmt(kernel: Any, code: str) -> StatementExecOutcome:
        res = kernel.run(code)
        return StatementExecOutcome(
            output=res.output,
            error=res.error,
            stopped=res.stopped,
            restarted=res.restarted,
            elapsed_s=res.elapsed,
            calls=list(res.calls),
        )

    def _write_breakdown(self, folder: Path, breakdown: EpisodeLatencyBreakdown) -> None:
        try:
            bdict = breakdown.to_dict()
            target = Path(folder) / "robodive_latency.json"
            target.write_text(json.dumps(bdict, indent=2), encoding="utf-8")
            # Enrich result.json with verifier-expected clock_mode & transparent latency fields
            res_path = Path(folder) / "result.json"
            if res_path.is_file():
                res = json.loads(res_path.read_text(encoding="utf-8"))
                res["robodive_mode"] = bdict["mode"]
                res["clock_mode"] = bdict["clock_mode"]
                res["preserve_reasoning_output"] = bool(self.cfg.preserve_reasoning_output)
                if self.effort_router is not None:
                    et = self.effort_router.telemetry_dict()
                    is_adaptive = self.cfg.mode == "robodive_v2" and self.effort_router.mode != "fixed"
                    res["adaptive_effort_enabled"] = bool(is_adaptive)
                    res["effort_router_mode"] = et["effort_routing_mode"]
                    res["effort_routing_mode"] = et["effort_routing_mode"]
                    res["effort_router_telemetry"] = et
                    res["stuck_nudges_emitted"] = int(self._stuck_detector.nudges_emitted)
                    if et["total_cloud_calls"] > 0:
                        res["effort_call_counts"] = et["effort_call_counts"]
                        res["effort_ratios"] = et["effort_ratios"]
                        res["effort_latency_mean_s"] = et["effort_latency_mean_s"]
                        if et.get("model_call_counts"):
                            res["model_call_counts"] = dict(et["model_call_counts"])
                            res["model_ratios"] = dict(et["model_ratios"])
                            res["model_latency_mean_s"] = dict(et.get("model_latency_mean_s") or {})
                            res["token_usage_by_model"] = dict(et.get("token_usage_by_model") or {})
                        else:
                            mname = self._active_model_name or str(res.get("model") or "")
                            if mname:
                                res["model_call_counts"] = {mname: int(et["total_cloud_calls"])}
                                res["model_ratios"] = {mname: 1.0}
                # Mandatory #15/#20 hardware & protocol parity fields
                res["gpu_sku"] = detect_gpu_sku()
                if self._ep_max_turns is not None:
                    res["max_turns"] = int(self._ep_max_turns)
                if self._active_model_name:
                    res["model"] = self._active_model_name
                if self._ep_skills is not None:
                    res["skills"] = bool(self._ep_skills)
                if self._ep_use_depth is not None:
                    res["use_depth"] = bool(self._ep_use_depth)
                if self._vision_window is not None:
                    res["vision_window_telemetry"] = self._vision_window.telemetry_dict()
                if self._async_compactor is not None:
                    res["async_compaction_telemetry"] = self._async_compactor.telemetry_dict()
                if self._cascade_gateway is not None:
                    res["cascade_fallback_telemetry"] = self._cascade_gateway.fallback_telemetry()
                if self.cfg.eval_tier_tag:
                    res["eval_tier_tag"] = self.cfg.eval_tier_tag
                if self.cfg.dev_proxy_only:
                    res["dev_proxy_only"] = True
                if getattr(self, "_last_stress_ticker_telemetry", None) is not None:
                    res["stress_ticker_telemetry"] = dict(self._last_stress_ticker_telemetry)
                res["latency_breakdown"] = bdict
                for k in (
                    "completion_time_s",
                    "sim_motion_s",
                    "cloud_wait_s",
                    "cloud_ttft_s",
                    "cloud_decode_s",
                    "render_s",
                    "perception_s",
                    "perception_wait_s",
                    "ipc_poll_s",
                    "compaction_s",
                    "async_compaction_bg_s",
                    "idle_wait_ratio",
                    "chunk_k_mean",
                    "get_obs_calls",
                    "take_action_calls",
                    "cached_tokens",
                    "cache_creation_tokens",
                    "prompt_tokens",
                    "prompt_cache_hit_ratio",
                    "first_turn_ttft_s",
                    "turns",
                    "overlap_saved_s",
                    "stream_ast_lead_s",
                    "prefetch_saved_s",
                    "jev_turns_saved",
                    "preempt_count",
                    "preempt_reaction_ms_p50",
                    "k2_late_bound_launches",
                    "k2_late_bound_commits",
                    "k2_late_bound_bind_ms_p50",
                ):
                    res[k] = bdict[k]
                if bdict.get("model_call_counts") and "model_call_counts" not in res:
                    res["model_call_counts"] = dict(bdict["model_call_counts"])
                if bdict.get("model_ratios") and "model_ratios" not in res:
                    res["model_ratios"] = dict(bdict["model_ratios"])
                if bdict.get("token_usage_by_model") and "token_usage_by_model" not in res:
                    res["token_usage_by_model"] = dict(bdict["token_usage_by_model"])
                res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        except Exception:
            pass
