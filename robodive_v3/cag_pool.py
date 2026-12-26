"""CAG Candidate Pool, Safety Guards, Immutable Detachment, Config & Timeline Logger.

Pure CPU, zero-network, zero-asyncio module extracted from `cag_engine.py` for lean modular CAG architecture.
Contains:
  - `CAGConfig`, `LiveObsSnapshot`, `CAGCandidate`, `CAGSelectionResult`, `CandidateEntry` (`_PoolEntry`)
  - `CAGTimelineLogger` (atomic POSIX `dir_fd` `O_DIRECTORY|O_NOFOLLOW` JSONL persistence)
  - `CandidatePool` (single-source-of-truth `_entries`, ABA-proof `_seen_req_ids`, immutable `_FrozenReplyTemplate`,
    fail-closed holding/TCP/IK/replay/outcome gates, write-once authoritative scheduler binding)
  - General robotics AST/code classification, dual-arm drift helpers, and structured `progress_ledger` sanitization.
"""
from __future__ import annotations

import ast
import base64
import copy
from dataclasses import dataclass, field
import errno
import io
import json
import math
import os
from pathlib import Path
import secrets
import stat
import threading
import time
from types import MappingProxyType
import urllib.parse
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

from hexashell.runtime.llm import Reply  # type: ignore[import]

from .contingency import (
    ContingencyOption,
    _dedupe_spatially_overlapping_options,
    _has_invalid_robot_api_usage,
    _is_holding_retry_suppressed,
    _is_stale_replay_option,
    _violates_holding_safety,
    extract_structured_actions,
)

_AUTHORITATIVE_SCHEDULER_CLS: Optional[type] = None
_SCHEDULER_CLS_LOCK = threading.Lock()


def _register_authoritative_scheduler_cls(cls: type) -> None:
    """Write-once registration of the exact `ContinuousS2Scheduler` class for unforgeable pool owner binding."""
    global _AUTHORITATIVE_SCHEDULER_CLS
    if not isinstance(cls, type):
        raise TypeError("authoritative scheduler class must be a type")
    with _SCHEDULER_CLS_LOCK:
        if _AUTHORITATIVE_SCHEDULER_CLS is not None and _AUTHORITATIVE_SCHEDULER_CLS is not cls:
            raise RuntimeError("authoritative scheduler class already registered")
        _AUTHORITATIVE_SCHEDULER_CLS = cls


MACRO_CHUNK_GUIDANCE = (
    "Prefer safe, reversible 2-3 primitive macro-blocks (for example, approach + descend + gripper, "
    "or lift + transit + align) when targets are already localized, avoiding isolated tiny micro-moves."
)

MACRO_CHUNK_LIBERO_GUIDANCE = (
    "\n## Efficient Preemptible Macro-Motion Chaining\n"
    "- Once target 3D coordinates are already localized in REPL variables, chain natural safe, reversible "
    "2-4 primitive physical macro-blocks in a single Python cell (for example: approach -> descend -> "
    "`robot.gripper('close')` -> lift, or lift -> transit -> align -> `robot.gripper('open')`) instead of "
    "splitting each tiny move into separate single-primitive turns.\n"
    "- Keep every primitive collision-safe with clear vertical approach/lift margins, and stop at a clean "
    "boundary whenever new visual localization (`find`/`measure`) or post-contact verification is needed.\n"
)

SAFE_MACRO_CHUNK_V2_GUIDANCE = (
    "\n## Watchdog-Guarded Safe Macro-Motion Chaining\n"
    "- When 3D target coordinates are already localized in REPL variables, chain natural safe, reversible "
    "2-4 primitive physical macro-blocks in one Python cell (for example: approach -> descend -> "
    "`g = robot.gripper(arm, 'close')` -> `if g.holding: robot.goto(arm, by=(0, 0, 0.10))`, "
    "or lift -> transit -> pre_place guarded with `if m.ok:`) instead of isolated 1-move micro-steps; "
    "active mid-motion visual and proprioceptive watchdogs protect long transits.\n"
    "- Strict safety boundaries: NEVER chain 5 or more physical primitives in one cell; NEVER chain another "
    "motion past `contact=True` or past an unverified blind grasp/release without checking `if g.holding:` / "
    "`if m.ok:`; stop at a clean boundary whenever `find`/`measure` visual localization is needed.\n"
)

_SAFE_MACRO_MAX_CODE_CHARS = 8192
_SAFE_MACRO_MAX_AST_NODES = 256
_SAFE_MACRO_MAX_IF_DEPTH = 4
_SAFE_MACRO_MAX_PATHS = 16
_SAFE_MACRO_ROBOT_RECEIVERS = frozenset({"robot", "session", "env"})
_SAFE_MACRO_MOTION_OPS = frozenset({"goto", "gripper", "both", "home", "arc", "push_arc", "hand"})
_SAFE_MACRO_COMPAT_OPS = frozenset({"goto", "gripper", "home"})
_SAFE_MACRO_FORBIDDEN_OPS = frozenset(
    {
        "find",
        "measure",
        "to_world",
        "to_pixel",
        "look_crop",
        "crop",
        "grid",
        "wait",
        "things",
        "task",
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
    }
)
_SAFE_MACRO_PURE_BUILTINS = frozenset({"print", "len", "round", "abs", "min", "max", "int", "float", "bool"})
_SAFE_MACRO_DYNAMIC_ARM = "__dynamic__"
_SAFE_MACRO_MATH_FUNCS = frozenset(
    {"sqrt", "sin", "cos", "tan", "atan2", "hypot", "fabs", "floor", "ceil", "degrees", "radians", "copysign"}
)


def _safe_eval_static_num(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        try:
            fv = float(node.value)
        except (TypeError, ValueError, OverflowError):
            return None
        return fv if math.isfinite(fv) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _safe_eval_static_num(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _extract_static_gripper_arm_cmd(call: ast.Call) -> Tuple[Optional[str], Optional[str]]:
    """Extract `(arm, cmd)` from a `gripper(...)` AST call:
    - `arm`: `'left'` / `'right'` / `None` (single-arm) / `'_SAFE_MACRO_DYNAMIC_ARM'` (dynamic arm var).
    - `cmd`: `'open'` / `'close'` / `None` (unknown/dynamic/contradictory).
    guard: Preserves statically known `cmd` when `arm` is dynamic (e.g. `robot.gripper(arm, 'close')`)."""
    arm: Optional[str] = None
    cmd: Optional[str] = None
    dyn_arm = False

    def _norm_cmd(v: Any) -> Optional[str]:
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("close", "closed", "grasp", "grab"):
                return "close"
            if s in ("open", "opened", "release"):
                return "open"
        if isinstance(v, bool):
            return "open" if v else "close"
        return None

    for kw in call.keywords:
        if kw.arg == "arm":
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                av = kw.value.value.strip().lower()
                if av not in ("left", "right") or (arm is not None and arm != av):
                    return _SAFE_MACRO_DYNAMIC_ARM, None
                arm = av
            else:
                dyn_arm = True
        elif kw.arg in ("action", "cmd", "state", "grip", "open"):
            if not isinstance(kw.value, ast.Constant):
                return (_SAFE_MACRO_DYNAMIC_ARM if dyn_arm else arm), None
            cv = _norm_cmd(kw.value.value)
            if cv is None or (cmd is not None and cmd != cv):
                return (_SAFE_MACRO_DYNAMIC_ARM if dyn_arm else arm), None
            cmd = cv
    if len(call.args) > 2:
        return _SAFE_MACRO_DYNAMIC_ARM, None
    for idx_a, a in enumerate(call.args):
        if isinstance(a, ast.Constant):
            if isinstance(a.value, str) and a.value.strip().lower() in ("left", "right"):
                av = a.value.strip().lower()
                if arm is not None and arm != av:
                    return _SAFE_MACRO_DYNAMIC_ARM, None
                arm = av
            else:
                cv = _norm_cmd(a.value)
                if cv is None or (cmd is not None and cmd != cv):
                    return (_SAFE_MACRO_DYNAMIC_ARM if dyn_arm else arm), None
                cmd = cv
        elif idx_a == 0 and len(call.args) == 2 and arm is None:
            # 2-arg `robot.gripper(arm_var, 'close')`: arg 0 is dynamic arm; still inspect arg 1 for static cmd!
            dyn_arm = True
        else:
            return (_SAFE_MACRO_DYNAMIC_ARM if dyn_arm else arm), None
    eff_arm = _SAFE_MACRO_DYNAMIC_ARM if dyn_arm else arm
    return eff_arm, cmd


def _extract_static_xyz_tuple(node: ast.AST) -> Optional[Tuple[float, float, float]]:
    if not isinstance(node, (ast.Tuple, ast.List)) or len(node.elts) != 3:
        return None
    vals: List[float] = []
    for elt in node.elts:
        v = _safe_eval_static_num(elt)
        if v is None:
            return None
        vals.append(v)
    return (vals[0], vals[1], vals[2])


def _extract_first_motion_orient_and_dry(
    code: str,
) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[bool], Optional[Tuple[float, float, float]], Dict[str, Optional[float]]]]:
    """Return `(op_name, ast_arm, ast_grip_cmd, ast_has_by, ast_xyz, orient_dict)` for the first unconditional
    physical (non-dry-run) motion call in statement/evaluation order, or `None` if conditional, preceded by
    `dry_run=True`, or dynamic arm/translation/orientation."""
    if type(code) is not str or not code.strip() or len(code) > _SAFE_MACRO_MAX_CODE_CHARS:
        return None
    try:
        tree = ast.parse(code)
        compile(tree, "<safe_macro>", "exec")
    except Exception:
        return None

    def _collect_expr_calls(n: ast.AST, out: List[ast.Call]) -> bool:
        if isinstance(n, ast.Call):
            for a in n.args:
                if not _collect_expr_calls(a, out):
                    return False
            for kw in n.keywords:
                if not _collect_expr_calls(kw.value, out):
                    return False
            out.append(n)
            return True
        if isinstance(n, ast.Dict):
            for dk, dv in zip(n.keys, n.values):
                if dk is None:
                    return False
                if not _collect_expr_calls(dk, out):
                    return False
                if not _collect_expr_calls(dv, out):
                    return False
            return True
        for ch in ast.iter_child_nodes(n):
            if not _collect_expr_calls(ch, out):
                return False
        return True

    for stmt in tree.body:
        if isinstance(stmt, ast.If):
            # Conditional first motion: fail-closed (do not pool!)
            return None
        expr_node: Optional[ast.AST] = None
        if isinstance(stmt, ast.Expr):
            expr_node = stmt.value
        elif isinstance(stmt, ast.Assign):
            expr_node = stmt.value
        elif isinstance(stmt, ast.Pass):
            continue
        else:
            return None
        calls: List[ast.Call] = []
        if not _collect_expr_calls(expr_node, calls):
            return None
        for node in calls:
            cname: Optional[str] = None
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in _SAFE_MACRO_ROBOT_RECEIVERS:
                    cname = node.func.attr
            elif isinstance(node.func, ast.Name):
                cname = node.func.id
            if cname not in _SAFE_MACRO_MOTION_OPS:
                continue
            for kw in node.keywords:
                if kw.arg == "dry_run":
                    if not (
                        isinstance(kw.value, ast.Constant)
                        and (kw.value.value is False or kw.value.value is None or (type(kw.value.value) is int and kw.value.value == 0))
                    ):
                        return None
            ast_arm: Optional[str] = None
            ast_grip_cmd: Optional[str] = None
            if cname == "gripper":
                g_arm, g_cmd = _extract_static_gripper_arm_cmd(node)
                if g_arm == _SAFE_MACRO_DYNAMIC_ARM or g_cmd not in ("open", "close"):
                    return None
                ast_arm = g_arm
                ast_grip_cmd = g_cmd
            else:
                for kw in node.keywords:
                    if kw.arg in ("grip", "grip_cmd", "gripper", "open", "release"):
                        return None
                    if kw.arg == "arm":
                        if not (isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)):
                            return None
                        av = kw.value.value.strip().lower()
                        if av not in ("left", "right"):
                            return None
                        ast_arm = av
                if node.args:
                    a0_node = node.args[0]
                    if isinstance(a0_node, ast.Constant) and isinstance(a0_node.value, str):
                        av = a0_node.value.strip().lower()
                        if av in ("left", "right"):
                            if ast_arm is not None and ast_arm != av:
                                return None
                            ast_arm = av
                        elif cname in ("goto", "home"):
                            return None
                    elif cname == "home":
                        return None
                    elif cname == "goto" and not isinstance(a0_node, (ast.Tuple, ast.List)):
                        return None
            ast_has_by: Optional[bool] = None
            ast_xyz: Optional[Tuple[float, float, float]] = None
            if cname == "goto":
                kw_by: Optional[ast.AST] = None
                kw_targets: List[ast.AST] = []
                for kw in node.keywords:
                    if kw.arg == "by":
                        kw_by = kw.value
                    elif kw.arg in ("xyz", "pos", "target", "to", "point"):
                        kw_targets.append(kw.value)
                pos_target: Optional[ast.AST] = None
                if ast_arm is not None and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    if len(node.args) > 2:
                        return None
                    if len(node.args) == 2:
                        pos_target = node.args[1]
                elif node.args:
                    if len(node.args) > 1:
                        return None
                    pos_target = node.args[0]
                if len(kw_targets) > 1 or (pos_target is not None and kw_targets):
                    return None
                tgt_node = pos_target if pos_target is not None else (kw_targets[0] if kw_targets else None)
                if kw_by is not None and tgt_node is not None:
                    # Reject combined absolute+relative translation (fail-closed)
                    return None
                if kw_by is not None:
                    ast_xyz = _extract_static_xyz_tuple(kw_by)
                    if ast_xyz is None:
                        return None
                    ast_has_by = True
                elif tgt_node is not None:
                    ast_xyz = _extract_static_xyz_tuple(tgt_node)
                    if ast_xyz is None:
                        return None
                    ast_has_by = False
                else:
                    return None
            orient: Dict[str, Optional[float]] = {"pitch": None, "yaw": None, "roll": None}
            for kw in node.keywords:
                if kw.arg in orient:
                    v = _safe_eval_static_num(kw.value)
                    if v is None:
                        return None
                    orient[kw.arg] = v
            return cname, ast_arm, ast_grip_cmd, ast_has_by, ast_xyz, orient
    return None


def safe_macro_first_action_compatible(
    code_a: str,
    actions_a: Sequence[Mapping[str, Any]],
    code_b: str,
    actions_b: Sequence[Mapping[str, Any]],
    *,
    tol_m: float = 0.03,
    tol_deg: float = 15.0,
) -> bool:
    """CAG guard: Fail-closed semantic compatibility gate before pooling S1 probabilities across
    a 1-primitive micro-move and a 2-4 primitive safe macro-chunk. Requires exact match on first physical
    primitive (`fn`, `arm`, `grip_cmd`, `has_by`), finite target/by within `tol_m`, and static orientation within `tol_deg`."""
    phys_a = [a for a in actions_a if str(a.get("fn") or "").lower() in _SAFE_MACRO_MOTION_OPS]
    phys_b = [b for b in actions_b if str(b.get("fn") or "").lower() in _SAFE_MACRO_MOTION_OPS]
    if not phys_a or not phys_b:
        return False
    a0, b0 = phys_a[0], phys_b[0]
    fn_a = str(a0.get("fn") or "").lower()
    fn_b = str(b0.get("fn") or "").lower()
    if fn_a != fn_b or fn_a not in _SAFE_MACRO_COMPAT_OPS:
        return False
    if a0.get("arm") != b0.get("arm"):
        return False
    if a0.get("grip_cmd") != b0.get("grip_cmd"):
        return False
    if fn_a == "gripper":
        if a0.get("grip_cmd") not in ("open", "close"):
            return False
    elif fn_a == "goto":
        has_by_a = bool(a0.get("has_by"))
        has_by_b = bool(b0.get("has_by"))
        if has_by_a != has_by_b:
            return False
        k_xyz = "by_xyz" if has_by_a else "target_xyz"
        va = a0.get(k_xyz)
        vb = b0.get(k_xyz)
        if not (isinstance(va, (list, tuple)) and isinstance(vb, (list, tuple)) and len(va) == 3 and len(vb) == 3):
            return False
        if any(isinstance(x, bool) for x in va) or any(isinstance(x, bool) for x in vb):
            return False
        try:
            fa = [float(x) for x in va]
            fb = [float(x) for x in vb]
        except (TypeError, ValueError, OverflowError):
            return False
        if not (all(math.isfinite(x) for x in fa) and all(math.isfinite(x) for x in fb)):
            return False
        try:
            dist = math.dist(fa, fb)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(dist) or dist > float(tol_m) + 1e-9:
            return False

    oa = _extract_first_motion_orient_and_dry(code_a)
    ob = _extract_first_motion_orient_and_dry(code_b)
    if oa is None or ob is None or oa[0] != fn_a or ob[0] != fn_b:
        return False
    # guard: Require exact AST-arm AND AST-grip_cmd equality & consistency with metadata!
    ast_arm_a, ast_arm_b = oa[1], ob[1]
    if ast_arm_a != ast_arm_b:
        return False
    if a0.get("arm") != ast_arm_a or b0.get("arm") != ast_arm_b:
        return False
    ast_gc_a, ast_gc_b = oa[2], ob[2]
    if fn_a == "gripper":
        if ast_gc_a not in ("open", "close") or ast_gc_b not in ("open", "close") or ast_gc_a != ast_gc_b:
            return False
        if a0.get("grip_cmd") != ast_gc_a or b0.get("grip_cmd") != ast_gc_b:
            return False
    else:
        if ast_gc_a is not None or ast_gc_b is not None or a0.get("grip_cmd") is not None or b0.get("grip_cmd") is not None:
            return False
    if fn_a == "goto":
        ast_by_a, ast_xyz_a = oa[3], oa[4]
        ast_by_b, ast_xyz_b = ob[3], ob[4]
        if ast_by_a is None or ast_by_b is None or ast_xyz_a is None or ast_xyz_b is None:
            return False
        if ast_by_a != has_by_a or ast_by_b != has_by_b or ast_by_a != ast_by_b:
            return False
        try:
            d_meta_a = math.dist(ast_xyz_a, fa)
            d_meta_b = math.dist(ast_xyz_b, fb)
            d_ast = math.dist(ast_xyz_a, ast_xyz_b)
        except (TypeError, ValueError, OverflowError):
            return False
        if not (math.isfinite(d_meta_a) and math.isfinite(d_meta_b) and math.isfinite(d_ast)):
            return False
        if d_meta_a > 1e-6 or d_meta_b > 1e-6 or d_ast > float(tol_m) + 1e-9:
            return False
    for ok in ("pitch", "yaw", "roll"):
        va_o, vb_o = oa[5][ok], ob[5][ok]
        if (va_o is None) != (vb_o is None):
            return False
        if va_o is not None and vb_o is not None:
            raw_diff = va_o - vb_o
            if not math.isfinite(raw_diff):
                return False
            diff_deg = abs((raw_diff + 180.0) % 360.0 - 180.0)
            if not math.isfinite(diff_deg) or diff_deg > float(tol_deg) + 1e-9:
                return False
    return True


def classify_safe_macro_chunk(code: Any) -> Tuple[bool, int]:
    """CAG: Pure deterministic bounded AST classifier for safe multi-substep macro-chunks.

    Returns:
      - `(True, n)` with `2 <= n <= 4` iff `code` is a verified safe guarded 2-4 primitive physical macro-block
        (zero loops/try/defs/imports/walrus/perception, zero contact=True or dynamic contact, zero unguarded
        motion after `gripper(...)`, zero `>=5` primitive chains, zero indirect/aliased/short-circuit calls).
      - `(False, 1)` iff `code` is a clean, non-contact 1-primitive micro-move (eligible for safe-macro tiebreak).
      - `(False, 0)` for everything else (unsafe, perception, contact=True, >=5 primitives, unparsed, or empty).
    """
    if type(code) is not str or not code.strip() or len(code) > _SAFE_MACRO_MAX_CODE_CHARS:
        return False, 0
    try:
        tree = ast.parse(code)
    except Exception:
        return False, 0
    if not tree.body:
        return False, 0

    node_count = 0
    forbidden_nodes = (
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Try,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Import,
        ast.ImportFrom,
        ast.Lambda,
        ast.With,
        ast.AsyncWith,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
        ast.Yield,
        ast.YieldFrom,
        ast.Await,
        ast.Global,
        ast.Nonlocal,
        ast.Delete,
        ast.Raise,
        ast.Starred,
        ast.NamedExpr,
        ast.JoinedStr,
        ast.FormattedValue,
        ast.Dict,
        ast.Set,
        ast.Slice,
        ast.IfExp,
        ast.Compare,
    )
    for node in ast.walk(tree):
        node_count += 1
        if node_count > _SAFE_MACRO_MAX_AST_NODES:
            return False, 0
        if isinstance(node, forbidden_nodes):
            return False, 0
        if isinstance(node, ast.Attribute) and str(node.attr).startswith("_"):
            return False, 0
        if isinstance(node, ast.Constant):
            cv = node.value
            if isinstance(cv, (complex, bytes)) or cv is Ellipsis:
                return False, 0
            if isinstance(cv, str) and len(cv) > 256:
                return False, 0
            if not isinstance(cv, bool) and isinstance(cv, (int, float)):
                try:
                    cfv = float(cv)
                except (TypeError, ValueError, OverflowError):
                    return False, 0
                if not (math.isfinite(cfv) and abs(cfv) <= 1e4):
                    return False, 0
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return False, 0
        if isinstance(node, ast.BinOp) and not isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)
        ):
            return False, 0
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in _SAFE_MACRO_ROBOT_RECEIVERS and node.attr == "things":
                return False, 0
    try:
        compile(tree, "<safe_macro>", "exec")
    except Exception:
        return False, 0

    def _is_zero_arg_state(node: ast.AST, assigned: Set[str]) -> bool:
        if not isinstance(node, ast.Call) or node.args or node.keywords:
            return False
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in _SAFE_MACRO_ROBOT_RECEIVERS
            and node.func.attr == "state"
        ):
            return True
        return isinstance(node.func, ast.Name) and node.func.id == "state" and "state" not in assigned

    def _is_plain_look(call: ast.Call) -> bool:
        if len(call.args) > 1:
            return False
        if len(call.args) == 1 and not (isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
            return False
        seen_kw: Set[str] = set()
        for kw in call.keywords:
            if kw.arg is None or kw.arg in seen_kw:
                return False
            if kw.arg == "tile":
                if not (isinstance(kw.value, ast.Constant) and type(kw.value.value) is bool):
                    return False
            elif kw.arg == "grid":
                if not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                    return False
            else:
                return False
            seen_kw.add(kw.arg)
        return True

    def _parse_call_kind(call: ast.Call, assigned: Set[str]) -> Optional[Tuple[str, bool]]:
        """Return `(op_name, is_dry_run)` for allowlisted robot/pure calls, or `None` (fail-closed) for anything
        unsafe, unknown, indirect, or contact-bearing (including dynamic `contact=...`)."""
        for kw in call.keywords:
            if kw.arg is None:
                return None
        cname: Optional[str] = None
        is_robot_recv = False
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            if call.func.value.id in _SAFE_MACRO_ROBOT_RECEIVERS:
                cname = call.func.attr
                is_robot_recv = True
            elif call.func.value.id == "math" and not call.keywords and call.func.attr in _SAFE_MACRO_MATH_FUNCS:
                return ("pure", False)
            else:
                return None
        elif isinstance(call.func, ast.Name):
            if call.func.id in assigned:
                return None
            cname = call.func.id
        else:
            return None

        if cname in _SAFE_MACRO_FORBIDDEN_OPS:
            return None
        if cname == "state":
            return ("state", False) if (not call.args and not call.keywords) else None
        if cname == "look":
            return ("look", False) if _is_plain_look(call) else None
        if not is_robot_recv and cname in _SAFE_MACRO_PURE_BUILTINS:
            return ("pure", False) if not call.keywords else None
        if cname not in _SAFE_MACRO_MOTION_OPS:
            return None

        is_dry = False
        for kw in call.keywords:
            if cname != "gripper" and kw.arg in ("grip", "grip_cmd", "gripper", "open", "release"):
                # guard: Reject embedded grip actuation kwargs on goto / non-gripper motion primitives!
                return None
            if kw.arg == "contact":
                # guard: Reject ALL contact=True and dynamic contact=<expr> calls immediately (even terminal/dry_run)!
                if not (
                    isinstance(kw.value, ast.Constant)
                    and (
                        kw.value.value is False
                        or kw.value.value is None
                        or (type(kw.value.value) is int and kw.value.value == 0)
                    )
                ):
                    return None
            elif kw.arg == "dry_run":
                if isinstance(kw.value, ast.Constant):
                    dv = kw.value.value
                    if dv is True or (type(dv) is int and dv == 1):
                        is_dry = True
                    elif dv is False or dv is None or (type(dv) is int and dv == 0):
                        is_dry = False
                    else:
                        return None
                else:
                    return None
        return (cname, is_dry)

    _reserved_callables = _SAFE_MACRO_MOTION_OPS | _SAFE_MACRO_FORBIDDEN_OPS | frozenset({"look", "state", "math"})

    def _expr_has_robot_alias(expr: ast.AST, parent_is_call_func: bool = False) -> bool:
        if isinstance(expr, ast.Name) and (expr.id in _SAFE_MACRO_ROBOT_RECEIVERS or expr.id in _reserved_callables):
            return not parent_is_call_func
        if (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.value, ast.Name)
            and (expr.value.id in _SAFE_MACRO_ROBOT_RECEIVERS or expr.value.id == "math")
        ):
            return not parent_is_call_func
        if isinstance(expr, ast.Call):
            if _expr_has_robot_alias(expr.func, parent_is_call_func=True):
                return True
            if any(_expr_has_robot_alias(a, False) for a in expr.args):
                return True
            return any(_expr_has_robot_alias(kw.value, False) for kw in expr.keywords)
        for ch in ast.iter_child_nodes(expr):
            if _expr_has_robot_alias(ch, False):
                return True
        return False

    def _extract_lhs(tgt: ast.AST, out: List[str], *, allow_seq: bool = True) -> bool:
        if isinstance(tgt, ast.Name):
            if (
                tgt.id in _SAFE_MACRO_ROBOT_RECEIVERS
                or tgt.id in _SAFE_MACRO_MOTION_OPS
                or tgt.id in _SAFE_MACRO_FORBIDDEN_OPS
                or tgt.id in _SAFE_MACRO_PURE_BUILTINS
                or tgt.id in ("look", "state", "math")
            ):
                return False
            out.append(tgt.id)
            return True
        if allow_seq and isinstance(tgt, (ast.Tuple, ast.List)):
            return bool(tgt.elts) and all(_extract_lhs(e, out, allow_seq=False) for e in tgt.elts)
        return False

    def _is_bounded_num_literal(n: ast.AST) -> bool:
        """guard: Accept ONLY finite numeric literals within `abs(v) <= 1e4` (robot-scale bound)."""
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            n = n.operand
        if not isinstance(n, ast.Constant) or isinstance(n.value, bool) or not isinstance(n.value, (int, float)):
            return False
        try:
            fv = float(n.value)
        except (TypeError, ValueError, OverflowError):
            return False
        return math.isfinite(fv) and abs(fv) <= 1e4

    def _extract_bounded_round_ndigits(n: ast.AST) -> Optional[int]:
        """guard: Extract small integer literal `ndigits` in `[-6, 6]` for `round(x, ndigits)`."""
        sign = 1
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            if isinstance(n.op, ast.USub):
                sign = -1
            n = n.operand
        if isinstance(n, ast.Constant) and type(n.value) is int:
            v = sign * n.value
            return v if -6 <= v <= 6 else None
        return None

    def _check_native_num_bound(val: Any, limit: float) -> Any:
        """safety guard: Validate finite numeric bound while preserving native Python `int` vs `float` type."""
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        try:
            fv = float(val)
        except (TypeError, ValueError, OverflowError):
            return None
        return val if (math.isfinite(fv) and abs(fv) <= limit) else None

    def _expr_is_all_static_num(n: ast.AST, const_nums: Mapping[str, Any]) -> bool:
        """safety guard: Return True iff `n` is fully statically evaluable using constants & path-local `const_nums`."""
        if isinstance(n, ast.Constant):
            return not isinstance(n.value, bool) and isinstance(n.value, (int, float))
        if isinstance(n, ast.Name):
            return n.id in const_nums
        if isinstance(n, ast.UnaryOp):
            return isinstance(n.op, (ast.UAdd, ast.USub)) and _expr_is_all_static_num(n.operand, const_nums)
        if isinstance(n, ast.BinOp):
            return _expr_is_all_static_num(n.left, const_nums) and _expr_is_all_static_num(n.right, const_nums)
        if isinstance(n, ast.Call) and not n.keywords:
            if isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "math":
                return bool(n.args) and all(_expr_is_all_static_num(a, const_nums) for a in n.args)
            if isinstance(n.func, ast.Name) and n.func.id in ("abs", "int", "float", "round", "min", "max"):
                return bool(n.args) and all(_expr_is_all_static_num(a, const_nums) for a in n.args)
        return False

    def _eval_static_macro_num(n: ast.AST, const_nums: Mapping[str, Any], depth: int = 0) -> Any:
        """safety guard/02/03: Recursively evaluate static numeric expressions preserving native `int`/`float` types
        and resolving path-local `const_nums`, enforcing `math.isfinite(float(res)) and abs(res) <= 1e6` at every step."""
        if depth > 4:
            return None
        if isinstance(n, ast.Constant):
            return _check_native_num_bound(n.value, 1e4)
        if isinstance(n, ast.Name):
            return const_nums.get(n.id)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = _eval_static_macro_num(n.operand, const_nums, depth + 1)
            if v is None:
                return None
            res_u = -v if isinstance(n.op, ast.USub) else +v
            return _check_native_num_bound(res_u, 1e6)
        if isinstance(n, ast.BinOp) and isinstance(
            n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)
        ):
            lv = _eval_static_macro_num(n.left, const_nums, depth + 1)
            rv = _eval_static_macro_num(n.right, const_nums, depth + 1)
            if lv is None or rv is None:
                return None
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                rv_f = float(rv)
                if abs(rv_f) < 1e-6 or abs(rv_f) > 1e4:
                    return None
            try:
                if isinstance(n.op, ast.Add):
                    res_b = lv + rv
                elif isinstance(n.op, ast.Sub):
                    res_b = lv - rv
                elif isinstance(n.op, ast.Mult):
                    res_b = lv * rv
                elif isinstance(n.op, ast.Div):
                    res_b = lv / rv
                elif isinstance(n.op, ast.FloorDiv):
                    res_b = lv // rv
                else:
                    res_b = lv % rv
            except (TypeError, ValueError, OverflowError, ZeroDivisionError):
                return None
            return _check_native_num_bound(res_b, 1e6)
        if isinstance(n, ast.Call) and not n.keywords:
            if isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "math":
                m_attr = n.func.attr
                if m_attr not in _SAFE_MACRO_MATH_FUNCS:
                    return None
                vals = [_eval_static_macro_num(a, const_nums, depth + 1) for a in n.args]
                if not vals or any(v is None for v in vals):
                    return None
                try:
                    res_m = getattr(math, m_attr)(*vals)
                except (TypeError, ValueError, OverflowError, ZeroDivisionError):
                    return None
                return _check_native_num_bound(res_m, 1e6)
            if isinstance(n.func, ast.Name):
                fn = n.func.id
                if fn == "round":
                    if len(n.args) == 1:
                        v0 = _eval_static_macro_num(n.args[0], const_nums, depth + 1)
                        if v0 is None:
                            return None
                        try:
                            res_r = round(v0)
                        except (TypeError, ValueError, OverflowError):
                            return None
                        return _check_native_num_bound(res_r, 1e6)
                    if len(n.args) == 2:
                        v0 = _eval_static_macro_num(n.args[0], const_nums, depth + 1)
                        nd = _extract_bounded_round_ndigits(n.args[1])
                        if v0 is None or nd is None:
                            return None
                        try:
                            res_r = round(v0, nd)
                        except (TypeError, ValueError, OverflowError):
                            return None
                        return _check_native_num_bound(res_r, 1e6)
                    return None
                if fn in ("abs", "int", "float", "min", "max"):
                    vals = [_eval_static_macro_num(a, const_nums, depth + 1) for a in n.args]
                    if not vals or any(v is None for v in vals):
                        return None
                    try:
                        if fn == "abs":
                            res_c = abs(vals[0])
                        elif fn == "int":
                            res_c = int(vals[0])
                        elif fn == "float":
                            res_c = float(vals[0])
                        elif fn == "min":
                            res_c = min(vals)
                        else:
                            res_c = max(vals)
                    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
                        return None
                    return _check_native_num_bound(res_c, 1e6)
        return None

    def _is_valid_pure_call(
        call: ast.Call, numeric_vars: Set[str], assigned: Set[str], const_nums: Mapping[str, Any], depth: int = 0
    ) -> bool:
        """guard + guard + safety: Strictly validate pure numeric/math/builtin call arities, argument types,
        and static domain/range evaluation (blocks `round(1, 10**9)`, `abs("a")`, `math.sqrt(-1)`, `x=-1; math.sqrt(x)`)."""
        if call.keywords or depth > 4:
            return False
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            if call.func.value.id == "math":
                m_attr = call.func.attr
                ok_arity = False
                if m_attr in ("sqrt", "sin", "cos", "tan", "fabs", "floor", "ceil", "degrees", "radians"):
                    ok_arity = len(call.args) == 1
                elif m_attr in ("atan2", "copysign"):
                    ok_arity = len(call.args) == 2
                elif m_attr == "hypot":
                    ok_arity = 1 <= len(call.args) <= 2
                if not ok_arity:
                    return False
                if not all(_is_numeric_scalar_expr(a, numeric_vars, assigned, const_nums, depth + 1) for a in call.args):
                    return False
                if all(_expr_is_all_static_num(a, const_nums) for a in call.args):
                    return _eval_static_macro_num(call, const_nums, depth) is not None
                return True
            return False
        if not (isinstance(call.func, ast.Name) and call.func.id not in assigned):
            return False
        fn = call.func.id
        if fn in ("abs", "int", "float"):
            if len(call.args) != 1 or not _is_numeric_scalar_expr(call.args[0], numeric_vars, assigned, const_nums, depth + 1):
                return False
            if _expr_is_all_static_num(call.args[0], const_nums):
                return _eval_static_macro_num(call, const_nums, depth) is not None
            return True
        if fn == "round":
            if len(call.args) == 1:
                if not _is_numeric_scalar_expr(call.args[0], numeric_vars, assigned, const_nums, depth + 1):
                    return False
                return (_eval_static_macro_num(call, const_nums, depth) is not None) if _expr_is_all_static_num(call.args[0], const_nums) else True
            if len(call.args) == 2:
                if not (
                    _is_numeric_scalar_expr(call.args[0], numeric_vars, assigned, const_nums, depth + 1)
                    and _extract_bounded_round_ndigits(call.args[1]) is not None
                ):
                    return False
                return (_eval_static_macro_num(call, const_nums, depth) is not None) if _expr_is_all_static_num(call.args[0], const_nums) else True
            return False
        if fn in ("min", "max"):
            if not (
                2 <= len(call.args) <= 8
                and all(_is_numeric_scalar_expr(a, numeric_vars, assigned, const_nums, depth + 1) for a in call.args)
            ):
                return False
            if all(_expr_is_all_static_num(a, const_nums) for a in call.args):
                return _eval_static_macro_num(call, const_nums, depth) is not None
            return True
        if fn == "len":
            if len(call.args) != 1:
                return False
            a0 = call.args[0]
            if isinstance(a0, (ast.List, ast.Tuple)):
                return True
            return isinstance(a0, ast.Constant) and isinstance(a0.value, str) and len(a0.value) <= 256
        if fn == "bool":
            return len(call.args) == 1 and (
                _is_numeric_scalar_expr(call.args[0], numeric_vars, assigned, const_nums, depth + 1)
                or (isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, (bool, type(None))))
            )
        if fn == "print":
            return True  # `print(...)` args are strictly validated in `_validate_and_apply_expr`
        return False

    def _is_numeric_scalar_expr(
        n: ast.AST, numeric_vars: Set[str], assigned: Set[str], const_nums: Mapping[str, Any], depth: int = 0
    ) -> bool:
        """guard/safety: Strictly verify bounded numeric scalar operands, depth <= 4, and recursive static eval."""
        if depth > 4:
            return False
        if isinstance(n, ast.Constant):
            return _is_bounded_num_literal(n)
        if isinstance(n, ast.Name):
            return n.id in numeric_vars
        if isinstance(n, ast.UnaryOp):
            return isinstance(n.op, (ast.UAdd, ast.USub)) and _is_numeric_scalar_expr(
                n.operand, numeric_vars, assigned, const_nums, depth + 1
            )
        if isinstance(n, ast.BinOp):
            if not isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
                return False
            if not (
                _is_numeric_scalar_expr(n.left, numeric_vars, assigned, const_nums, depth + 1)
                and _is_numeric_scalar_expr(n.right, numeric_vars, assigned, const_nums, depth + 1)
            ):
                return False
            # guard: Require at least one bounded numeric literal operand on Mult (blocks `x = x * x`!)
            if isinstance(n.op, ast.Mult):
                if not (_is_bounded_num_literal(n.left) or _is_bounded_num_literal(n.right)):
                    return False
            # safety guard: For Div/FloorDiv/Mod, require RHS denominator to be statically known with 1e-6 <= abs(d) <= 1e4
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                d_val = _eval_static_macro_num(n.right, const_nums, depth + 1)
                if d_val is None or abs(float(d_val)) < 1e-6 or abs(float(d_val)) > 1e4:
                    return False
            # safety guard/02: Reject any all-static BinOp (or operand) whose recursive static eval fails or exceeds 1e6!
            if _expr_is_all_static_num(n.left, const_nums) and _eval_static_macro_num(n.left, const_nums, depth + 1) is None:
                return False
            if _expr_is_all_static_num(n.right, const_nums) and _eval_static_macro_num(n.right, const_nums, depth + 1) is None:
                return False
            if _expr_is_all_static_num(n, const_nums) and _eval_static_macro_num(n, const_nums, depth) is None:
                return False
            return True
        if isinstance(n, ast.Call):
            # safety guard: Exclude `len` from numeric scalar expressions (blocks `len("abc") * 10000 * 10000` & `math.sqrt(-len("a"))`)!
            if isinstance(n.func, ast.Name) and n.func.id in ("print", "bool", "len"):
                return False
            return _is_valid_pure_call(n, numeric_vars, assigned, const_nums, depth)
        return False

    def _is_flat_scalar_elem(
        n: ast.AST, numeric_vars: Set[str], assigned: Set[str], motion_res_vars: Set[str], const_nums: Mapping[str, Any]
    ) -> bool:
        """guard: Flat scalar element allowed inside `List`/`Tuple` or `print` (blocks nested container reference-wrapping!)."""
        if isinstance(n, ast.Constant):
            if isinstance(n.value, (str, bytes)):
                return len(n.value) <= 256
            if n.value is None or isinstance(n.value, bool):
                return True
            return _is_bounded_num_literal(n)
        if _is_numeric_scalar_expr(n, numeric_vars, assigned, const_nums):
            return True
        if isinstance(n, ast.Name):
            return n.id in numeric_vars or n.id in motion_res_vars
        if isinstance(n, ast.Attribute):
            if isinstance(n.value, ast.Name) and n.value.id in motion_res_vars:
                return True
            if _is_zero_arg_state(n.value, assigned):
                return True
            if (
                isinstance(n.value, ast.Attribute)
                and n.value.attr in ("left", "right")
                and _is_zero_arg_state(n.value.value, assigned)
            ):
                return True
        return False

    def _preds_satisfy_grip_guard(
        preds: Mapping[Tuple[str, ...], bool],
        g_var: Optional[str],
        g_arm: Optional[str],
        g_cmd: Optional[str],
    ) -> bool:
        # guard + guard: Require statically known `close`/`open` cmd AND give explicit negative outcome evidence
        # strict precedence over generic `g.ok` (and reject explicit `g.ok is False`!) across all path predicates!
        if g_var and preds.get(("var", g_var, "ok")) is False:
            return False
        if g_cmd == "close":
            if g_var and (
                preds.get(("var", g_var, "holding")) is False
                or preds.get(("var", g_var, "open")) is True
            ):
                return False
            if g_arm in ("left", "right") and (
                preds.get(("state", g_arm, "holding")) is False
                or preds.get(("state", g_arm, "open")) is True
            ):
                return False
            if g_arm is None and (
                preds.get(("state", "", "holding")) is False
                or preds.get(("state", "", "open")) is True
            ):
                return False
            if g_arm == _SAFE_MACRO_DYNAMIC_ARM and any(
                preds.get(("state", a, "holding")) is False or preds.get(("state", a, "open")) is True
                for a in ("left", "right", "")
            ):
                return False
            if g_var and (
                preds.get(("var", g_var, "holding")) is True
                or preds.get(("var", g_var, "ok")) is True
            ):
                return True
            if g_arm in ("left", "right") and preds.get(("state", g_arm, "holding")) is True:
                return True
            if g_arm is None and preds.get(("state", "", "holding")) is True:
                return True
            return False
        if g_cmd == "open":
            if g_var and (
                preds.get(("var", g_var, "holding")) is True
                or preds.get(("var", g_var, "open")) is False
            ):
                return False
            if g_arm in ("left", "right") and preds.get(("state", g_arm, "holding")) is True:
                return False
            if g_arm is None and preds.get(("state", "", "holding")) is True:
                return False
            if g_arm == _SAFE_MACRO_DYNAMIC_ARM and any(
                preds.get(("state", a, "holding")) is True for a in ("left", "right", "")
            ):
                return False
            if g_var and (
                preds.get(("var", g_var, "holding")) is False
                or preds.get(("var", g_var, "ok")) is True
                or preds.get(("var", g_var, "open")) is True
            ):
                return True
            if g_arm in ("left", "right") and preds.get(("state", g_arm, "holding")) is False:
                return True
            if g_arm is None and preds.get(("state", "", "holding")) is False:
                return True
            return False
        return False

    def _is_external_repl_attr(node: ast.AST, assigned: Set[str]) -> bool:
        """safety guard: Walk `ast.Attribute` root and require an external pre-existing REPL `Name` (`not in assigned`)."""
        if not isinstance(node, ast.Attribute):
            return False
        cur: ast.AST = node
        while isinstance(cur, ast.Attribute):
            cur = cur.value
        return isinstance(cur, ast.Name) and cur.id not in assigned

    def _validate_and_apply_expr(
        expr: ast.AST, st: List[Any], assign_single_name: Optional[str], bound_motion_out: Optional[List[str]] = None
    ) -> bool:
        """Validate all calls, numeric BinOps, and flat container literals in `expr` in evaluation order and update `st`:
        `[n_prims, pending_grip_var, need_grip_guard, seen_look, assigned_names, pending_grip_arm, pending_grip_cmd, motion_res_vars, known_preds, numeric_vars]`."""
        if _expr_has_robot_alias(expr):
            return False
        assigned: Set[str] = st[4]
        motion_res_vars: Set[str] = st[7]
        numeric_vars: Set[str] = st[9]
        const_nums: Dict[str, Any] = st[10]
        seq_lens: Dict[str, Optional[int]] = st[11]
        call_func_attrs = {id(n.func) for n in ast.walk(expr) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        for sub in ast.walk(expr):
            if isinstance(sub, ast.BinOp):
                if not _is_numeric_scalar_expr(sub, numeric_vars, assigned, const_nums):
                    return False
            elif isinstance(sub, ast.UnaryOp):
                if not isinstance(sub.op, ast.Not) and not _is_numeric_scalar_expr(sub, numeric_vars, assigned, const_nums):
                    return False
            elif isinstance(sub, ast.Subscript):
                if isinstance(sub.slice, ast.Slice):
                    return False
                idx_v = _eval_static_macro_num(sub.slice, const_nums)
                if type(idx_v) is not int:
                    return False
                if isinstance(sub.value, (ast.Tuple, ast.List)):
                    n_el = len(sub.value.elts)
                    if not (-n_el <= idx_v < n_el):
                        return False
                elif isinstance(sub.value, ast.Constant) and isinstance(sub.value.value, str):
                    n_ch = len(sub.value.value)
                    if not (-n_ch <= idx_v < n_ch):
                        return False
                elif isinstance(sub.value, (ast.Name, ast.Attribute)):
                    if isinstance(sub.value, ast.Name):
                        nm_s = sub.value.id
                        if nm_s in numeric_vars:
                            return False
                        if nm_s in seq_lens:
                            sl = seq_lens[nm_s]
                            if sl is None or not (-sl <= idx_v < sl):
                                return False
                        elif nm_s in assigned or not (-3 <= idx_v <= 2):
                            return False
                    elif not (_is_external_repl_attr(sub.value, assigned) and -3 <= idx_v <= 2):
                        return False
                else:
                    return False
            elif isinstance(sub, ast.Attribute) and id(sub) not in call_func_attrs:
                # safety guard: Allow ONLY external REPL attrs OR known result/state attrs on robot.state / motion_res_vars!
                ok_attr = _is_external_repl_attr(sub, assigned)
                if not ok_attr and isinstance(sub.value, ast.Name) and sub.value.id in motion_res_vars:
                    ok_attr = sub.attr in ("ok", "holding", "open", "reached", "at")
                if not ok_attr and _is_zero_arg_state(sub.value, assigned):
                    ok_attr = sub.attr in ("holding", "open", "at", "left", "right")
                if (
                    not ok_attr
                    and isinstance(sub.value, ast.Attribute)
                    and sub.value.attr in ("left", "right")
                    and _is_zero_arg_state(sub.value.value, assigned)
                ):
                    ok_attr = sub.attr in ("holding", "open", "at")
                if not ok_attr:
                    return False
            elif isinstance(sub, (ast.List, ast.Tuple)):
                # guard: Only flat scalar tuples/lists (len <= 8) — prevents `a = [0]; a = [a, a]; ...` exponential blowup!
                if len(sub.elts) > 8 or not all(
                    _is_flat_scalar_elem(e, numeric_vars, assigned, motion_res_vars, const_nums) for e in sub.elts
                ):
                    return False
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "print":
                for pa in sub.args:
                    if isinstance(pa, (ast.List, ast.Tuple)):
                        continue  # Already validated above as flat scalar container
                    if isinstance(pa, ast.Call) and _parse_call_kind(pa, assigned) is not None:
                        continue  # e.g. `print(robot.goto(..., dry_run=True))`
                    if not _is_flat_scalar_elem(pa, numeric_vars, assigned, motion_res_vars, const_nums):
                        return False
        ordered_calls: List[Tuple[ast.Call, bool]] = []

        def _collect_calls(n: ast.AST, in_sc: bool) -> bool:
            if isinstance(n, ast.Call):
                for a in n.args:
                    if not _collect_calls(a, in_sc):
                        return False
                for kw in n.keywords:
                    if not _collect_calls(kw.value, in_sc):
                        return False
                ordered_calls.append((n, in_sc))
                return True
            if isinstance(n, ast.Dict):
                for dk, dv in zip(n.keys, n.values):
                    if dk is None:
                        return False
                    if not _collect_calls(dk, in_sc):
                        return False
                    if not _collect_calls(dv, in_sc):
                        return False
                return True
            if isinstance(n, (ast.BoolOp, ast.IfExp, ast.Compare)):
                for ch in ast.iter_child_nodes(n):
                    if not _collect_calls(ch, True):
                        return False
                return True
            for ch in ast.iter_child_nodes(n):
                if not _collect_calls(ch, in_sc):
                    return False
            return True

        if not _collect_calls(expr, False):
            return False
        for call, in_sc in ordered_calls:
            parsed = _parse_call_kind(call, assigned)
            if parsed is None:
                return False
            op, is_dry = parsed
            if op == "state":
                continue
            if op == "pure":
                if not _is_valid_pure_call(call, numeric_vars, assigned, const_nums):
                    return False
                continue
            # guard: Reject ANY robot motion or look call inside BoolOp / IfExp / Compare!
            if in_sc:
                return False
            if op == "look":
                if st[0] < 1:
                    return False
                st[3] = True
                continue
            if op in _SAFE_MACRO_MOTION_OPS and not is_dry:
                if st[3]:  # motion after look
                    return False
                if st[2]:  # guard + guard: verify pending gripper guard against FULL accumulated path predicates!
                    if not _preds_satisfy_grip_guard(st[8], st[1], st[5], st[6]):
                        return False
                    st[2] = False
                    st[1] = None
                    st[5] = None
                    st[6] = None
                st[0] += 1
                if st[0] > 4:
                    return False
                # Physical motion updates robot state -> invalidate cached `state` path predicates
                st[8] = {k: v for k, v in st[8].items() if k[0] != "state"}
                if call is expr and assign_single_name is not None:
                    if bound_motion_out is not None:
                        bound_motion_out.append(assign_single_name)
                    else:
                        st[7].add(assign_single_name)
                if op == "gripper":
                    g_arm, g_cmd = _extract_static_gripper_arm_cmd(call)
                    st[2] = True
                    st[1] = assign_single_name if (call is expr and assign_single_name is not None) else None
                    st[5] = g_arm
                    st[6] = g_cmd
        return True

    def _infer_seq_len(n: ast.AST, seq_lens: Mapping[str, Optional[int]]) -> Tuple[bool, Optional[int]]:
        """safety guard: Infer `(is_known, len_or_None)` (`None` means known non-sequence)."""
        if isinstance(n, (ast.Tuple, ast.List)):
            return True, len(n.elts)
        if isinstance(n, ast.Constant):
            return (True, len(n.value)) if isinstance(n.value, str) else (True, None)
        if isinstance(n, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call)):
            return True, None
        if isinstance(n, ast.Name):
            return (True, seq_lens[n.id]) if n.id in seq_lens else (False, None)
        return False, None

    def _clone(st: List[Any]) -> List[Any]:
        return [st[0], st[1], st[2], st[3], set(st[4]), st[5], st[6], set(st[7]), dict(st[8]), set(st[9]), dict(st[10]), dict(st[11])]

    def _extract_if_atom_key(node: ast.AST, assigned: Set[str], motion_res_vars: Set[str]) -> Optional[Tuple[str, ...]]:
        """guard: Positive allowlist for runtime guard atoms in `ast.If.test`:
        disallows bare `Name` variables; returns normalized atom key ONLY for motion/gripper result attrs
        (`holding`/`ok`/`open`/`reached`) or `robot.state[.<arm>].holding`."""
        if not isinstance(node, ast.Attribute):
            return None
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in motion_res_vars
            and node.attr in ("holding", "ok", "open", "reached")
        ):
            return ("var", node.value.id, node.attr)
        if node.attr == "holding":
            if _is_zero_arg_state(node.value, assigned):
                return ("state", "", "holding")
            if (
                isinstance(node.value, ast.Attribute)
                and node.value.attr in ("left", "right")
                and _is_zero_arg_state(node.value.value, assigned)
            ):
                return ("state", node.value.attr, "holding")
        return None

    def _extract_if_literals(
        node: ast.AST, assigned: Set[str], motion_res_vars: Set[str], out: Dict[Tuple[str, ...], bool]
    ) -> bool:
        """guard: Extract normalized `(atom_key -> polarity)` conjunction literals; fail closed on any
        disallowed expression OR intra-test contradiction (e.g., `m.ok and not m.ok`)."""
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, ast.And):
                return False
            return all(_extract_if_literals(v, assigned, motion_res_vars, out) for v in node.values)
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, ast.Not):
                return False
            ak = _extract_if_atom_key(node.operand, assigned, motion_res_vars)
            if ak is None:
                return False
            if ak in out and out[ak] is not False:
                return False
            out[ak] = False
            return True
        ak = _extract_if_atom_key(node, assigned, motion_res_vars)
        if ak is None:
            return False
        if ak in out and out[ak] is not True:
            return False
        out[ak] = True
        return True

    def _exec(stmts: List[ast.stmt], states: List[List[Any]], if_depth: int) -> Optional[List[List[Any]]]:
        cur = states
        for stmt in stmts:
            nxt: List[List[Any]] = []
            for st in cur:
                if isinstance(stmt, ast.If):
                    if if_depth >= _SAFE_MACRO_MAX_IF_DEPTH:
                        return None
                    test_lits: Dict[Tuple[str, ...], bool] = {}
                    if not _extract_if_literals(stmt.test, st[4], st[7], test_lits) or not test_lits:
                        return None
                    # Reject branches whose `then` condition contradicts already-established path predicates!
                    known_preds: Dict[Tuple[str, ...], bool] = st[8]
                    if any(k in known_preds and known_preds[k] != pol for k, pol in test_lits.items()):
                        return None
                    # Also reject tautological `if` with `orelse` (where `orelse` would be dead!)
                    all_already_true = all(known_preds.get(k) == pol for k, pol in test_lits.items())
                    if all_already_true and stmt.orelse:
                        return None
                    pre_n = st[0]
                    if not _validate_and_apply_expr(stmt.test, st, None):
                        return None
                    if st[0] != pre_n:
                        return None
                    then_st = _clone(st)
                    then_st[8].update(test_lits)
                    then_out = _exec(stmt.body, [then_st], if_depth + 1)
                    if then_out is None:
                        return None
                    # guard: De Morgan split for multi-atom conjunctions in `else:` branch; preserve pending grip
                    # provenance so `_preds_satisfy_grip_guard` checks FULL accumulated predicates at next motion!
                    else_states: List[List[Any]] = []
                    prefix_preds: Dict[Tuple[str, ...], bool] = {}
                    for lk, lpol in test_lits.items():
                        if known_preds.get(lk) != lpol:
                            es = _clone(st)
                            es[8].update(prefix_preds)
                            es[8][lk] = not lpol
                            else_states.append(es)
                        prefix_preds[lk] = lpol
                    if len(else_states) > _SAFE_MACRO_MAX_PATHS:
                        return None
                    if stmt.orelse:
                        if not else_states:
                            return None
                        else_out = _exec(stmt.orelse, else_states, if_depth + 1)
                        if else_out is None:
                            return None
                    else:
                        else_out = else_states
                    nxt.extend(then_out)
                    nxt.extend(else_out)
                    if len(nxt) > _SAFE_MACRO_MAX_PATHS:
                        return None
                elif isinstance(stmt, ast.Assign):
                    lhs: List[str] = []
                    if len(stmt.targets) != 1 or not _extract_lhs(stmt.targets[0], lhs):
                        return None
                    # safety guard/02: Validate destructuring unpack targets against RHS sequence length/type BEFORE binding!
                    for tgt in stmt.targets:
                        if isinstance(tgt, (ast.Tuple, ast.List)):
                            n_unp = len(tgt.elts)
                            if isinstance(stmt.value, (ast.Tuple, ast.List)):
                                if len(stmt.value.elts) != n_unp:
                                    return None
                            elif isinstance(stmt.value, ast.Name):
                                if stmt.value.id in st[11]:
                                    if st[11][stmt.value.id] != n_unp:
                                        return None
                                elif stmt.value.id in st[4] or not (1 <= n_unp <= 4):
                                    return None
                            elif isinstance(stmt.value, ast.Attribute):
                                if not (_is_external_repl_attr(stmt.value, st[4]) and 1 <= n_unp <= 4):
                                    return None
                            else:
                                return None
                    single_nm = lhs[0] if (len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)) else None
                    # guard + safety guard + safety guard: Evaluate RHS metadata against pre-assignment state BEFORE invalidating LHS!
                    rhs_is_num = _is_numeric_scalar_expr(stmt.value, st[9], st[4], st[10])
                    rhs_const_val = (
                        _eval_static_macro_num(stmt.value, st[10])
                        if (rhs_is_num and _expr_is_all_static_num(stmt.value, st[10]))
                        else None
                    )
                    rhs_sl_known, rhs_sl_val = _infer_seq_len(stmt.value, st[11])
                    # Snapshot per-element bindings when unpacking a literal Tuple/List (`x, y, z = (0.1, 0.2, 0.9)`)
                    unpack_elem_meta: List[Tuple[str, bool, Any, bool, Optional[int]]] = []
                    if isinstance(stmt.value, (ast.Tuple, ast.List)):
                        for tgt in stmt.targets:
                            if isinstance(tgt, (ast.Tuple, ast.List)) and len(tgt.elts) == len(stmt.value.elts):
                                for t_elt, v_elt in zip(tgt.elts, stmt.value.elts):
                                    if isinstance(t_elt, ast.Name):
                                        e_num = _is_numeric_scalar_expr(v_elt, st[9], st[4], st[10])
                                        e_cv = (
                                            _eval_static_macro_num(v_elt, st[10])
                                            if (e_num and _expr_is_all_static_num(v_elt, st[10]))
                                            else None
                                        )
                                        e_sk, e_sv = _infer_seq_len(v_elt, st[11])
                                        unpack_elem_meta.append((t_elt.id, e_num, e_cv, e_sk, e_sv))
                    pre_n_assign = st[0]
                    pre_pending_var = st[1] if st[2] else None
                    bound_motion: List[str] = []
                    if not _validate_and_apply_expr(stmt.value, st, single_nm, bound_motion):
                        return None
                    # guard: Reject rebinding unresolved pending grip variable unless RHS itself executed an authorized motion!
                    if pre_pending_var is not None and pre_pending_var in lhs and st[0] == pre_n_assign:
                        return None
                    for nm in lhs:
                        st[7].discard(nm)
                        st[9].discard(nm)
                        st[10].pop(nm, None)
                        st[11].pop(nm, None)
                    if lhs:
                        lhs_set = set(lhs)
                        st[8] = {k: v for k, v in st[8].items() if not (k[0] == "var" and k[1] in lhs_set)}
                    for bm in bound_motion:
                        st[7].add(bm)
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            if rhs_is_num:
                                st[9].add(tgt.id)
                                if rhs_const_val is not None:
                                    st[10][tgt.id] = rhs_const_val
                            if rhs_sl_known:
                                st[11][tgt.id] = rhs_sl_val
                    for e_nm, e_num, e_cv, e_sk, e_sv in unpack_elem_meta:
                        st[9].discard(e_nm)
                        st[10].pop(e_nm, None)
                        st[11].pop(e_nm, None)
                        if e_num:
                            st[9].add(e_nm)
                            if e_cv is not None:
                                st[10][e_nm] = e_cv
                        if e_sk:
                            st[11][e_nm] = e_sv
                    st[4].update(lhs)
                    nxt.append(st)
                elif isinstance(stmt, ast.Expr):
                    if not _validate_and_apply_expr(stmt.value, st, None):
                        return None
                    nxt.append(st)
                elif isinstance(stmt, ast.Pass):
                    nxt.append(st)
                else:
                    return None
            cur = nxt
        return cur

    final_states = _exec(tree.body, [[0, None, False, False, set(), None, None, set(), {}, set(), {}, {}]], 0)
    if not final_states:
        return False, 0
    max_n = max(st[0] for st in final_states)
    if 2 <= max_n <= 4:
        return True, max_n
    if max_n == 1:
        return False, 1
    return False, 0

_ALLOWED_EFFORT_TIERS = frozenset({"low", "medium", "high"})


def _sanitize_effort_tier(raw: Any) -> str:
    if type(raw) is not str:
        return ""
    norm = raw.strip().lower()
    return norm if norm in _ALLOWED_EFFORT_TIERS else ""

_HARD_INVALID_PERC_OPS: Set[str] = {
    "find",
    "measure",
    "to_world",
    "to_pixel",
    "look_crop",
    "crop",
    "grid",
    "wait",
    "things",
    "task",
}

_SAFE_STATUS_TOKENS: Set[str] = {
    "ok",
    "in_flight",
    "streaming",
    "admitted",
    "cancelled",
    "stale_hard_epoch",
    "pool_cap",
    "hard_epoch_mismatch",
    "ttl_expired",
    "obs_too_old",
    "holding_flipped",
    "tcp_drift",
    "stale_replay",
    "holding_safety_veto",
    "holding_retry_suppressed",
    "ik_unreachable",
    "trailing_error_or_perception",
    "trailing_perception_stdout",
    "motion_exception",
    "early_stop",
    "parent_not_committed",
    "look_exception",
    "passive_op_exc",
    "episode_end",
    "superseded_turn",
    "exception",
    "rejected_empty_code",
    "rejected_syntax_error",
    "rejected_non_action_perception",
    "rejected_non_action_noop",
    "rejected_non_action_finish",
    "rejected_non_action_no_tool",
    "rejected_invalid_robot_api",
    "rejected_invalid_tool_call",
    "mid_preempt",
    "partial_move",
    "not_executed",
    "unexpected_holding_drop",
    "outcome_mismatch",
    "in_motion_switch",
}

_ALLOWED_ERROR_NAMES: Set[str] = {
    "TimeoutError",
    "CancelledError",
    "RuntimeError",
    "ValueError",
    "TypeError",
    "KeyError",
    "OSError",
    "ConnectionError",
    "HTTPError",
    "HTTPStatusError",
    "RequestError",
    "ConnectError",
    "ReadTimeout",
    "WriteTimeout",
    "ConnectTimeout",
    "PoolTimeout",
    "RemoteProtocolError",
    "LocalProtocolError",
    "DecodingError",
    "JSONDecodeError",
    "UnicodeDecodeError",
}


def _sanitize_status_reason(reason: str) -> str:
    """Restrict persisted JSONL status/reason values to a strict closed allowlist (never leak URLs/secrets)."""
    raw = str(reason or "").strip()
    if raw in _SAFE_STATUS_TOKENS:
        return raw
    if raw.startswith("perception_op:"):
        op = raw.split(":", 1)[1].strip().lower()
        if op in _HARD_INVALID_PERC_OPS:
            return f"perception_op:{op}"
        return "perception_op:other"
    if raw.startswith("error:"):
        cls_nm = raw.split(":", 1)[1].strip()
        if cls_nm in _ALLOWED_ERROR_NAMES:
            return f"error:{cls_nm}"
        return "error:other"
    return "exception"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return default


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
        if not math.isfinite(v):
            return default
        return max(lo, min(hi, v))
    except ValueError:
        return default


_MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB hard cumulative cap on HTTP JSON/SSE responses
_MAX_TOOL_CALLS = 16
_MAX_TOOL_CALL_ARGS_BYTES = 256 * 1024  # 256 KiB per tool call


def _sanitize_url(url: str) -> str:
    """Return ONLY normalized origin (`scheme://host[:port]`), stripping userinfo, path, query, and fragment."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urllib.parse.urlsplit(raw)
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        if not scheme or not host:
            return ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = parts.port
        if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
            netloc = f"{host}:{port}"
        else:
            netloc = host
        return f"{scheme}://{netloc}"
    except Exception:
        return ""


def _normalize_chat_completions_url(ep_url: str) -> str:
    """Normalize endpoint URL path to `/chat/completions` using urlsplit (preserves custom prefixes & query)."""
    raw = str(ep_url or "").strip()
    if not raw:
        return ""
    parts = urllib.parse.urlsplit(raw)
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        norm_path = path
    elif not path:
        norm_path = "/v1/chat/completions"
    else:
        norm_path = path + "/chat/completions"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, norm_path, parts.query, parts.fragment))


def _url_origin(url: str) -> Tuple[str, str, Optional[int]]:
    parts = urllib.parse.urlsplit(str(url or "").strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    if port is None:
        if scheme == "https":
            port = 443
        elif scheme == "http":
            port = 80
    return (scheme, host, port)


def _copy_rgb(rgb: Any) -> Any:
    """Make an immutable private copy of camera RGB arrays/images so driver buffer reuse cannot mutate snapshots."""
    if rgb is None:
        return None
    try:
        if isinstance(rgb, np.ndarray):
            return np.array(rgb, copy=True)
        if isinstance(rgb, Image.Image):
            return rgb.copy()
        if hasattr(rgb, "copy") and callable(rgb.copy):
            return rgb.copy()
    except Exception:
        pass
    return copy.deepcopy(rgb)


def _is_valid_image_bytes(raw: bytes) -> bool:
    return len(raw) >= 8 and (raw[:3] == b"\xff\xd8\xff" or raw[:8] == b"\x89PNG\r\n\x1a\n")


def _has_valid_rgb_image(obj: Any) -> bool:
    """Strict F08 RGB check: accept ONLY 3/4-ch RGB NumPy arrays, RGB/RGBA PIL Images, or valid JPEG/PNG bytes/data-URLs."""
    if obj is None:
        return False
    if isinstance(obj, np.ndarray):
        return obj.ndim == 3 and obj.shape[0] > 0 and obj.shape[1] > 0 and obj.shape[2] in (3, 4) and obj.size > 0
    if isinstance(obj, Image.Image):
        w, h = obj.size
        return obj.mode in ("RGB", "RGBA") and w > 0 and h > 0
    if isinstance(obj, (bytes, bytearray)):
        return _is_valid_image_bytes(bytes(obj))
    if isinstance(obj, str):
        s = obj.strip()
        if s.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
            try:
                raw = base64.b64decode(s.split(",", 1)[1], validate=True)
                return _is_valid_image_bytes(raw)
            except Exception:
                return False
        return False
    if isinstance(obj, Mapping):
        return any(_has_valid_rgb_image(v) for k, v in obj.items() if not str(k).startswith("_"))
    if isinstance(obj, (list, tuple)):
        return any(_has_valid_rgb_image(v) for v in obj)
    return False


def _encode_rgb_jpeg_data_url(rgb: Any, *, max_side: int = 448, quality: int = 85) -> Optional[str]:
    if rgb is None:
        return None
    try:
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] < 3:
            return None
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr[:, :, :3], mode="RGB")
        w, h = img.size
        if max(w, h) > max_side > 0:
            scale = max_side / float(max(w, h))
            img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _extract_allowed_tool_names(tools: Sequence[Mapping[str, Any]]) -> Set[str]:
    """Return ONLY declared Python-code tool names (restricted to code-executing tools)."""
    names: Set[str] = set()
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        fn = t.get("function")
        if isinstance(fn, Mapping):
            nm = str(fn.get("name") or "").strip()
            params = fn.get("parameters")
            props = params.get("properties") if isinstance(params, Mapping) else None
            has_code_param = isinstance(props, Mapping) and "code" in props
            if nm and (nm in _DEFAULT_ALLOWED_TOOL_NAMES or has_code_param):
                names.add(nm)
        else:
            nm2 = str(t.get("name") or "").strip()
            if nm2 and nm2 in _DEFAULT_ALLOWED_TOOL_NAMES:
                names.add(nm2)
    return names


def _extract_primary_tool_name(tools: Sequence[Mapping[str, Any]]) -> str:
    allowed = _extract_allowed_tool_names(tools)
    for t in tools:
        fn = t.get("function") if isinstance(t, Mapping) else None
        nm = str(fn.get("name") or "").strip() if isinstance(fn, Mapping) else (str(t.get("name") or "").strip() if isinstance(t, Mapping) else "")
        if nm and nm in allowed and nm in _DEFAULT_ALLOWED_TOOL_NAMES:
            return nm
    for t in tools:
        fn = t.get("function") if isinstance(t, Mapping) else None
        nm = str(fn.get("name") or "").strip() if isinstance(fn, Mapping) else (str(t.get("name") or "").strip() if isinstance(t, Mapping) else "")
        if nm and nm in allowed:
            return nm
    return "python"


def _extract_code_from_tool_call(tc: Mapping[str, Any]) -> Optional[str]:
    """Extract Python `code` from a tool call; returns None if arguments are malformed/non-dict JSON."""
    fn = tc.get("function")
    raw_args: Any = fn.get("arguments") if isinstance(fn, Mapping) else tc.get("arguments")
    if isinstance(raw_args, Mapping):
        code = raw_args.get("code")
        return str(code).strip() if isinstance(code, str) else None
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("code"), str):
                return parsed["code"].strip()
        except Exception:
            return None
    return None


_DEFAULT_ALLOWED_TOOL_NAMES: Set[str] = {"python", "run", "run_python"}


def _extract_all_codes_from_reply(
    reply: Reply, *, allowed_tool_names: Optional[Set[str]] = None
) -> Tuple[List[str], bool]:
    """Return `(codes, all_calls_valid)` covering EVERY tool call in `reply.calls` and checking allowed tool names."""
    eff_allowed = _DEFAULT_ALLOWED_TOOL_NAMES if allowed_tool_names is None else allowed_tool_names
    calls = getattr(reply, "calls", None) or []
    if calls:
        codes: List[str] = []
        for tc in calls:
            if not isinstance(tc, Mapping):
                return [], False
            fn = tc.get("function")
            if isinstance(fn, Mapping):
                nm = str(fn.get("name") or "").strip()
            else:
                nm = str(tc.get("name") or "").strip()
            if not nm or nm not in eff_allowed:
                return [], False
            code = _extract_code_from_tool_call(tc)
            if not code:
                return [], False
            codes.append(code)
        return codes, True
    # guard: Text fallback (fenced or unfenced) MUST require an authorized Python-code tool name
    # AND enforce _MAX_TOOL_CALL_ARGS_BYTES BEFORE `.strip`, `.split`, or AST parsing!
    if not (eff_allowed & _DEFAULT_ALLOWED_TOOL_NAMES):
        return [], False
    raw_txt = str(getattr(reply, "text", "") or "")
    if len(raw_txt.encode("utf-8", "replace")) > _MAX_TOOL_CALL_ARGS_BYTES:
        return [], False
    txt = raw_txt.strip()
    if not txt:
        return [], True
    if "```" in txt:
        parts = txt.split("```")
        if len(parts) >= 3:
            blk = parts[1]
            if blk.startswith("python"):
                blk = blk[6:]
            elif blk.startswith("py"):
                blk = blk[2:]
            blk = blk.strip()
            if blk:
                return [blk], True
    # v3.9.2 : Under enable_thinking=False, 27B frequently emits clean unfenced Python
    # (`# TRIGGER: ...\nrobot.goto(...)`) directly in reply.text in 1.0-1.2s; accept ONLY if valid AST action!
    if _classify_code_kind(txt) == "action":
        return [txt], True
    return [], True


def _extract_code_from_reply(reply: Reply, *, allowed_tool_names: Optional[Set[str]] = None) -> str:
    codes, ok = _extract_all_codes_from_reply(reply, allowed_tool_names=allowed_tool_names)
    if not ok or not codes:
        return ""
    return "\n".join(codes)


_GROUNDED_PERCEPTION_OPS: FrozenSet[str] = frozenset(
    {"look", "look_crop", "find", "measure", "to_world", "to_pixel", "state", "camera", "things", "image"}
)
_INDEXABLE_PERCEPTION_OPS: FrozenSet[str] = frozenset({"find", "to_world", "to_pixel"})
_READONLY_ROBOT_ATTRS: FrozenSet[str] = frozenset({"task", "things", "state"})
_MAX_GROUNDED_SUBSCRIPT_IDX: int = 32


def _grounded_perception_call_op(expr: ast.Call) -> str:
    """Return canonical op name if `expr` is a direct grounded robot/session perception call, else empty string."""
    fn = expr.func
    if isinstance(fn, ast.Name) and isinstance(fn.ctx, ast.Load) and fn.id in _GROUNDED_PERCEPTION_OPS:
        return fn.id
    if (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.ctx, ast.Load)
        and isinstance(fn.value, ast.Name)
        and isinstance(fn.value.ctx, ast.Load)
        and fn.value.id in ("robot", "session")
        and fn.attr in _GROUNDED_PERCEPTION_OPS
    ):
        return fn.attr
    return ""


def _has_grounded_robot_perception_call(code: str) -> bool:
    """CAG (guard + real HexaShell idioms): Strict positive AST allowlist across ALL top-level statements.
    Returns True ONLY if EVERY statement in `code` is a safe straight-line perception/print/literal-assign
    statement with:
    - Single/chained plain-Name targets (NO tuple/list unpacking, NO protected-name shadowing)
    - Tracked bound-name validation (NO unresolved names)
    - Grounded non-negative bounded int subscripts ONLY on indexable perception calls (`find`/`to_world`/`to_pixel`)
      or locals whose most recent binding was a direct indexable perception call (`0 <= idx < 32`, `type(idx) is int`,
      NEVER `[][0]`, NEVER `robot.look[0]`, NEVER `print(...)[0]`, NEVER arbitrary container subscript)
    - Nested grounded perception calls inside `print(...)` and inside grounded perception call args
      (`print(...)` itself is permitted ONLY as a top-level `Expr` with optional `sep`/`end` str/None kwargs)
    - Closed read-only robot/session inspection attributes (`task`/`things`/`state`) ONLY inside `print(...)`
      (never sufficient on their own without an actual grounded perception call)
    - ZERO BinOp, ZERO setattr/delattr, ZERO non-numeric UnaryOp, ZERO NamedExpr, ZERO control flow/defs/imports/
      raise/return, ZERO attribute mutation, ZERO finish anywhere in AST
    AND at least one grounded robot perception call (`find`/`measure`/`look`/`look_crop`/etc.) is executed."""
    src = _plain_str(code or "").strip()
    if not src:
        return False
    try:
        tree = ast.parse(src)
        # guard: Compile check rejects duplicate kwargs (`robot.find("bowl", x=1, x=2)`), top-level `return`, etc.
        compile(tree, "<cag>", "exec")
    except (SyntaxError, ValueError, TypeError):
        return False
    if not tree.body:
        return False

    # 1. Unconditionally reject `finish` or `NamedExpr` anywhere in the AST.
    for node in ast.walk(tree):
        if isinstance(node, ast.NamedExpr):
            return False
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name == "finish":
                return False

    protected = _GROUNDED_PERCEPTION_OPS | {"robot", "session", "print"}
    bound_names: Set[str] = set()
    indexable_perc_bound_names: Set[str] = set()

    def _is_safe_bounded_int_index(sl: ast.AST) -> bool:
        return isinstance(sl, ast.Constant) and type(sl.value) is int and 0 <= sl.value < _MAX_GROUNDED_SUBSCRIPT_IDX

    def _check_perc_call(expr: ast.Call, *, depth: int) -> Tuple[bool, bool]:
        if depth > 6 or not _grounded_perception_call_op(expr):
            return False, False
        for arg in expr.args:
            if isinstance(arg, ast.Starred):
                return False, False
            ok_arg, _ = _check_expr(arg, allow_readonly_robot_attr=False, depth=depth + 1)
            if not ok_arg:
                return False, False
        for kw in expr.keywords:
            if kw.arg is None:
                return False, False
            ok_kw, _ = _check_expr(kw.value, allow_readonly_robot_attr=False, depth=depth + 1)
            if not ok_kw:
                return False, False
        return True, True

    def _check_expr(node: ast.AST, *, allow_readonly_robot_attr: bool, depth: int) -> Tuple[bool, bool]:
        """Return `(is_safe_expr, contains_grounded_perception_call)`."""
        if depth > 6:
            return False, False
        if isinstance(node, ast.Constant):
            return True, False
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            return (node.id in bound_names), False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return (isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)), False
        if isinstance(node, (ast.Tuple, ast.List)):
            has_p = False
            for elt in node.elts:
                ok_e, p_e = _check_expr(elt, allow_readonly_robot_attr=allow_readonly_robot_attr, depth=depth + 1)
                if not ok_e:
                    return False, False
                has_p = has_p or p_e
            return True, has_p
        if isinstance(node, ast.Dict):
            has_p = False
            for k, v in zip(node.keys, node.values):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, (str, int, float, bool, bytes, type(None)))):
                    return False, False
                ok_v, p_v = _check_expr(v, allow_readonly_robot_attr=allow_readonly_robot_attr, depth=depth + 1)
                if not ok_v:
                    return False, False
                has_p = has_p or p_v
            return True, has_p
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if (
                allow_readonly_robot_attr
                and isinstance(node.value, ast.Name)
                and isinstance(node.value.ctx, ast.Load)
                and node.value.id in ("robot", "session")
                and node.attr in _READONLY_ROBOT_ATTRS
            ):
                return True, False
            return False, False
        if isinstance(node, ast.Call):
            return _check_perc_call(node, depth=depth + 1)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if not _is_safe_bounded_int_index(node.slice):
                return False, False
            if isinstance(node.value, ast.Name) and isinstance(node.value.ctx, ast.Load):
                return (node.value.id in indexable_perc_bound_names), False
            if isinstance(node.value, ast.Call) and _grounded_perception_call_op(node.value) in _INDEXABLE_PERCEPTION_OPS:
                return _check_perc_call(node.value, depth=depth + 1)
            return False, False
        return False, False

    def _check_print_call(expr: ast.Call) -> Tuple[bool, bool]:
        if not (isinstance(expr.func, ast.Name) and isinstance(expr.func.ctx, ast.Load) and expr.func.id == "print"):
            return False, False
        has_p = False
        for arg in expr.args:
            if isinstance(arg, ast.Starred):
                return False, False
            ok_arg, p_arg = _check_expr(arg, allow_readonly_robot_attr=True, depth=1)
            if not ok_arg:
                return False, False
            has_p = has_p or p_arg
        for kw in expr.keywords:
            if kw.arg is None or kw.arg not in ("sep", "end"):
                return False, False
            if not (isinstance(kw.value, ast.Constant) and (kw.value.value is None or type(kw.value.value) is str)):
                return False, False
        return True, has_p

    has_perc = False
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr):
            if not isinstance(stmt.value, ast.Call):
                return False
            if isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "print":
                ok_call, is_perc = _check_print_call(stmt.value)
            else:
                ok_call, is_perc = _check_perc_call(stmt.value, depth=0)
            if not ok_call:
                return False
            if is_perc:
                has_perc = True
        elif isinstance(stmt, ast.Assign):
            # guard: Single/chained plain `ast.Name` targets ONLY (reject tuple/list unpacking like `a, b = []`!)
            if not stmt.targets or not all(isinstance(tgt, ast.Name) and tgt.id not in protected for tgt in stmt.targets):
                return False
            is_direct_indexable_perc = (
                isinstance(stmt.value, ast.Call)
                and _grounded_perception_call_op(stmt.value) in _INDEXABLE_PERCEPTION_OPS
            )
            ok_val, is_perc = _check_expr(stmt.value, allow_readonly_robot_attr=False, depth=0)
            if not ok_val:
                return False
            if is_perc:
                has_perc = True
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    bound_names.add(tgt.id)
                    if is_direct_indexable_perc:
                        indexable_perc_bound_names.add(tgt.id)
                    else:
                        indexable_perc_bound_names.discard(tgt.id)
        else:
            # Reject ALL other statements (control flow, defs, imports, raise, return, assert, delete, etc.)!
            return False
    return has_perc


_PHYSICAL_ACTION_OPS: FrozenSet[str] = frozenset(
    {"goto", "gripper", "move_to", "open_gripper", "close_gripper", "both", "home"}
)


def _classify_code_kind(code: str) -> str:
    """guard: Classify executable cell kind; reject `finish` anywhere in AST and use an explicit recursive
    reachability walker (NEVER `ast.walk`!) that skips Def/Class/Lambda/comprehensions/generators, respects
    constant `If`/`IfExp`/`BoolOp` short-circuits, and stops blocks after terminating statements."""
    src = str(code or "").strip()
    if not src:
        return "no_tool"
    try:
        tree = ast.parse(src)
        # guard: Compile check rejects invalid top-level `return`/`break`/`continue`, duplicate kwargs, etc.
        compile(tree, "<cag>", "exec")
    except (SyntaxError, ValueError, TypeError):
        return "syntax_error"

    # 1. Unconditionally classify `finish` anywhere in the AST as `'finish'` (never allowed in CAG!).
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name == "finish":
                return "finish"

    shadowed: Set[str] = set()
    protected = _PHYSICAL_ACTION_OPS | {"robot", "session"}

    def _mark_shadowed(target: ast.AST) -> None:
        if isinstance(target, ast.Name) and target.id in protected:
            shadowed.add(target.id)
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id in ("robot", "session"):
            if target.attr in _PHYSICAL_ACTION_OPS:
                shadowed.add(target.attr)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _mark_shadowed(elt)

    # guard: Pre-collect ALL `ast.NamedExpr` targets anywhere in the AST (closes lambda/def defaults, decorators,
    # class bases, comprehensions, and short-circuits in one airtight pass!).
    for _wn in ast.walk(tree):
        if isinstance(_wn, ast.NamedExpr):
            _mark_shadowed(_wn.target)

    def _collect_shadows(node: Optional[ast.AST]) -> None:
        """guard: Conservatively collect any binding/shadowing/mutation of protected names inside
        skipped expressions, branches, comprehensions (PEP 572 walrus leaks!), or control-flow blocks,
        stopping ONLY at true scope boundaries (`Def`/`AsyncDef`/`Class`/`Lambda`)."""
        if node is None or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.NamedExpr):
            _mark_shadowed(node.target)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                _mark_shadowed(tgt)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            _mark_shadowed(node.target)
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                _mark_shadowed(tgt)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if bound in protected:
                    shadowed.add(bound)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _mark_shadowed(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _mark_shadowed(item.optional_vars)
        elif isinstance(node, ast.ExceptHandler):
            if node.name and node.name in protected:
                shadowed.add(node.name)
        for child in ast.iter_child_nodes(node):
            _collect_shadows(child)

    def _expr_has_reachable_action(expr: Optional[ast.AST]) -> bool:
        if expr is None:
            return False
        # Explicitly skip deferred / unevaluated scopes (Lambda never executes eagerly; comprehensions collect walrus shadows only!).
        if isinstance(expr, ast.Lambda):
            return False
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            _collect_shadows(expr)
            return False
        if isinstance(expr, ast.IfExp):
            # guard: Inspect ONLY `expr.test` — NEVER credit ternary `body` or `orelse` as a guaranteed reachable action!
            hit = _expr_has_reachable_action(expr.test)
            _collect_shadows(expr.body)
            _collect_shadows(expr.orelse)
            return hit
        if isinstance(expr, ast.BoolOp):
            # guard & guard: ONLY `values[0]` is credited for reachability; collect shadows across skipped `values[1:]`!
            hit = bool(expr.values) and _expr_has_reachable_action(expr.values[0])
            for skipped in expr.values[1:]:
                _collect_shadows(skipped)
            return hit
        if isinstance(expr, ast.Call):
            fn = expr.func
            if isinstance(fn, ast.Name) and fn.id in _PHYSICAL_ACTION_OPS and fn.id not in shadowed:
                return True
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id in ("robot", "session")
                and fn.value.id not in shadowed
                and fn.attr in _PHYSICAL_ACTION_OPS
                and fn.attr not in shadowed
            ):
                return True
            if _expr_has_reachable_action(fn):
                return True
            for a in expr.args:
                if _expr_has_reachable_action(a):
                    return True
            for kw in expr.keywords:
                if _expr_has_reachable_action(kw.value):
                    return True
            return False
        if isinstance(expr, ast.NamedExpr):
            hit = _expr_has_reachable_action(expr.value)
            _mark_shadowed(expr.target)
            return hit
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            hit = False
            for e in expr.elts:
                if _expr_has_reachable_action(e):
                    hit = True
            return hit
        if isinstance(expr, ast.Dict):
            hit = False
            for k, v in zip(expr.keys, expr.values):
                if _expr_has_reachable_action(k) or _expr_has_reachable_action(v):
                    hit = True
            return hit
        if isinstance(expr, ast.UnaryOp):
            return _expr_has_reachable_action(expr.operand)
        if isinstance(expr, ast.BinOp):
            l_hit = _expr_has_reachable_action(expr.left)
            r_hit = _expr_has_reachable_action(expr.right)
            return l_hit or r_hit
        if isinstance(expr, ast.Compare):
            # guard & guard: ONLY `left` and `comparators[0]` are credited; collect shadows across skipped `comparators[1:]`!
            l_hit = _expr_has_reachable_action(expr.left)
            c0_hit = bool(expr.comparators) and _expr_has_reachable_action(expr.comparators[0])
            for skipped in expr.comparators[1:]:
                _collect_shadows(skipped)
            return l_hit or c0_hit
        if isinstance(expr, ast.Attribute):
            return _expr_has_reachable_action(expr.value)
        if isinstance(expr, ast.Subscript):
            v_hit = _expr_has_reachable_action(expr.value)
            s_hit = _expr_has_reachable_action(expr.slice)
            return v_hit or s_hit
        if isinstance(expr, ast.Starred):
            return _expr_has_reachable_action(expr.value)
        if isinstance(expr, ast.JoinedStr):
            hit = False
            for v in expr.values:
                if _expr_has_reachable_action(v):
                    hit = True
            return hit
        if isinstance(expr, ast.FormattedValue):
            return _expr_has_reachable_action(expr.value)
        return False

    def _walk_block(stmts: Sequence[ast.stmt]) -> Tuple[bool, bool]:
        """Return `(found_reachable_action, block_terminated)`."""
        found = False
        for stmt in stmts:
            if isinstance(stmt, (ast.Raise, ast.Return, ast.Break, ast.Continue)):
                if isinstance(stmt, ast.Raise) and stmt.exc is not None:
                    found = found or _expr_has_reachable_action(stmt.exc)
                elif isinstance(stmt, ast.Return) and stmt.value is not None:
                    found = found or _expr_has_reachable_action(stmt.value)
                return found, True
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.name in protected:
                    shadowed.add(stmt.name)
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if bound in protected:
                        shadowed.add(bound)
                continue
            if isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    _mark_shadowed(tgt)
                continue
            if isinstance(stmt, ast.If):
                found = found or _expr_has_reachable_action(stmt.test)
                if isinstance(stmt.test, ast.Constant):
                    taken = stmt.body if bool(stmt.test.value) else stmt.orelse
                    skipped_b = stmt.orelse if bool(stmt.test.value) else stmt.body
                    b_found, b_term = _walk_block(taken)
                    found = found or b_found
                    for s_skip in skipped_b:
                        _collect_shadows(s_skip)
                    if b_term:
                        return found, True
                else:
                    for s_sub in stmt.body:
                        _collect_shadows(s_sub)
                    for s_sub in stmt.orelse:
                        _collect_shadows(s_sub)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)):
                _collect_shadows(stmt)
                continue
            if isinstance(stmt, ast.Expr):
                if _expr_has_reachable_action(stmt.value):
                    found = True
            elif isinstance(stmt, ast.Assign):
                if _expr_has_reachable_action(stmt.value):
                    found = True
                for tgt in stmt.targets:
                    _mark_shadowed(tgt)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None and _expr_has_reachable_action(stmt.value):
                    found = True
                _mark_shadowed(stmt.target)
            elif isinstance(stmt, ast.AugAssign):
                if _expr_has_reachable_action(stmt.value):
                    found = True
                _mark_shadowed(stmt.target)
        return found, False

    has_action, _ = _walk_block(tree.body)
    if has_action:
        return "action"
    return "perception"


def _extract_last_goto_xyz(actions: Sequence[Mapping[str, Any]]) -> Optional[Tuple[float, float, float]]:
    last_pt: Optional[Tuple[float, float, float]] = None
    for a in actions:
        if a.get("fn") == "goto" and a.get("target_xyz") is not None:
            xyz = a.get("target_xyz")
            if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
                try:
                    pt = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
                    if all(math.isfinite(v) for v in pt):
                        last_pt = pt
                except (TypeError, ValueError):
                    continue
    return last_pt


def _extract_last_goto_xyz_by_arm(actions: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Tuple[float, float, float]]]:
    """CAG (guard): Extract terminal finite absolute `goto` target per explicit dual-arm (`left`/`right`) for
    non-relative TCP drift relaxation. Any subsequent malformed/NaN/relative/ambiguous move for an arm IMMEDIATELY
    clears any prior recorded target for that arm (fail-closed — never retains a stale earlier target!)."""
    by_arm: Dict[str, Tuple[float, float, float]] = {}
    for a in actions or ():
        if not isinstance(a, Mapping):
            continue
        fn = str(a.get("fn") or "").strip().lower()
        if fn not in ("goto", "move_to", "both", "home"):
            continue
        raw_arm = a.get("arm")
        arm_s = str(raw_arm).strip().lower() if raw_arm is not None else ""
        if fn in ("both", "home"):
            if arm_s in ("left", "right"):
                by_arm.pop(arm_s, None)
            else:
                by_arm.clear()
            continue
        # fn in ("goto", "move_to")
        if arm_s not in ("left", "right"):
            # Unqualified / `both` / unknown arm move: cannot guarantee either arm stayed at prior target
            by_arm.clear()
            continue
        # Always invalidate any earlier recorded target for this arm before evaluating the terminal move!
        by_arm.pop(arm_s, None)
        if a.get("has_by"):
            continue
        xyz = a.get("target_xyz")
        if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
            x = _strict_finite_float(xyz[0])
            y = _strict_finite_float(xyz[1])
            z = _strict_finite_float(xyz[2])
            if x is not None and y is not None and z is not None:
                by_arm[arm_s] = (x, y, z)
    return by_arm if by_arm else None


def _classify_active_phase(
    active_actions: Sequence[Mapping[str, Any]],
    active_code: str = "",
) -> str:
    """Classify the active physical phase for Phase-Conditioned 3-Slot S2-for-S1 Matrix:
    - `'grasp_close'`: terminal physical op is an explicit `gripper('close')` call
    - `'goto'`: terminal physical op is a motion (`goto`/`move_to`/`both`/`home`, including `goto(..., grip='open'|'close')`)
    - `'other'`: terminal physical op is `gripper('open')` or unrecognized
    """
    acts: Sequence[Mapping[str, Any]] = active_actions
    if not acts and active_code and str(active_code).strip():
        acts = extract_structured_actions(str(active_code).strip())
    last_phase = "other"
    for act in acts or ():
        if not isinstance(act, Mapping):
            continue
        fn = str(act.get("fn") or "").strip().lower()
        if fn == "gripper":
            gcmd = str(act.get("grip_cmd") or "").strip().lower()
            if gcmd == "close":
                last_phase = "grasp_close"
            elif gcmd == "open":
                last_phase = "other"
        elif fn in ("goto", "move_to", "both", "home"):
            last_phase = "goto"
    return last_phase


def _grasp_fail_outcome_matched(
    entry_or_cand: Any,
    live_holding: Optional[bool],
    live_arms_holding: Optional[Mapping[str, Optional[bool]]],
) -> bool:
    """Deterministic fail-closed outcome gate for `deep_grasp_fail` / `contingency_grasp_fail` (guard):
    Requires BOTH confirmed empty spawn state (`False`) AND confirmed `holding == False` post-motion on every
    target grasp arm (or global `holding_at_spawn is False and live_holding is False` when unqualified) —
    an unexpected `True -> False` drop can NEVER authorize grasp-fail recovery!"""
    exp_arms = getattr(entry_or_cand, "expected_arms_holding", None)
    exp_h = getattr(entry_or_cand, "expected_holding", None)
    spawn_arms = getattr(entry_or_cand, "arms_holding_at_spawn", None)
    spawn_h = getattr(entry_or_cand, "holding_at_spawn", None)
    if exp_arms:
        if not live_arms_holding or not spawn_arms:
            return False
        has_false_target = False
        for ak, ev in exp_arms.items():
            if ev is not False:
                return False
            has_false_target = True
            # guard: Target grasp arm MUST have been confirmed empty (`False`) at spawn!
            if spawn_arms.get(ak) is not False:
                return False
            if live_arms_holding.get(ak) is not False:
                return False
        return has_false_target
    if exp_h is False:
        # guard: Unqualified grasp-fail MUST have confirmed empty spawn holding (`holding_at_spawn is False`)!
        if spawn_h is not False:
            return False
        return live_holding is False
    return False


def _unpack_authenticated_motion_outcome(
    motion_outcome: Any,
) -> Tuple[Optional[bool], Optional[bool], Optional[int], Optional[int]]:
    """guard: Parse authenticated 4-tuple `(blocked, reached, origin_hard_epoch, origin_motion_seq)`.
    Fail-closed (`(None, None, None, None)`) on missing/unauthenticated 2-tuples or non-int provenance."""
    if not isinstance(motion_outcome, (tuple, list)) or len(motion_outcome) != 4:
        return None, None, None, None
    blk = _plain_bool(motion_outcome[0])
    rch = _plain_bool(motion_outcome[1])
    orig_he = _strict_int(motion_outcome[2])
    orig_ms = _strict_int(motion_outcome[3])
    if orig_he is None or orig_ms is None:
        return None, None, None, None
    return blk, rch, orig_he, orig_ms


def _blocked_retract_outcome_matched(
    outcome_blocked: Optional[bool],
    outcome_reached: Optional[bool],
) -> bool:
    """Deterministic fail-closed outcome gate for `contingency_blocked_retract`:
    Requires confirmed `blocked is True or reached is False` from the exact matching `(hard_epoch, motion_seq)`."""
    return (outcome_blocked is True) or (outcome_reached is False)


def _extract_first_goto_xyz(actions: Sequence[Mapping[str, Any]]) -> Optional[Tuple[float, float, float]]:
    for a in actions:
        if a.get("fn") == "goto" and a.get("target_xyz") is not None:
            xyz = a.get("target_xyz")
            if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
                try:
                    pt = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
                    if all(math.isfinite(v) for v in pt):
                        return pt
                except (TypeError, ValueError):
                    continue
    return None


_LIVE_FRESH_BRANCH_TYPES: FrozenSet[str] = frozenset({"live_fresh_fast", "live_fresh_deep"})
_FAST_NOMINAL_BRANCH_TYPES: FrozenSet[str] = frozenset(
    {"fast_nominal", "contingency_nominal", "contingency_grasp_ok"}
)
_DEEP_SUBGOAL_BRANCH_TYPES: FrozenSet[str] = frozenset({"deep_subgoal_next"})
_DEPTH2_BRANCH_TYPES: FrozenSet[str] = frozenset({"depth2_chained"})
_GRASP_FAIL_BRANCH_TYPES: FrozenSet[str] = frozenset({"deep_grasp_fail", "contingency_grasp_fail"})
_BLOCKED_RETRACT_BRANCH_TYPES: FrozenSet[str] = frozenset({"deep_blocked_retract", "contingency_blocked_retract"})
_OUTCOME_GATED_RECOVERY_BRANCHES: FrozenSet[str] = _GRASP_FAIL_BRANCH_TYPES | _BLOCKED_RETRACT_BRANCH_TYPES
_PERCEPTION_RELOCALIZE_BRANCHES: FrozenSet[str] = frozenset(
    {"deep_subgoal_next", "deep_grasp_fail", "deep_blocked_retract"}
)
_EXPECTED_HOLDING_ELIGIBLE_BRANCHES: FrozenSet[str] = frozenset(
    {
        "fast_nominal",
        "contingency_nominal",
        "contingency_grasp_ok",
        "deep_subgoal_next",
        "live_fresh_fast",
        "live_fresh_deep",
    }
)
# CAG: Opt-in planned-release handoff (`CAG_ALLOW_PLANNED_RELEASE_HANDOFF=1`) ONLY on nominal/fresh branches
# (plus `depth2_chained` ONLY when `CAG_DEPTH2_CHAIN=1` is affirmatively enabled!).
_PLANNED_RELEASE_ELIGIBLE_BRANCHES: FrozenSet[str] = frozenset(
    {"contingency_nominal", "live_fresh_fast"}
)
_SINGLE_ARM_RELEASE_TOKEN = "__single_arm__"
_SINGLE_ARM_CANONICAL_KEYS: FrozenSet[str] = frozenset({"left", "right", "arm", "main", "panda"})
_AST_MAX_CODE_BYTES = 32768
_AST_MAX_NODES = 512
_AST_MAX_DEPTH = 32
_AST_ALLOWED_ROBOT_METHODS: FrozenSet[str] = frozenset({"goto", "gripper", "home", "look", "sleep", "wait", "state"})
_AST_ALLOWED_BARE_CALLS: FrozenSet[str] = _AST_ALLOWED_ROBOT_METHODS | frozenset({"print"})
_AST_GOTO_ALLOWED_KWARGS: FrozenSet[str] = frozenset(
    {"arm", "xyz", "by", "pitch", "yaw", "roll", "grip", "grip_cmd", "open", "path", "dry_run", "contact", "gentle", "speed"}
)
_AST_RESERVED_IDENTIFIERS: FrozenSet[str] = (
    _AST_ALLOWED_BARE_CALLS | frozenset({"robot", "both", "eval", "exec", "getattr", "setattr", "delattr", "__import__", "open"})
)

_RELEASE_INTENT_UNSAFE_CALLS: FrozenSet[str] = frozenset({
    "release",
    "open_gripper",
    "gripper_open",
    "drop",
    "ungrasp",
    "eval",
    "exec",
    "getattr",
    "setattr",
    "delattr",
    "__import__",
})

_RELEASE_INTENT_SYMBOL_REFS: FrozenSet[str] = _RELEASE_INTENT_UNSAFE_CALLS | frozenset({"gripper"})

_RELEASE_INTENT_GOTO_GRIP_KWS: FrozenSet[str] = frozenset({"grip", "grip_cmd", "gripper"})

_RELEASE_INTENT_GOTO_BOOL_KWS: FrozenSet[str] = frozenset({"open", "release"})

_SAFE_NON_RELEASE_DIRECT_RECEIVERS: FrozenSet[str] = frozenset({"robot", "math", "time", "np", "numpy"})

_SAFE_NON_RELEASE_ALLOWLIST: FrozenSet[str] = frozenset({
    "home",
    "state",
    "look",
    "sleep",
    "wait",
    "print",
    "find",
    "measure",
    "to_world",
    "to_pixel",
    "finish",
    "move",
    "move_to",
    "lift",
    "approach",
    "grasp",
    "pick",
    "push",
    "pull",
    "rotate",
    "set_pose",
    "len",
    "min",
    "max",
    "abs",
    "round",
    "range",
    "list",
    "tuple",
    "dict",
    "set",
    "float",
    "int",
    "str",
    "bool",
    "sorted",
    "enumerate",
    "zip",
    "sum",
    "all",
    "any",
    "sin",
    "cos",
    "tan",
    "sqrt",
    "atan2",
    "radians",
    "degrees",
    "array",
    "norm",
    "clip",
})


def _validate_goto_ast_args(
    call: ast.Call,
    kw_map: Mapping[str, ast.AST],
    *,
    is_valid_xyz_fn: Callable[[Optional[ast.AST]], bool],
    const_num_fn: Callable[[Optional[ast.AST]], Optional[float]],
    const_str_fn: Callable[[Optional[ast.AST]], Optional[str]],
    const_bool_fn: Callable[[Optional[ast.AST]], Optional[bool]],
) -> Tuple[bool, bool, Optional[str], Optional[str]]:
    """CAG safety guard: Shared strict positive `goto(...)` AST validator used by BOTH `_code_has_release_intent`
    and `_extract_planned_release_arms_from_ast`. Returns `(ok, goto_has_arm, raw_arm, grip_cmd)`."""
    if any(isinstance(a, ast.Starred) for a in call.args):
        return False, False, None, None
    if len(call.args) > 2 or not set(kw_map.keys()).issubset(_AST_GOTO_ALLOWED_KWARGS):
        return False, False, None, None
    if "xyz" in kw_map and "by" in kw_map:
        return False, False, None, None
    by_with_arm_arg = (
        "by" in kw_map
        and len(call.args) == 1
        and "arm" not in kw_map
        and const_str_fn(call.args[0]) in ("left", "right")
    )
    xyz_with_arm_arg = (
        "xyz" in kw_map
        and len(call.args) == 1
        and "arm" not in kw_map
        and const_str_fn(call.args[0]) in ("left", "right")
    )
    goto_has_arm = (
        ("arm" in kw_map)
        or (len(call.args) == 2)
        or xyz_with_arm_arg
        or by_with_arm_arg
    )
    if "xyz" in kw_map:
        if len(call.args) >= 2:
            return False, False, None, None
        if len(call.args) == 1 and ("arm" in kw_map or not xyz_with_arm_arg):
            return False, False, None, None
        if not is_valid_xyz_fn(kw_map["xyz"]):
            return False, False, None, None
    elif "by" in kw_map:
        if len(call.args) >= 2:
            return False, False, None, None
        if len(call.args) == 1 and ("arm" in kw_map or not by_with_arm_arg):
            return False, False, None, None
        if not is_valid_xyz_fn(kw_map["by"]):
            return False, False, None, None
    else:
        if "arm" in kw_map:
            if len(call.args) != 1 or not is_valid_xyz_fn(call.args[0]):
                return False, False, None, None
        elif len(call.args) == 2:
            if const_str_fn(call.args[0]) not in ("left", "right", "both"):
                return False, False, None, None
            if not is_valid_xyz_fn(call.args[1]):
                return False, False, None, None
        elif len(call.args) == 1:
            if not is_valid_xyz_fn(call.args[0]):
                return False, False, None, None
        else:
            return False, False, None, None

    if "arm" in kw_map:
        if const_str_fn(kw_map["arm"]) not in ("left", "right", "both"):
            return False, False, None, None

    for num_kw in ("pitch", "yaw", "roll"):
        if num_kw in kw_map and const_num_fn(kw_map[num_kw]) is None:
            return False, False, None, None
    if "speed" in kw_map:
        sp_v = const_num_fn(kw_map["speed"])
        if sp_v is None or sp_v <= 0.0:
            return False, False, None, None
    for bool_kw in ("dry_run", "contact", "gentle"):
        if bool_kw in kw_map and const_bool_fn(kw_map[bool_kw]) is None:
            return False, False, None, None
    if "path" in kw_map:
        p_v = const_str_fn(kw_map["path"])
        if p_v not in ("line", "joint", "arc", "direct", "safe"):
            return False, False, None, None

    grip_keys = [gk for gk in ("grip", "grip_cmd", "open") if gk in kw_map]
    if len(grip_keys) > 1:
        return False, False, None, None
    # CAG safety guard: Never credit physical gripper release/close on a `dry_run=True` goto!
    if grip_keys and const_bool_fn(kw_map.get("dry_run")) is True:
        return False, False, None, None
    gcmd: Optional[str] = None
    if len(grip_keys) == 1:
        gk = grip_keys[0]
        if gk == "open":
            ob = const_bool_fn(kw_map[gk])
            if ob is None:
                return False, False, None, None
            gcmd = "open" if ob else "close"
        else:
            gcmd = const_str_fn(kw_map[gk])
            if gcmd not in ("open", "close"):
                return False, False, None, None
    raw_arm: Optional[str] = None
    if goto_has_arm:
        raw_arm = const_str_fn(kw_map["arm"]) if "arm" in kw_map else (const_str_fn(call.args[0]) if call.args else None)
        if raw_arm not in ("left", "right", "both"):
            return False, False, None, None
    return True, goto_has_arm, raw_arm, gcmd


def _is_valid_active_code_ast(code: str) -> bool:
    """CAG safety guard: Bounded AST parse + `compile(..., '<cag>', 'exec')` preflight for `active_code`
    (checking char & UTF-8 byte bounds first; short-circuiting ONLY on exact empty string `""`)."""
    if type(code) is not str:
        return False
    if code == "":
        return True
    try:
        if len(code) > _AST_MAX_CODE_BYTES or len(code.encode("utf-8")) > _AST_MAX_CODE_BYTES:
            return False
        tree = ast.parse(code)
        node_count = 0
        stack: List[Tuple[ast.AST, int]] = [(tree, 0)]
        while stack:
            cur, depth = stack.pop()
            node_count += 1
            if node_count > _AST_MAX_NODES or depth > _AST_MAX_DEPTH:
                return False
            for ch in ast.iter_child_nodes(cur):
                stack.append((ch, depth + 1))
        compile(tree, "<cag>", "exec")
        return True
    except Exception:
        return False



def _extract_pure_release_arms_for_visual_verify(
    code: str,
    *,
    single_arm_topology: bool = False,
) -> Tuple[bool, FrozenSet[str]]:
    """CAG: Strict fail-closed AST detector for pure post-carry release candidates
    (`gripper(..., 'open')` / `open_gripper(...)`, optional read-only `look`/`state`/`print`,
    optional post-open upward retract `goto` WITHOUT `grip='close'`, and ZERO pre-open `goto` or close calls).
    Returns `(True, frozenset(release_arms))` ONLY when strictly valid; else `(False, frozenset())`."""
    if type(code) is not str or not code.strip():
        return False, frozenset()
    if len(code) > _AST_MAX_CODE_BYTES or len(code.encode("utf-8", "replace")) > _AST_MAX_CODE_BYTES:
        return False, frozenset()
    try:
        tree = ast.parse(code)
        compile(tree, "<cag_vrv>", "exec")
    except Exception:
        return False, frozenset()
    if not tree.body or len(tree.body) > 12:
        return False, frozenset()

    _READONLY_FNS = frozenset({"look", "state", "print"})
    _OPEN_WORDS = frozenset({"open", "opened", "release"})
    rel_arms: Set[str] = set()
    saw_release = False
    bound_names: Set[str] = set()

    def _str_lit(nd: Optional[ast.AST]) -> Optional[str]:
        if isinstance(nd, ast.Constant) and type(nd.value) is str:
            return nd.value.strip().lower()
        return None

    def _is_safe_expr(nd: ast.AST, depth: int = 0) -> bool:
        if depth > 8:
            return False
        if isinstance(nd, ast.Constant):
            return type(nd.value) in (int, float, str, bool, type(None))
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, (ast.UAdd, ast.USub)):
            return _is_safe_expr(nd.operand, depth + 1)
        if isinstance(nd, (ast.Tuple, ast.List)):
            return len(nd.elts) <= 8 and all(_is_safe_expr(e, depth + 1) for e in nd.elts)
        if isinstance(nd, ast.Name):
            return nd.id in bound_names
        return False

    for stmt in tree.body:
        val: Optional[ast.AST] = None
        assign_name: Optional[str] = None
        if isinstance(stmt, ast.Expr):
            val = stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            tgt = stmt.targets[0].id
            if tgt in ("robot", "gripper", "goto", "open_gripper") or tgt.startswith("__"):
                return False, frozenset()
            assign_name = tgt
            val = stmt.value
        else:
            return False, frozenset()

        if not isinstance(val, ast.Call):
            return False, frozenset()
        fn_node = val.func
        if isinstance(fn_node, ast.Attribute):
            if not (isinstance(fn_node.value, ast.Name) and fn_node.value.id == "robot"):
                return False, frozenset()
            fn_name = fn_node.attr
        elif isinstance(fn_node, ast.Name):
            fn_name = fn_node.id
        else:
            return False, frozenset()
        if fn_name.startswith("__"):
            return False, frozenset()

        if any(isinstance(a, ast.Starred) for a in val.args) or any(kw.arg is None for kw in val.keywords):
            return False, frozenset()
        kw_map = {kw.arg: kw.value for kw in val.keywords if kw.arg is not None}

        if fn_name in _READONLY_FNS:
            if fn_name == "print" and len(val.args) == 1 and isinstance(val.args[0], ast.Call):
                inner = val.args[0]
                if any(isinstance(a, ast.Starred) for a in inner.args) or any(kw.arg is None for kw in inner.keywords):
                    return False, frozenset()
                val = inner
                fn_node = val.func
                if isinstance(fn_node, ast.Attribute) and isinstance(fn_node.value, ast.Name) and fn_node.value.id == "robot":
                    fn_name = fn_node.attr
                elif isinstance(fn_node, ast.Name):
                    fn_name = fn_node.id
                else:
                    return False, frozenset()
                kw_map = {kw.arg: kw.value for kw in val.keywords if kw.arg is not None}
                if fn_name in _READONLY_FNS:
                    if assign_name:
                        bound_names.add(assign_name)
                    continue
            else:
                if not all(_is_safe_expr(a) for a in val.args) or not all(_is_safe_expr(v) for v in kw_map.values()):
                    return False, frozenset()
                if assign_name:
                    bound_names.add(assign_name)
                continue

        if fn_name in ("gripper", "open_gripper"):
            if not all(_is_safe_expr(a) for a in val.args) or not all(_is_safe_expr(v) for v in kw_map.values()):
                return False, frozenset()
            arm_lit: Optional[str] = None
            cmd_lit: Optional[str] = "open" if fn_name == "open_gripper" else None
            if "arm" in kw_map:
                arm_lit = _str_lit(kw_map["arm"])
            if "opening" in kw_map:
                v_op = kw_map["opening"]
                if isinstance(v_op, ast.Constant) and type(v_op.value) in (int, float) and float(v_op.value) >= 0.9:
                    cmd_lit = "open"
                else:
                    cmd_lit = _str_lit(v_op)
            if "action" in kw_map:
                cmd_lit = _str_lit(kw_map["action"])
            pos_lits = [_str_lit(a) for a in val.args]
            if fn_name == "open_gripper":
                if len(val.args) == 1 and pos_lits[0] in ("left", "right"):
                    arm_lit = pos_lits[0]
                elif len(val.args) > 1:
                    return False, frozenset()
            else:
                if len(val.args) == 1:
                    a0 = val.args[0]
                    if isinstance(a0, ast.Constant) and type(a0.value) in (int, float) and float(a0.value) >= 0.9:
                        cmd_lit = "open"
                    else:
                        cmd_lit = pos_lits[0]
                elif len(val.args) == 2:
                    arm_lit = pos_lits[0]
                    a1 = val.args[1]
                    if isinstance(a1, ast.Constant) and type(a1.value) in (int, float) and float(a1.value) >= 0.9:
                        cmd_lit = "open"
                    else:
                        cmd_lit = pos_lits[1]
                elif len(val.args) > 2:
                    return False, frozenset()
            if cmd_lit not in _OPEN_WORDS:
                return False, frozenset()
            if single_arm_topology:
                if arm_lit is not None and arm_lit not in ("left", "right", "arm", "main", "panda"):
                    return False, frozenset()
                rel_arms.add(_SINGLE_ARM_RELEASE_TOKEN)
            else:
                if arm_lit not in ("left", "right"):
                    return False, frozenset()
                rel_arms.add(arm_lit)
            saw_release = True
            if assign_name:
                bound_names.add(assign_name)
            continue

        if fn_name == "goto":
            # ZERO pre-open `goto` allowed; optional post-open retract ONLY without `grip='close'`!
            if not saw_release:
                return False, frozenset()
            if not all(_is_safe_expr(a) for a in val.args) or not all(_is_safe_expr(v) for v in kw_map.values()):
                return False, frozenset()
            if "grip" in kw_map:
                g_lit = _str_lit(kw_map["grip"])
                if g_lit not in _OPEN_WORDS:
                    return False, frozenset()
            if assign_name:
                bound_names.add(assign_name)
            continue

        return False, frozenset()

    if not saw_release or not rel_arms:
        return False, frozenset()
    return True, frozenset(rel_arms)

def _code_has_release_intent(code: str) -> bool:
    """CAG safety guard: Strict positive-allowlist fail-closed AST detector for release intent.
    Returns `False` ONLY when code compiles cleanly within bounds and EVERY call/reference stays strictly inside
    direct non-dunder allowlisted non-release forms (`goto` without release kwargs, literal `gripper(..., 'close')`,
    and known non-release robot/math/builtin direct calls). Anything outside the positive allowlist fails closed (`True`)."""
    if type(code) is not str:
        return False
    if code == "":
        return False
    try:
        if len(code) > _AST_MAX_CODE_BYTES or len(code.encode("utf-8")) > _AST_MAX_CODE_BYTES:
            return True
        tree = ast.parse(code)
        compile(tree, "<cag>", "exec")
    except Exception:
        return True

    # Pass 1: Bounded iterative AST walk to collect direct call-target/receiver IDs and locally bound names.
    def _const_num_ri(nd: Optional[ast.AST]) -> Optional[float]:
        if isinstance(nd, ast.Constant) and type(nd.value) in (int, float):
            val = nd.value
            if type(val) is int and abs(val) > 10**18:
                return None
            try:
                fv = float(val)
            except (OverflowError, ValueError, TypeError):
                return None
            return fv if math.isfinite(fv) else None
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, (ast.UAdd, ast.USub)):
            base = _const_num_ri(nd.operand)
            if base is None:
                return None
            return -base if isinstance(nd.op, ast.USub) else base
        return None

    def _is_const_num_ri(nd: Optional[ast.AST]) -> bool:
        return _const_num_ri(nd) is not None

    def _const_str_ri(nd: Optional[ast.AST]) -> Optional[str]:
        if isinstance(nd, ast.Constant) and type(nd.value) is str and len(nd.value) <= 64:
            try:
                nd.value.encode("utf-8", errors="strict")
            except UnicodeEncodeError:
                return None
            return nd.value
        return None

    def _const_bool_ri(nd: Optional[ast.AST]) -> Optional[bool]:
        if isinstance(nd, ast.Constant) and type(nd.value) is bool:
            return nd.value
        return None

    nodes: List[ast.AST] = []
    direct_call_func_ids: Set[int] = set()
    direct_call_recv_ids: Set[int] = set()
    bound_names: Set[str] = set()
    node_count = 0
    stack: List[Tuple[ast.AST, int]] = [(tree, 0)]
    while stack:
        cur, depth = stack.pop()
        node_count += 1
        if node_count > _AST_MAX_NODES or depth > _AST_MAX_DEPTH:
            return True
        nodes.append(cur)
        if isinstance(cur, (ast.NamedExpr, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return True
        if isinstance(cur, ast.Call):
            direct_call_func_ids.add(id(cur.func))
            if isinstance(cur.func, ast.Attribute) and isinstance(cur.func.value, ast.Name):
                direct_call_recv_ids.add(id(cur.func.value))
        elif isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Store) and type(cur.id) is str:
            bound_names.add(cur.id)
        elif isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and type(cur.name) is str:
            bound_names.add(cur.name)
        elif isinstance(cur, ast.arg) and type(cur.arg) is str:
            bound_names.add(cur.arg)
        elif isinstance(cur, ast.Import):
            for al in cur.names:
                if al.asname is not None or al.name not in ("math", "time"):
                    return True
        elif isinstance(cur, ast.ImportFrom):
            return True
        for ch in ast.iter_child_nodes(cur):
            stack.append((ch, depth + 1))

    # Pass 1b (CAG safety guard): Forward-order flow-sensitive tracking of literal 3-float xyz bindings per call site,
    # invalidating on reassignment, subscript/attribute mutation, or compound control flow!
    call_valid_xyz_names: Dict[int, FrozenSet[str]] = {}
    fwd_xyz_names: Set[str] = set()
    for stmt in tree.body:
        is_simple_top_stmt = isinstance(stmt, (ast.Expr, ast.Assign, ast.Pass, ast.Import))
        if not is_simple_top_stmt:
            fwd_xyz_names.clear()
        cur_snap_xyz = frozenset(fwd_xyz_names)
        # Collect calls inside `stmt` in forward order; if `stmt` contains ANY subscript/attribute mutation or
        # deletion (e.g. `p[0] = box[goto(p)] = "invalid"`), invalidate xyz bindings BEFORE annotating calls!
        st_stack: List[ast.AST] = [stmt]
        stmt_calls: List[ast.Call] = []
        mutated_any_xyz = False
        while st_stack:
            nd_s = st_stack.pop()
            if isinstance(nd_s, ast.Call):
                stmt_calls.append(nd_s)
            elif isinstance(nd_s, (ast.Subscript, ast.Attribute)) and isinstance(getattr(nd_s, "ctx", None), (ast.Store, ast.Del)):
                mutated_any_xyz = True
            elif isinstance(nd_s, ast.Delete):
                mutated_any_xyz = True
            children_s = list(ast.iter_child_nodes(nd_s))
            for ch_s in reversed(children_s):
                st_stack.append(ch_s)
        eff_stmt_xyz = frozenset() if mutated_any_xyz else cur_snap_xyz
        for call_nd in stmt_calls:
            call_valid_xyz_names[id(call_nd)] = eff_stmt_xyz
        if mutated_any_xyz:
            # CAG safety guard: Invalidate ALL tracked xyz bindings on any subscript/attribute mutation or deletion!
            fwd_xyz_names.clear()
        if isinstance(stmt, ast.Assign):
            if (
                (not mutated_any_xyz)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and type(stmt.targets[0].id) is str
            ):
                tgt_nm = stmt.targets[0].id
                val_nd = stmt.value
                is_lit_xyz = (
                    isinstance(val_nd, (ast.List, ast.Tuple))
                    and len(val_nd.elts) == 3
                    and all(_is_const_num_ri(elt) for elt in val_nd.elts)
                )
                if is_lit_xyz:
                    fwd_xyz_names.add(tgt_nm)
                else:
                    # Also invalidate aliased source name if `q = p` creates a mutable alias!
                    if isinstance(val_nd, ast.Name) and type(val_nd.id) is str:
                        fwd_xyz_names.discard(val_nd.id)
                    fwd_xyz_names.discard(tgt_nm)
            else:
                fwd_xyz_names.clear()
        elif not is_simple_top_stmt:
            fwd_xyz_names.clear()

    def _is_valid_xyz_ri(nd: Optional[ast.AST], valid_names: FrozenSet[str]) -> bool:
        if isinstance(nd, (ast.List, ast.Tuple)) and len(nd.elts) == 3:
            return all(_is_const_num_ri(elt) for elt in nd.elts)
        if isinstance(nd, ast.Name) and type(nd.id) is str and nd.id in valid_names:
            return True
        return False

    # Pass 2: Enforce positive allowlist — ban ALL dunders, non-call gripper/release/robot refs, and unknown/indirect calls!
    for cur in nodes:
        if isinstance(cur, ast.Name):
            nm = cur.id if type(cur.id) is str else ""
            if nm.startswith("__") or nm.endswith("__"):
                return True
            if id(cur) not in direct_call_func_ids and nm.lower() in _RELEASE_INTENT_SYMBOL_REFS:
                return True
            if id(cur) not in direct_call_recv_ids and nm == "robot":
                return True
        elif isinstance(cur, ast.Attribute):
            at = cur.attr if type(cur.attr) is str else ""
            if at.startswith("__") or at.endswith("__"):
                return True
            if id(cur) not in direct_call_func_ids and at.lower() in _RELEASE_INTENT_SYMBOL_REFS:
                return True
        elif isinstance(cur, ast.Call):
            fn_l = ""
            if isinstance(cur.func, ast.Name) and type(cur.func.id) is str:
                if cur.func.id in bound_names or cur.func.id.startswith("__") or cur.func.id.endswith("__"):
                    return True
                fn_l = cur.func.id.lower()
            elif (
                isinstance(cur.func, ast.Attribute)
                and isinstance(cur.func.value, ast.Name)
                and type(cur.func.value.id) is str
                and type(cur.func.attr) is str
            ):
                recv_id = cur.func.value.id
                if (
                    recv_id in bound_names
                    or recv_id not in _SAFE_NON_RELEASE_DIRECT_RECEIVERS
                    or cur.func.attr.startswith("__")
                    or cur.func.attr.endswith("__")
                ):
                    return True
                fn_l = cur.func.attr.lower()
            else:
                return True

            if fn_l == "gripper":
                # CAG safety guard: Require an explicit literal `"close"` command argument (rejecting `gripper`,
                # `gripper("left")`, `gripper(arm="left")`, dynamic args, or any non-close command)!
                if any(isinstance(a, ast.Starred) for a in cur.args):
                    return True
                kw_g: Dict[str, ast.AST] = {}
                for kw in cur.keywords:
                    if kw.arg is None or kw.arg in kw_g:
                        return True
                    kw_g[kw.arg] = kw.value
                cmd_keys_g = [ck for ck in ("cmd", "action", "goal", "state") if ck in kw_g]
                if len(cmd_keys_g) > 1 or not set(kw_g.keys()).issubset({"arm", "cmd", "action", "goal", "state"}):
                    return True
                g_arm_nd: Optional[ast.AST] = None
                g_cmd_nd: Optional[ast.AST] = None
                if len(cur.args) == 2 and not kw_g:
                    g_arm_nd, g_cmd_nd = cur.args[0], cur.args[1]
                elif len(cur.args) == 1 and not kw_g:
                    g_cmd_nd = cur.args[0]
                elif len(cur.args) == 1 and set(kw_g.keys()) == {"arm"}:
                    g_cmd_nd, g_arm_nd = cur.args[0], kw_g["arm"]
                elif len(cur.args) == 0 and len(cmd_keys_g) == 1:
                    g_cmd_nd = kw_g[cmd_keys_g[0]]
                    g_arm_nd = kw_g.get("arm")
                else:
                    return True
                if g_arm_nd is not None:
                    if not (
                        isinstance(g_arm_nd, ast.Constant)
                        and type(g_arm_nd.value) is str
                        and g_arm_nd.value.strip().lower() in ("left", "right", "both")
                    ):
                        return True
                if not (
                    isinstance(g_cmd_nd, ast.Constant)
                    and type(g_cmd_nd.value) is str
                    and g_cmd_nd.value.strip().lower() == "close"
                ):
                    return True
            elif fn_l == "goto":
                # CAG safety guard: Share exact strict `goto` validator with
                # `_extract_planned_release_arms_from_ast` (arity, exact arm literals, finite numeric bounds,
                # speed/path/bool domain checks, and rejection of any release grip/open command)!
                kw_gt: Dict[str, ast.AST] = {}
                for kw in cur.keywords:
                    if kw.arg is None or kw.arg in kw_gt:
                        return True
                    kw_gt[kw.arg] = kw.value
                cur_xyz_ok = call_valid_xyz_names.get(id(cur), frozenset())
                gt_ok, _gt_has_arm, _gt_arm, gt_gcmd = _validate_goto_ast_args(
                    cur,
                    kw_gt,
                    is_valid_xyz_fn=lambda nd, _vn=cur_xyz_ok: _is_valid_xyz_ri(nd, _vn),
                    const_num_fn=_const_num_ri,
                    const_str_fn=_const_str_ri,
                    const_bool_fn=_const_bool_ri,
                )
                if (not gt_ok) or (gt_gcmd == "open"):
                    return True
            elif fn_l in _SAFE_NON_RELEASE_ALLOWLIST:
                if any(isinstance(a, ast.Starred) for a in cur.args):
                    return True
                for kw in cur.keywords:
                    if kw.arg is None:
                        return True
                    kw_l = kw.arg.lower()
                    if kw_l in _RELEASE_INTENT_GOTO_GRIP_KWS or kw_l in _RELEASE_INTENT_GOTO_BOOL_KWS:
                        return True
            else:
                return True
    return False


def _analyze_gripper_ast(
    code: str, *, allow_single_arm: bool = False
) -> Tuple[Optional[FrozenSet[str]], Optional[FrozenSet[str]], Optional[FrozenSet[str]]]:
    """CAG/8.6 R91/R92 strict positive-grammar AST analyzer returning
    `(planned_release_arms, open_then_close_grasp_arms, commanded_close_arms)`.

    Fail-closed invariants (guard):
    - Exact `type(code) is str`, char & UTF-8 byte bounds `<= 32768` checked BEFORE `strip`/`parse`,
      iterative node count `<= 512` & depth `<= 32`, and `compile(tree, '<cag_ast>', 'exec')` verification.
    - Exact case-sensitive whitelisted callables (`robot.<fn>` or bare `<fn>`), NO `.lower` on identifiers,
      NO dunder assignment targets (`__...`), NO `ast.BinOp` (prevents `1/0` or `1+"x"` raising before release/grasp).
    - Unconditional `goto(...)` arity, arm-conflict, and closed-kwarg validation.
    - Returns `(frozenset(released_arms), None, None)` ONLY if every explicitly opened arm ends open and no `close -> open` occurs.
    - Returns `(None, frozenset(ever_opened_arms), frozenset(all_closed_arms))` ONLY if every opened arm is subsequently
      closed in the same unconditional straight-line sequence (never re-opened) and NO arm ends open.
    - Anything else (ambiguous, mixed release+grasp, control flow, unknown calls) returns `(None, None, None)`.
    """
    if type(code) is not str or type(allow_single_arm) is not bool:
        return None, None, None
    try:
        if len(code) > _AST_MAX_CODE_BYTES or len(code.encode("utf-8")) > _AST_MAX_CODE_BYTES:
            return None, None, None
        if not code.strip():
            return None, None, None
        tree = ast.parse(code)
        if not isinstance(tree, ast.Module) or not tree.body:
            return None, None, None

        # Iterative size & depth bound (100% immune to RecursionError / AST DoS)
        node_count = 0
        stack: List[Tuple[ast.AST, int]] = [(tree, 0)]
        while stack:
            cur, depth = stack.pop()
            node_count += 1
            if node_count > _AST_MAX_NODES or depth > _AST_MAX_DEPTH:
                return None, None, None
            for ch in ast.iter_child_nodes(cur):
                stack.append((ch, depth + 1))

        # guard: Verify AST actually compiles cleanly (rejects `__debug__ = False` and compile-invalid constructs)
        compile(tree, "<cag_ast>", "exec")

        bound_names: Set[str] = set()
        bound_xyz_names: Set[str] = set()
        bound_repr_cost: Dict[str, int] = {}
        _AST_MAX_REPR_COST = 4096

        def _is_valid_utf8_str(s: str) -> bool:
            try:
                s.encode("utf-8", errors="strict")
                return True
            except UnicodeEncodeError:
                return False

        def _const_finite_num(nd: Optional[ast.AST]) -> Optional[float]:
            if isinstance(nd, ast.Constant) and type(nd.value) in (int, float):
                val = nd.value
                if type(val) is int and abs(val) > 10**18:
                    return None
                try:
                    fv = float(val)
                except (OverflowError, ValueError, TypeError):
                    return None
                return fv if math.isfinite(fv) else None
            if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, (ast.UAdd, ast.USub)):
                base = _const_finite_num(nd.operand)
                if base is None:
                    return None
                return -base if isinstance(nd.op, ast.USub) else base
            return None

        def _is_valid_xyz_node(nd: Optional[ast.AST]) -> bool:
            if isinstance(nd, ast.Name):
                return type(nd.id) is str and nd.id in bound_xyz_names
            if isinstance(nd, (ast.Tuple, ast.List)) and len(nd.elts) == 3:
                return all(_const_finite_num(elt) is not None for elt in nd.elts)
            return False

        def _passive_expr_cost(root: ast.AST) -> Optional[int]:
            """guard & guard: Validate passive expression AND compute saturating expanded repr cost (<= 4096),
            rejecting unpaired UTF-8 surrogates and exponential container aliasing (`a = [a, a]`)."""
            # Iterative post-order evaluation (immune to recursion depth)
            work: List[Tuple[ast.AST, bool]] = [(root, False)]
            costs: Dict[int, int] = {}
            while work:
                nd, expanded = work.pop()
                if isinstance(nd, ast.Constant):
                    val = nd.value
                    tv = type(val)
                    if tv is int:
                        if abs(val) > 10**18:
                            return None
                        costs[id(nd)] = 24
                        continue
                    if tv is float:
                        if not math.isfinite(val):
                            return None
                        costs[id(nd)] = 24
                        continue
                    if tv is str:
                        if len(val) > 256 or not _is_valid_utf8_str(val):
                            return None
                        # CAG safety guard: Charge escaped representation size (handles `\x00` 4x expansion accurately!)
                        costs[id(nd)] = max(len(val.encode("utf-8")), len(repr(val).encode("utf-8")))
                        continue
                    if tv in (bool, type(None)):
                        costs[id(nd)] = 5
                        continue
                    return None
                if isinstance(nd, ast.Name):
                    if (
                        type(nd.id) is not str
                        or nd.id.startswith("__")
                        or nd.id in _AST_RESERVED_IDENTIFIERS
                        or nd.id not in bound_names
                        or nd.id not in bound_repr_cost
                    ):
                        return None
                    costs[id(nd)] = bound_repr_cost[nd.id]
                    continue
                if isinstance(nd, (ast.Tuple, ast.List)):
                    if not expanded:
                        work.append((nd, True))
                        for elt in nd.elts:
                            work.append((elt, False))
                        continue
                    total = 2
                    for elt in nd.elts:
                        ec = costs.get(id(elt))
                        if ec is None:
                            return None
                        total += ec + 2
                        if total > _AST_MAX_REPR_COST:
                            return None
                    costs[id(nd)] = total
                    continue
                if isinstance(nd, ast.UnaryOp):
                    if isinstance(nd.op, (ast.UAdd, ast.USub)):
                        if _const_finite_num(nd) is None:
                            return None
                        costs[id(nd)] = 25
                        continue
                    if isinstance(nd.op, ast.Not):
                        if not expanded:
                            work.append((nd, True))
                            work.append((nd.operand, False))
                            continue
                        oc = costs.get(id(nd.operand))
                        if oc is None or (oc + 4) > _AST_MAX_REPR_COST:
                            return None
                        costs[id(nd)] = oc + 4
                        continue
                    return None
                return None
            res_c = costs.get(id(root))
            if res_c is None or res_c > _AST_MAX_REPR_COST:
                return None
            return res_c

        def _is_pure_passive_expr(root: ast.AST) -> bool:
            return _passive_expr_cost(root) is not None

        def _const_exact_str(nd: Optional[ast.AST]) -> Optional[str]:
            if isinstance(nd, ast.Constant) and type(nd.value) is str and len(nd.value) <= 64 and _is_valid_utf8_str(nd.value):
                return nd.value
            return None

        def _const_bool(nd: Optional[ast.AST]) -> Optional[bool]:
            if isinstance(nd, ast.Constant) and type(nd.value) is bool:
                return nd.value
            return None

        arm_state: Dict[str, bool] = {}
        explicit_open_arms: Set[str] = set()
        ever_opened_arms: Set[str] = set()
        has_explicit_arm = False
        has_unqual_arm = False
        unqual_state: Optional[bool] = None
        unqual_explicit_open = False
        unqual_ever_opened = False
        total_sleep_s = 0.0

        def _validate_robot_call(call: ast.Call, *, allow_print: bool) -> bool:
            nonlocal has_explicit_arm, has_unqual_arm, unqual_state, unqual_explicit_open, unqual_ever_opened, total_sleep_s
            fn_name = ""
            if isinstance(call.func, ast.Attribute):
                # guard: Exact case-sensitive receiver `"robot"` & method name!
                if not (isinstance(call.func.value, ast.Name) and call.func.value.id == "robot"):
                    return False
                if type(call.func.attr) is not str or call.func.attr not in _AST_ALLOWED_ROBOT_METHODS:
                    return False
                fn_name = call.func.attr
            elif isinstance(call.func, ast.Name):
                allowed_bare = _AST_ALLOWED_BARE_CALLS if allow_print else _AST_ALLOWED_ROBOT_METHODS
                if type(call.func.id) is not str or call.func.id not in allowed_bare:
                    return False
                fn_name = call.func.id
            else:
                return False

            # Zero *args, zero **kwargs, zero duplicate kwargs
            if any(isinstance(a, ast.Starred) for a in call.args):
                return False
            kw_map: Dict[str, ast.AST] = {}
            for kw in call.keywords:
                if kw.arg is None or kw.arg in kw_map:
                    return False
                kw_map[kw.arg] = kw.value

            if fn_name == "print":
                # guard / CAG R2 / safety guard: Disallow kwargs on `print(...)`; allow either purely passive args
                # with bounded total expanded repr cost (<= 4096) OR a SINGLE top-level validated robot call!
                if kw_map:
                    return False
                if len(call.args) == 1 and isinstance(call.args[0], ast.Call):
                    return _validate_robot_call(call.args[0], allow_print=False)
                total_print_cost = 0
                for arg_nd in call.args:
                    ac = _passive_expr_cost(arg_nd)
                    if ac is None:
                        return False
                    total_print_cost += ac + 1
                    if total_print_cost > _AST_MAX_REPR_COST:
                        return False
                return True

            for arg_nd in call.args:
                if not _is_pure_passive_expr(arg_nd):
                    return False
            for val_nd in kw_map.values():
                if not _is_pure_passive_expr(val_nd):
                    return False

            if fn_name == "gripper":
                cmd_keys_present = [ck for ck in ("cmd", "action", "goal", "state") if ck in kw_map]
                if len(cmd_keys_present) > 1 or not set(kw_map.keys()).issubset({"arm", "cmd", "action", "goal", "state"}):
                    return False
                raw_arm: Optional[str] = None
                raw_cmd: Optional[str] = None
                is_unqual = False
                if len(call.args) == 2:
                    if kw_map:
                        return False
                    raw_arm = _const_exact_str(call.args[0])
                    raw_cmd = _const_exact_str(call.args[1])
                elif len(call.args) == 1:
                    if not kw_map:
                        is_unqual = True
                        raw_cmd = _const_exact_str(call.args[0])
                    elif set(kw_map.keys()) == {"arm"}:
                        raw_arm = _const_exact_str(kw_map["arm"])
                        raw_cmd = _const_exact_str(call.args[0])
                    else:
                        return False
                elif len(call.args) == 0:
                    if "arm" in kw_map and len(cmd_keys_present) == 1 and len(kw_map) == 2:
                        raw_arm = _const_exact_str(kw_map["arm"])
                        raw_cmd = _const_exact_str(kw_map[cmd_keys_present[0]])
                    else:
                        return False
                else:
                    return False

                if raw_cmd not in ("open", "close"):
                    return False
                if is_unqual:
                    if (not allow_single_arm) or has_explicit_arm:
                        return False
                    has_unqual_arm = True
                    if raw_cmd == "open":
                        if unqual_state is True:
                            return False
                        unqual_state = False
                        unqual_explicit_open = True
                        unqual_ever_opened = True
                    else:
                        unqual_state = True
                        unqual_explicit_open = False
                else:
                    if has_unqual_arm or raw_arm not in ("left", "right", "both"):
                        return False
                    has_explicit_arm = True
                    targets = ("left", "right") if raw_arm == "both" else (raw_arm,)
                    for t_arm in targets:
                        if raw_cmd == "open":
                            if arm_state.get(t_arm) is True:
                                return False
                            arm_state[t_arm] = False
                            explicit_open_arms.add(t_arm)
                            ever_opened_arms.add(t_arm)
                        else:
                            arm_state[t_arm] = True
                            explicit_open_arms.discard(t_arm)
                return True
            elif fn_name == "state":
                return (len(call.args) == 0) and (not kw_map)
            elif fn_name in ("sleep", "wait"):
                if len(call.args) != 1 or kw_map:
                    return False
                dur = _const_finite_num(call.args[0])
                if dur is None or dur < 0.0 or dur > 10.0:
                    return False
                # CAG safety guard: Bound cumulative sleep/wait delay across the entire cell (<= 10.0s total)!
                total_sleep_s += dur
                return total_sleep_s <= 10.0
            elif fn_name == "look":
                if len(call.args) > 2 or not set(kw_map.keys()).issubset({"tile", "crop", "grid"}):
                    return False
                for arg_nd in call.args:
                    s_v = _const_exact_str(arg_nd)
                    if s_v is None or not s_v or len(s_v) > 32:
                        return False
                for kw_v in kw_map.values():
                    if not (isinstance(kw_v, ast.Constant) and (type(kw_v.value) is bool or kw_v.value is None)):
                        return False
                return True
            elif fn_name == "home":
                if len(call.args) == 0 and not kw_map:
                    if (not allow_single_arm) or has_explicit_arm:
                        return False
                    has_unqual_arm = True
                    return True
                if len(call.args) == 1 and not kw_map:
                    h_arm = _const_exact_str(call.args[0])
                    if h_arm not in ("left", "right", "both") or has_unqual_arm:
                        return False
                    has_explicit_arm = True
                    return True
                if len(call.args) == 0 and set(kw_map.keys()) == {"arm"}:
                    h_arm = _const_exact_str(kw_map["arm"])
                    if h_arm not in ("left", "right", "both") or has_unqual_arm:
                        return False
                    has_explicit_arm = True
                    return True
                return False
            elif fn_name == "goto":
                # guard / CAG safety: Shared strict `goto` argument validator (exact arity, xyz/by, finite bounds,
                # arm literals, speed/path/bool domain checks, and grip/open keyword validation).
                gt_ok, goto_has_arm, raw_arm, gcmd = _validate_goto_ast_args(
                    call,
                    kw_map,
                    is_valid_xyz_fn=_is_valid_xyz_node,
                    const_num_fn=_const_finite_num,
                    const_str_fn=_const_exact_str,
                    const_bool_fn=_const_bool,
                )
                if not gt_ok:
                    return False

                if goto_has_arm:
                    if has_unqual_arm:
                        return False
                    has_explicit_arm = True
                else:
                    if (not allow_single_arm) or has_explicit_arm:
                        return False
                    has_unqual_arm = True

                if gcmd is not None:
                    if goto_has_arm:
                        if raw_arm not in ("left", "right", "both"):
                            return False
                        targets = ("left", "right") if raw_arm == "both" else (raw_arm,)
                        for t_arm in targets:
                            if gcmd == "open":
                                if arm_state.get(t_arm) is True:
                                    return False
                                arm_state[t_arm] = False
                                ever_opened_arms.add(t_arm)
                            else:
                                arm_state[t_arm] = True
                                explicit_open_arms.discard(t_arm)
                    else:
                        if gcmd == "open":
                            if unqual_state is True:
                                return False
                            unqual_state = False
                            unqual_ever_opened = True
                        else:
                            unqual_state = True
                            unqual_explicit_open = False
                return True
            return False

        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                if not stmt.targets:
                    return None, None, None
                for tgt in stmt.targets:
                    if not isinstance(tgt, ast.Name) or type(tgt.id) is not str:
                        return None, None, None
                    if tgt.id.startswith("__") or tgt.id in _AST_RESERVED_IDENTIFIERS:
                        return None, None, None
                rhs_cost = _passive_expr_cost(stmt.value)
                if rhs_cost is None:
                    return None, None, None
                rhs_is_xyz = _is_valid_xyz_node(stmt.value)
                for tgt in stmt.targets:
                    bound_names.add(tgt.id)
                    bound_repr_cost[tgt.id] = rhs_cost
                    if rhs_is_xyz:
                        bound_xyz_names.add(tgt.id)
                    else:
                        bound_xyz_names.discard(tgt.id)
                continue

            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
                return None, None, None
            if not _validate_robot_call(stmt.value, allow_print=True):
                return None, None, None

        if has_explicit_arm and has_unqual_arm:
            return None, None, None
        if has_explicit_arm:
            if explicit_open_arms and arm_state and all(v is False for v in arm_state.values()) and explicit_open_arms.issuperset(arm_state.keys()):
                return frozenset(explicit_open_arms), None, None
            if ever_opened_arms and arm_state and all(v is True for v in arm_state.values()) and ever_opened_arms.issubset(arm_state.keys()):
                return None, frozenset(ever_opened_arms), frozenset(arm_state.keys())
            return None, None, None
        if has_unqual_arm and not arm_state:
            if unqual_explicit_open and unqual_state is False:
                return frozenset({_SINGLE_ARM_RELEASE_TOKEN}), None, None
            if unqual_ever_opened and unqual_state is True:
                return None, frozenset({_SINGLE_ARM_RELEASE_TOKEN}), frozenset({_SINGLE_ARM_RELEASE_TOKEN})
        return None, None, None
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError, UnicodeError):
        return None, None, None


def _extract_planned_release_arms_from_ast(
    code: str, *, allow_single_arm: bool = False
) -> Optional[FrozenSet[str]]:
    """CAG R3 strict positive-grammar AST analyzer for unconditional explicit `gripper(arm, 'open')` releases."""
    return _analyze_gripper_ast(code, allow_single_arm=allow_single_arm)[0]


def _is_verified_empty_grasp_match(
    ent: Any,
    grasp_arms: Optional[FrozenSet[str]],
    live_holding: Optional[bool],
    live_arms_holding: Optional[Mapping[str, Optional[bool]]],
    *,
    single_arm_topology: bool = False,
    closed_arms: Optional[FrozenSet[str]] = None,
    require_live_closed: bool = True,
) -> bool:
    """CAG safety guard: Verify strictly monotonic open-then-close grasp sequences ONLY when every opened
    arm had confirmed empty spawn (`False`), every commanded closed arm has expected holding `True` (and matching closed
    live telemetry `True` when `require_live_closed=True`), and every untouched arm preserves its spawn holding state."""
    if not grasp_arms:
        return False
    spawn_arms = getattr(ent, "arms_holding_at_spawn", None) or {}
    exp_arms = getattr(ent, "expected_arms_holding", None) or {}
    spawn_h = getattr(ent, "holding_at_spawn", None)
    exp_h = getattr(ent, "expected_holding", None)
    eff_closed = set(closed_arms) if closed_arms else set(grasp_arms)
    if (
        type(single_arm_topology) is bool
        and single_arm_topology is False
        and set(grasp_arms).issubset({"left", "right"})
        and eff_closed.issubset({"left", "right"})
        and set(grasp_arms).issubset(eff_closed)
        and set(spawn_arms.keys()) == {"left", "right"}
        and all(type(v) is bool for v in spawn_arms.values())
        and bool(exp_arms)
        and set(exp_arms.keys()).issubset({"left", "right"})
        and eff_closed.issubset(exp_arms.keys())
        and all(type(v) is bool for v in exp_arms.values())
    ):
        eff_exp_arms = {a: (exp_arms[a] if a in exp_arms else spawn_arms[a]) for a in ("left", "right")}
        struct_ok = (
            all(spawn_arms[a] is False for a in grasp_arms)
            and all(eff_exp_arms[a] is True for a in eff_closed)
            and all(eff_exp_arms[a] == spawn_arms[a] for a in ({"left", "right"} - eff_closed))
            and type(spawn_h) is bool
            and spawn_h == any(spawn_arms.values())
            and type(exp_h) is bool
            and exp_h == any(eff_exp_arms.values())
        )
        if struct_ok:
            if not require_live_closed:
                return True
            if (
                isinstance(live_arms_holding, Mapping)
                and set(live_arms_holding.keys()) == {"left", "right"}
                and all(type(v) is bool for v in live_arms_holding.values())
                and all(live_arms_holding[a] is True for a in eff_closed)
                and all(live_arms_holding[a] == spawn_arms[a] for a in ({"left", "right"} - eff_closed))
                and type(live_holding) is bool
                and live_holding == any(live_arms_holding.values())
            ):
                return True
    if (
        type(single_arm_topology) is bool
        and single_arm_topology is True
        and spawn_h is False
        and exp_h is True
        and ((not require_live_closed) or live_holding is True)
    ):
        # CAG safety guard: Inside single-arm topology ONLY, reject extra commanded closes on unverified arms!
        if eff_closed != set(grasp_arms):
            return False
        if grasp_arms == frozenset({_SINGLE_ARM_RELEASE_TOKEN}):
            if not spawn_arms and not exp_arms and ((not require_live_closed) or live_arms_holding is None or not live_arms_holding):
                return True
            if len(spawn_arms) == 1 and len(exp_arms) == 1:
                (sa_k, sa_v), = spawn_arms.items()
                if (
                    type(sa_k) is str
                    and sa_k in _SINGLE_ARM_CANONICAL_KEYS
                    and sa_v is False
                    and exp_arms == {sa_k: True}
                ):
                    if not require_live_closed:
                        return True
                    return (
                        isinstance(live_arms_holding, Mapping)
                        and len(live_arms_holding) == 1
                        and set(live_arms_holding.keys()) == {sa_k}
                        and live_arms_holding[sa_k] is True
                    )
        elif len(grasp_arms) == 1 and len(spawn_arms) == 1 and len(exp_arms) == 1:
            (sa_k, sa_v), = spawn_arms.items()
            if (
                type(sa_k) is str
                and sa_k in _SINGLE_ARM_CANONICAL_KEYS
                and grasp_arms == frozenset({sa_k})
                and sa_v is False
                and exp_arms == {sa_k: True}
            ):
                if not require_live_closed:
                    return True
                return (
                    isinstance(live_arms_holding, Mapping)
                    and len(live_arms_holding) == 1
                    and set(live_arms_holding.keys()) == {sa_k}
                    and live_arms_holding[sa_k] is True
                )
    return False
_RECOVERY_S1_MIN_PROB_FLOOR = 0.70
_RECOVERY_S1_MIN_MARGIN_FLOOR = 0.30
_DEEP_SUBGOAL_MIN_PROB_FLOOR = 0.65
_DEEP_SUBGOAL_MIN_MARGIN_FLOOR = 0.20


def _derive_expected_holding(
    active_actions: Sequence[Mapping[str, Any]],
    arms_holding_at_spawn: Optional[Mapping[str, Optional[bool]]] = None,
    *,
    holding_at_spawn: Optional[bool] = None,
    branch_type: Optional[str] = None,
    active_code: Optional[str] = None,
    allow_planned_release: Optional[bool] = None,
    single_arm_topology: bool = False,
    allow_depth2: bool = False,
) -> Tuple[Optional[bool], Optional[Dict[str, bool]]]:
    """Derive expected post-cell holding state STRICTLY for monotonic planned grasps (`open* -> close+`).

    Safety invariants (guard / v3.9.2.1):
    - ONLY enabled for `contingency_nominal` and `live_fresh_*` (NEVER `contingency_recovery`/`misalign`).
    - Allows leading approach `open` (`goto(..., grip='open')` / `gripper('open')`) ONLY when:
      (1) followed monotonically by `close` (`open* -> close+`, NEVER `close -> open` and NEVER ending in `open`), AND
      (2) target arm(s) (or global holding when unqualified) had `holding_at_spawn is False` (NEVER already `True`,
          so an unexpected drop during `open` or failed re-grasp while holding can NEVER pass!).
    - Fail-closed on ANY unresolved gripper command, unknown arm name, mixed explicit/unqualified arm addressing,
      any `close -> open` transition, any touched arm ending in `open`, or non-False spawn holding on leading `open`.
    """
    if branch_type in _GRASP_FAIL_BRANCH_TYPES:
        # CAG (guard) deterministic grasp-fail expectation: expect `False` strictly on target grasp-close arm(s)
        # ONLY when spawn holding on EVERY target grasp arm (or global when unqualified) is confirmed `False`
        # (never authorize `grasp_fail` on an unexpected `True -> False` drop!).
        gf_arms: Dict[str, bool] = {}
        gf_has_exp = False
        gf_has_unqual = False
        gf_unqual_close = False
        for act in active_actions or ():
            if not isinstance(act, Mapping):
                continue
            fn = str(act.get("fn") or "").strip().lower()
            is_grip = fn == "gripper" or ("grip" in act) or ("open" in act) or ("grip_cmd" in act)
            if not is_grip:
                continue
            gcmd = str(act.get("grip_cmd") or "").strip().lower()
            if gcmd not in ("close", "open"):
                return None, None
            raw_arm = act.get("arm")
            arm_str = str(raw_arm).strip().lower() if raw_arm is not None else ""
            if arm_str not in ("", "left", "right", "both"):
                return None, None
            if arm_str in ("left", "right", "both"):
                gf_has_exp = True
                if gf_has_unqual:
                    return None, None
                for t_arm in (("left", "right") if arm_str == "both" else (arm_str,)):
                    if gcmd == "close":
                        gf_arms[t_arm] = False
                    else:
                        gf_arms.pop(t_arm, None)
            else:
                gf_has_unqual = True
                if gf_has_exp:
                    return None, None
                gf_unqual_close = (gcmd == "close")
        if gf_arms:
            if not arms_holding_at_spawn or any(arms_holding_at_spawn.get(t_arm) is not False for t_arm in gf_arms):
                return None, None
            return None, gf_arms
        if gf_unqual_close:
            if holding_at_spawn is not False:
                return None, None
            return False, None
        return None, None

    if branch_type is not None:
        d2_ok = (type(allow_depth2) is bool and allow_depth2 is True and branch_type in _DEPTH2_BRANCH_TYPES)
        if branch_type not in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES and not d2_ok:
            return None, None

    arm_state: Dict[str, bool] = {}
    arm_saw_open: Set[str] = set()
    arm_explicit_gripper_open: Set[str] = set()
    has_explicit_arm = False
    has_unqualified_arm = False
    has_opaque_both = False
    unqual_state: Optional[bool] = None
    unqual_saw_open = False
    unqual_explicit_gripper_open = False

    for act in active_actions or ():
        if not isinstance(act, Mapping):
            continue
        fn = str(act.get("fn") or "").strip().lower()
        if fn == "both":
            has_opaque_both = True
        is_grip_action = (
            fn == "gripper"
            or ("grip" in act)
            or ("open" in act)
            or ("grip_cmd" in act)
        )
        if not is_grip_action:
            continue
        grip_cmd = str(act.get("grip_cmd") or "").strip().lower()
        if grip_cmd not in ("close", "open"):
            return None, None
        raw_arm = act.get("arm")
        arm_str = str(raw_arm).strip().lower() if raw_arm is not None else ""
        if arm_str not in ("", "left", "right", "both"):
            return None, None
        is_close = grip_cmd == "close"
        if arm_str in ("left", "right", "both"):
            has_explicit_arm = True
            if has_unqualified_arm:
                return None, None
            targets = ("left", "right") if arm_str == "both" else (arm_str,)
            for t_arm in targets:
                if not is_close:
                    # Strictly monotonic open* -> close+ ONLY: reject any close -> open!
                    if arm_state.get(t_arm) is True:
                        return None, None
                    arm_saw_open.add(t_arm)
                    if fn == "gripper":
                        arm_explicit_gripper_open.add(t_arm)
                    arm_state[t_arm] = False
                else:
                    arm_state[t_arm] = True
                    arm_explicit_gripper_open.discard(t_arm)
        else:
            has_unqualified_arm = True
            if has_explicit_arm:
                return None, None
            if not is_close:
                if unqual_state is True:
                    return None, None
                unqual_saw_open = True
                if fn == "gripper":
                    unqual_explicit_gripper_open = True
                unqual_state = False
            else:
                unqual_state = True
                unqual_explicit_gripper_open = False

    if arm_state:
        if all(v is True for v in arm_state.values()):
            if arm_saw_open:
                # CAG safety guard: Single-arm topology with explicit canonical arm key (e.g. `arms_holding_at_spawn={"left": False}`):
                # validate sole canonical key, commanded arm, and empty spawn state before dual-arm completeness check!
                if type(single_arm_topology) is bool and single_arm_topology is True:
                    if (
                        not arms_holding_at_spawn
                        or len(arms_holding_at_spawn) != 1
                        or (holding_at_spawn is not None and holding_at_spawn is not False)
                    ):
                        return None, None
                    (sa_k, sa_v), = arms_holding_at_spawn.items()
                    if (
                        type(sa_k) is not str
                        or sa_k not in _SINGLE_ARM_CANONICAL_KEYS
                        or sa_v is not False
                        or set(arm_state.keys()) != {sa_k}
                        or set(arm_saw_open) != {sa_k}
                    ):
                        return None, None
                    return True, {sa_k: True}
                # guard: Require complete known boolean dual-arm telemetry so an untracked arm cannot mask a drop!
                if (
                    not arms_holding_at_spawn
                    or any(type(arms_holding_at_spawn.get(a)) is not bool for a in ("left", "right"))
                    or any(type(v) is not bool for v in arms_holding_at_spawn.values())
                ):
                    return None, None
                for t_arm in arm_saw_open:
                    if arms_holding_at_spawn.get(t_arm) is not False:
                        return None, None
            return True, dict(arm_state)

        # CAG / safety guard: Opt-in fail-closed planned release (`CAG_ALLOW_PLANNED_RELEASE_HANDOFF=1`, strict exact bool!).
        if allow_planned_release is not None and type(allow_planned_release) is not bool:
            return None, None
        eff_allow_rel = (
            allow_planned_release
            if allow_planned_release is not None
            else _env_bool("CAG_ALLOW_PLANNED_RELEASE_HANDOFF", False)
        )
        rel_branch_ok = (branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
            type(allow_depth2) is bool and allow_depth2 is True and branch_type in _DEPTH2_BRANCH_TYPES
        )
        if (
            eff_allow_rel
            and type(single_arm_topology) is bool
            and single_arm_topology is False
            and not has_opaque_both
            and rel_branch_ok
            and all(v is False for v in arm_state.values())
            and arm_explicit_gripper_open.issuperset(arm_state.keys())
        ):
            # guard: Pass raw exact-str directly into bounded AST parser (no caller-side `.strip`!)
            if type(active_code) is not str:
                return None, None
            ast_rel_arms = _extract_planned_release_arms_from_ast(active_code)
            if not ast_rel_arms or ast_rel_arms != set(arm_state.keys()):
                return None, None
            if (
                not arms_holding_at_spawn
                or set(arms_holding_at_spawn.keys()) != {"left", "right"}
                or type(holding_at_spawn) is not bool
                or any(type(arms_holding_at_spawn.get(a)) is not bool for a in ("left", "right"))
                or holding_at_spawn != any(bool(v) for v in arms_holding_at_spawn.values())
            ):
                return None, None
            if any(arms_holding_at_spawn.get(t_arm) is not True for t_arm in arm_state):
                return None, None
            # guard: Return complete dual-arm `post_arms` (`{"left": bool, "right": bool}`) so every arm is explicitly verified!
            post_arms = {a: bool(arm_state.get(a, arms_holding_at_spawn[a])) for a in ("left", "right")}
            exp_global = any(post_arms.values())
            return exp_global, post_arms
        return None, None

    if unqual_state is True:
        if unqual_saw_open and holding_at_spawn is not False:
            return None, None
        if arms_holding_at_spawn is not None:
            if type(single_arm_topology) is bool and single_arm_topology is True:
                if not isinstance(arms_holding_at_spawn, Mapping) or len(arms_holding_at_spawn) != 1:
                    return None, None
                (sa_k, sa_v), = arms_holding_at_spawn.items()
                if type(sa_k) is not str or sa_k not in _SINGLE_ARM_CANONICAL_KEYS or type(sa_v) is not bool:
                    return None, None
                if unqual_saw_open and sa_v is not False:
                    return None, None
                return True, {sa_k: True}
            if unqual_saw_open and (
                any(arms_holding_at_spawn.get(a) is not False for a in ("left", "right"))
                or any(v is not False for v in arms_holding_at_spawn.values())
            ):
                return None, None
        return True, None

    # CAG safety: Opt-in single-arm LIBERO planned-release handoff (`CAG_ALLOW_PLANNED_RELEASE_HANDOFF=1` AND
    # explicit `single_arm_topology=True` / `CAG_SINGLE_ARM_TOPOLOGY=1`, strictly failing closed on dual-arm robots!).
    if unqual_state is False:
        if allow_planned_release is not None and type(allow_planned_release) is not bool:
            return None, None
        if type(single_arm_topology) is not bool or not single_arm_topology:
            return None, None
        eff_allow_rel_sa = (
            allow_planned_release
            if allow_planned_release is not None
            else _env_bool("CAG_ALLOW_PLANNED_RELEASE_HANDOFF", False)
        )
        rel_branch_ok_sa = (branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
            type(allow_depth2) is bool and allow_depth2 is True and branch_type in _DEPTH2_BRANCH_TYPES
        )
        if (
            eff_allow_rel_sa
            and not has_opaque_both
            and not has_explicit_arm
            and rel_branch_ok_sa
            and unqual_explicit_gripper_open
            and type(active_code) is str
            and type(holding_at_spawn) is bool
            and holding_at_spawn is True
        ):
            ast_sa = _extract_planned_release_arms_from_ast(active_code, allow_single_arm=True)
            if ast_sa == frozenset({_SINGLE_ARM_RELEASE_TOKEN}):
                # CAG safety guard: Single-arm planned release MUST have verified canonical single-arm key telemetry
                # (NEVER authorize missing/empty `arms_holding_at_spawn is None` with zero verified arm keys!).
                if isinstance(arms_holding_at_spawn, Mapping) and len(arms_holding_at_spawn) == 1:
                    (sa_k, sa_v), = arms_holding_at_spawn.items()
                    if type(sa_k) is str and sa_k in _SINGLE_ARM_CANONICAL_KEYS and type(sa_v) is bool and sa_v is True:
                        return False, {sa_k: False}
        return None, None

    return None, None


def _format_active_steps_summary(
    active_actions: Sequence[Mapping[str, Any]],
    expected_holding: Optional[bool],
    expected_arms_holding: Optional[Mapping[str, bool]],
    *,
    max_steps: int = 8,
    max_bytes: int = 512,
) -> Tuple[str, int]:
    """Format a bounded, canonical summary of physical steps in Turn-(t-1) (guard: canonical arms, max 8 steps / 512B)."""
    step_strs: List[str] = []
    total_phys = 0
    for act in active_actions or ():
        if not isinstance(act, Mapping):
            continue
        fn = str(act.get("fn") or "").strip().lower()
        if fn not in ("goto", "gripper", "both", "home"):
            continue
        total_phys += 1
        if len(step_strs) >= max_steps:
            continue
        raw_arm = str(act.get("arm") or "").strip().lower()
        arm = raw_arm if raw_arm in ("left", "right", "both") else ""
        arm_prefix = f"{arm}, " if arm else ""
        if fn == "goto":
            txyz = act.get("target_xyz")
            bxyz = act.get("by_xyz")
            if _is_finite_xyz(txyz):
                loc = f"[{float(txyz[0]):.3f},{float(txyz[1]):.3f},{float(txyz[2]):.3f}]"
            elif act.get("has_by") and _is_finite_xyz(bxyz):
                loc = f"by=[{float(bxyz[0]):.3f},{float(bxyz[1]):.3f},{float(bxyz[2]):.3f}]"
            else:
                loc = "..."
            gcmd = str(act.get("grip_cmd") or "").strip().lower()
            gbit = f", grip='{gcmd}'" if gcmd in ("close", "open") else ""
            step_strs.append(f"goto({arm_prefix}{loc}{gbit})")
        elif fn == "gripper":
            gcmd = str(act.get("grip_cmd") or "").strip().lower()
            glabel = f"'{gcmd}'" if gcmd in ("close", "open") else "'?'"
            step_strs.append(f"gripper({arm_prefix}{glabel})")
        else:
            step_strs.append(f"{fn}({arm})" if arm else f"{fn}()")
    if not step_strs:
        return "", 0
    seq_txt = " -> ".join(f"step {i}: {s}" for i, s in enumerate(step_strs, 1))
    if total_phys > len(step_strs):
        seq_txt += f" -> ... (+{total_phys - len(step_strs)} more)"
    if expected_arms_holding:
        arm_h_txt = ", ".join(f"{k}={v}" for k, v in sorted(expected_arms_holding.items()))
        seq_txt += f" [expected_arms_holding: {arm_h_txt}]"
    elif expected_holding is not None:
        seq_txt += f" [expected_holding={expected_holding}]"
    raw_b = seq_txt.encode("utf-8", "replace")
    if len(raw_b) > max_bytes:
        seq_txt = raw_b[: max(0, max_bytes - 3)].decode("utf-8", "ignore") + "..."
    return seq_txt, total_phys


def _last_assistant_code(conv_wire: Sequence[Mapping[str, Any]]) -> str:
    for m in reversed(conv_wire):
        if str(m.get("role") or "").strip().lower() == "assistant":
            for tc in (m.get("tool_calls") or []):
                if isinstance(tc, Mapping):
                    code = _extract_code_from_tool_call(tc)
                    if code:
                        return code
            return ""
    return ""


def _count_goto_calls(code: str) -> int:
    """Return exact AST count of `goto`/`move_to` calls in `code`, or `-1` on syntax error."""
    try:
        tree = ast.parse(str(code or ""))
    except SyntaxError:
        return -1
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in ("goto", "move_to"):
                count += 1
    return count


def _plain_str(value: Any) -> str:
    """Return an exact built-in `str` (stripping any `str` subclass with custom `__hash__`/`__eq__`)."""
    s = str(value)
    return s if type(s) is str else str.__str__(s)


def _plain_int(value: Any) -> int:
    """Return an exact built-in `int` (stripping any `int` subclass)."""
    i = int(value)
    return i if type(i) is int else int.__int__(i)


def _plain_float(value: Any) -> float:
    """Return an exact built-in `float` (stripping any `float` subclass)."""
    f = float(value)
    return f if type(f) is float else float.__float__(f)


def _plain_bool(value: Any) -> Optional[bool]:
    """Return exact built-in `bool` for `bool` or `np.bool_`, else `None` (never truthy-coerce ints/strings!)."""
    if type(value) is bool:
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    return None


def _ik_result_is_ok(res: Any) -> bool:
    """Fail-closed IK verdict check (guard): require at least one of `ok`/`reachable` to be True,
    AND reject if EITHER present key is not strictly True (rejects contradictory `{'ok': True, 'reachable': False}`)!"""
    if not isinstance(res, Mapping):
        return False
    has_ok = "ok" in res
    has_reach = "reachable" in res
    if not (has_ok or has_reach):
        return False
    if has_ok and _plain_bool(res.get("ok")) is not True:
        return False
    if has_reach and _plain_bool(res.get("reachable")) is not True:
        return False
    return True


def _strict_int(value: Any) -> Optional[int]:
    """Return exact built-in `int` ONLY if `type(value) is int` (rejects bool, float, str, int subclasses)."""
    return value if type(value) is int else None


def _strict_finite_float(value: Any) -> Optional[float]:
    """Return exact built-in finite `float` (rejects bool, str, NaN, Inf, non-numeric)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        f = _plain_float(value)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _deep_freeze(obj: Any) -> Any:
    """Recursively freeze containers AND mutable leaves (`bytearray`, `memoryview`, `np.ndarray`, custom objects) into immutable built-ins."""
    if obj is None or type(obj) is bool or type(obj) is int or type(obj) is float or type(obj) is bytes:
        return obj
    if type(obj) is str:
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (bytearray, memoryview)):
        return bytes(obj)
    if isinstance(obj, np.ndarray):
        return _deep_freeze(obj.tolist())
    if isinstance(obj, str):
        return _plain_str(obj)
    if isinstance(obj, Mapping):
        return MappingProxyType({_plain_str(k): _deep_freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_deep_freeze(v) for v in obj)
    if isinstance(obj, (set, frozenset)):
        return frozenset(_deep_freeze(v) for v in obj)
    return _plain_str(obj)


def _detach_json_value(obj: Any) -> Any:
    """Rebuild JSON-like structures with strictly fresh built-in containers/primitives (zero caller aliasing)."""
    if obj is None or type(obj) is bool or type(obj) is int or type(obj) is float or type(obj) is str:
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, str):
        return _plain_str(obj)
    if isinstance(obj, int) and not isinstance(obj, bool):
        return _plain_int(obj)
    if isinstance(obj, float):
        return _plain_float(obj)
    if isinstance(obj, (bytearray, memoryview)):
        return bytes(obj)
    if isinstance(obj, Mapping):
        return {_plain_str(k): _detach_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_detach_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_detach_json_value(v) for v in obj]
    return _plain_str(obj)


@dataclass(frozen=True)
class _FrozenReplyTemplate:
    """guard: Immutable canonical reply snapshot stored privately inside `_PoolEntry`."""
    text: str
    calls: Tuple[Any, ...]
    finish_reason: Optional[str]
    usage: Any
    reasoning: Optional[str]
    attempts: int
    seconds: float
    raw_message: Any


def _freeze_reply_once(reply: Reply) -> _FrozenReplyTemplate:
    """guard: Read `reply` attributes EXACTLY ONCE into an immutable `_FrozenReplyTemplate`."""
    raw_calls = getattr(reply, "calls", None) or []
    frozen_calls = tuple(_deep_freeze(tc) for tc in raw_calls)
    raw_usage = getattr(reply, "usage", None)
    frozen_usage = _deep_freeze(raw_usage) if isinstance(raw_usage, Mapping) else MappingProxyType({})
    raw_msg = getattr(reply, "raw_message", None)
    frozen_msg = _deep_freeze(raw_msg) if isinstance(raw_msg, Mapping) else None
    raw_reas = getattr(reply, "reasoning", None)
    frozen_reas = _plain_str(raw_reas) if raw_reas is not None else None
    raw_fr = getattr(reply, "finish_reason", None)
    frozen_fr = _plain_str(raw_fr) if raw_fr is not None else None
    raw_sec = getattr(reply, "seconds", 0.0)
    det_sec = _strict_finite_float(raw_sec)
    raw_att = getattr(reply, "attempts", 1)
    det_att = _plain_int(raw_att) if isinstance(raw_att, (int, np.integer)) and not isinstance(raw_att, bool) else 1
    return _FrozenReplyTemplate(
        text=_plain_str(getattr(reply, "text", "") or ""),
        calls=frozen_calls,
        finish_reason=frozen_fr,
        usage=frozen_usage,
        reasoning=frozen_reas,
        attempts=det_att,
        seconds=(det_sec if det_sec is not None else 0.0),
        raw_message=frozen_msg,
    )


def _thaw_reply(tpl: _FrozenReplyTemplate) -> Reply:
    """Reconstruct a fresh detached `Reply` from an immutable `_FrozenReplyTemplate` (zero shared mutable state)."""
    return Reply(
        text=tpl.text,
        calls=[_detach_json_value(tc) for tc in tpl.calls],
        finish_reason=tpl.finish_reason,
        usage=_detach_json_value(tpl.usage) if isinstance(tpl.usage, Mapping) else {},
        reasoning=tpl.reasoning,
        attempts=tpl.attempts,
        seconds=tpl.seconds,
        raw_message=(_detach_json_value(tpl.raw_message) if isinstance(tpl.raw_message, Mapping) else None),
    )


def _extract_ast_relative_goto_arms(code: str) -> Tuple[str, ...]:
    """Parse AST of `code` to detect ANY relative `goto(by=...)` or non-literal-target `goto(...)` and its exact arm (including unknown arms -> `'__invalid__'`)."""
    src = _plain_str(code or "").strip()
    if not src:
        return ()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ()
    arms: Set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if name not in ("goto", "move_to"):
            continue
        has_by = any(kw.arg == "by" for kw in node.keywords)
        if not has_by:
            continue
        raw_arm: Optional[str] = None
        arm_kw_present = False
        for kw in node.keywords:
            if kw.arg == "arm":
                arm_kw_present = True
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    raw_arm = kw.value.value
                else:
                    arms.add("__invalid__")
                break
        if arm_kw_present and raw_arm is None:
            continue
        if raw_arm is None and node.args:
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                raw_arm = node.args[0].value
            elif not isinstance(node.args[0], (ast.List, ast.Tuple)):
                arms.add("__invalid__")
                continue
        norm = str(raw_arm or "").strip().lower()
        if not norm:
            arms.add("__global__")
        elif norm in ("left", "right"):
            arms.add(norm)
        elif norm == "both":
            arms.add("left")
            arms.add("right")
        else:
            arms.add("__invalid__")
    return tuple(sorted(arms))


def _canonical_actions_from_code(code: str) -> Tuple[Any, ...]:
    """guard: Derive authoritative frozen structured actions STRICTLY from executable `code` (never caller-supplied `actions`)."""
    src = _plain_str(code or "").strip()
    if not src:
        return ()
    return tuple(_deep_freeze(dict(a)) for a in extract_structured_actions(src))


def _derive_canonical_relative_goto_arms(
    code: str,
    reply: Optional[Reply],
    actions: Sequence[Mapping[str, Any]] = (),
    *,
    allowed_tool_names: Optional[Set[str]] = None,
) -> Tuple[str, ...]:
    """guard: Derive relative-goto arms STRICTLY from executable `code` and `reply` calls (ignoring spoofed caller `actions`!)."""
    arms: Set[str] = set()
    code_s = _plain_str(code or "").strip()
    if code_s:
        arms.update(_extract_relative_goto_arms(extract_structured_actions(code_s)))
        arms.update(_extract_ast_relative_goto_arms(code_s))
    if reply is not None:
        r_codes, _ok = _extract_all_codes_from_reply(reply, allowed_tool_names=allowed_tool_names)
        for rc in r_codes:
            if rc and rc.strip():
                arms.update(_extract_relative_goto_arms(extract_structured_actions(rc)))
                arms.update(_extract_ast_relative_goto_arms(rc))
    return tuple(_plain_str(a) for a in sorted(arms))


def _extract_relative_goto_arms(actions: Sequence[Mapping[str, Any]]) -> Tuple[str, ...]:
    """guard: Return deduplicated tuple of commanded arms (`'left'`/`'right'`/`'__global__'`/`'__invalid__'`) for any relative `goto(by=...)`."""
    arms: Set[str] = set()
    for act in actions:
        if act.get("fn") == "goto" and (bool(act.get("has_by")) or not _is_finite_xyz(act.get("target_xyz"))):
            raw_arm = act.get("arm")
            norm_arm = str(raw_arm).strip().lower() if raw_arm is not None else ""
            if not norm_arm:
                arms.add("__global__")
            elif norm_arm in ("left", "right"):
                arms.add(norm_arm)
            elif norm_arm == "both":
                arms.add("left")
                arms.add("right")
            else:
                arms.add("__invalid__")
    return tuple(sorted(arms))


def _has_relative_goto(actions: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if any `goto` action uses a relative `by=` offset (sensitive to pre-dispatch TCP drift!)."""
    return bool(_extract_relative_goto_arms(actions))


_NOMGATE_MIN_PROB_FLOOR: float = 0.92
_NOMGATE_MIN_MARGIN_FLOOR: float = 0.75
_RELATIVE_GOTO_MAX_DRIFT_M: float = 0.015
_ALLOWED_DEEP_EFFORTS: FrozenSet[str] = frozenset({"low", "medium", "high"})
_LEDGER_ALLOWED_OPS: FrozenSet[str] = frozenset(
    {
        "goto",
        "gripper",
        "both",
        "home",
        "arc",
        "push_arc",
        "look",
        "look_crop",
        "find",
        "measure",
        "to_world",
        "to_pixel",
        "state",
        "camera",
        "things",
        "wait",
        "none",
        "cell",
    }
)
_LEDGER_ALLOWED_OUTCOMES: FrozenSet[str] = frozenset(
    {
        "ok",
        "grasp_acquired",
        "released",
        "grasp_missed",
        "holding_dropped",
        "blocked",
        "unreached",
        "perception_reloc",
        "mid_preempt",
    }
)
_LEDGER_ALLOWED_SOURCES: FrozenSet[str] = frozenset(
    {
        "live_s2",
        "live_s2_bok",
        "fast_nominal",
        "deep_subgoal_next",
        "deep_grasp_fail",
        "deep_blocked_retract",
        "contingency_nominal",
        "contingency_grasp_ok",
        "contingency_grasp_fail",
        "contingency_blocked_retract",
        "contingency_misalign",
        "live_fresh_fast",
        "live_fresh_deep",
        "joined_inflight",
        "cag_hit_fresh",
        "cag_hit_contingency",
        "cag_joined_inflight",
        "none",
    }
)


def _clean_ascii_token(val: Any, *, max_len: int = 48) -> str:
    raw = _plain_str(val or "").strip()
    cleaned = "".join(ch for ch in raw if 32 <= ord(ch) <= 126)
    return cleaned[:max_len]


def _sanitize_progress_ledger(ledger: Optional[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    """CAG (guard): Strictly sanitize & deep-freeze general robotic `progress_ledger` into an immutable
    MappingProxyType (closed allowlists for ops/outcomes/sources, zero arbitrary prose injection, bounded milestones)."""
    if not isinstance(ledger, Mapping):
        return None
    out: Dict[str, Any] = {}
    for ik in ("turn", "step", "step_limit", "recent_perception_count"):
        if ik in ledger:
            iv = _strict_int(ledger.get(ik))
            if iv is not None and 0 <= iv <= 1_000_000:
                out[ik] = iv
    for bk in ("holding_state", "reached", "blocked"):
        if bk in ledger:
            bv = _plain_bool(ledger.get(bk))
            if bv is not None:
                out[bk] = bv
    if "arms_holding" in ledger and isinstance(ledger.get("arms_holding"), Mapping):
        ah: Dict[str, Optional[bool]] = {}
        for ak, av in ledger["arms_holding"].items():
            ak_s = _clean_ascii_token(ak, max_len=16).lower()
            if ak_s in ("left", "right"):
                ah[ak_s] = None if av is None else _plain_bool(av)
        if ah:
            out["arms_holding"] = MappingProxyType(ah)
    if "last_op" in ledger:
        lo = _clean_ascii_token(ledger.get("last_op"), max_len=24).lower()
        if lo in _LEDGER_ALLOWED_OPS:
            out["last_op"] = lo
    if "cag_source" in ledger:
        cs = _clean_ascii_token(ledger.get("cag_source"), max_len=48).lower()
        if cs in _LEDGER_ALLOWED_SOURCES:
            out["cag_source"] = cs
    raw_ms = ledger.get("milestones")
    if isinstance(raw_ms, (list, tuple)):
        ms_clean: List[Any] = []
        # guard: Slice directly BEFORE copying to prevent unbounded copy overhead on oversized inputs!
        tail_ms = raw_ms[-8:]
        for item in tail_ms:
            if not isinstance(item, Mapping):
                continue
            row: Dict[str, Any] = {}
            t_v = _strict_int(item.get("turn"))
            if t_v is not None and 0 <= t_v <= 1_000_000:
                row["turn"] = t_v
            op_v = _clean_ascii_token(item.get("op"), max_len=24).lower()
            if op_v in _LEDGER_ALLOWED_OPS:
                row["op"] = op_v
            out_v = _clean_ascii_token(item.get("outcome"), max_len=32).lower()
            if out_v in _LEDGER_ALLOWED_OUTCOMES:
                row["outcome"] = out_v
            for f_b in ("ok", "holding", "blocked", "reached"):
                if f_b in item:
                    bv2 = _plain_bool(item.get(f_b))
                    if bv2 is not None:
                        row[f_b] = bv2
            src_v = _clean_ascii_token(item.get("source"), max_len=32).lower()
            if src_v in _LEDGER_ALLOWED_SOURCES:
                row["source"] = src_v
            if row:
                ms_clean.append(MappingProxyType(row))
        if ms_clean:
            out["milestones"] = tuple(ms_clean)
    return MappingProxyType(out) if out else None


def _format_progress_ledger_text(ledger: Optional[Mapping[str, Any]]) -> str:
    """Format a frozen sanitized `progress_ledger` into a compact structured prompt line for `deep_subgoal_next`."""
    if not isinstance(ledger, Mapping) or not ledger:
        return ""
    bits: List[str] = []
    if "turn" in ledger:
        bits.append(f"turn={ledger['turn']}")
    if "step" in ledger and "step_limit" in ledger:
        bits.append(f"step={ledger['step']}/{ledger['step_limit']}")
    elif "step" in ledger:
        bits.append(f"step={ledger['step']}")
    if "last_op" in ledger:
        bits.append(f"last_op={ledger['last_op']}")
    if "arms_holding" in ledger and isinstance(ledger["arms_holding"], Mapping):
        ah_s = ",".join(f"{k}={v}" for k, v in sorted(ledger["arms_holding"].items()))
        bits.append(f"arms_holding={{{ah_s}}}")
    elif "holding_state" in ledger:
        bits.append(f"holding={ledger['holding_state']}")
    if "reached" in ledger:
        bits.append(f"reached={ledger['reached']}")
    if "blocked" in ledger:
        bits.append(f"blocked={ledger['blocked']}")
    if "recent_perception_count" in ledger:
        bits.append(f"recent_perc={ledger['recent_perception_count']}")
    if "cag_source" in ledger:
        bits.append(f"source={ledger['cag_source']}")
    line = "[Progress Ledger] " + " ".join(bits) if bits else ""
    ms = ledger.get("milestones")
    if isinstance(ms, (list, tuple)) and ms:
        m_parts: List[str] = []
        for row in ms[-5:]:
            if not isinstance(row, Mapping):
                continue
            tok = f"t{row.get('turn', '?')}:{row.get('op', '?')}"
            if row.get("outcome"):
                tok += f"({row['outcome']})"
            elif row.get("blocked") is True:
                tok += "(blocked)"
            elif row.get("reached") is False:
                tok += "(unreached)"
            elif "holding" in row:
                tok += f"(hold={row['holding']})"
            m_parts.append(tok)
        if m_parts:
            line = (line + " | recent: " + " -> ".join(m_parts)) if line else ("recent: " + " -> ".join(m_parts))
    return line


def _is_finite_xyz(pt: Any) -> bool:
    if not isinstance(pt, (list, tuple)) or len(pt) < 3:
        return False
    try:
        return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in pt[:3])
    except (TypeError, ValueError):
        return False


def _ends_with_unresolved_tool_call(conv_wire: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if ANY assistant `tool_call` ID in `conv_wire` lacks a subsequent matching `role=="tool"` response."""
    if not conv_wire:
        return False
    pending_ids: Set[str] = set()
    for m in conv_wire:
        role = str(m.get("role") or "").strip().lower()
        if role == "assistant":
            tcs = m.get("tool_calls")
            if isinstance(tcs, (list, tuple)) and len(tcs) > 0:
                for tc in tcs:
                    if not isinstance(tc, Mapping):
                        return True
                    tc_id = str(tc.get("id") or "").strip()
                    if not tc_id:
                        return True
                    pending_ids.add(tc_id)
        elif role == "tool":
            tid = str(m.get("tool_call_id") or "").strip()
            if tid:
                pending_ids.discard(tid)
    return bool(pending_ids)


@dataclass(frozen=True)
class CAGConfig:
    enabled: bool = False
    concurrency: int = 4
    stagger_s: float = 0.35
    ttl_s: float = 8.0
    max_obs_age_s: float = 10.0
    max_tcp_drift_m: float = 0.12
    join_wait_s: float = 2.0
    replan_join_wait_s: float = 1.5
    macro_chunk: bool = True
    max_stale_consec: int = 1
    max_fresh_consec: int = 4
    min_prob: float = 0.68
    min_margin: float = 0.25
    live_fresh_min_prob: float = 0.78
    live_fresh_min_margin: float = 0.35
    non_nominal_min_prob: float = 0.92
    non_nominal_min_margin: float = 0.75
    tool_choice_mode: str = "auto"
    fast_nominal_model: str = ""
    fast_nominal_bases: Tuple[str, ...] = ()
    fast_nominal_api_key: str = ""
    s1_timeout_s: float = 5.0
    request_timeout_s: float = 20.0
    max_pool_size: int = 12
    image_max_side: int = 448
    image_quality: int = 85
    # CAG modular knobs (dead CAG_PRE_SELECT & CAG_FAST_REPLAN removed!)
    rolling_live_fresh: bool = False
    mid_preempt_enabled: bool = False
    phase_matrix_enabled: bool = False
    bg_max_tokens: int = 384
    recovery_s1_min_prob: float = 0.75
    recovery_s1_min_margin: float = 0.35
    adaptive_join_enabled: bool = False
    adaptive_join_max_s: float = 3.0
    # CAG Dual-Speed Async S2 + Multi-Candidate Gather
    dual_speed_enabled: bool = False
    deep_reasoning_effort: str = "low"
    deep_max_tokens: int = 640
    deep_subgoal_min_prob: float = 0.72
    deep_subgoal_min_margin: float = 0.25
    multi_gather_ms: int = 0
    # CAG Cross-Turn Deep Subgoal Survival
    deep_max_turn_age: int = 3
    deep_max_obs_age_s: float = 12.0
    deep_max_tcp_drift_m: float = 0.18
    # CAG Track B (spec, all default-OFF for strict backward compatibility):
    macro_chunk_libero: bool = False
    bg_effort_mix_enabled: bool = False
    bg_effort_low_max_tokens: int = 256
    bg_effort_med_max_tokens: int = 768
    mid_motion_dispatch_s: float = 0.0
    mid_motion_dispatch_frac: float = 0.45
    # CAG Track 7B (spec, all default-OFF for strict backward compatibility):
    unified_inmotion_bridge: bool = False
    phase_diverse_slots: bool = False
    # CAG / 8.6: Opt-in fail-closed planned release handoff + explicit single-arm topology marker (both default OFF)
    allow_planned_release_handoff: bool = False
    single_arm_topology: bool = False
    # CAG Track B: Opt-in Depth-2 `planned_end` speculative queue chaining (default OFF)
    depth2_chain_enabled: bool = False
    depth2_slots: int = 1
    depth2_max_ttl_s: float = 15.0
    depth2_max_drift_m: float = 0.10
    # CAG: Opt-in bounded Depth-2 post-validation promotion join wait & dedicated Depth-2 token cap (kw_only for strict positional compat; default OFF)
    depth2_promote_join_s: float = field(default=0.0, kw_only=True)
    depth2_max_tokens: int = field(default=0, kw_only=True)
    # CAG: Opt-in Depth-2 stale-cap exemption, visual-S1-verified post-carry release, and perc-streak CAG pause (kw_only; default OFF)
    depth2_exempt_stale_cap: bool = field(default=False, kw_only=True)
    depth2_max_consec: int = field(default=2, kw_only=True)
    allow_visual_release_verify: bool = field(default=False, kw_only=True)
    pause_on_perc_streak: bool = field(default=False, kw_only=True)
    pause_on_perc_streak_min: int = field(default=1, kw_only=True)
    # CAG / 8.7: Opt-in Watchdog-Guarded Safe Macro-Chunk V2 (appended at end for positional compat; default OFF)
    safe_macro_chunk_v2: bool = False
    safe_macro_chunk_tiebreak_margin: float = 0.0

    def __post_init__(self) -> None:
        # guard: Immutable NomGate floor for non-nominal contingencies
        raw_np = float(self.non_nominal_min_prob) if math.isfinite(float(self.non_nominal_min_prob)) else _NOMGATE_MIN_PROB_FLOOR
        raw_nm = float(self.non_nominal_min_margin) if math.isfinite(float(self.non_nominal_min_margin)) else _NOMGATE_MIN_MARGIN_FLOOR
        object.__setattr__(self, "non_nominal_min_prob", max(_NOMGATE_MIN_PROB_FLOOR, min(1.0, raw_np)))
        object.__setattr__(self, "non_nominal_min_margin", max(_NOMGATE_MIN_MARGIN_FLOOR, min(1.0, raw_nm)))
        # CAG immutable safety floors for outcome-matched physical recovery & adaptive join cap
        raw_rp = float(self.recovery_s1_min_prob) if math.isfinite(float(self.recovery_s1_min_prob)) else 0.75
        raw_rm = float(self.recovery_s1_min_margin) if math.isfinite(float(self.recovery_s1_min_margin)) else 0.35
        object.__setattr__(self, "recovery_s1_min_prob", max(_RECOVERY_S1_MIN_PROB_FLOOR, min(1.0, raw_rp)))
        object.__setattr__(self, "recovery_s1_min_margin", max(_RECOVERY_S1_MIN_MARGIN_FLOOR, min(1.0, raw_rm)))
        raw_aj = float(self.adaptive_join_max_s) if math.isfinite(float(self.adaptive_join_max_s)) else 3.0
        object.__setattr__(self, "adaptive_join_max_s", max(0.2, min(8.0, raw_aj)))
        raw_bg = int(self.bg_max_tokens) if isinstance(self.bg_max_tokens, (int, np.integer)) and not isinstance(self.bg_max_tokens, bool) else 384
        object.__setattr__(self, "bg_max_tokens", max(64, min(1024, raw_bg)))
        # CAG Dual-Speed immutable safety floors & bounds
        raw_dp = float(self.deep_subgoal_min_prob) if math.isfinite(float(self.deep_subgoal_min_prob)) else 0.72
        raw_dm = float(self.deep_subgoal_min_margin) if math.isfinite(float(self.deep_subgoal_min_margin)) else 0.25
        object.__setattr__(self, "deep_subgoal_min_prob", max(_DEEP_SUBGOAL_MIN_PROB_FLOOR, min(1.0, raw_dp)))
        object.__setattr__(self, "deep_subgoal_min_margin", max(_DEEP_SUBGOAL_MIN_MARGIN_FLOOR, min(1.0, raw_dm)))
        raw_eff = str(self.deep_reasoning_effort or "low").strip().lower()
        object.__setattr__(self, "deep_reasoning_effort", raw_eff if raw_eff in _ALLOWED_DEEP_EFFORTS else "low")
        raw_dmax = int(self.deep_max_tokens) if isinstance(self.deep_max_tokens, (int, np.integer)) and not isinstance(self.deep_max_tokens, bool) else 640
        object.__setattr__(self, "deep_max_tokens", max(128, min(2048, raw_dmax)))
        raw_mg_v = self.multi_gather_ms
        if isinstance(raw_mg_v, (int, float, np.integer, np.floating)) and not isinstance(raw_mg_v, bool) and math.isfinite(float(raw_mg_v)):
            raw_mg = int(round(float(raw_mg_v)))
        else:
            raw_mg = 0
        object.__setattr__(self, "multi_gather_ms", max(0, min(1500, raw_mg)))
        raw_dta = (
            int(self.deep_max_turn_age)
            if isinstance(self.deep_max_turn_age, (int, np.integer)) and not isinstance(self.deep_max_turn_age, bool)
            else 3
        )
        object.__setattr__(self, "deep_max_turn_age", max(0, min(8, raw_dta)))
        raw_doa_v = self.deep_max_obs_age_s
        raw_doa = (
            float(raw_doa_v)
            if isinstance(raw_doa_v, (int, float, np.integer, np.floating))
            and not isinstance(raw_doa_v, bool)
            and math.isfinite(float(raw_doa_v))
            else 12.0
        )
        object.__setattr__(self, "deep_max_obs_age_s", max(1.0, min(30.0, raw_doa)))
        raw_dtd_v = self.deep_max_tcp_drift_m
        raw_dtd = (
            float(raw_dtd_v)
            if isinstance(raw_dtd_v, (int, float, np.integer, np.floating))
            and not isinstance(raw_dtd_v, bool)
            and math.isfinite(float(raw_dtd_v))
            else 0.18
        )
        object.__setattr__(self, "deep_max_tcp_drift_m", max(0.02, min(0.50, raw_dtd)))
        # CAG Track B strict validation (reject bool/NaN/inf, clamp safe domains)
        object.__setattr__(self, "macro_chunk_libero", bool(self.macro_chunk_libero))
        v2_on = bool(self.safe_macro_chunk_v2)
        object.__setattr__(self, "safe_macro_chunk_v2", v2_on)
        raw_tb = self.safe_macro_chunk_tiebreak_margin
        tb_f = 0.08 if v2_on else 0.0
        if not isinstance(raw_tb, bool) and isinstance(raw_tb, (int, float)):
            try:
                tb_cand = float(raw_tb)
            except (TypeError, ValueError, OverflowError):
                tb_cand = float("nan")
            if math.isfinite(tb_cand):
                tb_f = min(0.25, max(0.0, tb_cand))
        object.__setattr__(self, "safe_macro_chunk_tiebreak_margin", tb_f if v2_on else 0.0)
        object.__setattr__(self, "bg_effort_mix_enabled", bool(self.bg_effort_mix_enabled))
        raw_low_tok = self.bg_effort_low_max_tokens
        low_tok = (
            int(raw_low_tok)
            if isinstance(raw_low_tok, (int, np.integer)) and not isinstance(raw_low_tok, bool)
            else 256
        )
        object.__setattr__(self, "bg_effort_low_max_tokens", max(64, min(512, low_tok)))
        raw_med_tok = self.bg_effort_med_max_tokens
        med_tok = (
            int(raw_med_tok)
            if isinstance(raw_med_tok, (int, np.integer)) and not isinstance(raw_med_tok, bool)
            else 768
        )
        object.__setattr__(self, "bg_effort_med_max_tokens", max(128, min(2048, med_tok)))
        raw_mmd = self.mid_motion_dispatch_s
        mmd = (
            float(raw_mmd)
            if isinstance(raw_mmd, (int, float, np.integer, np.floating))
            and not isinstance(raw_mmd, bool)
            and math.isfinite(float(raw_mmd))
            else 0.0
        )
        object.__setattr__(self, "mid_motion_dispatch_s", max(0.0, min(10.0, mmd)))
        raw_mmf = self.mid_motion_dispatch_frac
        mmf = (
            float(raw_mmf)
            if isinstance(raw_mmf, (int, float, np.integer, np.floating))
            and not isinstance(raw_mmf, bool)
            and math.isfinite(float(raw_mmf))
            else 0.45
        )
        object.__setattr__(self, "mid_motion_dispatch_frac", max(0.15, min(0.85, mmf)))
        object.__setattr__(
            self,
            "unified_inmotion_bridge",
            self.unified_inmotion_bridge if type(self.unified_inmotion_bridge) is bool else False,
        )
        object.__setattr__(
            self,
            "phase_diverse_slots",
            self.phase_diverse_slots if type(self.phase_diverse_slots) is bool else False,
        )
        object.__setattr__(
            self,
            "allow_planned_release_handoff",
            self.allow_planned_release_handoff if type(self.allow_planned_release_handoff) is bool else False,
        )
        object.__setattr__(
            self,
            "single_arm_topology",
            self.single_arm_topology if type(self.single_arm_topology) is bool else False,
        )
        # CAG Track B strict fail-closed domain validation BEFORE clamping (safety guard)!
        d2_en = self.depth2_chain_enabled if type(self.depth2_chain_enabled) is bool else False
        raw_d2s = self.depth2_slots
        d2s_is_int = isinstance(raw_d2s, (int, np.integer)) and not isinstance(raw_d2s, bool)
        d2s_val = int(raw_d2s) if d2s_is_int else 1
        d2t_opt = _strict_finite_float(self.depth2_max_ttl_s)
        d2d_opt = _strict_finite_float(self.depth2_max_drift_m)
        d2_domain_ok = (
            d2s_is_int
            and (1 <= d2s_val <= 2)
            and d2t_opt is not None
            and (3.0 <= d2t_opt <= 30.0)
            and d2d_opt is not None
            and (0.02 <= d2d_opt <= 0.25)
        )
        if not d2_domain_ok:
            d2_en = False
        object.__setattr__(self, "depth2_chain_enabled", d2_en)
        object.__setattr__(self, "depth2_slots", max(1, min(2, d2s_val)))
        d2t = d2t_opt if d2t_opt is not None else 15.0
        object.__setattr__(self, "depth2_max_ttl_s", max(3.0, min(30.0, d2t)))
        d2d = d2d_opt if d2d_opt is not None else 0.10
        object.__setattr__(self, "depth2_max_drift_m", max(0.02, min(0.25, d2d)))
        # CAG: Clamp `depth2_promote_join_s` in [0.0, 4.0] and `depth2_max_tokens` (0 = inherit bg_max_tokens, else [64, 1024])
        d2pj_opt = _strict_finite_float(self.depth2_promote_join_s)
        object.__setattr__(self, "depth2_promote_join_s", max(0.0, min(4.0, d2pj_opt)) if d2pj_opt is not None else 0.0)
        raw_d2mt = self.depth2_max_tokens
        d2mt_is_int = isinstance(raw_d2mt, (int, np.integer)) and not isinstance(raw_d2mt, bool)
        d2mt_val = int(raw_d2mt) if d2mt_is_int else 0
        object.__setattr__(self, "depth2_max_tokens", 0 if d2mt_val <= 0 else max(64, min(1024, d2mt_val)))
        object.__setattr__(self, "depth2_exempt_stale_cap", bool(self.depth2_exempt_stale_cap))
        raw_d2mc = self.depth2_max_consec
        d2mc_i = int(raw_d2mc) if isinstance(raw_d2mc, (int, np.integer)) and not isinstance(raw_d2mc, bool) else 2
        object.__setattr__(self, "depth2_max_consec", max(1, min(8, d2mc_i)))
        object.__setattr__(self, "allow_visual_release_verify", bool(self.allow_visual_release_verify))
        object.__setattr__(self, "pause_on_perc_streak", bool(self.pause_on_perc_streak))
        raw_ppm = self.pause_on_perc_streak_min
        ppm_i = int(raw_ppm) if isinstance(raw_ppm, (int, np.integer)) and not isinstance(raw_ppm, bool) else 1
        object.__setattr__(self, "pause_on_perc_streak_min", max(1, min(10, ppm_i)))

    @classmethod
    def from_env(cls) -> "CAGConfig":
        raw_bases = os.environ.get("CAG_FAST_NOMINAL_BASES", "").strip()
        fn_bases = tuple(u.strip() for u in raw_bases.split(",") if u.strip())
        raw_tc = os.environ.get("CAG_TOOL_CHOICE", "auto").strip().lower()
        tc_mode = raw_tc if raw_tc in ("auto", "required", "function") else "auto"
        dual_speed = _env_bool("CAG_DUAL_SPEED", False)
        phase_matrix = _env_bool("CAG_PHASE_MATRIX", False)
        raw_slots_env = os.environ.get("CAG_SLOTS", "").strip()
        if dual_speed or phase_matrix:
            conc = _env_int("CAG_SLOTS", 3, 3, 6) if raw_slots_env else _env_int("CAG_CONCURRENCY", 3, 1, 8)
            bg_max_tok_default = 192
        else:
            # guard: Explicit CAG_SLOTS domain is strictly 4..6 in legacy mode
            conc = _env_int("CAG_SLOTS", 4, 4, 6) if raw_slots_env else _env_int("CAG_CONCURRENCY", 4, 1, 8)
            bg_max_tok_default = 384
        raw_hb_env = os.environ.get("CAG_HEARTBEAT_S", "").strip()
        stagger = _env_float("CAG_HEARTBEAT_S", 0.35, 0.05, 10.0) if raw_hb_env else _env_float("CAG_STAGGER_S", 0.35, 0.05, 10.0)
        rolling_default = bool((not dual_speed) and (not phase_matrix) and raw_slots_env and conc >= 5)
        lf_prob_def = 0.85 if dual_speed else 0.78
        lf_marg_def = 0.45 if dual_speed else 0.35
        mg_def = 250 if dual_speed else 0
        raw_eff = os.environ.get("CAG_DEEP_REASONING_EFFORT", "low").strip().lower()
        # CAG safety guard & safety guard: Distinguish absent (`None`) from present-but-blank (`""`) env vars fail-closed!
        raw_d2_slots_raw = os.environ.get("CAG_DEPTH2_SLOTS")
        if raw_d2_slots_raw is None:
            d2_slots_env: Any = 1
        elif not raw_d2_slots_raw.strip():
            d2_slots_env = -1
        else:
            try:
                d2_slots_env = int(raw_d2_slots_raw.strip())
            except Exception:
                d2_slots_env = -1
        raw_d2_ttl_raw = os.environ.get("CAG_DEPTH2_MAX_TTL_S")
        if raw_d2_ttl_raw is None:
            d2_ttl_env: Any = 15.0
        elif not raw_d2_ttl_raw.strip():
            d2_ttl_env = float("nan")
        else:
            try:
                d2_ttl_env = float(raw_d2_ttl_raw.strip())
            except Exception:
                d2_ttl_env = float("nan")
        raw_d2_drift_raw = os.environ.get("CAG_DEPTH2_MAX_DRIFT_M")
        if raw_d2_drift_raw is None:
            d2_drift_env: Any = 0.10
        elif not raw_d2_drift_raw.strip():
            d2_drift_env = float("nan")
        else:
            try:
                d2_drift_env = float(raw_d2_drift_raw.strip())
            except Exception:
                d2_drift_env = float("nan")
        return cls(
            enabled=_env_bool("RTC_CAG_ENABLED", False),
            concurrency=conc,
            stagger_s=stagger,
            ttl_s=_env_float("CAG_TTL_S", 8.0, 0.5, 60.0),
            max_obs_age_s=_env_float("CAG_MAX_OBS_AGE_S", 10.0, 0.5, 60.0),
            max_tcp_drift_m=_env_float("CAG_MAX_TCP_DRIFT_M", 0.12, 0.01, 1.0),
            join_wait_s=_env_float("CAG_JOIN_WAIT_S", 2.0, 0.0, 15.0),
            replan_join_wait_s=_env_float("CAG_REPLAN_JOIN_WAIT_S", 1.5, 0.0, 10.0),
            macro_chunk=_env_bool("CAG_MACRO_CHUNK", True),
            max_stale_consec=_env_int("CAG_MAX_STALE_CONSEC", 1, 0, 10),
            max_fresh_consec=_env_int("CAG_MAX_FRESH_CONSEC", 4, 0, 20),
            min_prob=_env_float("CAG_MIN_PROB", 0.68, 0.0, 1.0),
            min_margin=_env_float("CAG_MIN_MARGIN", 0.25, 0.0, 1.0),
            live_fresh_min_prob=_env_float("CAG_LIVE_FRESH_MIN_PROB", lf_prob_def, 0.0, 1.0),
            live_fresh_min_margin=_env_float("CAG_LIVE_FRESH_MIN_MARGIN", lf_marg_def, 0.0, 1.0),
            non_nominal_min_prob=_env_float("CAG_NON_NOMINAL_MIN_PROB", 0.92, _NOMGATE_MIN_PROB_FLOOR, 1.0),
            non_nominal_min_margin=_env_float("CAG_NON_NOMINAL_MIN_MARGIN", 0.75, _NOMGATE_MIN_MARGIN_FLOOR, 1.0),
            tool_choice_mode=tc_mode,
            fast_nominal_model=os.environ.get("CAG_FAST_NOMINAL_MODEL", "").strip(),
            fast_nominal_bases=fn_bases,
            fast_nominal_api_key=os.environ.get("CAG_FAST_NOMINAL_API_KEY", "").strip(),
            s1_timeout_s=_env_float("CAG_S1_TIMEOUT_S", 5.0, 0.2, 30.0),
            request_timeout_s=_env_float("CAG_REQUEST_TIMEOUT_S", 20.0, 1.0, 120.0),
            max_pool_size=_env_int("CAG_MAX_POOL_SIZE", 12, 2, 64),
            rolling_live_fresh=_env_bool("CAG_ROLLING_LIVE_FRESH", rolling_default),
            mid_preempt_enabled=_env_bool("CAG_MID_PREEMPT", False),
            phase_matrix_enabled=phase_matrix,
            bg_max_tokens=_env_int("CAG_BG_MAX_TOKENS", bg_max_tok_default, 64, 1024),
            recovery_s1_min_prob=_env_float("CAG_RECOVERY_S1_MIN_CONF", 0.75, _RECOVERY_S1_MIN_PROB_FLOOR, 1.0),
            recovery_s1_min_margin=_env_float("CAG_RECOVERY_S1_MIN_MARGIN", 0.35, _RECOVERY_S1_MIN_MARGIN_FLOOR, 1.0),
            adaptive_join_enabled=_env_bool("CAG_ADAPTIVE_JOIN", dual_speed),
            adaptive_join_max_s=_env_float("CAG_ADAPTIVE_JOIN_MAX_S", 3.0, 0.2, 8.0),
            dual_speed_enabled=dual_speed,
            deep_reasoning_effort=(raw_eff if raw_eff in _ALLOWED_DEEP_EFFORTS else "low"),
            deep_max_tokens=_env_int("CAG_DEEP_MAX_TOKENS", 640, 128, 2048),
            deep_subgoal_min_prob=_env_float("CAG_DEEP_SUBGOAL_MIN_CONF", 0.72, _DEEP_SUBGOAL_MIN_PROB_FLOOR, 1.0),
            deep_subgoal_min_margin=_env_float("CAG_DEEP_SUBGOAL_MIN_MARGIN", 0.25, _DEEP_SUBGOAL_MIN_MARGIN_FLOOR, 1.0),
            multi_gather_ms=_env_int("CAG_MULTI_GATHER_MS", mg_def, 0, 1500),
            deep_max_turn_age=_env_int("CAG_DEEP_MAX_TURN_AGE", 3 if dual_speed else 0, 0, 8),
            deep_max_obs_age_s=_env_float("CAG_DEEP_MAX_OBS_AGE_S", 12.0, 1.0, 30.0),
            deep_max_tcp_drift_m=_env_float("CAG_DEEP_MAX_TCP_DRIFT_M", 0.18, 0.02, 0.50),
            macro_chunk_libero=_env_bool("CAG_MACRO_CHUNK_LIBERO", False),
            safe_macro_chunk_v2=_env_bool("RTC_SAFE_MACRO_CHUNK_V2", False),
            safe_macro_chunk_tiebreak_margin=_env_float(
                "RTC_SAFE_MACRO_CHUNK_TIEBREAK_MARGIN",
                0.08 if _env_bool("RTC_SAFE_MACRO_CHUNK_V2", False) else 0.0,
                0.0,
                0.25,
            ),
            bg_effort_mix_enabled=_env_bool("CAG_BG_EFFORT_MIX", False),
            bg_effort_low_max_tokens=_env_int("CAG_BG_EFFORT_LOW_MAX_TOKENS", 256, 64, 512),
            bg_effort_med_max_tokens=_env_int("CAG_BG_EFFORT_MED_MAX_TOKENS", 768, 128, 2048),
            mid_motion_dispatch_s=_env_float("CAG_MID_MOTION_DISPATCH_S", 0.0, 0.0, 10.0),
            mid_motion_dispatch_frac=_env_float("CAG_MID_MOTION_DISPATCH_FRAC", 0.45, 0.15, 0.85),
            unified_inmotion_bridge=_env_bool("CAG_UNIFIED_INMOTION_BRIDGE", False),
            phase_diverse_slots=_env_bool("CAG_PHASE_DIVERSE_SLOTS", False),
            allow_planned_release_handoff=_env_bool("CAG_ALLOW_PLANNED_RELEASE_HANDOFF", False),
            single_arm_topology=_env_bool("CAG_SINGLE_ARM_TOPOLOGY", False),
            depth2_chain_enabled=_env_bool("CAG_DEPTH2_CHAIN", False),
            depth2_slots=d2_slots_env,
            depth2_max_ttl_s=d2_ttl_env,
            depth2_max_drift_m=d2_drift_env,
            depth2_promote_join_s=_env_float("CAG_DEPTH2_PROMOTE_JOIN_S", 0.0, 0.0, 4.0),
            depth2_max_tokens=_env_int("CAG_DEPTH2_MAX_TOKENS", 0, 0, 1024),
            depth2_exempt_stale_cap=_env_bool("CAG_DEPTH2_EXEMPT_STALE_CAP", False),
            depth2_max_consec=_env_int("CAG_DEPTH2_MAX_CONSEC", 2, 1, 8),
            allow_visual_release_verify=_env_bool("CAG_ALLOW_VISUAL_RELEASE_VERIFY", False),
            pause_on_perc_streak=_env_bool("CAG_PAUSE_ON_PERC_STREAK", False),
            pause_on_perc_streak_min=_env_int(
                "CAG_PAUSE_ON_PERC_STREAK_MIN",
                _env_int("BOK_PERC_FAST_TRACK_MIN_STREAK", 1, 1, 10),
                1,
                10,
            ),
        )




def _detach_opt_xyz(raw: Any) -> Tuple[Optional[Tuple[float, float, float]], bool]:
    if raw is None:
        return None, False
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        try:
            pt = (_plain_float(raw[0]), _plain_float(raw[1]), _plain_float(raw[2]))
            if all(math.isfinite(v) for v in pt):
                return pt, False
        except (TypeError, ValueError, OverflowError):
            pass
    return None, True


def _detach_arms_tcp(raw: Any) -> Tuple[Optional[Dict[str, Tuple[float, float, float]]], bool]:
    if raw is None:
        return None, False
    if not isinstance(raw, Mapping):
        return None, True
    out: Dict[str, Tuple[float, float, float]] = {}
    for ak, av in raw.items():
        pt, bad = _detach_opt_xyz(av)
        if bad or pt is None:
            return None, True
        out[_plain_str(ak)] = pt
    return (out if out else None), False


def _detach_arms_holding_opt(raw: Any) -> Tuple[Optional[Dict[str, Optional[bool]]], bool]:
    if raw is None:
        return None, False
    if not isinstance(raw, Mapping):
        return None, True
    out: Dict[str, Optional[bool]] = {}
    for ak, av in raw.items():
        if av is None:
            out[_plain_str(ak)] = None
        else:
            bv = _plain_bool(av)
            if bv is None:
                return None, True
            out[_plain_str(ak)] = bv
    return (out if out else None), False




@dataclass(frozen=True)
class _DetachedPostState:
    obs_epoch: Optional[int] = None
    holding: Optional[bool] = None
    arms_holding: Optional[Dict[str, bool]] = None
    tcp: Optional[Tuple[float, float, float]] = None
    tcp_invalid: bool = False
    arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
    arms_tcp_invalid: bool = False


def _detach_post_state_info(post_state_info: Optional[Mapping[str, Any]]) -> _DetachedPostState:
    """Normalize caller `post_state_info` into exact built-in primitives BEFORE acquiring any lock."""
    if post_state_info is None:
        return _DetachedPostState()
    post_ep: Optional[int] = None
    post_hold: Optional[bool] = None
    post_arms_hold: Optional[Dict[str, bool]] = None
    post_tcp: Optional[Tuple[float, float, float]] = None
    post_tcp_invalid = False
    post_arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
    post_arms_tcp_invalid = False
    raw_ep = post_state_info.get("obs_epoch")
    if type(raw_ep) is int:
        post_ep = raw_ep
    raw_hold = post_state_info.get("holding")
    norm_hold = _plain_bool(raw_hold)
    if norm_hold is not None:
        post_hold = norm_hold
    raw_arms_h = post_state_info.get("arms_holding")
    if isinstance(raw_arms_h, Mapping):
        parsed_ah: Dict[str, bool] = {}
        for ak, av in raw_arms_h.items():
            norm_av = _plain_bool(av)
            if norm_av is not None:
                parsed_ah[_plain_str(ak)] = norm_av
        if parsed_ah:
            post_arms_hold = parsed_ah
    raw_tcp = post_state_info.get("tcp_xyz")
    if raw_tcp is not None:
        if isinstance(raw_tcp, (list, tuple)) and len(raw_tcp) >= 3:
            try:
                post_tcp = (_plain_float(raw_tcp[0]), _plain_float(raw_tcp[1]), _plain_float(raw_tcp[2]))
            except (TypeError, ValueError, OverflowError):
                post_tcp_invalid = True
        else:
            post_tcp_invalid = True
    raw_arms_tcp = post_state_info.get("arms_tcp")
    if raw_arms_tcp is not None:
        if isinstance(raw_arms_tcp, Mapping):
            parsed_at: Dict[str, Tuple[float, float, float]] = {}
            for ak, av in raw_arms_tcp.items():
                if isinstance(av, (list, tuple)) and len(av) >= 3:
                    try:
                        parsed_at[_plain_str(ak)] = (
                            _plain_float(av[0]),
                            _plain_float(av[1]),
                            _plain_float(av[2]),
                        )
                    except (TypeError, ValueError, OverflowError):
                        post_arms_tcp_invalid = True
                        break
                else:
                    post_arms_tcp_invalid = True
                    break
            if not post_arms_tcp_invalid and parsed_at:
                post_arms_tcp = parsed_at
        else:
            post_arms_tcp_invalid = True
    return _DetachedPostState(
        obs_epoch=post_ep,
        holding=post_hold,
        arms_holding=post_arms_hold,
        tcp=post_tcp,
        tcp_invalid=post_tcp_invalid,
        arms_tcp=post_arms_tcp,
        arms_tcp_invalid=post_arms_tcp_invalid,
    )


def _merge_authoritative_snap_state(
    snap: "LiveObsSnapshot",
    post: _DetachedPostState,
) -> Optional[
    Tuple[
        Optional[bool],
        Optional[Dict[str, Optional[bool]]],
        Optional[Tuple[float, float, float]],
        Optional[Dict[str, Tuple[float, float, float]]],
        Optional[Tuple[float, float, float]],
        Optional[Dict[str, Tuple[float, float, float]]],
    ]
]:
    """Merge detached version-matched `post_state_info` onto authoritative `snap`; return None on fail-closed conflict."""
    eff_hold = snap.holding
    eff_arms_hold = snap.arms_holding
    eff_tcp = snap.tcp_xyz
    eff_arms_tcp = snap.arms_tcp
    post_tcp_extra: Optional[Tuple[float, float, float]] = None
    post_arms_tcp_extra: Optional[Dict[str, Tuple[float, float, float]]] = None
    if post.obs_epoch is not None and post.obs_epoch == snap.obs_epoch:
        if post.tcp_invalid or post.arms_tcp_invalid:
            return None
        if post.holding is not None:
            if eff_hold is not None and eff_hold != post.holding:
                return None
            if eff_hold is None:
                eff_hold = post.holding
        if post.arms_holding is not None:
            merged_arms: Dict[str, Optional[bool]] = dict(eff_arms_hold) if eff_arms_hold else {}
            for ak, pv in post.arms_holding.items():
                sv = merged_arms.get(ak)
                if type(sv) is bool and sv != pv:
                    return None
                if sv is None:
                    merged_arms[ak] = pv
            if merged_arms:
                eff_arms_hold = merged_arms
        if post.arms_tcp is not None:
            if eff_arms_tcp is None:
                eff_arms_tcp = post.arms_tcp
            else:
                post_arms_tcp_extra = post.arms_tcp
        if post.tcp is not None:
            if eff_tcp is None:
                eff_tcp = post.tcp
            else:
                post_tcp_extra = post.tcp
    return eff_hold, eff_arms_hold, eff_tcp, eff_arms_tcp, post_tcp_extra, post_arms_tcp_extra




@dataclass(frozen=True)
class LiveObsSnapshot:
    obs_epoch: int = 0
    hard_epoch: int = 0
    turn_seq: int = 0
    motion_seq: int = 0
    committed_seq: int = 0
    obs_ts: float = 0.0
    rgb_ts: float = 0.0
    primary_rgb_ts: float = 0.0
    wrist_rgb_ts: float = 0.0
    left_wrist_rgb_ts: float = 0.0
    primary_rgb: Any = None
    wrist_rgb: Any = None
    left_wrist_rgb: Any = None
    projectors: Optional[Dict[str, Any]] = None
    tcp_xyz: Optional[Tuple[float, float, float]] = None
    arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
    holding: Optional[bool] = None
    arms_holding: Optional[Dict[str, Optional[bool]]] = None
    active_summary: str = ""
    active_code: str = ""
    active_actions: Tuple[Dict[str, Any], ...] = ()
    conv_wire: Tuple[Dict[str, Any], ...] = ()
    tools: Tuple[Dict[str, Any], ...] = ()
    task_description: str = ""
    is_in_motion: bool = False
    progress_ledger: Optional[Mapping[str, Any]] = None
    # CAG BUG-1: Authoritative post-motion outcome fields synchronized atomically by `record_motion_outcome`
    # and strictly cleared on new motion start / committed turn / hard or soft invalidation.
    last_motion_reached: Optional[bool] = None
    last_motion_blocked: Optional[bool] = None
    last_motion_outcome_seq: int = 0
    # CAG: Authoritative immediately-preceding committed clean >=5cm carry state.
    prev_carry_clean_scalar: bool = False
    prev_carry_clean_arms: FrozenSet[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        # guard: Always sanitize & freeze `progress_ledger` on direct LiveObsSnapshot construction!
        object.__setattr__(self, "progress_ledger", _sanitize_progress_ledger(self.progress_ledger))
        object.__setattr__(
            self,
            "last_motion_reached",
            self.last_motion_reached if type(self.last_motion_reached) is bool else None,
        )
        object.__setattr__(self, "prev_carry_clean_scalar", bool(self.prev_carry_clean_scalar is True))
        raw_pca = self.prev_carry_clean_arms
        if isinstance(raw_pca, (set, frozenset, tuple, list)):
            clean_pca = frozenset(a for a in raw_pca if type(a) is str and a in ("left", "right"))
        else:
            clean_pca = frozenset()
        object.__setattr__(self, "prev_carry_clean_arms", clean_pca)
        object.__setattr__(
            self,
            "last_motion_blocked",
            self.last_motion_blocked if type(self.last_motion_blocked) is bool else None,
        )
        raw_seq = self.last_motion_outcome_seq
        norm_seq = int(raw_seq) if (isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 0) else 0
        object.__setattr__(self, "last_motion_outcome_seq", norm_seq)


@dataclass
class CAGCandidate:
    req_id: str
    slot_id: int
    model: str
    endpoint: str
    branch_type: str
    scenario_label: str
    obs_epoch: int
    hard_epoch: int
    motion_seq: int
    turn_seq: int
    spawn_ts: float
    first_tok_ts: Optional[float]
    done_ts: float
    obs_ts: float
    expected_tcp: Optional[Tuple[float, float, float]]
    tcp_at_spawn: Optional[Tuple[float, float, float]]
    holding_at_spawn: Optional[bool]
    arms_holding_at_spawn: Optional[Dict[str, Optional[bool]]]
    trigger: str
    code: str
    reply: Reply
    kind: str
    actions: List[Dict[str, Any]] = field(default_factory=list)
    rgb_ts: float = 0.0
    used_synthetic_no_rgb: bool = False
    arms_tcp_at_spawn: Optional[Dict[str, Tuple[float, float, float]]] = None
    active_target_tcp: Optional[Tuple[float, float, float]] = None
    active_arms_target_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
    expected_holding: Optional[bool] = None
    expected_arms_holding: Optional[Dict[str, bool]] = None
    ik_verified: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    effort_tier: str = ""
    mid_motion_dispatched: bool = False
    parent_req_id: str = ""
    requires_visual_release_verify: bool = False
    has_relative_goto: bool = field(default=False, init=False)
    relative_goto_arms: Tuple[str, ...] = field(default=(), init=False)
    _rel_meta_locked: bool = field(default=False, init=False, repr=False, compare=False)
    _payload_locked: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # guard: Derive authoritative frozen actions STRICTLY from executable `code` (ignore spoofed caller `actions`!)
        canon_acts = _canonical_actions_from_code(self.code)
        rel_arms = _derive_canonical_relative_goto_arms(self.code, self.reply)
        object.__setattr__(self, "actions", canon_acts)
        object.__setattr__(self, "relative_goto_arms", rel_arms)
        object.__setattr__(self, "has_relative_goto", bool(rel_arms))
        object.__setattr__(self, "_rel_meta_locked", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in (
            "actions",
            "has_relative_goto",
            "relative_goto_arms",
            "_rel_meta_locked",
        ) and getattr(self, "_rel_meta_locked", False):
            raise AttributeError(f"CAGCandidate.{name} is immutable after initialization")
        if name in ("req_id", "code", "reply", "_payload_locked") and getattr(self, "_payload_locked", False):
            raise AttributeError(f"CAGCandidate.{name} is immutable after pool admission")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in (
            "actions",
            "has_relative_goto",
            "relative_goto_arms",
            "_rel_meta_locked",
        ) and getattr(self, "_rel_meta_locked", False):
            raise AttributeError(f"CAGCandidate.{name} cannot be deleted")
        if name in ("req_id", "code", "reply", "_payload_locked") and getattr(self, "_payload_locked", False):
            raise AttributeError(f"CAGCandidate.{name} cannot be deleted after pool admission")
        object.__delattr__(self, name)

    @property
    def is_fresh(self) -> bool:
        return self.branch_type in _LIVE_FRESH_BRANCH_TYPES

    @property
    def allow_perception_relocalize(self) -> bool:
        return self.branch_type in _PERCEPTION_RELOCALIZE_BRANCHES

    @property
    def is_non_nominal_contingency(self) -> bool:
        return self.branch_type in ("contingency_misalign", "contingency_recovery") or (
            self.branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES
        )


@dataclass
class CAGSelectionResult:
    hit: bool = False
    chosen: Optional[CAGCandidate] = None
    decision: str = "empty"
    conf: float = 0.0
    margin: float = 0.0
    s1_latency_ms: float = 0.0
    wait_join_s: float = 0.0
    wall_saved_s: float = 0.0
    source: str = ""
    reusable_candidates: List[CAGCandidate] = field(default_factory=list)


class CAGTimelineLogger:
    """Thread-safe multi-lane timeline recorder emitting exact `spec` §4 `cag_timeline.jsonl` schema."""

    def __init__(self, ep_t0: Optional[float] = None) -> None:
        self._ep_t0 = float(ep_t0 if ep_t0 is not None else time.monotonic())
        self._lock = threading.RLock()
        self._records: List[Dict[str, Any]] = []
        self._last_motion_end_ts: Optional[float] = None
        self._last_motion_turn_seq: Optional[int] = None

    @property
    def ep_t0(self) -> float:
        return self._ep_t0

    def rel_t(self, mono_ts: Optional[float] = None) -> float:
        if mono_ts is None:
            ts = time.monotonic()
        else:
            try:
                ts = float(mono_ts)
            except (TypeError, ValueError, OverflowError):
                return 0.0
        if not math.isfinite(ts):
            return 0.0
        return round(max(0.0, ts - self._ep_t0), 4)

    def append(self, rec: Dict[str, Any]) -> None:
        now_m = time.monotonic()
        row = dict(rec)
        row.setdefault("t_rel_s", round(max(0.0, now_m - self._ep_t0), 4))
        row.setdefault("ts_unix", round(time.time(), 4))
        if "endpoint" in row and row["endpoint"]:
            row["endpoint"] = _sanitize_url(str(row["endpoint"]))
        if "status" in row and row["status"]:
            row["status"] = _sanitize_status_reason(str(row["status"]))
        if "reason" in row and row["reason"]:
            row["reason"] = _sanitize_status_reason(str(row["reason"]))
        with self._lock:
            self._records.append(row)

    def log_s2(
        self,
        *,
        event: str,
        req_id: str,
        slot_id: int,
        model: str,
        endpoint: str,
        branch_type: str,
        obs_epoch: int,
        hard_epoch: int,
        motion_seq: int,
        t_spawn: float,
        t_first_tok: Optional[float] = None,
        t_done: Optional[float] = None,
        status: str = "ok",
        prompt_tok: int = 0,
        comp_tok: int = 0,
        reas_tok: int = 0,
        has_trigger: bool = False,
    ) -> None:
        self.append(
            {
                "lane": "s2",
                "event": str(event),
                "req_id": str(req_id),
                "slot_id": int(slot_id),
                "model": str(model),
                "endpoint": _sanitize_url(endpoint),
                "branch_type": str(branch_type),
                "obs_epoch": int(obs_epoch),
                "hard_epoch": int(hard_epoch),
                "motion_seq": int(motion_seq),
                "t_spawn": self.rel_t(t_spawn),
                "t_first_tok": (self.rel_t(t_first_tok) if t_first_tok is not None else None),
                "t_done": (self.rel_t(t_done) if t_done is not None else None),
                "status": _sanitize_status_reason(status),
                "prompt_tok": int(prompt_tok),
                "comp_tok": int(comp_tok),
                "reas_tok": int(reas_tok),
                "has_trigger": bool(has_trigger),
            }
        )

    def log_s1(
        self,
        *,
        turn_seq: int,
        obs_epoch: int,
        t_start: float,
        t_end: float,
        backend: str,
        pool_size_raw: int,
        candidate_ids: Sequence[str],
        chosen_id: Optional[str],
        decision: str,
        conf: float,
        margin: float,
    ) -> None:
        self.append(
            {
                "lane": "s1",
                "event": "select",
                "turn_seq": int(turn_seq),
                "obs_epoch": int(obs_epoch),
                "t_start": self.rel_t(t_start),
                "t_end": self.rel_t(t_end),
                "latency_ms": round(max(0.0, (t_end - t_start) * 1000.0), 2),
                "backend": str(backend),
                "pool_size_raw": int(pool_size_raw),
                "candidate_ids": list(candidate_ids),
                "chosen_id": chosen_id,
                "decision": str(decision),
                "conf": round(float(conf), 4),
                "margin": round(float(margin), 4),
            }
        )

    def log_s0(
        self,
        *,
        event: str,
        cell_idx: int,
        turn_seq: int,
        motion_seq: int,
        op: str,
        t_start: float,
        t_end: float,
        steps: int,
        source: str,
        reached: Optional[bool] = None,
        blocked: Optional[bool] = None,
        holding_after: Optional[bool] = None,
    ) -> None:
        with self._lock:
            gap: Optional[float] = None
            if event == "motion" and self._last_motion_end_ts is not None:
                try:
                    raw_delta = float(t_start) - float(self._last_motion_end_ts)
                    if math.isfinite(raw_delta) and raw_delta >= 0.0:
                        gap = round(raw_delta, 4)
                except (TypeError, ValueError, OverflowError):
                    gap = None
            is_cross_turn: Optional[bool] = None
            if event == "motion":
                if self._last_motion_turn_seq is not None:
                    is_cross_turn = int(turn_seq) != self._last_motion_turn_seq
                self._last_motion_turn_seq = int(turn_seq)
                try:
                    t_end_f = float(t_end)
                    self._last_motion_end_ts = t_end_f if math.isfinite(t_end_f) else None
                except (TypeError, ValueError, OverflowError):
                    self._last_motion_end_ts = None
            try:
                raw_dur = float(t_end) - float(t_start)
                dur_s = round(max(0.0, raw_dur), 4) if math.isfinite(raw_dur) else 0.0
            except (TypeError, ValueError, OverflowError):
                dur_s = 0.0
            now_m = time.monotonic()
            self._records.append(
                {
                    "lane": "s0",
                    "event": str(event),
                    "cell_idx": int(cell_idx),
                    "turn_seq": int(turn_seq),
                    "motion_seq": int(motion_seq),
                    "op": str(op),
                    "t_start": self.rel_t(t_start),
                    "t_end": self.rel_t(t_end),
                    "dur_s": dur_s,
                    "gap_from_prev_s": gap,
                    "is_cross_turn": is_cross_turn,
                    "steps": int(steps),
                    "source": str(source),
                    "reached": reached,
                    "blocked": blocked,
                    "holding_after": holding_after,
                    "t_rel_s": round(max(0.0, now_m - self._ep_t0), 4),
                    "ts_unix": round(time.time(), 4),
                }
            )

    def records(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def continuity_metrics(self) -> Dict[str, Any]:
        """CAG guard: Honest cross-turn vs intra-turn fluidity, CAG handoff rate, and in-motion switch count."""
        with self._lock:
            recs = list(self._records)
        cross_gaps: List[float] = []
        intra_gaps: List[float] = []
        cross_transitions = 0
        cag_handoffs = 0
        in_motion_switches = 0
        prev_motion: Optional[Dict[str, Any]] = None
        for r in recs:
            if r.get("lane") != "s0":
                continue
            ev = str(r.get("event") or "")
            if ev == "in_motion_switch":
                in_motion_switches += 1
                continue
            if ev != "motion":
                continue
            if prev_motion is not None:
                cur_t = r.get("turn_seq")
                prev_t = prev_motion.get("turn_seq")
                is_ct = (
                    isinstance(cur_t, int)
                    and not isinstance(cur_t, bool)
                    and isinstance(prev_t, int)
                    and not isinstance(prev_t, bool)
                    and cur_t != prev_t
                )
                raw_gap = r.get("gap_from_prev_s")
                gap_val: Optional[float] = None
                if isinstance(raw_gap, (int, float)) and not isinstance(raw_gap, bool):
                    gv = float(raw_gap)
                    if math.isfinite(gv) and gv >= 0.0:
                        gap_val = gv
                if is_ct:
                    cross_transitions += 1
                    src_s = str(r.get("source") or "").strip().lower()
                    if src_s.startswith("cag_"):
                        cag_handoffs += 1
                    if gap_val is not None:
                        cross_gaps.append(gap_val)
                else:
                    if gap_val is not None:
                        intra_gaps.append(gap_val)
            prev_motion = r

        cross_gaps.sort()
        intra_gaps.sort()
        n_ct = len(cross_gaps)
        n_it = len(intra_gaps)
        ct_p50 = round(cross_gaps[n_ct // 2], 4) if n_ct > 0 else 0.0
        ct_p95 = round(cross_gaps[min(n_ct - 1, max(0, math.ceil(0.95 * n_ct) - 1))], 4) if n_ct > 0 else 0.0
        ct_lt_2s = round(sum(1 for g in cross_gaps if g < 2.0) / n_ct, 4) if n_ct > 0 else 0.0
        it_p50 = round(intra_gaps[n_it // 2], 4) if n_it > 0 else 0.0
        handoff_rate = round(cag_handoffs / cross_transitions, 4) if cross_transitions > 0 else 0.0
        return {
            "cross_turn_gap_p50": ct_p50,
            "cross_turn_gap_p95": ct_p95,
            "cross_turn_gap_lt_2s": ct_lt_2s,
            "cross_turn_gap_count": n_ct,
            "intra_turn_gap_p50": it_p50,
            "intra_turn_gap_count": n_it,
            "cag_handoff_rate": handoff_rate,
            "cag_handoff_count": cag_handoffs,
            "cross_turn_transition_count": cross_transitions,
            "in_motion_switch_count": in_motion_switches,
        }

    def write_jsonl(self, ep_dir: Path) -> Path:
        """Atomically write `cag_timeline.jsonl` via step-by-step POSIX `dir_fd` (`O_DIRECTORY|O_NOFOLLOW`) traversal + `O_EXCL` temp."""
        abs_dir = Path(ep_dir).absolute()
        if not abs_dir.is_absolute():
            raise RuntimeError(f"Expected absolute directory path: {abs_dir}")
        parts = [p for p in abs_dir.parts if p not in ("", "/")]
        open_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        root_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)

        dir_fd = os.open("/", root_flags)
        final_name = "cag_timeline.jsonl"
        tmp_name: Optional[str] = None
        try:
            for part in parts:
                if part in (".", ".."):
                    raise RuntimeError(f"Refusing relative traversal component in timeline path: {abs_dir}")
                try:
                    next_fd = os.open(part, open_flags, dir_fd=dir_fd)
                except FileNotFoundError:
                    try:
                        os.mkdir(part, 0o755, dir_fd=dir_fd)
                    except FileExistsError:
                        pass
                    try:
                        next_fd = os.open(part, open_flags, dir_fd=dir_fd)
                    except OSError as exc:
                        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                            raise RuntimeError(f"Refusing symlink/non-dir component in timeline path: {abs_dir}") from exc
                        raise
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise RuntimeError(f"Refusing symlink/non-dir component in timeline path: {abs_dir}") from exc
                    raise
                os.close(dir_fd)
                dir_fd = next_fd

            dir_st = os.fstat(dir_fd)
            if not stat.S_ISDIR(dir_st.st_mode):
                raise RuntimeError(f"Invalid CAG timeline directory fd: {abs_dir}")

            def _check_target_safe() -> None:
                try:
                    t_st = os.lstat(final_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    return
                if stat.S_ISLNK(t_st.st_mode) or not stat.S_ISREG(t_st.st_mode) or t_st.st_nlink > 1:
                    raise RuntimeError(
                        f"Refusing to overwrite symlink/hardlink/non-regular timeline target: {abs_dir / final_name}"
                    )

            _check_target_safe()
            recs = self.records()
            cand_tmp = f".cag_timeline.{secrets.token_hex(12)}.tmp"
            tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            tmp_fd = os.open(cand_tmp, tmp_flags, 0o600, dir_fd=dir_fd)
            tmp_name = cand_tmp
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            _check_target_safe()
            os.replace(tmp_name, final_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            tmp_name = None
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
            os.close(dir_fd)
        return abs_dir / final_name


@dataclass(frozen=True)
class _PoolEntry:
    """guard: Private immutable pool record materialized with exact built-in primitives & frozen reply template
    BEFORE lock in `CandidatePool.admit` — ZERO mutable `CAGCandidate` or `Reply` retained in pool!"""
    admission_seq: int
    req_id: str
    slot_id: int
    model: str
    endpoint: str
    branch_type: str
    scenario_label: str
    obs_epoch: int
    hard_epoch: int
    motion_seq: int
    turn_seq: int
    spawn_ts: float
    first_tok_ts: Optional[float]
    done_ts: float
    obs_ts: float
    rgb_ts: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    trigger: str
    has_trigger: bool
    code: str
    canonical_actions: Tuple[Any, ...]
    reply_tpl: _FrozenReplyTemplate
    expected_tcp: Optional[Tuple[float, float, float]]
    is_fresh: bool
    used_synthetic_no_rgb: bool
    has_relative_goto: bool
    relative_goto_arms: Tuple[str, ...]
    holding_at_spawn: Optional[bool]
    arms_holding_at_spawn: Optional[Dict[str, Optional[bool]]]
    expected_holding: Optional[bool]
    expected_arms_holding: Optional[Dict[str, bool]]
    tcp_at_spawn: Optional[Tuple[float, float, float]]
    arms_tcp_at_spawn: Optional[Dict[str, Tuple[float, float, float]]]
    active_target_tcp: Optional[Tuple[float, float, float]]
    active_arms_target_tcp: Optional[Dict[str, Tuple[float, float, float]]]
    tcp_invalid: bool
    kind: str = "action"
    effort_tier: str = ""
    mid_motion_dispatched: bool = False
    depth2_promoted: bool = False
    parent_req_id: str = ""


CandidateEntry = _PoolEntry


def _materialize_candidate(entry: _PoolEntry, *, ik_verified: bool = False) -> CAGCandidate:
    """guard: Reconstruct a fresh detached `CAGCandidate` + fresh `Reply` from an immutable `_PoolEntry`."""
    cand = CAGCandidate(
        req_id=entry.req_id,
        slot_id=entry.slot_id,
        model=entry.model,
        endpoint=entry.endpoint,
        branch_type=entry.branch_type,
        scenario_label=entry.scenario_label,
        obs_epoch=entry.obs_epoch,
        hard_epoch=entry.hard_epoch,
        motion_seq=entry.motion_seq,
        turn_seq=entry.turn_seq,
        spawn_ts=entry.spawn_ts,
        first_tok_ts=entry.first_tok_ts,
        done_ts=entry.done_ts,
        obs_ts=entry.obs_ts,
        rgb_ts=entry.rgb_ts,
        used_synthetic_no_rgb=entry.used_synthetic_no_rgb,
        expected_tcp=entry.expected_tcp,
        tcp_at_spawn=entry.tcp_at_spawn,
        arms_tcp_at_spawn=(dict(entry.arms_tcp_at_spawn) if entry.arms_tcp_at_spawn else None),
        active_target_tcp=entry.active_target_tcp,
        active_arms_target_tcp=(dict(entry.active_arms_target_tcp) if entry.active_arms_target_tcp else None),
        holding_at_spawn=entry.holding_at_spawn,
        arms_holding_at_spawn=(dict(entry.arms_holding_at_spawn) if entry.arms_holding_at_spawn else None),
        expected_holding=entry.expected_holding,
        expected_arms_holding=(dict(entry.expected_arms_holding) if entry.expected_arms_holding else None),
        trigger=entry.trigger,
        code=entry.code,
        reply=_thaw_reply(entry.reply_tpl),
        kind=entry.kind,
        actions=(),
        ik_verified=bool(ik_verified),
        prompt_tokens=entry.prompt_tokens,
        completion_tokens=entry.completion_tokens,
        reasoning_tokens=entry.reasoning_tokens,
        effort_tier=entry.effort_tier,
        mid_motion_dispatched=entry.mid_motion_dispatched,
        parent_req_id=entry.parent_req_id,
    )
    object.__setattr__(cand, "_payload_locked", True)
    return cand


class CandidatePool:
    """Thread-safe rolling candidate pool with single-source-of-truth `_entries`, ABA-proof `_seen_req_ids`,
    detached immutable payloads, staleness eviction, IK & 3D dedup."""

    def __init__(self, cfg: CAGConfig, timeline: CAGTimelineLogger) -> None:
        self._cfg = cfg
        self._timeline = timeline
        self._lock = threading.RLock()
        self._authoritative_outcome_owner: Optional["ContinuousS2Scheduler"] = None
        self._entries: Dict[str, _PoolEntry] = {}
        # CAG: Immutable `(count, max_hard_epoch)` mirror updated under `self._lock` on every `_entries` mutation
        # so O(1) motion-thread pre-checks NEVER acquire `self._lock`!
        self._fast_ready_meta: Tuple[int, int] = (0, -1)
        self._seen_req_ids: Set[str] = set()
        self._admission_seq: int = 0
        self._eviction_hist: Dict[str, int] = {}
        self._admitted_total = 0
        self._api_rejected = 0
        self._syntax_rejected = 0
        self._non_action_rejected = 0
        self._ik_rejected = 0
        self._spatial_dedup_dropped = 0
        self._replay_rejected = 0
        self._holding_vetoed = 0
        self._visual_release_verify_admitted = 0
        self._deep_survived_cross_turn = 0
        self._deep_survived_perception_op = 0

    def _bind_authoritative_outcome_scheduler(self, owner: Any) -> None:
        """guard: Write-once binding strictly to the exact registered `ContinuousS2Scheduler` class (rejects arbitrary callables, subclasses & rebinding)."""
        if _AUTHORITATIVE_SCHEDULER_CLS is None or type(owner) is not _AUTHORITATIVE_SCHEDULER_CLS:
            raise TypeError("authoritative_outcome_owner must be a ContinuousS2Scheduler instance")
        with self._lock:
            if self._authoritative_outcome_owner is not None:
                raise RuntimeError("authoritative_outcome_owner already bound")
            self._authoritative_outcome_owner = owner

    def _sync_fast_ready_meta_locked(self) -> None:
        """CAG: Caller MUST hold `self._lock`. Publishes an immutable `(count, max_hard_epoch)` tuple for O(1) lock-free reads."""
        n = len(self._entries)
        if n <= 0:
            self._fast_ready_meta = (0, -1)
        else:
            self._fast_ready_meta = (n, max(e.hard_epoch for e in self._entries.values()))

    def has_ready_candidate_fast(self, expected_hard_epoch: Optional[int] = None) -> bool:
        """CAG: O(1) lock-free fast-path pre-check (NEVER acquires `self._lock`!).

        Returns True iff at least one pool entry is present (and, when `expected_hard_epoch` is provided as a strict
        int, at least one entry has `hard_epoch >= expected_hard_epoch`). Authoritative TTL/epoch/IK/holding/TCP
        filtering still runs off the motion thread inside `select_eligible`.
        """
        cnt, max_he = self._fast_ready_meta
        if cnt <= 0:
            return False
        if expected_hard_epoch is not None:
            exp_i = _strict_int(expected_hard_epoch)
            if exp_i is None or max_he < exp_i:
                return False
        return True

    def _record_evict(self, target: Any, reason: str) -> None:
        """guard: Log eviction strictly from immutable `_PoolEntry` built-in primitives (zero hostile `cand` reads)."""
        safe_reason = _sanitize_status_reason(reason)
        with self._lock:
            self._eviction_hist[safe_reason] = self._eviction_hist.get(safe_reason, 0) + 1
        if isinstance(target, _PoolEntry):
            self._timeline.log_s2(
                event="evict",
                req_id=target.req_id,
                slot_id=target.slot_id,
                model=target.model,
                endpoint=target.endpoint,
                branch_type=target.branch_type,
                obs_epoch=target.obs_epoch,
                hard_epoch=target.hard_epoch,
                motion_seq=target.motion_seq,
                t_spawn=target.spawn_ts,
                t_first_tok=target.first_tok_ts,
                t_done=target.done_ts,
                status=safe_reason,
                prompt_tok=target.prompt_tokens,
                comp_tok=target.completion_tokens,
                reas_tok=target.reasoning_tokens,
                has_trigger=target.has_trigger,
            )
            return
        self._timeline.log_s2(
            event="evict",
            req_id=target.req_id,
            slot_id=target.slot_id,
            model=target.model,
            endpoint=target.endpoint,
            branch_type=target.branch_type,
            obs_epoch=target.obs_epoch,
            hard_epoch=target.hard_epoch,
            motion_seq=target.motion_seq,
            t_spawn=target.spawn_ts,
            t_first_tok=target.first_tok_ts,
            t_done=target.done_ts,
            status=safe_reason,
            prompt_tok=target.prompt_tokens,
            comp_tok=target.completion_tokens,
            reas_tok=target.reasoning_tokens,
            has_trigger=bool(target.trigger),
        )

    @staticmethod
    def _has_usable_holding_baseline(
        holding_at_spawn: Optional[bool],
        arms_holding_at_spawn: Optional[Mapping[str, Optional[bool]]],
        *,
        single_arm_topology: bool = False,
    ) -> bool:
        """CAG safety guard & guard: Strict topology & aggregate-consistency holding baseline validator.
        - Dual-arm (`single_arm_topology=False`): REQUIRES exact `{'left','right'}` boolean map (NEVER scalar-only!)
          and if `holding_at_spawn` is provided, requires `holding_at_spawn == any(arms_holding_at_spawn.values)`.
        - Single-arm (`single_arm_topology=True`): allows scalar-only exact bool (when `arms_holding_at_spawn is None`)
          OR a single canonical key with exact bool matching `holding_at_spawn` (rejects contradictory 2-arm maps!)."""
        if type(single_arm_topology) is not bool:
            return False
        if single_arm_topology:
            if arms_holding_at_spawn is not None:
                if not isinstance(arms_holding_at_spawn, Mapping) or len(arms_holding_at_spawn) != 1:
                    return False
                (sa_k, sa_v), = arms_holding_at_spawn.items()
                if type(sa_k) is not str or sa_k not in _SINGLE_ARM_CANONICAL_KEYS or type(sa_v) is not bool:
                    return False
                if holding_at_spawn is not None and (type(holding_at_spawn) is not bool or holding_at_spawn != sa_v):
                    return False
                return True
            return type(holding_at_spawn) is bool
        # Dual-arm topology: unconditionally require complete `{'left', 'right'}` exact boolean telemetry!
        if not isinstance(arms_holding_at_spawn, Mapping) or set(arms_holding_at_spawn.keys()) != {"left", "right"}:
            return False
        if not all(type(v) is bool for v in arms_holding_at_spawn.values()):
            return False
        if holding_at_spawn is not None:
            if type(holding_at_spawn) is not bool:
                return False
            if holding_at_spawn != any(arms_holding_at_spawn.values()):
                return False
        return True

    def _prepare_admit_entry(
        self,
        cand: CAGCandidate,
        *,
        allowed_tool_names: Optional[Set[str]] = None,
        allow_depth2_promotion: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Validate & detach `cand` into immutable `_PoolEntry` kwargs with ZERO lock acquisition & ZERO pool mutation!
        CAG safety guard: Ordinary admission (`allow_depth2_promotion=False`) unconditionally rejects `depth2_chained`!"""
        try:
            reply_tpl = _freeze_reply_once(cand.reply)
            snap_reply = _thaw_reply(reply_tpl)
            raw_code = _plain_str(cand.code or "").strip()
            branch_s = _plain_str(cand.branch_type)
        except Exception:
            return None, "invalid_tool_call"

        branch_allows_relocalize = branch_s in _PERCEPTION_RELOCALIZE_BRANCHES
        is_d2_adm = branch_s in _DEPTH2_BRANCH_TYPES
        if is_d2_adm:
            if not self._cfg.depth2_chain_enabled:
                return None, "depth2_disabled"
            if type(allow_depth2_promotion) is not bool or not allow_depth2_promotion:
                return None, "depth2_quarantine_required"

        codes, calls_valid = _extract_all_codes_from_reply(snap_reply, allowed_tool_names=allowed_tool_names)
        if not calls_valid:
            return None, "invalid_tool_call"
        if codes:
            reply_code = "\n".join(_plain_str(c).strip() for c in codes if _plain_str(c).strip()).strip()
            # guard: Reject mismatch between `cand.code` and `cand.reply` executable code!
            if raw_code and raw_code != reply_code:
                return None, "code_reply_mismatch"
            canon_code = reply_code
        else:
            if not raw_code:
                return None, "empty_code"
            # guard: Reject as `code_reply_mismatch` if reply has non-empty text/calls yet yielded zero extracted code!
            if bool(snap_reply.calls) or bool(_plain_str(snap_reply.text or "").strip()):
                return None, "code_reply_mismatch"
            codes = [raw_code]
            canon_code = raw_code

        has_any_action = False
        has_any_grounded_perc = False
        for c_part in codes:
            k_part = _classify_code_kind(c_part)
            if k_part == "syntax_error":
                return None, "syntax_error"
            if k_part == "finish":
                return None, "non_action_finish"
            if k_part == "no_tool":
                return None, "non_action_no_tool"
            if _has_invalid_robot_api_usage(c_part):
                return None, "invalid_robot_api"
            # guard: Require BOTH reachable top-level physical primitive AND non-empty canonical extracted actions!
            if k_part == "action" and bool(_canonical_actions_from_code(c_part)):
                has_any_action = True
            elif branch_allows_relocalize and _has_grounded_robot_perception_call(c_part):
                has_any_grounded_perc = True
            else:
                return None, ("non_action_noop" if branch_allows_relocalize else f"non_action_{k_part}")
        if not has_any_action and not (branch_allows_relocalize and has_any_grounded_perc):
            return None, "non_action_noop"
        canon_kind = "action" if has_any_action else "perception"

        # guard, guard, guard, guard: Strictly validate & detach ALL primitives + reject future timestamps BEFORE `_lock`!
        try:
            req_id_s = _plain_str(cand.req_id)
            if not req_id_s:
                return None, "invalid_req_id"
            obs_ep_i = _strict_int(cand.obs_epoch)
            hard_ep_i = _strict_int(cand.hard_epoch)
            turn_i = _strict_int(cand.turn_seq)
            motion_i = _strict_int(cand.motion_seq)
            slot_i = _strict_int(cand.slot_id)
            if obs_ep_i is None or hard_ep_i is None or turn_i is None or motion_i is None or slot_i is None:
                return None, "invalid_candidate_metadata"
            done_f = _strict_finite_float(cand.done_ts)
            obs_f = _strict_finite_float(cand.obs_ts)
            rgb_f = _strict_finite_float(cand.rgb_ts)
            spawn_f = _strict_finite_float(cand.spawn_ts)
            first_f = None if cand.first_tok_ts is None else _strict_finite_float(cand.first_tok_ts)
            admit_now = time.monotonic()
            if (
                done_f is None
                or done_f <= 0.0
                or done_f > admit_now
                or obs_f is None
                or obs_f < 0.0
                or obs_f > admit_now
                or rgb_f is None
                or rgb_f < 0.0
                or rgb_f > admit_now
                or spawn_f is None
                or (cand.first_tok_ts is not None and first_f is None)
            ):
                return None, "invalid_candidate_metadata"
            # CAG safety guard & safety guard: Dedicated Depth-2 spawn/done TTL + non-synthetic fresh obs/rgb timestamp guard!
            if is_d2_adm:
                d2_max_ttl = float(self._cfg.depth2_max_ttl_s)
                d2_done_ttl = min(float(self._cfg.ttl_s), d2_max_ttl)
                d2_obs_lim = float(self._cfg.max_obs_age_s)
                if (
                    spawn_f <= 0.0
                    or spawn_f > done_f
                    or (admit_now - spawn_f) > d2_max_ttl
                    or (admit_now - done_f) > d2_done_ttl
                    or obs_f <= 0.0
                    or rgb_f <= 0.0
                    or (admit_now - obs_f) > d2_obs_lim
                    or (admit_now - rgb_f) > d2_obs_lim
                ):
                    return None, "ttl_expired"
            scen_s = _plain_str(cand.scenario_label)
            model_s = _plain_str(cand.model)
            ep_s = _plain_str(cand.endpoint)
            trig_s = _plain_str(cand.trigger)
            is_fr_b = branch_s in _LIVE_FRESH_BRANCH_TYPES
            syn_b = _plain_bool(cand.used_synthetic_no_rgb)
            if syn_b is None:
                return None, "invalid_candidate_metadata"
            # guard & CAG safety guard: Reject synthetic Depth-2 candidates (Depth-2 always requires real fresh RGB/obs)!
            if is_d2_adm and syn_b:
                return None, "invalid_candidate_metadata"
            if (not syn_b) and (obs_f <= 0.0 or rgb_f <= 0.0):
                return None, "invalid_candidate_metadata"
            p_tok = _strict_int(cand.prompt_tokens)
            c_tok = _strict_int(cand.completion_tokens)
            r_tok = _strict_int(cand.reasoning_tokens)
            if p_tok is None or c_tok is None or r_tok is None:
                return None, "invalid_candidate_metadata"
            # guard: Authoritative canonical actions & rel-arms derived STRICTLY from validated `canon_code` & `snap_reply`!
            canon_acts = _canonical_actions_from_code(canon_code)
            rel_arms_t = _derive_canonical_relative_goto_arms(
                canon_code, snap_reply, allowed_tool_names=allowed_tool_names
            )
            h_sp = None if cand.holding_at_spawn is None else _plain_bool(cand.holding_at_spawn)
            if cand.holding_at_spawn is not None and h_sp is None:
                return None, "invalid_candidate_metadata"
            ah_sp, bad_ah = _detach_arms_holding_opt(cand.arms_holding_at_spawn)
            exp_h = None if cand.expected_holding is None else _plain_bool(cand.expected_holding)
            if cand.expected_holding is not None and exp_h is None:
                return None, "invalid_candidate_metadata"
            exp_ah: Optional[Dict[str, bool]] = None
            if cand.expected_arms_holding is not None:
                if not isinstance(cand.expected_arms_holding, Mapping):
                    return None, "invalid_candidate_metadata"
                exp_ah = {}
                for ak, av in cand.expected_arms_holding.items():
                    bv = _plain_bool(av)
                    if bv is None:
                        return None, "invalid_candidate_metadata"
                    exp_ah[_plain_str(ak)] = bv
            tcp_sp, bad_tcp = _detach_opt_xyz(cand.tcp_at_spawn)
            atcp_sp, bad_atcp = _detach_arms_tcp(cand.arms_tcp_at_spawn)
            act_tgt, bad_tgt = _detach_opt_xyz(cand.active_target_tcp)
            act_arms_tgt, bad_atgt = _detach_arms_tcp(getattr(cand, "active_arms_target_tcp", None))
            exp_tcp, _bad_etcp = _detach_opt_xyz(cand.expected_tcp)
            if bad_ah:
                return None, "invalid_candidate_metadata"
            # CAG safety guard: Require valid TCP planning anchor, topology-aware holding baseline, AND
            # non-empty plain-string `parent_req_id` on every `depth2_chained` entry!
            raw_p_rid = getattr(cand, "parent_req_id", "")
            p_rid_s = raw_p_rid.strip() if (type(raw_p_rid) is str) else ""
            if is_d2_adm and (
                bad_tcp
                or bad_atcp
                or bad_tgt
                or bad_atgt
                or (tcp_sp is None and not atcp_sp)
                or (not p_rid_s)
                or (not self._has_usable_holding_baseline(h_sp, ah_sp, single_arm_topology=bool(self._cfg.single_arm_topology)))
            ):
                return None, "invalid_candidate_metadata"
            base_entry_kwargs: Dict[str, Any] = {
                "req_id": req_id_s,
                "slot_id": slot_i,
                "model": model_s,
                "endpoint": ep_s,
                "branch_type": branch_s,
                "scenario_label": scen_s,
                "obs_epoch": obs_ep_i,
                "hard_epoch": hard_ep_i,
                "motion_seq": motion_i,
                "turn_seq": turn_i,
                "spawn_ts": spawn_f,
                "first_tok_ts": first_f,
                "done_ts": done_f,
                "obs_ts": obs_f,
                "rgb_ts": rgb_f,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "reasoning_tokens": r_tok,
                "trigger": trig_s,
                "has_trigger": bool(trig_s),
                "code": canon_code,
                "canonical_actions": canon_acts,
                "reply_tpl": reply_tpl,
                "expected_tcp": exp_tcp,
                "is_fresh": is_fr_b,
                "used_synthetic_no_rgb": syn_b,
                "has_relative_goto": bool(rel_arms_t),
                "relative_goto_arms": rel_arms_t,
                "holding_at_spawn": h_sp,
                "arms_holding_at_spawn": ah_sp,
                "expected_holding": exp_h,
                "expected_arms_holding": exp_ah,
                "tcp_at_spawn": tcp_sp,
                "arms_tcp_at_spawn": atcp_sp,
                "active_target_tcp": act_tgt,
                "active_arms_target_tcp": act_arms_tgt,
                "tcp_invalid": (bad_tcp or bad_atcp or bad_tgt or bad_atgt),
                "kind": canon_kind,
                "effort_tier": _sanitize_effort_tier(cand.effort_tier),
                "mid_motion_dispatched": bool(cand.mid_motion_dispatched is True),
                "depth2_promoted": bool(is_d2_adm and allow_depth2_promotion is True),
                "parent_req_id": (p_rid_s if is_d2_adm else ""),
            }
            return base_entry_kwargs, "ok"
        except Exception:
            return None, "invalid_candidate_metadata"

    def _commit_prepared_entries_locked(
        self,
        prepared_list: Sequence[Dict[str, Any]],
        *,
        protect_batch: bool = False,
    ) -> Tuple[int, int, List[_PoolEntry]]:
        """Atomically insert prepared entries while `self._lock` is ALREADY held.
        - `protect_batch=False` (ordinary `admit`): preserves exact CAG eviction order (insert then evict oldest).
        - `protect_batch=True` (Depth-2 transactional promotion): revalidates freshness at commit time under `_lock`,
          rejects oversized/stale batches all-or-nothing, and evicts strictly from pre-existing entries FIRST!"""
        if not prepared_list:
            return 0, 0, []
        batch_n = len(prepared_list)
        cap = max(1, int(self._cfg.max_pool_size)) if protect_batch else int(self._cfg.max_pool_size)
        if protect_batch and batch_n > cap:
            return 0, batch_n, []
        # Preflight ALL req_ids (including intra-batch duplicates) BEFORE mutating any pool state!
        batch_ids: Set[str] = set()
        for base_kw in prepared_list:
            req_id_s = str(base_kw["req_id"])
            if req_id_s in self._entries or req_id_s in self._seen_req_ids or req_id_s in batch_ids:
                return 0, batch_n, []
            batch_ids.add(req_id_s)
        # CAG safety guard: Enforce homogeneous Depth-2 promotion provenance, freshness, AND
        # mandatory authoritative owner `(hard_epoch, positive turn_seq, motion_seq, is_in_motion is False, holding, TCP)`
        # parity BEFORE evicting any existing pool entries!
        owner_c_hold: Optional[bool] = None
        owner_c_arms_hold: Optional[Dict[str, bool]] = None
        owner_c_tcp: Optional[Tuple[float, float, float]] = None
        owner_c_arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
        owner_c_rel_arms: Optional[FrozenSet[str]] = None
        owner_c_detected_rel_arms: Optional[FrozenSet[str]] = None
        owner_c_grasp_otc_arms: Optional[FrozenSet[str]] = None
        owner_c_grasp_closed_arms: Optional[FrozenSet[str]] = None
        owner_c_rel_intent = False
        owner_c_has_hold = False
        eff_sa_cb = bool(self._cfg.single_arm_topology and self._cfg.depth2_chain_enabled)
        if protect_batch:
            commit_now = time.monotonic()
            owner_c = self._authoritative_outcome_owner
            owner_c_snap = getattr(owner_c, "_live_snap", None) if owner_c is not None else None
            owner_c_oe = _strict_int(getattr(owner_c_snap, "obs_epoch", None)) if owner_c_snap is not None else None
            owner_c_he = _strict_int(getattr(owner_c_snap, "hard_epoch", None)) if owner_c_snap is not None else None
            owner_c_ts = _strict_int(getattr(owner_c_snap, "turn_seq", None)) if owner_c_snap is not None else None
            owner_c_ms = _strict_int(getattr(owner_c_snap, "motion_seq", None)) if owner_c_snap is not None else None
            owner_c_im = getattr(owner_c_snap, "is_in_motion", None) if owner_c_snap is not None else None
            raw_och = getattr(owner_c_snap, "holding", None) if owner_c_snap is not None else None
            bad_och = False
            if raw_och is not None:
                owner_c_hold = _plain_bool(raw_och)
                if owner_c_hold is None:
                    bad_och = True
            owner_c_arms_hold, bad_ocah = _detach_arms_holding_opt(
                getattr(owner_c_snap, "arms_holding", None) if owner_c_snap is not None else None
            )
            owner_c_tcp, bad_octcp = _detach_opt_xyz(
                getattr(owner_c_snap, "tcp_xyz", None) if owner_c_snap is not None else None
            )
            owner_c_arms_tcp, bad_ocatcp = _detach_arms_tcp(
                getattr(owner_c_snap, "arms_tcp", None) if owner_c_snap is not None else None
            )
            o_c_ac = getattr(owner_c_snap, "active_code", None) if owner_c_snap is not None else None
            bad_ocac = o_c_ac is not None and (type(o_c_ac) is not str or not _is_valid_active_code_ast(o_c_ac))
            owner_c_has_hold = (owner_c_hold is not None) or (owner_c_arms_hold is not None)
            owner_c_valid = (
                owner_c is not None
                and owner_c_snap is not None
                and getattr(owner_c, "_closed", None) is False
                and getattr(owner_c, "_context_invalidated", None) is False
                and owner_c_oe is not None
                and owner_c_he is not None
                and owner_c_ts is not None
                and owner_c_ts > 0
                and owner_c_ms is not None
                and owner_c_im is False
                and (not bad_och)
                and (not bad_ocah)
                and (not bad_octcp)
                and (not bad_ocatcp)
                and (not bad_ocac)
                and owner_c_has_hold
            )
            # CAG safety guard: Separate release AST detection from planned-release authorization AND
            # recognize strictly verified empty-arm open-then-close grasp sequences separately from release intent!
            if owner_c_valid:
                if type(o_c_ac) is str:
                    owner_c_detected_rel_arms, owner_c_grasp_otc_arms, owner_c_grasp_closed_arms = _analyze_gripper_ast(
                        o_c_ac, allow_single_arm=eff_sa_cb
                    )
                    owner_c_rel_intent = bool(owner_c_detected_rel_arms) or _code_has_release_intent(o_c_ac)
                    if self._cfg.allow_planned_release_handoff:
                        owner_c_rel_arms = owner_c_detected_rel_arms
            d2_max_ttl = float(self._cfg.depth2_max_ttl_s)
            d2_done_ttl = min(float(self._cfg.ttl_s), d2_max_ttl)
            d2_obs_lim = float(self._cfg.max_obs_age_s)
            d2_drift_lim = min(float(self._cfg.max_tcp_drift_m), float(self._cfg.depth2_max_drift_m))
            batch_parent_rid: Optional[str] = None
            for base_kw in prepared_list:
                b_oe = _strict_int(base_kw.get("obs_epoch"))
                b_he = _strict_int(base_kw.get("hard_epoch"))
                b_ts = _strict_int(base_kw.get("turn_seq"))
                b_ms = _strict_int(base_kw.get("motion_seq"))
                raw_b_prid = base_kw.get("parent_req_id")
                b_prid = raw_b_prid.strip() if (type(raw_b_prid) is str) else ""
                if (
                    base_kw.get("branch_type") not in _DEPTH2_BRANCH_TYPES
                    or base_kw.get("depth2_promoted") is not True
                    or not self._cfg.depth2_chain_enabled
                    or not owner_c_valid
                    or not b_prid
                    or (batch_parent_rid is not None and b_prid != batch_parent_rid)
                    or b_oe is None
                    or b_oe > owner_c_oe  # type: ignore[operator]
                    or b_he != owner_c_he
                    or b_ts is None
                    or b_ts <= 0
                    or b_ts != owner_c_ts
                    or b_ms is None
                    or b_ms <= 0
                    or owner_c_ms is None
                    or owner_c_ms <= 0
                    or b_ms != owner_c_ms
                ):
                    return 0, batch_n, []
                if batch_parent_rid is None:
                    batch_parent_rid = b_prid
                sp_f = float(base_kw["spawn_ts"])
                dn_f = float(base_kw["done_ts"])
                ob_f = float(base_kw["obs_ts"])
                rg_f = float(base_kw["rgb_ts"])
                if (
                    sp_f <= 0.0
                    or sp_f > commit_now
                    or (commit_now - sp_f) > d2_max_ttl
                    or dn_f <= 0.0
                    or dn_f > commit_now
                    or (commit_now - dn_f) > d2_done_ttl
                    or ob_f <= 0.0
                    or ob_f > commit_now
                    or (commit_now - ob_f) > d2_obs_lim
                    or rg_f <= 0.0
                    or rg_f > commit_now
                    or (commit_now - rg_f) > d2_obs_lim
                ):
                    return 0, batch_n, []
        # CAG safety guard: Pre-build ALL `_PoolEntry` objects and verify owner holding + TCP drift for protected
        # Depth-2 batches BEFORE evicting any existing pool entries or mutating state!
        staged_entries: List[Tuple[str, _PoolEntry]] = []
        next_seq = self._admission_seq
        for base_kw in prepared_list:
            req_id_s = str(base_kw["req_id"])
            next_seq += 1
            ent_st = _PoolEntry(admission_seq=next_seq, **base_kw)
            if protect_batch:
                ent_cb_grasp_ok = _is_verified_empty_grasp_match(
                    ent_st,
                    owner_c_grasp_otc_arms,
                    owner_c_hold,
                    owner_c_arms_hold,
                    single_arm_topology=eff_sa_cb,
                    closed_arms=owner_c_grasp_closed_arms,
                )
                ent_cb_needs_rel_auth = self._candidate_needs_release_auth(
                    ent_st,
                    owner_c_hold,
                    owner_c_arms_hold,
                    owner_c_detected_rel_arms,
                    single_arm_topology=eff_sa_cb,
                )
                if (
                    ent_st.tcp_invalid
                    or (owner_c_rel_intent and ent_cb_needs_rel_auth and owner_c_rel_arms is None and not ent_cb_grasp_ok)
                    or (
                        not self._has_usable_holding_baseline(
                            ent_st.holding_at_spawn,
                            ent_st.arms_holding_at_spawn,
                            single_arm_topology=eff_sa_cb,
                        )
                    )
                    or self._holding_flipped(
                        ent_st,
                        owner_c_hold,
                        owner_c_arms_hold,
                        planned_release_arms=owner_c_rel_arms,  # type: ignore[arg-type]
                        single_arm_topology=eff_sa_cb,
                        allow_depth2=True,
                    )
                    or (not self._has_verified_tcp_anchor(ent_st, owner_c_tcp, owner_c_arms_tcp))
                    or self._tcp_drifted(
                        ent_st,
                        owner_c_tcp,
                        owner_c_arms_tcp,
                        d2_drift_lim,
                        has_relative_goto=ent_st.has_relative_goto,
                        relative_goto_arms=ent_st.relative_goto_arms,
                    )
                ):
                    return 0, batch_n, []
            staged_entries.append((req_id_s, ent_st))
        next_entries: Dict[str, _PoolEntry] = dict(self._entries)
        evicted: List[_PoolEntry] = []
        if protect_batch:
            # Evict strictly from pre-existing entries FIRST so every batch member is guaranteed retained!
            need_evict = max(0, len(next_entries) + batch_n - cap)
            for _ in range(need_evict):
                if not next_entries:
                    break
                oldest = min(next_entries.values(), key=lambda e: (e.obs_epoch, e.done_ts, e.admission_seq))
                next_entries.pop(oldest.req_id, None)
                evicted.append(oldest)
            for req_id_s, entry in staged_entries:
                next_entries[req_id_s] = entry
        else:
            # CAG safety guard: Preserve exact CAG eviction semantics for ordinary admission!
            for req_id_s, entry in staged_entries:
                next_entries[req_id_s] = entry
                while len(next_entries) > cap:
                    oldest = min(next_entries.values(), key=lambda e: (e.obs_epoch, e.done_ts, e.admission_seq))
                    next_entries.pop(oldest.req_id, None)
                    evicted.append(oldest)
        next_fast_meta = (
            (len(next_entries), max(e.hard_epoch for e in next_entries.values()))
            if next_entries
            else (0, -1)
        )
        next_admitted_total = self._admitted_total + batch_n
        # CAG safety guard: O(batch_n) in-place `_seen_req_ids.add` with rollback; record `rid` in
        # `added_seen` BEFORE `.add(rid)` so rollback cannot omit `rid` even on OOM!
        added_seen: List[str] = []
        try:
            for rid in batch_ids:
                added_seen.append(rid)
                self._seen_req_ids.add(rid)
        except BaseException:
            for rid in added_seen:
                self._seen_req_ids.discard(rid)
            raise
        # CAG safety guard: Allocation-free attribute swaps AFTER all allocations & arithmetic complete!
        self._entries = next_entries
        self._admission_seq = next_seq
        self._admitted_total = next_admitted_total
        self._fast_ready_meta = next_fast_meta
        return batch_n, 0, evicted

    def admit(
        self, cand: CAGCandidate, *, allowed_tool_names: Optional[Set[str]] = None
    ) -> Tuple[bool, str]:
        """guard: Read `cand.reply` & `cand.code` EXACTLY ONCE at entry into an immutable
        `_FrozenReplyTemplate`, validate strictly against that single snapshot, derive canonical `actions` strictly
        from validated `code`, reject future timestamps, and store ONLY immutable `_PoolEntry` primitives!"""
        base_entry_kwargs, prep_reason = self._prepare_admit_entry(
            cand, allowed_tool_names=allowed_tool_names, allow_depth2_promotion=False
        )
        if base_entry_kwargs is None:
            with self._lock:
                if prep_reason == "syntax_error":
                    self._syntax_rejected += 1
                elif prep_reason in ("invalid_tool_call", "depth2_disabled", "depth2_quarantine_required", "code_reply_mismatch", "invalid_robot_api"):
                    self._api_rejected += 1
                elif prep_reason == "empty_code" or prep_reason.startswith("non_action_"):
                    self._non_action_rejected += 1
            return False, prep_reason
        with self._lock:
            inserted, _rej, evicted = self._commit_prepared_entries_locked((base_entry_kwargs,))
        for ev in evicted:
            self._record_evict(ev, "pool_cap")
        if inserted <= 0:
            return False, "duplicate_req_id"
        return True, "admitted"

    def drain_depth2_locked(self, *, max_wm: Optional[Tuple[int, int]] = None) -> List[_PoolEntry]:
        """CAG safety guard: Caller MUST hold `self._lock` (in strict `_state_lock -> pool._lock -> _d2_lock` DAG).
        Atomically removes promoted `depth2_chained` entries (`(hard_epoch, turn_seq) <= max_wm`, or all if `max_wm is None`)
        while preserving all non-Depth-2 pool entries (e.g. recovery/fresh on partial move or mid-preempt)."""
        removed: List[_PoolEntry] = []
        keep_entries: Dict[str, _PoolEntry] = {}
        for eid, ent in self._entries.items():
            if ent.branch_type in _DEPTH2_BRANCH_TYPES and (
                max_wm is None or (int(ent.hard_epoch), int(ent.turn_seq)) <= max_wm
            ):
                removed.append(ent)
            else:
                keep_entries[eid] = ent
        if removed:
            self._entries = keep_entries
            self._sync_fast_ready_meta_locked()
        return removed

    def drain_below_hard_epoch(self, new_hard_epoch: int) -> List[_PoolEntry]:
        """Atomically remove all entries with `hard_epoch < new_hard_epoch` (caller logs evictions outside locks)."""
        new_he_i = _plain_int(new_hard_epoch)
        with self._lock:
            removed: List[_PoolEntry] = []
            keep_entries: Dict[str, _PoolEntry] = {}
            for eid, ent in self._entries.items():
                if ent.hard_epoch < new_he_i:
                    removed.append(ent)
                else:
                    keep_entries[eid] = ent
            self._entries = keep_entries
            self._sync_fast_ready_meta_locked()
            return removed

    def record_deep_survived_cross_turn(self, count: int = 1) -> None:
        n = _plain_int(count)
        if n > 0:
            with self._lock:
                self._deep_survived_cross_turn += n

    def record_deep_survived_perception_op(self, count: int = 1) -> None:
        n = _plain_int(count)
        if n > 0:
            with self._lock:
                self._deep_survived_perception_op += n

    def drain_non_deep(self, *, current_turn_seq: int = 0, deep_max_turn_age: int = 0) -> Tuple[List[_PoolEntry], int]:
        """CAG (POOL-guard): Soft zero-motion perception drain — retain `deep_subgoal_next` ONLY when
        `current_turn_seq > 0`, `deep_max_turn_age >= 0`, `ent.turn_seq > 0`, and `0 <= current_turn_seq - ent.turn_seq <= deep_max_turn_age`."""
        cur_ts = _strict_int(current_turn_seq)
        deep_age = _strict_int(deep_max_turn_age)
        valid_window = (cur_ts is not None and cur_ts > 0 and deep_age is not None and deep_age >= 0)
        with self._lock:
            removed: List[_PoolEntry] = []
            keep_entries: Dict[str, _PoolEntry] = {}
            for eid, ent in self._entries.items():
                keep_deep = (
                    valid_window
                    and ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                    and ent.turn_seq > 0
                    and 0 <= (cur_ts - ent.turn_seq) <= deep_age  # type: ignore[operator]
                )
                if keep_deep:
                    keep_entries[eid] = ent
                else:
                    removed.append(ent)
            self._entries = keep_entries
            self._sync_fast_ready_meta_locked()
            kept = len(keep_entries)
            if kept > 0:
                self._deep_survived_perception_op += kept
            return removed, kept

    def drain_below_turn_seq(self, new_turn_seq: int, *, deep_max_turn_age: int = 0) -> List[_PoolEntry]:
        """Atomically remove stale pre-action entries from earlier turns (`turn_seq < new_turn_seq`),
        optionally retaining `deep_subgoal_next` within `0 <= new_turn_seq - turn_seq <= deep_max_turn_age`."""
        new_ts_i = _plain_int(new_turn_seq)
        deep_age = max(0, _plain_int(deep_max_turn_age))
        with self._lock:
            removed: List[_PoolEntry] = []
            keep_entries: Dict[str, _PoolEntry] = {}
            for eid, ent in self._entries.items():
                if (
                    deep_age > 0
                    and ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                    and ent.turn_seq > 0
                    and 0 <= (new_ts_i - ent.turn_seq) <= deep_age
                ):
                    keep_entries[eid] = ent
                    if ent.turn_seq < new_ts_i:
                        self._deep_survived_cross_turn += 1
                elif ent.turn_seq < new_ts_i:
                    removed.append(ent)
                else:
                    keep_entries[eid] = ent
            self._entries = keep_entries
            self._sync_fast_ready_meta_locked()
            return removed

    def has_fresh_deep_subgoal(self, live_snap: LiveObsSnapshot, *, max_turn_age: int = 1) -> bool:
        """CAG: True iff a non-expired, non-holding-flipped, non-drifted `deep_subgoal_next` (`turn_age <= min(max_turn_age, deep_max_turn_age)`) is ready in pool."""
        raw_max_age = _strict_int(max_turn_age)
        if raw_max_age is None or raw_max_age < 0:
            return False
        max_age = min(raw_max_age, int(self._cfg.deep_max_turn_age))
        # Detach snapshot fields strictly BEFORE acquiring `self._lock`!
        snap_he = _strict_int(getattr(live_snap, "hard_epoch", None))
        snap_ts = _strict_int(getattr(live_snap, "turn_seq", None))
        if snap_he is None or snap_ts is None or snap_ts <= 0:
            return False
        raw_hold = getattr(live_snap, "holding", None)
        det_hold = _plain_bool(raw_hold) if raw_hold is not None else None
        if raw_hold is not None and det_hold is None:
            return False
        det_arms_hold, bad_ah = _detach_arms_holding_opt(getattr(live_snap, "arms_holding", None))
        if bad_ah:
            return False
        det_tcp, bad_tcp = _detach_opt_xyz(getattr(live_snap, "tcp_xyz", None))
        if bad_tcp:
            return False
        det_arms_tcp, bad_atcp = _detach_arms_tcp(getattr(live_snap, "arms_tcp", None))
        if bad_atcp:
            return False
        eff_obs_lim = float(self._cfg.deep_max_obs_age_s)
        now = time.monotonic()
        with self._lock:
            for ent in self._entries.values():
                if ent.branch_type not in _DEEP_SUBGOAL_BRANCH_TYPES:
                    continue
                if ent.hard_epoch != snap_he:
                    continue
                if ent.turn_seq <= 0:
                    continue
                turn_age = snap_ts - ent.turn_seq
                if turn_age < 0 or turn_age > max_age:
                    continue
                if (not math.isfinite(ent.done_ts)) or ent.done_ts <= 0.0 or ent.done_ts > now or (now - ent.done_ts) > self._cfg.ttl_s:
                    continue
                if (not math.isfinite(ent.obs_ts)) or ent.obs_ts <= 0.0 or ent.obs_ts > now or (now - ent.obs_ts) > eff_obs_lim:
                    continue
                if (not math.isfinite(ent.rgb_ts)) or ent.rgb_ts <= 0.0 or ent.rgb_ts > now or (now - ent.rgb_ts) > eff_obs_lim:
                    continue
                if self._holding_flipped(ent, det_hold, det_arms_hold):  # type: ignore[arg-type]
                    continue
                need_tcp = ent.has_relative_goto or (ent.kind != "perception" and turn_age > 0)
                if need_tcp:
                    if ent.tcp_invalid or not (
                        (_is_finite_xyz(det_tcp) and _is_finite_xyz(ent.tcp_at_spawn))
                        or (bool(det_arms_tcp) and bool(ent.arms_tcp_at_spawn))
                    ):
                        continue
                    eff_dlim = float(self._cfg.max_tcp_drift_m) if ent.has_relative_goto else float(self._cfg.deep_max_tcp_drift_m)
                    if self._tcp_drifted(
                        ent,
                        det_tcp,
                        det_arms_tcp,
                        eff_dlim,
                        has_relative_goto=ent.has_relative_goto,
                        relative_goto_arms=ent.relative_goto_arms,
                    ):
                        continue
                return True
        return False

    def flush_all(self, reason: str) -> int:
        safe_reason = _sanitize_status_reason(reason)
        with self._lock:
            old = list(self._entries.values())
            self._entries.clear()
            self._sync_fast_ready_meta_locked()
        for ent in old:
            self._record_evict(ent, safe_reason)
        return len(old)

    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    @staticmethod
    def _candidate_needs_release_auth(
        cand: Any,
        live_holding: Optional[bool],
        live_arms_holding: Optional[Mapping[str, Optional[bool]]],
        planned_release_arms: Optional[FrozenSet[str]] = None,
        *,
        single_arm_topology: bool = False,
        extra_holding: Optional[bool] = None,
        extra_arms_holding: Optional[Mapping[str, Optional[bool]]] = None,
    ) -> bool:
        """CAG: True iff planned-release authorization (`ast_rel_unmet_*`) is actually implicated for `cand`:
        1) Candidate expects a `True -> False` holding drop (`holding_at_spawn=True -> expected_holding=False`, or per-arm), OR
        2) Live/extra telemetry shows an actual `True -> False` holding drop from spawn (`holding_at_spawn=True -> False`), OR
        3) `planned_release_arms` explicitly targets an arm that WAS holding (`True`) at spawn (catches failed `True -> True` releases!).
        Returns `False` for unchanged empty-arm approaches (`False -> False` with `grip='open'`), grasps (`False -> True`),
        and steady carries (`True -> True` without explicit release) so normal Python cells (`print`/`if`/`measure`)
        never falsely evict valid CAG candidates as `holding_flipped`!"""
        spawn_arms = getattr(cand, "arms_holding_at_spawn", None) or {}
        exp_arms = getattr(cand, "expected_arms_holding", None) or {}
        h_spawn = getattr(cand, "holding_at_spawn", None)
        h_exp = getattr(cand, "expected_holding", None)
        if h_spawn is True and h_exp is False:
            return True
        if any(prev is True and exp_arms.get(arm) is False for arm, prev in spawn_arms.items()):
            return True
        for lh, lah in ((live_holding, live_arms_holding), (extra_holding, extra_arms_holding)):
            if h_spawn is True and lh is False:
                return True
            if isinstance(lah, Mapping) and any(
                prev is True and lah.get(arm) is False for arm, prev in spawn_arms.items()
            ):
                return True
        if planned_release_arms:
            if single_arm_topology and planned_release_arms == frozenset({_SINGLE_ARM_RELEASE_TOKEN}):
                if h_spawn is True or any(v is True for v in spawn_arms.values()):
                    return True
            else:
                if any(spawn_arms.get(arm) is True for arm in planned_release_arms):
                    return True
        return False

    @staticmethod
    def _holding_flipped(
        cand: CAGCandidate,
        live_holding: Optional[bool],
        live_arms_holding: Optional[Mapping[str, Optional[bool]]],
        *,
        planned_release_arms: Optional[FrozenSet[str]] = None,
        single_arm_topology: bool = False,
        allow_depth2: bool = False,
    ) -> bool:
        """Arm-aware, fail-closed holding consistency guard (guard / CAG):
        - Rejects ANY unexpected drop (`True -> False`) FIRST, BEFORE expected-holding overrides,
          EXCEPT when opt-in `planned_release_arms` explicitly authorizes release on dual-arm (`{"left","right"}`)
          OR on explicitly declared single-arm topology (`single_arm_topology=True`).
        - Allows planned grasp transitions (`expected_holding=True` / `expected_arms_holding={arm: True}`),
          while strictly failing closed on missing arm/global observations, failed grasps/releases, and untouched-arm flips."""
        exp_arms = cand.expected_arms_holding or {}
        spawn_arms = cand.arms_holding_at_spawn or {}
        cand_bt = getattr(cand, "branch_type", "")
        is_d2_hf = cand_bt in _DEPTH2_BRANCH_TYPES
        # CAG safety guard & guard: Enforce strict topology & aggregate consistency on Depth-2 spawn AND live telemetry!
        if is_d2_hf:
            if type(allow_depth2) is not bool or not allow_depth2:
                return True
            if not CandidatePool._has_usable_holding_baseline(
                cand.holding_at_spawn,
                cand.arms_holding_at_spawn,
                single_arm_topology=bool(single_arm_topology),
            ):
                return True
            if not CandidatePool._has_usable_holding_baseline(
                live_holding,
                live_arms_holding,
                single_arm_topology=bool(single_arm_topology),
            ):
                return True
        rel_branch_eligible = (cand_bt in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
            type(allow_depth2) is bool and allow_depth2 is True and is_d2_hf
        )
        # guard: Independently verify exact dual-arm `{"left", "right"}` boolean telemetry, transition invariants,
        # and global `any(...)` consistency across ALL THREE (`spawn_arms`, `exp_arms`, `live_arms_holding`)
        # BEFORE granting ANY per-arm OR global planned-release exception!
        rel_arms: Optional[FrozenSet[str]] = None
        single_arm_rel_ok = False
        if (
            type(single_arm_topology) is bool
            and single_arm_topology is False
            and planned_release_arms
            and set(planned_release_arms).issubset({"left", "right"})
            and rel_branch_eligible
            and isinstance(live_arms_holding, Mapping)
            and set(spawn_arms.keys()) == {"left", "right"}
            and all(type(v) is bool for v in spawn_arms.values())
            and set(exp_arms.keys()) == {"left", "right"}
            and all(type(v) is bool for v in exp_arms.values())
            and set(live_arms_holding.keys()) == {"left", "right"}
            and all(type(v) is bool for v in live_arms_holding.values())
            and all(
                spawn_arms[a] is True and exp_arms[a] is False and live_arms_holding[a] is False
                for a in planned_release_arms
            )
            and all(
                exp_arms[a] == spawn_arms[a] and live_arms_holding[a] == spawn_arms[a]
                for a in ({"left", "right"} - set(planned_release_arms))
            )
            and type(cand.holding_at_spawn) is bool
            and cand.holding_at_spawn == any(spawn_arms.values())
            and type(cand.expected_holding) is bool
            and cand.expected_holding == any(exp_arms.values())
            and type(live_holding) is bool
            and live_holding == any(live_arms_holding.values())
        ):
            rel_arms = planned_release_arms
        elif (
            type(single_arm_topology) is bool
            and single_arm_topology is True
            and planned_release_arms == frozenset({_SINGLE_ARM_RELEASE_TOKEN})
            and rel_branch_eligible
            and type(cand.holding_at_spawn) is bool
            and cand.holding_at_spawn is True
            and cand.expected_holding is False
            and type(live_holding) is bool
            and live_holding is False
            and len(spawn_arms) == 1
            and len(exp_arms) == 1
            and isinstance(live_arms_holding, Mapping)
            and len(live_arms_holding) == 1
        ):
            # CAG safety guard: Require verified canonical single-arm key across spawn, expected, AND live arm maps!
            (sa_k, sa_v), = spawn_arms.items()
            if (
                type(sa_k) is str
                and sa_k in _SINGLE_ARM_CANONICAL_KEYS
                and type(sa_v) is bool
                and sa_v is True
                and exp_arms == {sa_k: False}
                and set(live_arms_holding.keys()) == {sa_k}
                and type(live_arms_holding[sa_k]) is bool
                and live_arms_holding[sa_k] is False
            ):
                rel_arms = frozenset({sa_k})
                single_arm_rel_ok = True
        # CAG safety guard & CAG: Whenever `planned_release_arms` is active, fail closed unless EVERY
        # released arm either completed an authorized release (`True -> False`) OR was already empty (`False -> False`
        # with `expected != True`, e.g., empty-arm `robot.goto(..., grip='open')`). Any failed release (`True -> True`),
        # unexpected grasp on a released arm (`False -> True`), or missing baseline/live telemetry still fails closed!
        if planned_release_arms and rel_branch_eligible:
            if single_arm_topology is True:
                if planned_release_arms == frozenset({_SINGLE_ARM_RELEASE_TOKEN}):
                    _sa_empty_noop = (
                        cand.holding_at_spawn is False
                        and live_holding is False
                        and cand.expected_holding is not True
                        and (not spawn_arms or all(v is False for v in spawn_arms.values()))
                        and (
                            not (isinstance(live_arms_holding, Mapping) and live_arms_holding)
                            or all(v is False for v in live_arms_holding.values())
                        )
                    )
                    if not _sa_empty_noop:
                        if cand.holding_at_spawn is not True or live_holding is not False:
                            return True
                        if spawn_arms:
                            if any(v is not True for v in spawn_arms.values()):
                                return True
                            if not isinstance(live_arms_holding, Mapping) or not live_arms_holding:
                                return True
                            if any(v is not False for v in live_arms_holding.values()):
                                return True
                        elif isinstance(live_arms_holding, Mapping) and live_arms_holding:
                            if any(v is not False for v in live_arms_holding.values()):
                                return True
                else:
                    for rel_a in planned_release_arms:
                        _arm_empty_noop_sa = (
                            spawn_arms.get(rel_a) is False
                            and isinstance(live_arms_holding, Mapping)
                            and live_arms_holding.get(rel_a) is False
                            and exp_arms.get(rel_a) is not True
                        )
                        if not _arm_empty_noop_sa:
                            if (
                                cand.holding_at_spawn is not True
                                or live_holding is not False
                                or spawn_arms.get(rel_a) is not True
                                or not isinstance(live_arms_holding, Mapping)
                                or live_arms_holding.get(rel_a) is not False
                            ):
                                return True
            elif single_arm_topology is False and set(planned_release_arms).issubset({"left", "right"}):
                for rel_a in planned_release_arms:
                    _arm_empty_noop_da = (
                        spawn_arms.get(rel_a) is False
                        and isinstance(live_arms_holding, Mapping)
                        and live_arms_holding.get(rel_a) is False
                        and exp_arms.get(rel_a) is not True
                    )
                    if not _arm_empty_noop_da:
                        if (
                            spawn_arms.get(rel_a) is not True
                            or not isinstance(live_arms_holding, Mapping)
                            or live_arms_holding.get(rel_a) is not False
                        ):
                            return True
        required_arms = set(exp_arms.keys()) | {k for k, v in spawn_arms.items() if v is not None}
        if required_arms:
            if not live_arms_holding:
                return True
            for arm_k in required_arms:
                cur_v = live_arms_holding.get(arm_k)
                if cur_v is None:
                    return True
                prev_v = spawn_arms.get(arm_k)
                authorized_rel = bool(
                    rel_arms
                    and arm_k in rel_arms
                    and arm_k in exp_arms
                    and exp_arms[arm_k] is False
                    and cur_v is False
                )
                # guard: Unexpected True -> False drop ALWAYS fails closed BEFORE expected_arms_holding overrides!
                if prev_v is True and cur_v is not True and not authorized_rel:
                    return True
                if arm_k in exp_arms:
                    if cur_v != exp_arms[arm_k]:
                        return True
                elif prev_v is not None and cur_v != prev_v:
                    return True
        # guard: Global unexpected True -> False drop ALWAYS fails closed unless complete dual-arm or verified single-arm planned release passed!
        global_rel_ok = bool(
            (
                rel_arms
                and {"left", "right"}.issubset(required_arms)
                and cand.expected_holding is False
                and live_holding is False
            )
            or single_arm_rel_ok
        )
        if cand.holding_at_spawn is True and live_holding is not True and not global_rel_ok:
            return True
        if cand.expected_holding is not None:
            if live_holding is None or live_holding != cand.expected_holding:
                return True
        elif cand.holding_at_spawn is not None:
            if live_holding is None or live_holding != cand.holding_at_spawn:
                return True
        return False

    @staticmethod
    def _has_verified_tcp_anchor(
        ent: Any,
        live_tcp: Optional[Tuple[float, float, float]],
        live_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]],
    ) -> bool:
        """CAG safety guard: Whenever `ent.arms_tcp_at_spawn` is nonempty, require finite live TCP for EVERY
        spawn arm; permit scalar `tcp_at_spawn`/`live_tcp` fallback ONLY when no spawn arm map exists."""
        spawn_arms = getattr(ent, "arms_tcp_at_spawn", None)
        if spawn_arms:
            if not live_arms_tcp:
                return False
            return all(
                _is_finite_xyz(spawn_arms.get(arm)) and _is_finite_xyz(live_arms_tcp.get(arm))
                for arm in spawn_arms
            )
        return _is_finite_xyz(live_tcp) and _is_finite_xyz(getattr(ent, "tcp_at_spawn", None))

    @staticmethod
    def _tcp_drifted(
        cand: Any,
        live_tcp: Optional[Tuple[float, float, float]],
        live_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]],
        max_drift_m: float,
        *,
        has_relative_goto: Optional[bool] = None,
        relative_goto_arms: Optional[Tuple[str, ...]] = None,
    ) -> bool:
        if not (isinstance(max_drift_m, (int, float)) and not isinstance(max_drift_m, bool) and math.isfinite(float(max_drift_m))):
            return True
        rel_arms: Tuple[str, ...] = (
            relative_goto_arms
            if relative_goto_arms is not None
            else tuple(getattr(cand, "relative_goto_arms", ()) or ())
        )
        is_rel = bool(has_relative_goto) if has_relative_goto is not None else bool(getattr(cand, "has_relative_goto", False) or rel_arms)
        # guard: Relative `goto(by=...)` shifts with TCP — enforce strict `< 0.015m` (`>=` rejected!), NO target relaxation,
        # and require finite spawn & live TCP on EVERY commanded relative arm!
        eff_max_drift = min(float(max_drift_m), _RELATIVE_GOTO_MAX_DRIFT_M) if is_rel else float(max_drift_m)
        if is_rel:
            req_rel_arms = rel_arms if rel_arms else ("__global__",)
            for ra in req_rel_arms:
                if ra == "__invalid__":
                    return True
                if ra == "__global__":
                    if not (_is_finite_xyz(live_tcp) and _is_finite_xyz(cand.tcp_at_spawn)):
                        return True
                else:
                    if not (
                        live_arms_tcp
                        and cand.arms_tcp_at_spawn
                        and _is_finite_xyz(live_arms_tcp.get(ra))
                        and _is_finite_xyz(cand.arms_tcp_at_spawn.get(ra))
                    ):
                        return True
        if live_tcp is not None or cand.tcp_at_spawn is not None:
            if live_tcp is not None and not _is_finite_xyz(live_tcp):
                return True
            if cand.tcp_at_spawn is not None and not _is_finite_xyz(cand.tcp_at_spawn):
                return True
            if cand.active_target_tcp is not None and not _is_finite_xyz(cand.active_target_tcp):
                return True
            if live_tcp is not None and cand.tcp_at_spawn is not None:
                try:
                    live_pt = (float(live_tcp[0]), float(live_tcp[1]), float(live_tcp[2]))
                    d_spawn = math.dist(
                        live_pt,
                        (float(cand.tcp_at_spawn[0]), float(cand.tcp_at_spawn[1]), float(cand.tcp_at_spawn[2])),
                    )
                    if not math.isfinite(d_spawn):
                        return True
                    eff_d = d_spawn
                    # v3.9.1 (spec §4): During a normal >12cm goto, live_tcp moves toward active_target_tcp!
                    # Disabled for relative `by=` moves (guard) where origin drift shifts the resulting 3D target!
                    if (not is_rel) and cand.active_target_tcp is not None:
                        d_tgt = math.dist(
                            live_pt,
                            (
                                float(cand.active_target_tcp[0]),
                                float(cand.active_target_tcp[1]),
                                float(cand.active_target_tcp[2]),
                            ),
                        )
                        if not math.isfinite(d_tgt):
                            return True
                        eff_d = min(d_spawn, d_tgt)
                    if (eff_d >= eff_max_drift) if is_rel else (eff_d > eff_max_drift):
                        return True
                except Exception:
                    return True
        # guard: Independently validate EVERY arm coord first (fail closed on NaN/Inf or missing spawn arm!)
        active_arms_tgt = getattr(cand, "active_arms_target_tcp", None)
        if active_arms_tgt is not None:
            if not isinstance(active_arms_tgt, Mapping):
                return True
            for tgt_pt in active_arms_tgt.values():
                if not _is_finite_xyz(tgt_pt):
                    return True
        if live_arms_tcp:
            for cur_pt in live_arms_tcp.values():
                if not _is_finite_xyz(cur_pt):
                    return True
        if cand.arms_tcp_at_spawn:
            for prev_pt in cand.arms_tcp_at_spawn.values():
                if not _is_finite_xyz(prev_pt):
                    return True
        if live_arms_tcp:
            if not cand.arms_tcp_at_spawn:
                return True
            for ak, cur_pt in live_arms_tcp.items():
                prev_pt = cand.arms_tcp_at_spawn.get(ak)
                if prev_pt is None:
                    return True
                try:
                    cur_xyz = (float(cur_pt[0]), float(cur_pt[1]), float(cur_pt[2]))
                    d_spawn = math.dist(
                        cur_xyz,
                        (float(prev_pt[0]), float(prev_pt[1]), float(prev_pt[2])),
                    )
                    if not math.isfinite(d_spawn):
                        return True
                    eff_d = d_spawn
                    # CAG: Mirror single-arm `active_target_tcp` relaxation onto dual-arm `live_arms_tcp`
                    # STRICTLY for non-relative moves (NEVER relaxed for relative `goto(by=...)` where `<1.5cm` holds!).
                    if (not is_rel) and active_arms_tgt and ak in active_arms_tgt:
                        arm_tgt = active_arms_tgt[ak]
                        d_tgt = math.dist(
                            cur_xyz,
                            (float(arm_tgt[0]), float(arm_tgt[1]), float(arm_tgt[2])),
                        )
                        if not math.isfinite(d_tgt):
                            return True
                        eff_d = min(d_spawn, d_tgt)
                    if (eff_d >= eff_max_drift) if is_rel else (eff_d > eff_max_drift):
                        return True
                except Exception:
                    return True
        return False

    @staticmethod
    def _to_contingency_option(cand: CAGCandidate, option_id: str) -> ContingencyOption:
        targets: List[Tuple[float, float, float]] = []
        angles: Optional[Tuple[float, float, float]] = None
        arm: Optional[str] = None
        for act in cand.actions:
            if arm is None and act.get("arm"):
                arm = str(act.get("arm"))
            if act.get("fn") == "goto":
                txyz = act.get("target_xyz")
                if isinstance(txyz, (list, tuple)) and len(txyz) >= 3:
                    try:
                        pt = (float(txyz[0]), float(txyz[1]), float(txyz[2]))
                        if all(math.isfinite(v) for v in pt):
                            targets.append(pt)
                    except (TypeError, ValueError):
                        pass
                if angles is None and all(act.get(k) is not None for k in ("pitch", "yaw", "roll")):
                    try:
                        angles = (float(act["pitch"]), float(act["yaw"]), float(act["roll"]))
                    except (TypeError, ValueError):
                        pass
        return ContingencyOption(
            option_id=option_id,
            scenario_label=cand.scenario_label,
            scenario_title=cand.branch_type,
            color_name="GREEN",
            code=cand.code,
            reply=cand.reply,
            kind=cand.kind,
            extracted_actions=tuple(dict(a) for a in cand.actions),
            targets_xyz=tuple(targets),
            angles_deg=angles,
            arm=arm,
            obs_timestamp=cand.obs_ts,
            created_at=cand.done_ts,
            gen_latency_s=max(0.0, cand.done_ts - cand.spawn_ts),
            endpoint_url=cand.endpoint,
            turn_seq=cand.turn_seq,
            reasoning_tokens=cand.reasoning_tokens,
            visual_trigger=cand.trigger,
            has_explicit_trigger=bool(cand.trigger),
        )

    def _visual_release_verify_eligible(
        self,
        code: str,
        live_snap: Optional[LiveObsSnapshot],
        *,
        live_holding: Optional[bool],
        live_arms_holding: Optional[Mapping[str, Optional[bool]]],
        single_arm_topology: bool,
    ) -> bool:
        """CAG: Fail-closed eligibility for visual-S1-verified post-carry release.
        Requires:
        - `allow_visual_release_verify=True`
        - Pure-release AST (`gripper(..., 'open')` / `open_gripper(...)`, ZERO pre-open `goto` or close)
        - Authoritative immediately-preceding committed clean >=5cm carry on the EXACT target arm(s)
        - Live holding STILL `True` on those exact arm(s) (dual-arm isolated; single-arm requires scalar carry + holding)."""
        if not self._cfg.allow_visual_release_verify:
            return False
        is_pure, rel_arms = _extract_pure_release_arms_for_visual_verify(
            code, single_arm_topology=bool(single_arm_topology)
        )
        if not is_pure or not rel_arms:
            return False
        owner = self._authoritative_outcome_owner
        auth_snap = getattr(owner, "_live_snap", None) if owner is not None else live_snap
        if auth_snap is None:
            return False
        carry_scalar = bool(getattr(auth_snap, "prev_carry_clean_scalar", False) is True)
        raw_carry_arms = getattr(auth_snap, "prev_carry_clean_arms", frozenset())
        carry_arms = (
            frozenset(a for a in raw_carry_arms if type(a) is str and a in ("left", "right"))
            if isinstance(raw_carry_arms, (set, frozenset, tuple, list))
            else frozenset()
        )
        if single_arm_topology:
            if rel_arms != frozenset({_SINGLE_ARM_RELEASE_TOKEN}):
                return False
            if not carry_scalar:
                return False
            if live_arms_holding:
                if len(live_arms_holding) != 1:
                    return False
                (k_sa, v_sa), = live_arms_holding.items()
                return (v_sa is True) and (live_holding is None or live_holding is True)
            return live_holding is True
        if not rel_arms.issubset({"left", "right"}):
            return False
        if not rel_arms.issubset(carry_arms):
            return False
        if not isinstance(live_arms_holding, Mapping) or not live_arms_holding:
            return False
        return all(live_arms_holding.get(a) is True for a in rel_arms)

    def select_eligible(
        self,
        live_snap: LiveObsSnapshot,
        *,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        allow_fresh: bool = True,
        allow_stale_contingency: bool = True,
        allow_depth2_stale_exempt: bool = False,
        for_pre_arrival_s1: bool = False,
        active_code: str = "",
        active_actions: Sequence[Mapping[str, Any]] = (),
        post_state_info: Optional[Mapping[str, Any]] = None,
        history_env: Optional[Mapping[str, Any]] = None,
        max_candidates: int = 4,
        min_obs_epoch: int = 0,
        motion_outcome: Optional[Tuple[Optional[bool], Optional[bool], int, int]] = None,
        prefer_recovery: bool = False,
    ) -> Tuple[List[CAGCandidate], int]:
        """Main-thread candidate filtering: TTL, rgb_ts age, epochs, holding flip/safety, dual-arm TCP drift, replay, fail-closed IK, 3D dedup."""
        now_pre = time.monotonic()
        # CAG safety guard: Scope global CAG strictness (`w86_optin_sel`) strictly to `depth2_chain_enabled`,
        # keeping `allow_planned_release_handoff` (`rel_optin_sel`) scoped strictly to planned-release gating so
        # CAG-only configs (`allow_planned_release_handoff=True, depth2_chain_enabled=False`) preserve 100%
        # legacy parity on unrelated branches!
        w86_optin_sel = bool(self._cfg.depth2_chain_enabled)
        rel_optin_sel = bool(self._cfg.allow_planned_release_handoff or self._cfg.depth2_chain_enabled)
        # CAG safety guard: Capture & detach authoritative owner snapshot BEFORE `self._lock` so stale caller
        # snapshots can NEVER grant planned-release authorization or pass Depth-2 selection after owner advances!
        owner_sel = self._authoritative_outcome_owner if rel_optin_sel else None
        osnap_sel: Any = None
        owner_sel_bad = False
        owner_sel_parity_ok = True
        bad_sac_sel = False
        bad_caller_ac_sel = False
        bad_snap_tele_sel = False
        det_sel_oe: Optional[int] = None
        det_sel_he: Optional[int] = None
        det_sel_ts: Optional[int] = None
        det_sel_ms: Optional[int] = None
        det_sel_im: Optional[bool] = None
        det_sel_h: Optional[bool] = None
        det_sel_ah: Optional[Dict[str, bool]] = None
        det_sel_tcp: Optional[Tuple[float, float, float]] = None
        det_sel_atcp: Optional[Dict[str, Tuple[float, float, float]]] = None
        det_sel_ac: Optional[str] = None
        if rel_optin_sel:
            try:
                det_sel_oe = _strict_int(getattr(live_snap, "obs_epoch", None))
                det_sel_he = _strict_int(getattr(live_snap, "hard_epoch", None))
                det_sel_ts = _strict_int(getattr(live_snap, "turn_seq", None))
                det_sel_ms = _strict_int(getattr(live_snap, "motion_seq", None))
                raw_sim = getattr(live_snap, "is_in_motion", None)
                det_sel_im = _plain_bool(raw_sim) if raw_sim is not None else None
                bad_sim = raw_sim is not None and det_sel_im is None
                raw_sh = getattr(live_snap, "holding", None)
                det_sel_h = _plain_bool(raw_sh) if raw_sh is not None else None
                bad_sh = raw_sh is not None and det_sel_h is None
                det_sel_ah, bad_sah = _detach_arms_holding_opt(getattr(live_snap, "arms_holding", None))
                det_sel_tcp, bad_stcp = _detach_opt_xyz(getattr(live_snap, "tcp_xyz", None))
                det_sel_atcp, bad_satcp = _detach_arms_tcp(getattr(live_snap, "arms_tcp", None))
                raw_sac = getattr(live_snap, "active_code", None)
                bad_sac_sel = raw_sac is not None and (type(raw_sac) is not str or not _is_valid_active_code_ast(raw_sac))
                bad_caller_ac_sel = active_code is not None and (
                    type(active_code) is not str or not _is_valid_active_code_ast(active_code)
                )
                det_sel_ac = raw_sac if type(raw_sac) is str else None
                # CAG safety guard: Independently validate detached caller aggregate-vs-arm holding consistency under `w86_optin`!
                bad_sh_contra = bool(
                    det_sel_h is not None
                    and det_sel_ah is not None
                    and any(det_sel_ah.values()) != det_sel_h
                )
                if (
                    bad_sim
                    or bad_sh
                    or bad_sah
                    or bad_sh_contra
                    or bad_stcp
                    or bad_satcp
                ):
                    bad_snap_tele_sel = True
                if (
                    det_sel_oe is None
                    or det_sel_he is None
                    or det_sel_ts is None
                    or det_sel_ts <= 0
                    or bad_snap_tele_sel
                    or bad_sac_sel
                    or bad_caller_ac_sel
                ):
                    owner_sel_parity_ok = False
                if owner_sel is not None:
                    osnap_sel = owner_sel.latest_snapshot()
                    if osnap_sel is None:
                        owner_sel_bad = True
                    else:
                        o_oe_s = _strict_int(getattr(osnap_sel, "obs_epoch", None))
                        o_he_s = _strict_int(getattr(osnap_sel, "hard_epoch", None))
                        o_ts_s = _strict_int(getattr(osnap_sel, "turn_seq", None))
                        o_ms_s = _strict_int(getattr(osnap_sel, "motion_seq", None))
                        raw_oim_s = getattr(osnap_sel, "is_in_motion", None)
                        o_im_s = _plain_bool(raw_oim_s) if raw_oim_s is not None else None
                        bad_oim_s = raw_oim_s is not None and o_im_s is None
                        raw_oh_s = getattr(osnap_sel, "holding", None)
                        o_h_s = _plain_bool(raw_oh_s) if raw_oh_s is not None else None
                        bad_oh_s = raw_oh_s is not None and o_h_s is None
                        o_ah_s, bad_oah_s = _detach_arms_holding_opt(getattr(osnap_sel, "arms_holding", None))
                        o_tcp_s, bad_otcp_s = _detach_opt_xyz(getattr(osnap_sel, "tcp_xyz", None))
                        o_atcp_s, bad_oatcp_s = _detach_arms_tcp(getattr(osnap_sel, "arms_tcp", None))
                        o_ac_s = getattr(osnap_sel, "active_code", None)
                        bad_oac_s = o_ac_s is not None and (type(o_ac_s) is not str or not _is_valid_active_code_ast(o_ac_s))
                        # CAG safety guard: Enforce aggregate-vs-arm holding contradiction parity with `consume`
                        # across ALL owner-backed branches under `w86_optin`!
                        bad_oh_contra_s = bool(
                            o_h_s is not None
                            and o_ah_s is not None
                            and any(o_ah_s.values()) != o_h_s
                        )
                        owner_sel_parity_ok = (
                            owner_sel_parity_ok
                            and (not bad_oim_s)
                            and (not bad_oh_s)
                            and (not bad_oah_s)
                            and (not bad_oh_contra_s)
                            and (not bad_otcp_s)
                            and (not bad_oatcp_s)
                            and (not bad_oac_s)
                            and o_oe_s is not None
                            and det_sel_oe == o_oe_s
                            and det_sel_he is not None
                            and det_sel_he == o_he_s
                            and det_sel_ts is not None
                            and det_sel_ts == o_ts_s
                            and det_sel_ms is not None
                            and det_sel_ms == o_ms_s
                            and det_sel_im == o_im_s
                            and det_sel_h == o_h_s
                            and det_sel_ah == o_ah_s
                            and det_sel_tcp == o_tcp_s
                            and det_sel_atcp == o_atcp_s
                            and det_sel_ac == (o_ac_s if type(o_ac_s) is str else None)
                        )
                        if owner_sel_parity_ok:
                            det_sel_oe = o_oe_s
            except Exception:
                osnap_sel = None
                owner_sel_bad = True
                owner_sel_parity_ok = False
                bad_sac_sel = True
                bad_snap_tele_sel = True
        with self._lock:
            raw_entries = list(self._entries.values())
            # CAG safety guard: Preserve pre-lock `now_pre` on default-OFF & non-release CAG paths
            # for 100% `bf007c3` parity; clamp authoritative `auth_now_sel` inside `self._lock` for Depth-2 & planned release!
            auth_now_sel = max(now_pre, time.monotonic()) if rel_optin_sel else now_pre
            now = auth_now_sel if w86_optin_sel else now_pre
            pool_size_raw = len(raw_entries)
            owner_now_sel = self._authoritative_outcome_owner if rel_optin_sel else None
            owner_had_sel = bool(owner_sel is not None or owner_now_sel is not None)
            owner_outcome_sel: Any = None
            owner_sel_live_ok = True
            if rel_optin_sel and owner_had_sel:
                owner_sel_live_ok = (
                    (not owner_sel_bad)
                    and owner_sel_parity_ok
                    and owner_sel is not None
                    and owner_now_sel is owner_sel
                    and getattr(owner_sel, "_closed", None) is False
                    and getattr(owner_sel, "_context_invalidated", None) is False
                    and osnap_sel is not None
                    and getattr(owner_sel, "_live_snap", None) is osnap_sel
                )
                if owner_sel_live_ok:
                    owner_outcome_sel = getattr(owner_sel, "_prev_motion_outcome_tuple", None)
            elif rel_optin_sel and not owner_sel_parity_ok:
                owner_sel_live_ok = False
        # CAG safety guard: On standalone (`not owner_had_sel`) missing provenance (`None` obs_epoch/hard_epoch/turn_seq)
        # without malformed/contradictory telemetry, enter the per-entry loop so definitive `tcp_invalid`,
        # `hard_epoch_mismatch`, and `superseded_turn` evictions still run while valid entries skip non-destructively!
        standalone_missing_prov_sel = bool(
            (not owner_had_sel)
            and (not owner_sel_bad)
            and (not bad_snap_tele_sel)
            and (not bad_sac_sel)
            and (not bad_caller_ac_sel)
            and (det_sel_oe is None or det_sel_he is None or det_sel_ts is None)
            and (det_sel_ts is None or det_sel_ts > 0)
        )
        if w86_optin_sel and (not owner_sel_live_ok) and (not standalone_missing_prov_sel):
            return [], pool_size_raw
        # CAG safety guard: Under `w86_optin_sel` (`depth2_chain_enabled`), independently reject
        # explicit caller/snapshot `active_code` mismatches globally; under `rel_optin_sel` only, record `rel_ac_bad_sel`
        # so planned-release gating still fails closed without tightening unrelated CAG branches!
        rel_ac_bad_sel = bool(bad_caller_ac_sel)
        if rel_optin_sel:
            if active_code is not None and type(active_code) is not str:
                rel_ac_bad_sel = True
            elif owner_sel is not None:
                if active_code is not None and active_code != "" and active_code != det_sel_ac:
                    rel_ac_bad_sel = True
            elif (
                type(det_sel_ac) is str
                and det_sel_ac != ""
                and active_code is not None
                and active_code != ""
                and active_code != det_sel_ac
            ):
                rel_ac_bad_sel = True
        if w86_optin_sel and rel_ac_bad_sel:
            return [], pool_size_raw

        # CAG safety guard: Under owner-backed `w86_optin`, use authoritative owner `_prev_motion_outcome_tuple`
        # consistently with `consume` and fail closed on any contradictory caller-supplied `motion_outcome`!
        eff_outcome_sel: Any = motion_outcome
        if w86_optin_sel and owner_sel is not None:
            eff_outcome_sel = owner_outcome_sel
            if motion_outcome is not None and motion_outcome not in ((None, None), (None, None, None, None)):
                if _unpack_authenticated_motion_outcome(motion_outcome) != _unpack_authenticated_motion_outcome(owner_outcome_sel):
                    return [], pool_size_raw

        survivors: List[CAGCandidate] = []
        evicted_pairs: List[Tuple[_PoolEntry, str]] = []

        # NEW-02 & guard & guard: Authoritative live_snap for holding & TCP; ignore stale older obs_epoch
        # post_state_info, and NEVER let unversioned post_state_info mask holding flips OR TCP drift in live_snap!
        # CAG safety guard: Under CAG opt-in, evaluate ALL selection gates strictly on pre-lock detached locals
        # (never rereading mutable `live_snap.{hard_epoch,turn_seq,motion_seq,is_in_motion}` after parity check!).
        eff_sel_oe = det_sel_oe if w86_optin_sel else live_snap.obs_epoch
        eff_sel_he = det_sel_he if w86_optin_sel else live_snap.hard_epoch
        eff_sel_ts = det_sel_ts if w86_optin_sel else _strict_int(live_snap.turn_seq)
        eff_sel_ms = det_sel_ms if w86_optin_sel else _strict_int(live_snap.motion_seq)
        eff_sel_im = det_sel_im if w86_optin_sel else live_snap.is_in_motion
        live_holding = det_sel_h if w86_optin_sel else live_snap.holding
        live_arms_holding = (dict(det_sel_ah) if det_sel_ah is not None else None) if w86_optin_sel else live_snap.arms_holding
        live_tcp = det_sel_tcp if w86_optin_sel else live_snap.tcp_xyz
        live_arms_tcp = (dict(det_sel_atcp) if det_sel_atcp is not None else None) if w86_optin_sel else live_snap.arms_tcp
        post_holding_extra: Optional[bool] = None
        post_arms_holding_extra: Optional[Dict[str, Optional[bool]]] = None
        post_tcp_extra: Optional[Tuple[float, float, float]] = None
        post_arms_tcp_extra: Optional[Dict[str, Tuple[float, float, float]]] = None
        if post_state_info:
            pe = post_state_info.get("obs_epoch")
            post_is_older = isinstance(pe, int) and not isinstance(pe, bool) and eff_sel_oe is not None and pe < eff_sel_oe
            if not post_is_older:
                if isinstance(post_state_info.get("holding"), bool):
                    if live_holding is None:
                        live_holding = post_state_info.get("holding")
                    else:
                        post_holding_extra = post_state_info.get("holding")
                if isinstance(post_state_info.get("arms_holding"), Mapping):
                    if live_arms_holding is None:
                        live_arms_holding = dict(post_state_info["arms_holding"])
                    else:
                        post_arms_holding_extra = dict(post_state_info["arms_holding"])
                if isinstance(post_state_info.get("arms_tcp"), Mapping):
                    parsed_arms_tcp = dict(post_state_info["arms_tcp"])
                    if live_arms_tcp is None:
                        live_arms_tcp = parsed_arms_tcp
                    else:
                        post_arms_tcp_extra = parsed_arms_tcp
                if (
                    isinstance(post_state_info.get("tcp_xyz"), (list, tuple))
                    and len(post_state_info["tcp_xyz"]) >= 3
                ):
                    try:
                        parsed_tcp = (
                            float(post_state_info["tcp_xyz"][0]),
                            float(post_state_info["tcp_xyz"][1]),
                            float(post_state_info["tcp_xyz"][2]),
                        )
                        if live_tcp is None:
                            live_tcp = parsed_tcp
                        else:
                            post_tcp_extra = parsed_tcp
                    except (TypeError, ValueError):
                        pass

        arms_holding_bool: Optional[Dict[str, bool]] = (
            {str(k): bool(v) for k, v in live_arms_holding.items() if isinstance(v, bool)}
            if live_arms_holding
            else None
        )

        eff_sa_sel = bool(self._cfg.single_arm_topology and rel_optin_sel)
        planned_rel_arms_sel: Optional[FrozenSet[str]] = None
        grasp_otc_arms_sel: Optional[FrozenSet[str]] = None
        grasp_closed_arms_sel: Optional[FrozenSet[str]] = None
        rel_intent_sel = False
        owner_ac_mismatch_sel = False
        if rel_optin_sel:
            raw_snap_ac = det_sel_ac
            # CAG safety guard: Extract snapshot release AST, monotonic open-then-close
            # grasp arms, and conservative release intent whenever `rel_optin_sel` is active!
            if type(raw_snap_ac) is str and raw_snap_ac != "":
                planned_rel_arms_sel, grasp_otc_arms_sel, grasp_closed_arms_sel = _analyze_gripper_ast(
                    raw_snap_ac, allow_single_arm=eff_sa_sel
                )
                rel_intent_sel = bool(planned_rel_arms_sel) or _code_has_release_intent(raw_snap_ac)
                if active_code is not None and (
                    type(active_code) is not str or (active_code != "" and active_code != raw_snap_ac)
                ):
                    owner_ac_mismatch_sel = True
            elif owner_sel is None and type(active_code) is str and active_code != "":
                planned_rel_arms_sel, grasp_otc_arms_sel, grasp_closed_arms_sel = _analyze_gripper_ast(
                    active_code, allow_single_arm=eff_sa_sel
                )
                rel_intent_sel = bool(planned_rel_arms_sel) or _code_has_release_intent(active_code)

        for ent in raw_entries:
            is_d2_ent = ent.branch_type in _DEPTH2_BRANCH_TYPES
            ent_rel_eligible_sel = (ent.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
                is_d2_ent and self._cfg.depth2_chain_enabled
            )
            ent_rel_or_exp_sel = ent_rel_eligible_sel or (ent.branch_type in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES)
            # CAG safety guard: Check unified `rel_or_exp` owner validity, malformed/
            # contradictory snapshot telemetry (`bad_snap_tele_sel`), malformed `active_code` (`bad_sac_sel`), AND
            # contradictory/malformed caller `active_code` non-destructively AHEAD of evictions (standalone + owner)!
            if rel_optin_sel and ent_rel_or_exp_sel and (
                (owner_had_sel and (not owner_sel_live_ok))
                or bad_snap_tele_sel
                or bad_sac_sel
                or rel_ac_bad_sel
                or owner_ac_mismatch_sel
            ):
                continue
            # CAG safety guard: Unconditionally evict intrinsically invalid-TCP candidates (`ent.tcp_invalid=True`)
            # right after authoritative snapshot validation, BEFORE all early OTC/in-motion/recovery skips!
            if ent.tcp_invalid:
                evicted_pairs.append((ent, "tcp_drift"))
                continue
            ent_otc_preserve_branch_sel = (ent.branch_type in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES) or (
                is_d2_ent and self._cfg.depth2_chain_enabled and ent.depth2_promoted
            )
            ent_grasp_otc_prov_sel = bool(
                grasp_otc_arms_sel
                and owner_sel_live_ok
                and (not rel_ac_bad_sel)
                and (not owner_ac_mismatch_sel)
                and det_sel_he is not None
                and ent.hard_epoch == det_sel_he
                and det_sel_ts is not None
                and det_sel_ts > 0
                and ent.turn_seq == det_sel_ts
                and det_sel_ms is not None
                and det_sel_ms > 0
                and ent.motion_seq > 0
                and ent.motion_seq == det_sel_ms
                and det_sel_oe is not None
                and ent.obs_epoch <= det_sel_oe
            )
            ent_otc_struct_sel = bool(
                rel_optin_sel
                and ent_otc_preserve_branch_sel
                and grasp_otc_arms_sel
                and _is_verified_empty_grasp_match(
                    ent,
                    grasp_otc_arms_sel,
                    det_sel_h,
                    det_sel_ah,
                    single_arm_topology=eff_sa_sel,
                    closed_arms=grasp_closed_arms_sel,
                    require_live_closed=False,
                )
            )
            ent_otc_live_closed_sel = bool(
                ent_otc_struct_sel
                and _is_verified_empty_grasp_match(
                    ent,
                    grasp_otc_arms_sel,
                    det_sel_h,
                    det_sel_ah,
                    single_arm_topology=eff_sa_sel,
                    closed_arms=grasp_closed_arms_sel,
                )
            )
            # CAG safety guard: Precompute intrinsic spawn-TCP & Depth-2 holding-baseline usability UPFRONT
            # BEFORE any early non-destructive skip (OTC, Depth-2 in-motion, planned-release in-motion, holding, TCP)
            # so intrinsically unusable candidates (`tcp_invalid=True` or missing/non-finite required spawn TCP or
            # unusable Depth-2 baseline) are ALWAYS destructively evicted instead of preserved!
            deep_action_cross_turn_pre = bool(
                self._cfg.dual_speed_enabled
                and ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                and ent.kind != "perception"
                and eff_sel_ts is not None
                and ent.turn_seq < eff_sel_ts
            )
            ent_cand_spawn_tcp_ok_sel = bool(
                (not ent.tcp_invalid)
                and (
                    all(_is_finite_xyz(v) for v in ent.arms_tcp_at_spawn.values())
                    if ent.arms_tcp_at_spawn
                    else _is_finite_xyz(ent.tcp_at_spawn)
                )
            )
            ent_cand_hold_base_ok_sel = bool(
                (not is_d2_ent)
                or self._has_usable_holding_baseline(
                    ent.holding_at_spawn,
                    ent.arms_holding_at_spawn,
                    single_arm_topology=eff_sa_sel,
                )
            )
            ent_rel_drop_pre = bool(
                rel_optin_sel
                and (
                    (ent.holding_at_spawn is True and ent.expected_holding is False)
                    or any(
                        prev is True and (ent.expected_arms_holding or {}).get(arm) is False
                        for arm, prev in (ent.arms_holding_at_spawn or {}).items()
                    )
                )
            )
            ent_need_tcp_anchor_pre = bool(
                (is_d2_ent and self._cfg.depth2_chain_enabled)
                or deep_action_cross_turn_pre
                or ent.has_relative_goto
                or ent_rel_drop_pre
                or (
                    self._cfg.allow_planned_release_handoff
                    and ent_rel_eligible_sel
                    and bool(planned_rel_arms_sel)
                    and not ent_otc_struct_sel
                )
                or (
                    (
                        w86_optin_sel
                        or ent_otc_struct_sel
                        or (rel_optin_sel and ent_rel_or_exp_sel and owner_sel is not None)
                    )
                    and ent.is_fresh
                )
            )
            ent_cand_tcp_usable_pre = bool(
                (not ent.tcp_invalid)
                and ((not ent_need_tcp_anchor_pre) or ent_cand_spawn_tcp_ok_sel)
            )
            # CAG safety guard: Exact 1-to-1 mirror of `consume`'s upfront obsolescence order (`hard_epoch_mismatch`,
            # `depth2_disabled`, `superseded_turn` accounting for `deep_max_turn_age`) AHEAD of BOTH early OTC and
            # `det_sel_he is None` non-destructive skips so missing `hard_epoch` can never mask superseded turns!
            max_valid_turn_pre = ent.turn_seq + (
                int(self._cfg.deep_max_turn_age)
                if (self._cfg.dual_speed_enabled and ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES)
                else 0
            )
            enforce_turn_pre = bool(
                w86_optin_sel
                or is_d2_ent
                or ent_rel_drop_pre
                or (self._cfg.dual_speed_enabled and ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES)
            )
            if w86_optin_sel or rel_optin_sel:
                if det_sel_he is not None and ent.hard_epoch != det_sel_he:
                    evicted_pairs.append((ent, "hard_epoch_mismatch"))
                    continue
                if is_d2_ent and (not self._cfg.depth2_chain_enabled or not ent.depth2_promoted):
                    evicted_pairs.append((ent, "depth2_disabled"))
                    continue
                if (
                    enforce_turn_pre
                    and det_sel_ts is not None
                    and det_sel_ts > 0
                    and (ent.turn_seq <= 0 or det_sel_ts > max_valid_turn_pre)
                ):
                    evicted_pairs.append((ent, "superseded_turn"))
                    continue
            # CAG safety guard: Exclude structurally matching OTC entries non-destructively AHEAD of
            # Depth-2/holding evictions whenever motion is not settled, provenance doesn't match, OR live grasp
            # verification (`require_live_closed=True`) is unconfirmed — ONLY if candidate itself has usable spawn
            # TCP/baseline AND is NOT definitively obsolete (using identical `enforce_turn_pre` as `consume`)!
            if (
                ent_otc_struct_sel
                and ent_cand_tcp_usable_pre
                and ent_cand_hold_base_ok_sel
                and (det_sel_he is None or det_sel_he == ent.hard_epoch)
                and ((not enforce_turn_pre) or det_sel_ts is None or det_sel_ts <= max_valid_turn_pre)
                and (
                    det_sel_im is not False or (not ent_grasp_otc_prov_sel) or (not ent_otc_live_closed_sel)
                )
            ):
                continue
            # CAG safety guard: Under `rel_optin_sel`, skip ONLY missing `hard_epoch` (`det_sel_he is None`)
            # AHEAD of `hard_epoch_mismatch` so a definitively mismatched `hard_epoch` is NEVER masked by missing `obs_epoch`/`turn_seq`!
            ent_needs_prov_sel = bool(
                w86_optin_sel
                or is_d2_ent
                or ent_rel_drop_pre
                or (self._cfg.allow_planned_release_handoff and ent_rel_eligible_sel and bool(planned_rel_arms_sel))
                or (owner_sel is not None)
            )
            if (
                rel_optin_sel
                and (ent_rel_or_exp_sel or w86_optin_sel)
                and ent_cand_tcp_usable_pre
                and ent_cand_hold_base_ok_sel
                and det_sel_he is None
            ):
                continue
            # 1. Hard epoch & Depth-2 feature/turn gate & TTL & RGB/obs future/age -> permanently evict from pool
            if ent.hard_epoch != eff_sel_he:
                evicted_pairs.append((ent, "hard_epoch_mismatch"))
                continue
            if is_d2_ent and (not self._cfg.depth2_chain_enabled or not ent.depth2_promoted):
                evicted_pairs.append((ent, "depth2_disabled"))
                continue
            # CAG safety guard: Skip missing `turn_seq`/`obs_epoch` for provenance-requiring entries
            # ONLY when `turn_seq` is NOT definitively superseded (`det_sel_ts <= max_valid_turn_sel`, accounting for
            # `deep_max_turn_age` on dual-speed `deep_subgoal_next`!)
            max_valid_turn_sel = ent.turn_seq + (
                int(self._cfg.deep_max_turn_age)
                if (self._cfg.dual_speed_enabled and ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES)
                else 0
            )
            if (
                rel_optin_sel
                and (ent_rel_or_exp_sel or w86_optin_sel)
                and ent_needs_prov_sel
                and (not is_d2_ent or owner_sel is not None)
                and ent_cand_tcp_usable_pre
                and ent_cand_hold_base_ok_sel
                and (det_sel_ts is None or det_sel_ts <= max_valid_turn_sel)
                and (
                    (not (is_d2_ent or ent_rel_drop_pre or (self._cfg.allow_planned_release_handoff and ent_rel_eligible_sel and bool(planned_rel_arms_sel))))
                    or (det_sel_ms is None or det_sel_ms <= ent.motion_seq)
                )
                and (det_sel_ts is None or det_sel_oe is None)
            ):
                continue
            # CAG safety guard: For intrinsically valid planned-release candidates (matching
            # `hard_epoch`, valid spawn TCP & holding baseline, positive `turn_seq`/`motion_seq`), skip
            # non-destructively AHEAD of `superseded_turn` AND `ast_rel_unmet_sel`/`_holding_flipped` ONLY when
            # `turn_seq` and `motion_seq` are NOT definitively superseded (`<=`), while snapshot provenance is
            # missing (`None`) or stale (`<`) — 100% parity with `consume`!
            if (
                self._cfg.allow_planned_release_handoff
                and ent_rel_eligible_sel
                and (bool(planned_rel_arms_sel) or ent_rel_drop_pre)
                and (not is_d2_ent or owner_sel is not None)
                and (not rel_ac_bad_sel)
                and (not owner_ac_mismatch_sel)
                and ent_cand_spawn_tcp_ok_sel
                and ent_cand_hold_base_ok_sel
                and ent.motion_seq > 0
                and ent.turn_seq > 0
                and (det_sel_ts is None or det_sel_ts <= ent.turn_seq)
                and (det_sel_ms is None or det_sel_ms <= ent.motion_seq)
                and (
                    det_sel_ms is None
                    or det_sel_im is None
                    or det_sel_oe is None
                    or det_sel_ts is None
                    or det_sel_oe < ent.obs_epoch
                    or det_sel_ms < ent.motion_seq
                    or det_sel_ts < ent.turn_seq
                )
            ):
                continue
            # CAG safety guard: Depth-2 strictly requires a live authoritative owner, positive
            # exact matching turn, `motion_seq`, and settled motion (`eff_sel_im is False`) (100% parity with `consume`!)
            if is_d2_ent:
                if (
                    owner_sel is None
                    or (not owner_sel_live_ok)
                    or eff_sel_ts is None
                    or eff_sel_ts <= 0
                    or ent.turn_seq <= 0
                    or ent.turn_seq != eff_sel_ts
                    or eff_sel_ms is None
                    or eff_sel_ms <= 0
                    or ent.motion_seq <= 0
                    or ent.motion_seq != eff_sel_ms
                    or eff_sel_oe is None
                    or ent.obs_epoch > eff_sel_oe
                ):
                    evicted_pairs.append((ent, "superseded_turn"))
                    continue
                # CAG safety guard: When Depth-2 provenance matches and only motion settlement is pending
                # (`eff_sel_im is not False`), preserve non-destructively ONLY if candidate spawn TCP & baseline are usable!
                if eff_sel_im is not False and ent_cand_tcp_usable_pre and ent_cand_hold_base_ok_sel:
                    continue
            is_deep_dual = (
                self._cfg.dual_speed_enabled
                and ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            )
            # POOL-guard: Unconditionally fail closed on missing/zero/negative/future/over-age turn_seq for deep_subgoal_next!
            if is_deep_dual:
                if (
                    eff_sel_ts is None
                    or eff_sel_ts <= 0
                    or ent.turn_seq <= 0
                    or ent.turn_seq > eff_sel_ts
                    or (eff_sel_ts - ent.turn_seq) > self._cfg.deep_max_turn_age
                ):
                    evicted_pairs.append((ent, "superseded_turn"))
                    continue
            elif w86_optin_sel:
                # CAG safety guard: Parity across `select_eligible`, `count_healthy_ready`, & `consume` —
                # under `w86_optin`, EVERY non-dual-speed entry (owner-backed or standalone) requires positive exact `turn_seq`!
                if (
                    eff_sel_ts is None
                    or eff_sel_ts <= 0
                    or ent.turn_seq <= 0
                    or ent.turn_seq != eff_sel_ts
                ):
                    evicted_pairs.append((ent, "superseded_turn"))
                    continue
            eff_ttl_sel = (
                min(float(self._cfg.ttl_s), float(self._cfg.depth2_max_ttl_s))
                if is_d2_ent
                else float(self._cfg.ttl_s)
            )
            ent_exp_hold_branch_sel = (ent.branch_type in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES) or (
                is_d2_ent and self._cfg.depth2_chain_enabled
            )
            # CAG safety guard: Use lock-captured `auth_now_sel` for future-timestamp & age checks on
            # release-eligible AND expected-holding-eligible branches under `rel_optin_sel` so concurrently admitted
            # `fast_nominal`/`contingency_grasp_ok` candidates are never evicted as future against pre-lock `now_pre`!
            ent_now_sel = auth_now_sel if (rel_optin_sel and (ent_rel_eligible_sel or ent_exp_hold_branch_sel)) else now
            if (
                (not math.isfinite(ent.done_ts))
                or ent.done_ts <= 0.0
                or ent.done_ts > ent_now_sel
                or (ent_now_sel - ent.done_ts) > eff_ttl_sel
                or (is_d2_ent and ((not math.isfinite(ent.spawn_ts)) or ent.spawn_ts <= 0.0 or ent.spawn_ts > ent_now_sel or (ent_now_sel - ent.spawn_ts) > float(self._cfg.depth2_max_ttl_s)))
            ):
                evicted_pairs.append((ent, "ttl_expired"))
                continue
            # guard: ALWAYS reject future/negative/non-finite timestamps even for synthetic contingencies!
            if (not math.isfinite(ent.rgb_ts)) or ent.rgb_ts < 0.0 or ent.rgb_ts > ent_now_sel:
                evicted_pairs.append((ent, "obs_too_old"))
                continue
            if (not math.isfinite(ent.obs_ts)) or ent.obs_ts < 0.0 or ent.obs_ts > ent_now_sel:
                evicted_pairs.append((ent, "obs_too_old"))
                continue
            # v3.9.1 (guard) & CAG safety guard: Exclude Depth-2 from synthetic no-RGB obs-age exemption
            # and mirror `consume`'s authoritative synthetic-turn rejection under `rel_optin_sel`!
            owner_turn_cont_ok_sel = True
            if (w86_optin_sel or (rel_optin_sel and (ent_rel_eligible_sel or ent_exp_hold_branch_sel))) and owner_had_sel:
                owner_turn_cont_ok_sel = bool(
                    owner_sel_live_ok and det_sel_ts is not None and det_sel_ts > 0 and ent.turn_seq == det_sel_ts
                )
            if (
                (not owner_turn_cont_ok_sel)
                and ent.used_synthetic_no_rgb
                and (not ent.is_fresh)
                and (not is_d2_ent)
                and (ent.branch_type not in _DEEP_SUBGOAL_BRANCH_TYPES)
            ):
                evicted_pairs.append((ent, "superseded_turn"))
                continue
            active_turn_contingency = (
                (not is_d2_ent)
                and (ent.used_synthetic_no_rgb is True)
                and (not ent.is_fresh)
                and ent.turn_seq > 0
                and (eff_sel_ts is not None)
                and (ent.turn_seq == eff_sel_ts)
                and owner_turn_cont_ok_sel
            )
            # POOL-guard: Enforce `deep_max_obs_age_s` directly for `deep_subgoal_next` (NEVER `max(max_obs_age_s, deep_max_obs_age_s)`)!
            eff_entry_obs_age = (
                float(self._cfg.deep_max_obs_age_s)
                if is_deep_dual
                else float(self._cfg.max_obs_age_s)
            )
            if not active_turn_contingency:
                # guard: Non-synthetic candidates MUST have strictly positive obs_ts & rgb_ts within max_obs_age_s!
                if (not ent.used_synthetic_no_rgb) and (ent.rgb_ts <= 0.0 or ent.obs_ts <= 0.0):
                    evicted_pairs.append((ent, "obs_too_old"))
                    continue
                if ent.rgb_ts > 0.0 and (ent_now_sel - ent.rgb_ts) > eff_entry_obs_age:
                    evicted_pairs.append((ent, "obs_too_old"))
                    continue
                if ent.obs_ts > 0.0 and (ent_now_sel - ent.obs_ts) > eff_entry_obs_age:
                    evicted_pairs.append((ent, "obs_too_old"))
                    continue

            # 2. Holding flip & CAG/3 deterministic physical outcome gates (single & dual-arm; checks BOTH live_snap & non-older post_state_info!)
            ent_rel_arms: Optional[FrozenSet[str]] = None
            ent_grasp_otc_ok_sel = False
            if ent.is_fresh or ent.branch_type in _FAST_NOMINAL_BRANCH_TYPES or ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES or (is_d2_ent and self._cfg.depth2_chain_enabled):
                ent_rel_eligible = (ent.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
                    is_d2_ent and self._cfg.depth2_chain_enabled
                )
                # CAG safety guard: Separate planned-release provenance/AST/freshness
                # from settlement (`det_sel_im is False`) and skip matching in-motion candidates non-destructively!
                ent_rel_base_sel = bool(
                    self._cfg.allow_planned_release_handoff
                    and owner_sel_live_ok
                    and (not rel_ac_bad_sel)
                    and planned_rel_arms_sel
                    and (not owner_ac_mismatch_sel)
                    and ent_rel_eligible
                    and det_sel_ms is not None
                    and det_sel_ms > 0
                    and ent.motion_seq > 0
                    and ent.motion_seq == det_sel_ms
                    and det_sel_oe is not None
                    and ent.obs_epoch <= det_sel_oe
                    and ent.hard_epoch == det_sel_he
                    and ent.turn_seq > 0
                    and det_sel_ts is not None
                    and ent.turn_seq == det_sel_ts
                    and ent.done_ts <= auth_now_sel
                    and ent.obs_ts <= auth_now_sel
                    and ent.rgb_ts <= auth_now_sel
                    and (auth_now_sel - ent.done_ts) <= eff_ttl_sel
                    and (
                        active_turn_contingency
                        or (
                            (ent.rgb_ts <= 0.0 or (auth_now_sel - ent.rgb_ts) <= eff_entry_obs_age)
                            and (ent.obs_ts <= 0.0 or (auth_now_sel - ent.obs_ts) <= eff_entry_obs_age)
                        )
                    )
                )
                ent_needs_rel_auth_sel = self._candidate_needs_release_auth(
                    ent,
                    det_sel_h if det_sel_h is not None else live_holding,
                    det_sel_ah if det_sel_ah is not None else live_arms_holding,
                    planned_rel_arms_sel,
                    single_arm_topology=eff_sa_sel,
                    extra_holding=post_holding_extra if post_holding_extra is not None else live_holding,
                    extra_arms_holding=post_arms_holding_extra if post_arms_holding_extra is not None else live_arms_holding,
                )
                ent_rel_arms = planned_rel_arms_sel if (ent_rel_base_sel and det_sel_im is False) else None
                if ent_rel_base_sel and ent_needs_rel_auth_sel and det_sel_im is not False and ent_cand_tcp_usable_pre and ent_cand_hold_base_ok_sel:
                    continue
                is_deep_ent_sel = ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
                ent_grasp_otc_ok_sel = bool(
                    ent_grasp_otc_prov_sel
                    and det_sel_im is False
                    and _is_verified_empty_grasp_match(
                        ent,
                        grasp_otc_arms_sel,
                        det_sel_h,
                        det_sel_ah,
                        single_arm_topology=eff_sa_sel,
                        closed_arms=grasp_closed_arms_sel,
                    )
                )
                # CAG R78/R81/R90/R91 & CAG: Gate `rel_intent_sel` strictly when `ent_needs_rel_auth_sel`
                # (actual/expected `True -> False` drop or explicit planned release while holding), NEVER evicting
                # unchanged `False -> False`, `False -> True`, or steady `True -> True` cells on `grip='open'`/`print`/`if`/`measure`!
                ast_rel_unmet_sel = bool(
                    rel_optin_sel
                    and ent_rel_eligible
                    and (
                        (rel_intent_sel and ent_needs_rel_auth_sel and not ent_grasp_otc_ok_sel)
                        or rel_ac_bad_sel
                        or owner_ac_mismatch_sel
                    )
                    and ent_rel_arms is None
                )
                ent_has_hold_drop_sel = bool(
                    rel_optin_sel
                    and (
                        (ent.holding_at_spawn is True and ent.expected_holding is False)
                        or any(
                            prev is True and (ent.expected_arms_holding or {}).get(arm) is False
                            for arm, prev in (ent.arms_holding_at_spawn or {}).items()
                        )
                    )
                )
                # CAG safety guard: Evaluate Depth-2, planned-release,
                # `w86_optin_sel`, AND owner-backed `rel_optin_sel and ent_rel_or_exp_sel` holding-baseline entries
                # strictly on pre-`post_state_info` detached telemetry (1-to-1 parity with `consume`)!
                owner_has_hold_sel = (det_sel_h is not None) or (det_sel_ah is not None)
                ent_has_hold_base_sel = (
                    (ent.holding_at_spawn is not None)
                    or any(sv is not None for sv in (ent.arms_holding_at_spawn or {}).values())
                    or (ent.expected_holding is not None)
                    or any(sv is not None for sv in (ent.expected_arms_holding or {}).values())
                )
                owner_rel_exp_hold_sel = bool(
                    rel_optin_sel and ent_rel_or_exp_sel and owner_sel is not None and ent_has_hold_base_sel
                )
                is_strict_hold_sel = bool(
                    is_d2_ent
                    or ent_rel_arms is not None
                    or ent_has_hold_drop_sel
                    or owner_rel_exp_hold_sel
                    or (w86_optin_sel and (is_deep_ent_sel or owner_sel is not None or ent_has_hold_base_sel))
                )
                hold_chk_sel = det_sel_h if is_strict_hold_sel else live_holding
                ahold_chk_sel = det_sel_ah if is_strict_hold_sel else live_arms_holding
                missing_d2_hold_sel = (
                    is_d2_ent
                    and (
                        (
                            not self._has_usable_holding_baseline(
                                ent.holding_at_spawn,
                                ent.arms_holding_at_spawn,
                                single_arm_topology=eff_sa_sel,
                            )
                        )
                        or (hold_chk_sel is None and ahold_chk_sel is None)
                    )
                ) or (
                    (ent_rel_arms is not None or ent_has_hold_drop_sel)
                    and ((not owner_sel_live_ok) or (hold_chk_sel is None and ahold_chk_sel is None))
                ) or (
                    w86_optin_sel and is_deep_ent_sel and (det_sel_h is None and det_sel_ah is None)
                ) or (
                    (w86_optin_sel or owner_rel_exp_hold_sel) and (not owner_has_hold_sel) and ent_has_hold_base_sel
                )
                # CAG safety guard: Mirror R63/R65 `consume` non-destructive skip when snapshot omits required holding
                # fields (`holding=None` when scalar baseline exists, or missing required `arms_holding` keys) BEFORE
                # queuing permanent `holding_flipped` eviction — ONLY when candidate itself has valid spawn TCP & baseline!
                ent_cand_tcp_usable_sel = bool(
                    (not ent.tcp_invalid)
                    and (
                        (
                            not (
                                ent_need_tcp_anchor_pre
                                or ent_rel_arms is not None
                                or ent_has_hold_drop_sel
                                or (ent_grasp_otc_ok_sel and ent.is_fresh)
                            )
                        )
                        or ent_cand_spawn_tcp_ok_sel
                    )
                )
                incomplete_snap_hold_sel = bool(
                    (is_strict_hold_sel or (rel_optin_sel and ent_rel_or_exp_sel))
                    and ent_cand_tcp_usable_sel
                    and (
                        (
                            (ent.holding_at_spawn is not None or ent.expected_holding is not None)
                            and hold_chk_sel is None
                        )
                        or (
                            any(sv is not None for sv in (ent.arms_holding_at_spawn or {}).values())
                            and (
                                ahold_chk_sel is None
                                or any(
                                    ahold_chk_sel.get(ak) is None
                                    for ak, sv in (ent.arms_holding_at_spawn or {}).items()
                                    if sv is not None
                                )
                            )
                        )
                        or (
                            any(sv is not None for sv in (ent.expected_arms_holding or {}).values())
                            and (
                                ahold_chk_sel is None
                                or any(
                                    ahold_chk_sel.get(ak) is None
                                    for ak, sv in (ent.expected_arms_holding or {}).items()
                                    if sv is not None
                                )
                            )
                        )
                        or (
                            (is_d2_ent or ent_rel_arms is not None or ent_has_hold_drop_sel or (w86_optin_sel and is_deep_ent_sel))
                            and hold_chk_sel is None
                            and ahold_chk_sel is None
                        )
                    )
                    and (
                        (not is_d2_ent)
                        or self._has_usable_holding_baseline(
                            ent.holding_at_spawn,
                            ent.arms_holding_at_spawn,
                            single_arm_topology=eff_sa_sel,
                        )
                    )
                )
                if incomplete_snap_hold_sel and (not ast_rel_unmet_sel):
                    continue
                flipped_live = (
                    ast_rel_unmet_sel
                    or missing_d2_hold_sel
                    or self._holding_flipped(
                        ent,
                        hold_chk_sel,
                        ahold_chk_sel,
                        planned_release_arms=ent_rel_arms,  # type: ignore[arg-type]
                        single_arm_topology=eff_sa_sel,
                        allow_depth2=bool(self._cfg.depth2_chain_enabled),
                    )
                    or (
                        is_strict_hold_sel
                        and (live_holding != hold_chk_sel or live_arms_holding != ahold_chk_sel)
                        and self._holding_flipped(
                            ent,
                            live_holding,
                            live_arms_holding,
                            planned_release_arms=ent_rel_arms,  # type: ignore[arg-type]
                            single_arm_topology=eff_sa_sel,
                            allow_depth2=bool(self._cfg.depth2_chain_enabled),
                        )
                    )
                )
                flipped_post = (
                    (post_holding_extra is not None or post_arms_holding_extra is not None)
                    and self._holding_flipped(
                        ent,  # type: ignore[arg-type]
                        post_holding_extra if post_holding_extra is not None else live_holding,
                        post_arms_holding_extra if post_arms_holding_extra is not None else live_arms_holding,
                        planned_release_arms=ent_rel_arms,
                        single_arm_topology=eff_sa_sel,
                        allow_depth2=bool(self._cfg.depth2_chain_enabled),
                    )
                )
                if flipped_live or flipped_post:
                    evicted_pairs.append((ent, "holding_flipped"))
                    continue

            if ent.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                # guard, guard & guard / CAG safety guard: Deterministic hard gate on detached locals & authoritative outcome!
                m_blk_gf, m_rch_gf, orig_he_gf, orig_ms_gf = _unpack_authenticated_motion_outcome(eff_outcome_sel)
                gf_terminal = ((eff_sel_im is False) if w86_optin_sel else (not eff_sel_im)) or (
                    ((not w86_optin_sel) or (owner_sel is not None))
                    and orig_he_gf is not None
                    and orig_he_gf == eff_sel_he
                    and orig_ms_gf is not None
                    and eff_sel_ms is not None
                    and orig_ms_gf == eff_sel_ms
                    and (m_blk_gf is not None or m_rch_gf is not None)
                )
                same_gf_motion = (
                    eff_sel_ms is not None
                    and eff_sel_ms > 0
                    and ent.motion_seq == eff_sel_ms
                    and ent.hard_epoch == eff_sel_he
                    and gf_terminal
                )
                # CAG safety guard: Under `w86_optin_sel` (both owner-backed & standalone), evaluate primary
                # grasp-fail holding gate strictly against pre-`post_state_info` detached snapshot telemetry and apply
                # `post_state_info` strictly as an additional rejection check!
                gf_hold_primary = det_sel_h if w86_optin_sel else live_holding
                gf_ahold_primary = det_sel_ah if w86_optin_sel else live_arms_holding
                gf_live_ok = (
                    same_gf_motion
                    and _grasp_fail_outcome_matched(ent, gf_hold_primary, gf_ahold_primary)
                    and (not self._holding_flipped(ent, gf_hold_primary, gf_ahold_primary))  # type: ignore[arg-type]
                )
                gf_post_ok = True
                if (
                    w86_optin_sel
                    and (live_holding != gf_hold_primary or live_arms_holding != gf_ahold_primary)
                ):
                    gf_post_ok = _grasp_fail_outcome_matched(ent, live_holding, live_arms_holding) and (
                        not self._holding_flipped(ent, live_holding, live_arms_holding)  # type: ignore[arg-type]
                    )
                if gf_post_ok and (post_holding_extra is not None or post_arms_holding_extra is not None):
                    eff_ph = post_holding_extra if post_holding_extra is not None else live_holding
                    eff_pah = post_arms_holding_extra if post_arms_holding_extra is not None else live_arms_holding
                    gf_post_ok = _grasp_fail_outcome_matched(ent, eff_ph, eff_pah) and (
                        not self._holding_flipped(ent, eff_ph, eff_pah)  # type: ignore[arg-type]
                    )
                if not (gf_live_ok and gf_post_ok):
                    # Permanently evict if confirmed holding=True on target arm(s) (or global when unqualified); else skip fail-closed
                    target_confirmed_true = (
                        any(
                            (live_arms_holding is not None and live_arms_holding.get(ak) is True)
                            or (post_arms_holding_extra is not None and post_arms_holding_extra.get(ak) is True)
                            for ak in ent.expected_arms_holding
                        )
                        if ent.expected_arms_holding
                        else (live_holding is True or post_holding_extra is True)
                    )
                    if target_confirmed_true:
                        evicted_pairs.append((ent, "outcome_mismatch"))
                    continue

            if ent.branch_type in _BLOCKED_RETRACT_BRANCH_TYPES:
                # CAG safety guard: Under `w86_optin`, exclude standalone blocked-retract entries when no authoritative
                # outcome owner exists (100% parity with `consume`, preserving default-OFF!).
                if w86_optin_sel and owner_sel is None:
                    continue
                # guard / CAG safety guard: Deterministic hard gate on detached locals & authoritative outcome!
                m_blk, m_rch, orig_he, orig_ms = _unpack_authenticated_motion_outcome(eff_outcome_sel)
                same_motion = (
                    eff_sel_ms is not None
                    and eff_sel_ms > 0
                    and ent.motion_seq == eff_sel_ms
                    and orig_he is not None
                    and orig_he == eff_sel_he
                    and orig_he == ent.hard_epoch
                    and orig_ms is not None
                    and orig_ms == eff_sel_ms
                )
                if not (same_motion and _blocked_retract_outcome_matched(m_blk, m_rch)):
                    if same_motion and (m_blk is False and m_rch is True):
                        evicted_pairs.append((ent, "outcome_mismatch"))
                    continue
                # CAG safety guard: Mirror `consume`'s owner-backed blocked-retract holding consistency check
                # under `w86_optin` before ranking/dedup so unconsumable blocked-retract entries cannot displace hits!
                if w86_optin_sel and owner_sel is not None:
                    br_owner_has_hold = (det_sel_h is not None) or (det_sel_ah is not None)
                    br_has_baseline = (
                        (ent.holding_at_spawn is not None)
                        or any(sv is not None for sv in (ent.arms_holding_at_spawn or {}).values())
                        or (ent.expected_holding is not None)
                        or any(sv is not None for sv in (ent.expected_arms_holding or {}).values())
                    )
                    # CAG safety guard: Mirror non-destructive skip when snapshot omits required holding fields
                    # for a blocked-retract candidate carrying a holding baseline — ONLY if candidate spawn TCP is usable!
                    br_cand_tcp_usable_sel = bool(
                        (not ent.tcp_invalid)
                        and ((not ent_need_tcp_anchor_pre) or ent_cand_spawn_tcp_ok_sel)
                    )
                    br_incomplete_snap_hold = bool(
                        br_has_baseline
                        and br_cand_tcp_usable_sel
                        and (
                            (not br_owner_has_hold)
                            or (
                                (ent.holding_at_spawn is not None or ent.expected_holding is not None)
                                and det_sel_h is None
                            )
                            or (
                                any(sv is not None for sv in (ent.arms_holding_at_spawn or {}).values())
                                and (
                                    det_sel_ah is None
                                    or any(
                                        det_sel_ah.get(ak) is None
                                        for ak, sv in (ent.arms_holding_at_spawn or {}).items()
                                        if sv is not None
                                    )
                                )
                            )
                            or (
                                any(sv is not None for sv in (ent.expected_arms_holding or {}).values())
                                and (
                                    det_sel_ah is None
                                    or any(
                                        det_sel_ah.get(ak) is None
                                        for ak, sv in (ent.expected_arms_holding or {}).items()
                                        if sv is not None
                                    )
                                )
                            )
                        )
                    )
                    if br_incomplete_snap_hold:
                        continue
                    br_flipped = (
                        ((not br_owner_has_hold) and br_has_baseline)
                        or (
                            br_owner_has_hold
                            and self._holding_flipped(
                                ent,
                                det_sel_h,
                                det_sel_ah,
                                single_arm_topology=eff_sa_sel,
                                allow_depth2=bool(self._cfg.depth2_chain_enabled),
                            )
                        )
                        or (
                            (post_holding_extra is not None or post_arms_holding_extra is not None)
                            and self._holding_flipped(
                                ent,  # type: ignore[arg-type]
                                post_holding_extra if post_holding_extra is not None else det_sel_h,
                                post_arms_holding_extra if post_arms_holding_extra is not None else det_sel_ah,
                                single_arm_topology=eff_sa_sel,
                                allow_depth2=bool(self._cfg.depth2_chain_enabled),
                            )
                        )
                    )
                    if br_flipped:
                        evicted_pairs.append((ent, "holding_flipped"))
                        continue

            # 3. Single-arm & dual-arm TCP drift guard on live_fresh_*, relative goto, cross-turn deep_subgoal_next,
            # Depth-2, AND opt-in planned-release handoffs (100% parity with `consume`!)
            deep_action_cross_turn = (
                is_deep_dual
                and ent.kind != "perception"
                and eff_sel_ts is not None
                and ent.turn_seq < eff_sel_ts
            )
            is_planned_rel_sel = bool(
                rel_optin_sel
                and (
                    (ent_rel_arms is not None)
                    or (ent.holding_at_spawn is True and ent.expected_holding is False)
                    or any(
                        prev is True and (ent.expected_arms_holding or {}).get(arm) is False
                        for arm, prev in (ent.arms_holding_at_spawn or {}).items()
                    )
                )
            )
            # CAG safety guard: Revalidate TTL and non-exempt RGB/obs ages against `auth_now_sel` for planned-release
            # candidates before TCP/ranking/dedup (100% parity with `count_healthy_ready` & `consume`, preserving
            # legacy `now_pre` timing for unrelated CAG branches)!
            if is_planned_rel_sel and (
                ent.done_ts > auth_now_sel
                or (auth_now_sel - ent.done_ts) > eff_ttl_sel
                or ent.rgb_ts > auth_now_sel
                or ent.obs_ts > auth_now_sel
                or (
                    (not active_turn_contingency)
                    and (
                        (ent.rgb_ts > 0.0 and (auth_now_sel - ent.rgb_ts) > eff_entry_obs_age)
                        or (ent.obs_ts > 0.0 and (auth_now_sel - ent.obs_ts) > eff_entry_obs_age)
                    )
                )
            ):
                evicted_pairs.append(
                    (
                        ent,
                        "ttl_expired"
                        if (ent.done_ts > auth_now_sel or (auth_now_sel - ent.done_ts) > eff_ttl_sel)
                        else "obs_too_old",
                    )
                )
                continue
            if (
                ent.is_fresh
                or ent.has_relative_goto
                or deep_action_cross_turn
                or is_d2_ent
                or is_planned_rel_sel
                or (rel_optin_sel and ent_rel_or_exp_sel and owner_sel is not None)
            ):
                if is_d2_ent:
                    eff_drift_lim = min(float(self._cfg.max_tcp_drift_m), float(self._cfg.depth2_max_drift_m))
                elif deep_action_cross_turn and not ent.is_fresh and not ent.has_relative_goto:
                    eff_drift_lim = float(self._cfg.deep_max_tcp_drift_m)
                else:
                    eff_drift_lim = float(self._cfg.max_tcp_drift_m)
                # CAG safety guard: Under `w86_optin_sel`, planned-release, verified OTC,
                # or owner-backed `rel_optin_sel and ent_rel_or_exp_sel`, check authoritative TCP anchor presence strictly
                # against original detached snapshot telemetry (1-to-1 parity with `consume`'s `require_owner_tcp_anchor`)!
                owner_rel_exp_sel = bool(rel_optin_sel and ent_rel_or_exp_sel and owner_sel is not None)
                if w86_optin_sel or is_planned_rel_sel or ent_grasp_otc_ok_sel or owner_rel_exp_sel:
                    need_anchor_sel = bool(
                        deep_action_cross_turn
                        or is_d2_ent
                        or is_planned_rel_sel
                        or (
                            (w86_optin_sel or ent_grasp_otc_ok_sel or owner_rel_exp_sel)
                            and (ent.is_fresh or (owner_sel is not None and ent.has_relative_goto))
                        )
                    )
                    missing_cross_turn_anchor = need_anchor_sel and (
                        not self._has_verified_tcp_anchor(ent, det_sel_tcp, det_sel_atcp)
                    )
                    # CAG safety guard: Mirror `consume` non-destructive skip when snapshot omits required TCP fields
                    # for a candidate carrying valid spawn TCP (preserving destructive eviction for bad candidates)!
                    if (
                        missing_cross_turn_anchor
                        and ent_cand_spawn_tcp_ok_sel
                        and (
                            (det_sel_tcp is None and _is_finite_xyz(ent.tcp_at_spawn))
                            or (
                                bool(ent.arms_tcp_at_spawn)
                                and (
                                    det_sel_atcp is None
                                    or any(not _is_finite_xyz(det_sel_atcp.get(ak)) for ak in ent.arms_tcp_at_spawn)
                                )
                            )
                        )
                    ):
                        continue
                else:
                    missing_cross_turn_anchor = deep_action_cross_turn and not (
                        (_is_finite_xyz(live_tcp) and _is_finite_xyz(ent.tcp_at_spawn))
                        or (bool(live_arms_tcp) and bool(ent.arms_tcp_at_spawn))
                    )
                drifted_live = missing_cross_turn_anchor or ent.tcp_invalid or self._tcp_drifted(
                    ent,
                    live_tcp,
                    live_arms_tcp,
                    eff_drift_lim,
                    has_relative_goto=ent.has_relative_goto,
                    relative_goto_arms=ent.relative_goto_arms,
                )
                drifted_post = (
                    (post_tcp_extra is not None or post_arms_tcp_extra is not None)
                    and self._tcp_drifted(
                        ent,
                        post_tcp_extra if post_tcp_extra is not None else live_tcp,
                        post_arms_tcp_extra if post_arms_tcp_extra is not None else live_arms_tcp,
                        eff_drift_lim,
                        has_relative_goto=ent.has_relative_goto,
                        relative_goto_arms=ent.relative_goto_arms,
                    )
                )
                if drifted_live or drifted_post:
                    evicted_pairs.append((ent, "tcp_drift"))
                    continue

            # CAG safety guard: Airtight invariant — never materialize or return any candidate under `w86_optin_sel`
            # when standalone snapshot provenance (`obs_epoch`/`hard_epoch`/`turn_seq`) is missing (100% parity with `count_healthy_ready`)!
            if w86_optin_sel and standalone_missing_prov_sel:
                continue

            # guard: Materialize a fresh detached `CAGCandidate` copy for selection (zero shared mutable state with `_PoolEntry`!)
            c = _materialize_candidate(ent, ik_verified=False)

            # 4. Replay & holding-safety guards (reuse contingency.py battle-tested filters)
            opt_c = self._to_contingency_option(c, ent.req_id)
            if _is_stale_replay_option(
                opt_c,
                active_code=active_code,
                active_actions=list(active_actions),
                post_tcp_xyz=live_tcp,
                arms_tcp=live_arms_tcp,
                holding=live_holding,
            ):
                with self._lock:
                    self._replay_rejected += 1
                evicted_pairs.append((ent, "stale_replay"))
                continue

            vrv_tagged_sel = False
            if _violates_holding_safety(
                opt_c,
                holding=live_holding,
                post_tcp_xyz=live_tcp,
                arms_holding=arms_holding_bool,
                arms_tcp=live_arms_tcp,
            ):
                if self._visual_release_verify_eligible(
                    ent.code,
                    live_snap,
                    live_holding=live_holding,
                    live_arms_holding=live_arms_holding,
                    single_arm_topology=bool(self._cfg.single_arm_topology),
                ):
                    if for_pre_arrival_s1:
                        continue
                    vrv_tagged_sel = True
                    with self._lock:
                        self._visual_release_verify_admitted += 1
                else:
                    with self._lock:
                        self._holding_vetoed += 1
                    evicted_pairs.append((ent, "holding_safety_veto"))
                    continue

            if (not ent.is_fresh) and _is_holding_retry_suppressed(
                opt_c,
                holding=live_holding,
                arms_holding=arms_holding_bool,
            ):
                with self._lock:
                    self._holding_vetoed += 1
                evicted_pairs.append((ent, "holding_retry_suppressed"))
                continue

            if ent.obs_epoch < min_obs_epoch:
                continue
            if ent.is_fresh and not allow_fresh:
                continue
            d2_stale_exempt_sel = bool(
                is_d2_ent
                and allow_depth2_stale_exempt
                and self._cfg.depth2_chain_enabled
                and self._cfg.depth2_exempt_stale_cap
            )
            if (not ent.is_fresh) and (not allow_stale_contingency) and (not d2_stale_exempt_sel):
                continue

            # 5. Main-thread-only fail-closed dry_run IK verification using authoritative `ent.canonical_actions` (guard)!
            c.ik_verified = False
            c.requires_visual_release_verify = vrv_tagged_sel
            total_gotos = _count_goto_calls(ent.code)
            goto_acts = [act for act in ent.canonical_actions if act.get("fn") == "goto"]
            if total_gotos < 0 or len(goto_acts) != total_gotos:
                with self._lock:
                    self._ik_rejected += 1
                evicted_pairs.append((ent, "ik_unreachable"))
                continue

            resolved_targets: List[Tuple[Tuple[float, float, float], Optional[Tuple[Optional[float], Optional[float], Optional[float]]], Optional[str]]] = []
            cur_tcp_by_arm: Dict[str, Tuple[float, float, float]] = {}
            if live_arms_tcp:
                for ak, av in live_arms_tcp.items():
                    if _is_finite_xyz(av):
                        cur_tcp_by_arm[str(ak)] = (float(av[0]), float(av[1]), float(av[2]))
            if live_tcp is not None and _is_finite_xyz(live_tcp):
                cur_tcp_by_arm["_default"] = (float(live_tcp[0]), float(live_tcp[1]), float(live_tcp[2]))

            targets_valid = True
            for act in goto_acts:
                raw_arm = act.get("arm")
                a_arm: Optional[str] = None
                if raw_arm is not None and str(raw_arm).strip():
                    norm_arm = str(raw_arm).strip().lower()
                    if norm_arm not in ("left", "right"):
                        targets_valid = False
                        break
                    a_arm = norm_arm
                arm_key = a_arm if a_arm is not None else "_default"
                txyz = act.get("target_xyz")
                eff_xyz: Optional[Tuple[float, float, float]] = None
                if _is_finite_xyz(txyz):
                    eff_xyz = (float(txyz[0]), float(txyz[1]), float(txyz[2]))
                elif act.get("has_by") and _is_finite_xyz(act.get("by_xyz")):
                    # guard: When a_arm is explicitly specified, NEVER fall back to "_default" — fail closed if missing!
                    base_pt = cur_tcp_by_arm.get(a_arm) if a_arm is not None else cur_tcp_by_arm.get("_default")
                    if base_pt is not None:
                        by = act["by_xyz"]
                        cand_pt = (base_pt[0] + float(by[0]), base_pt[1] + float(by[1]), base_pt[2] + float(by[2]))
                        if _is_finite_xyz(cand_pt):
                            eff_xyz = cand_pt
                if eff_xyz is None:
                    targets_valid = False
                    break
                cur_tcp_by_arm[arm_key] = eff_xyz
                # guard: Fail closed if ANY explicitly provided orientation component is non-numeric or non-finite!
                angles_arg: Optional[Tuple[Optional[float], Optional[float], Optional[float]]] = None
                if any(act.get(k) is not None for k in ("pitch", "yaw", "roll")):
                    parsed_ang: List[Optional[float]] = []
                    for k in ("pitch", "yaw", "roll"):
                        raw_v = act.get(k)
                        if raw_v is None:
                            parsed_ang.append(None)
                        else:
                            if isinstance(raw_v, bool):
                                targets_valid = False
                                break
                            try:
                                fv = float(raw_v)
                            except (TypeError, ValueError, OverflowError):
                                targets_valid = False
                                break
                            if not math.isfinite(fv):
                                targets_valid = False
                                break
                            parsed_ang.append(fv)
                    if not targets_valid:
                        break
                    angles_arg = (parsed_ang[0], parsed_ang[1], parsed_ang[2])
                resolved_targets.append((eff_xyz, angles_arg, a_arm))

            if not targets_valid:
                with self._lock:
                    self._ik_rejected += 1
                evicted_pairs.append((ent, "ik_unreachable"))
                continue

            if resolved_targets:
                if ik_check_fn is None:
                    with self._lock:
                        self._ik_rejected += 1
                    evicted_pairs.append((ent, "ik_unreachable"))
                    continue
                ik_ok = True
                for eff_xyz, angles_arg, a_arm in resolved_targets:
                    try:
                        # Exact `vision_ik.build_session_ik_checker` signature: `(target_xyz, angles=None, arm=None)`
                        res = ik_check_fn(eff_xyz, angles_arg, arm=a_arm)
                    except Exception:
                        ik_ok = False
                        break
                    if not _ik_result_is_ok(res):
                        ik_ok = False
                        break
                if not ik_ok:
                    with self._lock:
                        self._ik_rejected += 1
                    evicted_pairs.append((ent, "ik_unreachable"))
                    continue
                c.ik_verified = True
            else:
                c.ik_verified = ik_check_fn is not None

            survivors.append(c)

        # guard & guard: Evict strictly by canonical `(ent.req_id, ent.admission_seq)` identity under `_lock` (zero caller-string hashing!)
        if evicted_pairs:
            actually_evicted: List[Tuple[_PoolEntry, str]] = []
            with self._lock:
                for ent, reason in evicted_pairs:
                    cur_ent = self._entries.get(ent.req_id)
                    if cur_ent is ent and cur_ent.admission_seq == ent.admission_seq:
                        self._entries.pop(ent.req_id, None)
                        actually_evicted.append((ent, reason))
                if actually_evicted:
                    self._sync_fast_ready_meta_locked()
            for ent, reason in actually_evicted:
                self._record_evict(ent, reason)

        if not survivors:
            return [], pool_size_raw

        survivors.sort(
            key=lambda c: (
                (1 if (prefer_recovery and c.branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES) else 0),
                (1 if c.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES else 0),
                int(c.obs_epoch),
                1 if c.is_fresh else 0,
                int(c.reasoning_tokens),
                float(c.done_ts),
            ),
            reverse=True,
        )

        # 6. 3D spatial deduplication (<1.5cm, <10 deg) so S1 sees genuinely distinct trajectories
        deduped = self._dedupe_candidates(survivors, live_tcp=live_tcp, live_arms_tcp=live_arms_tcp)
        limit = max(1, int(max_candidates))
        selected = list(deduped[:limit])
        # CAG Top-4 Diversity Reservation: guarantee >=1 `deep_subgoal_next` & >=1 `fast_nominal` in shown[:limit] when eligible!
        if limit >= 2 and len(deduped) > limit:
            if not any(c.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES for c in selected):
                best_deep = next((c for c in deduped if c.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES), None)
                if best_deep is not None:
                    rep_idx = next(
                        (i for i in range(len(selected) - 1, -1, -1) if selected[i].branch_type not in _OUTCOME_GATED_RECOVERY_BRANCHES),
                        len(selected) - 1,
                    )
                    selected[rep_idx] = best_deep
            if not any(c.branch_type in _FAST_NOMINAL_BRANCH_TYPES for c in selected):
                best_fast = next((c for c in deduped if c.branch_type in _FAST_NOMINAL_BRANCH_TYPES), None)
                if best_fast is not None:
                    n_rec = sum(1 for c in selected if c.branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES)
                    n_deep = sum(1 for c in selected if c.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES)
                    rep_idx = next(
                        (
                            i
                            for i in range(len(selected) - 1, -1, -1)
                            if not (n_rec == 1 and selected[i].branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES)
                            and not (n_deep == 1 and selected[i].branch_type in _DEEP_SUBGOAL_BRANCH_TYPES)
                        ),
                        -1,
                    )
                    if rep_idx >= 0:
                        selected[rep_idx] = best_fast
        return selected, pool_size_raw

    def has_ready_recovery(
        self,
        live_snap: LiveObsSnapshot,
        *,
        motion_outcome: Optional[Tuple[Optional[bool], Optional[bool], int, int]] = None,
    ) -> bool:
        """CAG (guard) Mid-Preempt v2: Strict non-destructive check using the exact same
        deterministic outcome, exact `(hard_epoch, motion_seq)`, `_holding_flipped`, freshness (`> 0.0` for
        non-synthetic), and relative-TCP-drift gates enforced by `select_eligible` and `consume`."""
        now = time.monotonic()
        with self._lock:
            entries = list(self._entries.values())
        m_blk, m_rch, orig_he, orig_ms = _unpack_authenticated_motion_outcome(motion_outcome)
        live_tcp = live_snap.tcp_xyz
        live_arms_tcp = live_snap.arms_tcp
        if live_snap.motion_seq <= 0:
            return False
        for ent in entries:
            if ent.branch_type not in _OUTCOME_GATED_RECOVERY_BRANCHES:
                continue
            if ent.hard_epoch != live_snap.hard_epoch or ent.motion_seq != live_snap.motion_seq:
                continue
            if (not math.isfinite(ent.done_ts)) or ent.done_ts <= 0.0 or ent.done_ts > now or (now - ent.done_ts) > self._cfg.ttl_s:
                continue
            if (not math.isfinite(ent.rgb_ts)) or ent.rgb_ts < 0.0 or ent.rgb_ts > now:
                continue
            if (not math.isfinite(ent.obs_ts)) or ent.obs_ts < 0.0 or ent.obs_ts > now:
                continue
            active_turn_cont = (
                (ent.branch_type not in _DEPTH2_BRANCH_TYPES)
                and (ent.used_synthetic_no_rgb is True)
                and (not ent.is_fresh)
                and ent.turn_seq > 0
                and ent.turn_seq == live_snap.turn_seq
            )
            if not active_turn_cont:
                if (not ent.used_synthetic_no_rgb) and (ent.rgb_ts <= 0.0 or ent.obs_ts <= 0.0):
                    continue
                if ent.rgb_ts > 0.0 and (now - ent.rgb_ts) > self._cfg.max_obs_age_s:
                    continue
                if ent.obs_ts > 0.0 and (now - ent.obs_ts) > self._cfg.max_obs_age_s:
                    continue
            if self._holding_flipped(ent, live_snap.holding, live_snap.arms_holding):  # type: ignore[arg-type]
                continue
            if ent.has_relative_goto and (
                ent.tcp_invalid
                or self._tcp_drifted(
                    ent,
                    live_tcp,
                    live_arms_tcp,
                    self._cfg.max_tcp_drift_m,
                    has_relative_goto=True,
                    relative_goto_arms=ent.relative_goto_arms,
                )
            ):
                continue
            if ent.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                # guard: Empty gripper while grasp is still in motion (no terminal outcome) is NOT a confirmed failed grasp!
                gf_terminal_r = (not live_snap.is_in_motion) or (
                    orig_he is not None
                    and orig_he == live_snap.hard_epoch
                    and orig_ms is not None
                    and orig_ms == live_snap.motion_seq
                    and (m_blk is not None or m_rch is not None)
                )
                if gf_terminal_r and _grasp_fail_outcome_matched(ent, live_snap.holding, live_snap.arms_holding):
                    return True
            elif ent.branch_type in _BLOCKED_RETRACT_BRANCH_TYPES:
                if (
                    orig_he is not None
                    and orig_he == live_snap.hard_epoch
                    and orig_ms is not None
                    and orig_ms == live_snap.motion_seq
                    and _blocked_retract_outcome_matched(m_blk, m_rch)
                ):
                    return True
        return False

    def count_healthy_ready(
        self,
        live_snap: LiveObsSnapshot,
        *,
        motion_outcome: Optional[Tuple[Optional[bool], Optional[bool], int, int]] = None,
        now_mono: Optional[float] = None,
    ) -> Dict[str, int]:
        """CAG guard: Strictly read-only, non-destructive count of healthy pool candidates eligible
        for `live_snap` (zero mutations, zero evictions, zero external callbacks)."""
        now_pre_chr = time.monotonic()
        now_opt = _strict_finite_float(now_mono) if now_mono is not None else None
        # CAG safety guard: Scope `w86_optin_chr` strictly to `depth2_chain_enabled`; keep `rel_optin_chr` scoped to planned release!
        w86_optin_chr = bool(self._cfg.depth2_chain_enabled)
        rel_optin_chr = bool(self._cfg.allow_planned_release_handoff or self._cfg.depth2_chain_enabled)
        # CAG safety guard: Detach BOTH caller `live_snap` AND authoritative owner telemetry
        # (including `tcp_xyz` & `arms_tcp`!) BEFORE acquiring `self._lock` so ZERO caller `__eq__` callbacks
        # ever execute under `self._lock` and stale caller TCP/holding/turn can NEVER inflate readiness!
        zero_ready = {
            "ready_total": 0,
            "ready_fresh": 0,
            "ready_nominal": 0,
            "ready_recovery": 0,
            "ready_depth2": 0,
            "distinct_branches": 0,
        }
        owner_chr = self._authoritative_outcome_owner if rel_optin_chr else None
        osnap_chr: Any = None
        owner_chr_bad = False
        owner_parity_pre_ok = True
        bad_cac_chr = False
        bad_snap_tele_chr = False
        det_c_oe: Optional[int] = None
        det_c_he: Optional[int] = None
        det_c_ts: Optional[int] = None
        det_c_ms: Optional[int] = None
        det_c_im: Optional[bool] = None
        det_c_h: Optional[bool] = None
        det_c_ah: Optional[Dict[str, bool]] = None
        det_c_tcp: Optional[Tuple[float, float, float]] = None
        det_c_atcp: Optional[Dict[str, Tuple[float, float, float]]] = None
        det_c_ac: Optional[str] = None
        if rel_optin_chr:
            try:
                det_c_oe = _strict_int(getattr(live_snap, "obs_epoch", None))
                det_c_he = _strict_int(getattr(live_snap, "hard_epoch", None))
                det_c_ts = _strict_int(getattr(live_snap, "turn_seq", None))
                det_c_ms = _strict_int(getattr(live_snap, "motion_seq", None))
                raw_cim = getattr(live_snap, "is_in_motion", None)
                det_c_im = _plain_bool(raw_cim) if raw_cim is not None else None
                bad_cim = raw_cim is not None and det_c_im is None
                raw_ch = getattr(live_snap, "holding", None)
                det_c_h = _plain_bool(raw_ch) if raw_ch is not None else None
                bad_ch = raw_ch is not None and det_c_h is None
                det_c_ah, bad_cah = _detach_arms_holding_opt(getattr(live_snap, "arms_holding", None))
                det_c_tcp, bad_ctcp = _detach_opt_xyz(getattr(live_snap, "tcp_xyz", None))
                det_c_atcp, bad_catcp = _detach_arms_tcp(getattr(live_snap, "arms_tcp", None))
                raw_cac = getattr(live_snap, "active_code", None)
                bad_cac_chr = raw_cac is not None and (type(raw_cac) is not str or not _is_valid_active_code_ast(raw_cac))
                det_c_ac = raw_cac if type(raw_cac) is str else None
                # CAG safety guard: Independently validate detached caller aggregate-vs-arm holding consistency under `w86_optin`!
                bad_ch_contra = bool(
                    det_c_h is not None
                    and det_c_ah is not None
                    and any(det_c_ah.values()) != det_c_h
                )
                if (
                    bad_cim
                    or bad_ch
                    or bad_cah
                    or bad_ch_contra
                    or bad_ctcp
                    or bad_catcp
                ):
                    bad_snap_tele_chr = True
                # CAG safety guard: Match `select_eligible` preflight by requiring non-None `hard_epoch` & positive
                # `turn_seq > 0` for detached caller/owner snapshots under `rel_optin_chr`!
                if (
                    det_c_oe is None
                    or det_c_he is None
                    or det_c_ts is None
                    or det_c_ts <= 0
                    or bad_snap_tele_chr
                    or bad_cac_chr
                ):
                    owner_parity_pre_ok = False
                if owner_chr is not None:
                    osnap_chr = owner_chr.latest_snapshot()
                    if osnap_chr is None:
                        owner_chr_bad = True
                    else:
                        o_oe_p = _strict_int(getattr(osnap_chr, "obs_epoch", None))
                        o_he_p = _strict_int(getattr(osnap_chr, "hard_epoch", None))
                        o_ts_p = _strict_int(getattr(osnap_chr, "turn_seq", None))
                        o_ms_p = _strict_int(getattr(osnap_chr, "motion_seq", None))
                        raw_oim = getattr(osnap_chr, "is_in_motion", None)
                        o_im_p = _plain_bool(raw_oim) if raw_oim is not None else None
                        bad_oim = raw_oim is not None and o_im_p is None
                        raw_oh = getattr(osnap_chr, "holding", None)
                        o_h_p = _plain_bool(raw_oh) if raw_oh is not None else None
                        bad_oh = raw_oh is not None and o_h_p is None
                        o_ah_p, bad_oah = _detach_arms_holding_opt(getattr(osnap_chr, "arms_holding", None))
                        o_tcp_p, bad_otcp = _detach_opt_xyz(getattr(osnap_chr, "tcp_xyz", None))
                        o_atcp_p, bad_oatcp = _detach_arms_tcp(getattr(osnap_chr, "arms_tcp", None))
                        o_ac_p = getattr(osnap_chr, "active_code", None)
                        bad_oac = o_ac_p is not None and (type(o_ac_p) is not str or not _is_valid_active_code_ast(o_ac_p))
                        # CAG safety guard: Enforce aggregate-vs-arm holding contradiction parity with `consume`
                        # across ALL owner-backed branches under `w86_optin`!
                        bad_oh_contra_p = bool(
                            o_h_p is not None
                            and o_ah_p is not None
                            and any(o_ah_p.values()) != o_h_p
                        )
                        owner_parity_pre_ok = (
                            owner_parity_pre_ok
                            and (not bad_oim)
                            and (not bad_oh)
                            and (not bad_oah)
                            and (not bad_oh_contra_p)
                            and (not bad_otcp)
                            and (not bad_oatcp)
                            and (not bad_oac)
                            and o_oe_p is not None
                            and det_c_oe == o_oe_p
                            and det_c_he is not None
                            and det_c_he == o_he_p
                            and det_c_ts is not None
                            and det_c_ts > 0
                            and o_ts_p is not None
                            and o_ts_p > 0
                            and det_c_ts == o_ts_p
                            and det_c_ms is not None
                            and det_c_ms == o_ms_p
                            and det_c_im == o_im_p
                            and det_c_h == o_h_p
                            and det_c_ah == o_ah_p
                            and det_c_tcp == o_tcp_p
                            and det_c_atcp == o_atcp_p
                            and det_c_ac == (o_ac_p if type(o_ac_p) is str else None)
                        )
            except Exception:
                osnap_chr = None
                owner_chr_bad = True
                owner_parity_pre_ok = False
                bad_cac_chr = True
                bad_snap_tele_chr = True
        with self._lock:
            entries = list(self._entries.values())
            # CAG safety guard: Preserve pre-lock `now_pre_chr` on default-OFF & non-release CAG paths
            # for 100% `bf007c3` parity; clamp `auth_now_chr` inside `self._lock` for Depth-2 & planned release!
            auth_now_chr = max(now_pre_chr, time.monotonic()) if rel_optin_chr else now_pre_chr
            owner_now_chr = self._authoritative_outcome_owner if rel_optin_chr else None
            owner_had_chr = bool(owner_chr is not None or owner_now_chr is not None)
            owner_outcome_chr: Any = None
            owner_live_ok_chr = True
            if rel_optin_chr and owner_had_chr:
                owner_live_ok_chr = (
                    (not owner_chr_bad)
                    and owner_parity_pre_ok
                    and owner_chr is not None
                    and owner_now_chr is owner_chr
                    and getattr(owner_chr, "_closed", None) is False
                    and getattr(owner_chr, "_context_invalidated", None) is False
                    and osnap_chr is not None
                    and getattr(owner_chr, "_live_snap", None) is osnap_chr
                )
                if owner_live_ok_chr:
                    owner_outcome_chr = getattr(owner_chr, "_prev_motion_outcome_tuple", None)
                elif w86_optin_chr:
                    return zero_ready
            elif rel_optin_chr and not owner_parity_pre_ok:
                owner_live_ok_chr = False
                if w86_optin_chr:
                    return zero_ready
        now = now_opt if now_opt is not None else (auth_now_chr if w86_optin_chr else now_pre_chr)
        # CAG safety guard: Under owner-backed `w86_optin`, use authoritative owner `_prev_motion_outcome_tuple`
        # consistently with `select_eligible` & `consume` and fail closed on contradictory caller outcomes!
        eff_outcome_chr: Any = motion_outcome
        if w86_optin_chr and owner_chr is not None:
            eff_outcome_chr = owner_outcome_chr
            if motion_outcome is not None and motion_outcome not in ((None, None), (None, None, None, None)):
                if _unpack_authenticated_motion_outcome(motion_outcome) != _unpack_authenticated_motion_outcome(owner_outcome_chr):
                    return zero_ready
        m_blk, m_rch, orig_he, orig_ms = _unpack_authenticated_motion_outcome(eff_outcome_chr)
        # CAG safety guard: Under CAG opt-in, evaluate ALL readiness gates strictly on the pre-lock detached telemetry
        # (never rereading mutable `live_snap` fields after owner parity check!).
        live_tcp = det_c_tcp if w86_optin_chr else live_snap.tcp_xyz
        live_arms_tcp = det_c_atcp if w86_optin_chr else live_snap.arms_tcp
        eff_chr_he = det_c_he if w86_optin_chr else live_snap.hard_epoch
        eff_chr_ts = det_c_ts if w86_optin_chr else live_snap.turn_seq
        eff_chr_ms = det_c_ms if w86_optin_chr else _strict_int(live_snap.motion_seq)
        eff_chr_im = det_c_im if w86_optin_chr else live_snap.is_in_motion
        eff_chr_hold = det_c_h if w86_optin_chr else live_snap.holding
        eff_chr_ahold = det_c_ah if w86_optin_chr else live_snap.arms_holding
        deep_age = self._cfg.deep_max_turn_age if self._cfg.dual_speed_enabled else 0
        ready_total = 0
        ready_fresh = 0
        ready_nominal = 0
        ready_recovery = 0
        ready_depth2 = 0
        branches: Set[str] = set()
        eff_sa_chr = bool(self._cfg.single_arm_topology and rel_optin_chr)
        planned_rel_arms_chr: Optional[FrozenSet[str]] = None
        grasp_otc_arms_chr: Optional[FrozenSet[str]] = None
        grasp_closed_arms_chr: Optional[FrozenSet[str]] = None
        rel_intent_chr = False
        if rel_optin_chr:
            raw_chr_ac = det_c_ac
            if type(raw_chr_ac) is str:
                planned_rel_arms_chr, grasp_otc_arms_chr, grasp_closed_arms_chr = _analyze_gripper_ast(
                    raw_chr_ac, allow_single_arm=eff_sa_chr
                )
                rel_intent_chr = bool(planned_rel_arms_chr) or _code_has_release_intent(raw_chr_ac)
        for ent in entries:
            # CAG safety guard: Unconditionally exclude `ent.tcp_invalid=True` at loop top (100% 3-way parity)!
            if ent.tcp_invalid:
                continue
            if eff_chr_he is None or ent.hard_epoch != eff_chr_he:
                continue
            is_d2_chr = ent.branch_type in _DEPTH2_BRANCH_TYPES
            if is_d2_chr and (not self._cfg.depth2_chain_enabled or not ent.depth2_promoted):
                continue
            ent_rel_eligible_chr = (ent.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
                is_d2_chr and self._cfg.depth2_chain_enabled
            )
            ent_otc_branch_chr = (ent.branch_type in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES) or (
                is_d2_chr and self._cfg.depth2_chain_enabled
            )
            ent_rel_or_exp_chr = ent_rel_eligible_chr or ent_otc_branch_chr
            is_deep_ent = ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            is_deep_dual = is_deep_ent and (self._cfg.dual_speed_enabled if w86_optin_chr else (deep_age > 0))
            if is_deep_dual:
                if w86_optin_chr:
                    if (
                        eff_chr_ts is None
                        or eff_chr_ts <= 0
                        or ent.turn_seq <= 0
                        or ent.turn_seq > eff_chr_ts
                        or (eff_chr_ts - ent.turn_seq) > deep_age
                    ):
                        continue
                elif eff_chr_ts is not None and eff_chr_ts > 0 and (ent.turn_seq <= 0 or ent.turn_seq > eff_chr_ts or (eff_chr_ts - ent.turn_seq) > deep_age):
                    continue
                # CAG safety guard: Align deep TTL & obs-age ceilings directly to `select_eligible`/`consume`
                # for `w86_optin_chr` OR `rel_optin_chr and ent_rel_or_exp_chr` (zero `max(...)` enlargement!).
                eff_ttl = (
                    float(self._cfg.ttl_s)
                    if (w86_optin_chr or (rel_optin_chr and ent_rel_or_exp_chr))
                    else max(float(self._cfg.ttl_s), float(self._cfg.deep_max_obs_age_s))
                )
                eff_obs_age = (
                    float(self._cfg.deep_max_obs_age_s)
                    if (w86_optin_chr or (rel_optin_chr and ent_rel_or_exp_chr))
                    else max(float(self._cfg.max_obs_age_s), float(self._cfg.deep_max_obs_age_s))
                )
            else:
                if is_d2_chr:
                    if (
                        owner_chr is None
                        or (not owner_live_ok_chr)
                        or eff_chr_ts is None
                        or eff_chr_ts <= 0
                        or ent.turn_seq <= 0
                        or ent.turn_seq != eff_chr_ts
                        or eff_chr_ms is None
                        or eff_chr_ms <= 0
                        or ent.motion_seq <= 0
                        or ent.motion_seq != eff_chr_ms
                        or det_c_oe is None
                        or ent.obs_epoch > det_c_oe
                        or eff_chr_im is not False
                    ):
                        continue
                elif w86_optin_chr:
                    if eff_chr_ts is None or eff_chr_ts <= 0 or ent.turn_seq <= 0 or ent.turn_seq != eff_chr_ts:
                        continue
                elif eff_chr_ts is not None and eff_chr_ts > 0 and ent.turn_seq != eff_chr_ts:
                    continue
                eff_ttl = (
                    min(float(self._cfg.ttl_s), float(self._cfg.depth2_max_ttl_s))
                    if is_d2_chr
                    else float(self._cfg.ttl_s)
                )
                eff_obs_age = float(self._cfg.max_obs_age_s)
            # CAG safety guard: Clamp caller `now_mono` against `auth_now_chr` for Depth-2 and
            # planned-release candidates while preserving legacy `bf007c3` parity on unrelated CAG branches!
            # CAG safety guard: Mirror `select_eligible`/`consume` pre-classification owner &
            # snapshot `active_code` validation and authoritative `auth_now_chr` enforcement across `rel_or_exp`!
            ent_rel_drop_chr_pre = bool(
                rel_optin_chr
                and (
                    (ent.holding_at_spawn is True and ent.expected_holding is False)
                    or any(
                        prev is True and (ent.expected_arms_holding or {}).get(arm) is False
                        for arm, prev in (ent.arms_holding_at_spawn or {}).items()
                    )
                )
            )
            ent_needs_prov_chr = bool(
                w86_optin_chr
                or is_d2_chr
                or ent_rel_drop_chr_pre
                or (self._cfg.allow_planned_release_handoff and ent_rel_eligible_chr and bool(planned_rel_arms_chr))
                or (owner_chr is not None)
            )
            if rel_optin_chr and ent_rel_or_exp_chr and (
                (owner_had_chr and (not owner_live_ok_chr))
                or bad_snap_tele_chr
                or bad_cac_chr
                or det_c_he is None
                or (ent_needs_prov_chr and (det_c_ts is None or det_c_oe is None))
            ):
                continue
            ent_has_hold_drop_chr = bool(
                rel_optin_chr
                and (
                    (ent.holding_at_spawn is True and ent.expected_holding is False)
                    or any(
                        prev is True and (ent.expected_arms_holding or {}).get(arm) is False
                        for arm, prev in (ent.arms_holding_at_spawn or {}).items()
                    )
                )
            )
            enforce_rel_or_w86_chr = bool(
                w86_optin_chr
                or ent_has_hold_drop_chr
                or (rel_optin_chr and (ent_rel_eligible_chr or ent_otc_branch_chr))
            )
            ent_now_chr = max(auth_now_chr, now) if enforce_rel_or_w86_chr else now
            if enforce_rel_or_w86_chr and (
                ent.done_ts > auth_now_chr
                or ent.obs_ts > auth_now_chr
                or ent.rgb_ts > auth_now_chr
                or (is_d2_chr and ent.spawn_ts > auth_now_chr)
            ):
                continue
            if (
                (not math.isfinite(ent.done_ts))
                or ent.done_ts <= 0.0
                or ent.done_ts > ent_now_chr
                or (ent_now_chr - ent.done_ts) > eff_ttl
                or (is_d2_chr and ((not math.isfinite(ent.spawn_ts)) or ent.spawn_ts <= 0.0 or ent.spawn_ts > ent_now_chr or (ent_now_chr - ent.spawn_ts) > float(self._cfg.depth2_max_ttl_s)))
            ):
                continue
            if (not math.isfinite(ent.rgb_ts)) or ent.rgb_ts < 0.0 or ent.rgb_ts > ent_now_chr:
                continue
            if (not math.isfinite(ent.obs_ts)) or ent.obs_ts < 0.0 or ent.obs_ts > ent_now_chr:
                continue
            active_turn_cont = (
                (not is_d2_chr)
                and (ent.used_synthetic_no_rgb is True)
                and (not ent.is_fresh)
                and ent.turn_seq > 0
                and eff_chr_ts is not None
                and ent.turn_seq == eff_chr_ts
            )
            if not active_turn_cont:
                if (not ent.used_synthetic_no_rgb) and (ent.rgb_ts <= 0.0 or ent.obs_ts <= 0.0):
                    continue
                if ent.rgb_ts > 0.0 and (ent_now_chr - ent.rgb_ts) > eff_obs_age:
                    continue
                if ent.obs_ts > 0.0 and (ent_now_chr - ent.obs_ts) > eff_obs_age:
                    continue
            if is_deep_ent and (eff_chr_hold is None and eff_chr_ahold is None):
                continue
            # CAG safety guard & guard: Depth-2 readiness requires topology-aware holding baseline + live holding telemetry!
            if is_d2_chr and (
                (
                    not self._has_usable_holding_baseline(
                        ent.holding_at_spawn,
                        ent.arms_holding_at_spawn,
                        single_arm_topology=eff_sa_chr,
                    )
                )
                or (eff_chr_hold is None and eff_chr_ahold is None)
            ):
                continue
            # CAG safety guard: Planned-release readiness MUST match `consume` settled-motion & owner parity
            # (`det_c_im is False`, exact `ent.motion_seq == det_c_ms`, AND `owner_live_ok_chr`)!
            ent_rel_arms_chr = (
                planned_rel_arms_chr
                if (
                    self._cfg.allow_planned_release_handoff
                    and owner_live_ok_chr
                    and planned_rel_arms_chr
                    and ent_rel_eligible_chr
                    and det_c_im is False
                    and det_c_ms is not None
                    and det_c_ms > 0
                    and ent.motion_seq > 0
                    and ent.motion_seq == det_c_ms
                    and det_c_oe is not None
                    and ent.obs_epoch <= det_c_oe
                    and ent.hard_epoch == det_c_he
                    and ent.turn_seq > 0
                    and det_c_ts is not None
                    and ent.turn_seq == det_c_ts
                )
                else None
            )
            # CAG safety guard: Mirror `select_eligible`/`consume` structural OTC exclusion across ALL
            # expected-holding-eligible branches whenever motion is not settled OR provenance doesn't match!
            ent_grasp_otc_prov_chr = bool(
                grasp_otc_arms_chr
                and owner_live_ok_chr
                and det_c_he is not None
                and ent.hard_epoch == det_c_he
                and det_c_ts is not None
                and det_c_ts > 0
                and ent.turn_seq == det_c_ts
                and det_c_ms is not None
                and det_c_ms > 0
                and ent.motion_seq > 0
                and ent.motion_seq == det_c_ms
                and det_c_oe is not None
                and ent.obs_epoch <= det_c_oe
            )
            if (
                rel_optin_chr
                and ent_otc_branch_chr
                and grasp_otc_arms_chr
                and _is_verified_empty_grasp_match(
                    ent,
                    grasp_otc_arms_chr,
                    det_c_h,
                    det_c_ah,
                    single_arm_topology=eff_sa_chr,
                    closed_arms=grasp_closed_arms_chr,
                    require_live_closed=False,
                )
                and (
                    det_c_im is not False
                    or (not ent_grasp_otc_prov_chr)
                    or (
                        not _is_verified_empty_grasp_match(
                            ent,
                            grasp_otc_arms_chr,
                            det_c_h,
                            det_c_ah,
                            single_arm_topology=eff_sa_chr,
                            closed_arms=grasp_closed_arms_chr,
                        )
                    )
                )
            ):
                continue
            ent_grasp_otc_ok_chr = bool(
                ent_grasp_otc_prov_chr
                and det_c_im is False
                and _is_verified_empty_grasp_match(
                    ent,
                    grasp_otc_arms_chr,
                    det_c_h,
                    det_c_ah,
                    single_arm_topology=eff_sa_chr,
                    closed_arms=grasp_closed_arms_chr,
                )
            )
            ent_needs_rel_auth_chr = self._candidate_needs_release_auth(
                ent,
                det_c_h if det_c_h is not None else eff_chr_hold,
                det_c_ah if det_c_ah is not None else eff_chr_ahold,
                planned_rel_arms_chr,
                single_arm_topology=eff_sa_chr,
                extra_holding=eff_chr_hold,
                extra_arms_holding=eff_chr_ahold,
            )
            if (
                rel_optin_chr
                and ent_rel_eligible_chr
                and rel_intent_chr
                and ent_needs_rel_auth_chr
                and (not ent_grasp_otc_ok_chr)
                and ent_rel_arms_chr is None
            ):
                continue
            is_planned_rel_chr = bool(
                rel_optin_chr
                and (
                    (ent_rel_arms_chr is not None)
                    or ent_has_hold_drop_chr
                )
            )
            if is_planned_rel_chr and ((not owner_live_ok_chr) or (det_c_h is None and det_c_ah is None)):
                continue
            ent_has_hold_base_chr = (
                (ent.holding_at_spawn is not None)
                or any(sv is not None for sv in (ent.arms_holding_at_spawn or {}).values())
                or (ent.expected_holding is not None)
                or any(sv is not None for sv in (ent.expected_arms_holding or {}).values())
            )
            if (
                (w86_optin_chr or (rel_optin_chr and ent_rel_or_exp_chr and owner_chr is not None))
                and ent_has_hold_base_chr
                and det_c_h is None
                and det_c_ah is None
            ):
                continue
            use_det_hold_chr = bool(is_planned_rel_chr or (rel_optin_chr and ent_rel_or_exp_chr and owner_chr is not None))
            chr_hold_chk = det_c_h if use_det_hold_chr else eff_chr_hold
            chr_ahold_chk = det_c_ah if use_det_hold_chr else eff_chr_ahold
            if self._holding_flipped(
                ent,
                chr_hold_chk,
                chr_ahold_chk,
                planned_release_arms=ent_rel_arms_chr,  # type: ignore[arg-type]
                single_arm_topology=eff_sa_chr,
                allow_depth2=bool(self._cfg.depth2_chain_enabled),
            ):
                continue
            deep_cross_turn = (
                is_deep_dual
                and ent.kind != "perception"
                and eff_chr_ts is not None
                and eff_chr_ts > 0
                and ent.turn_seq < eff_chr_ts
            )
            if is_d2_chr:
                eff_drift = min(float(self._cfg.max_tcp_drift_m), float(self._cfg.depth2_max_drift_m))
            elif deep_cross_turn and not ent.is_fresh and not ent.has_relative_goto:
                eff_drift = float(self._cfg.deep_max_tcp_drift_m)
            else:
                eff_drift = float(self._cfg.max_tcp_drift_m)
            # CAG safety guard: Unconditionally exclude `ent.tcp_invalid=True` (100% 3-way parity with `select_eligible` & `consume`)!
            if ent.tcp_invalid:
                continue
            if (
                ent.has_relative_goto
                or ent.is_fresh
                or deep_cross_turn
                or is_d2_chr
                or is_planned_rel_chr
                or (rel_optin_chr and ent_rel_or_exp_chr and owner_chr is not None)
            ):
                if ent.tcp_invalid:
                    continue
                chr_tcp_chk = (
                    det_c_tcp
                    if (is_planned_rel_chr or ent_grasp_otc_ok_chr or (rel_optin_chr and ent_rel_or_exp_chr and owner_chr is not None))
                    else live_tcp
                )
                chr_atcp_chk = (
                    det_c_atcp
                    if (is_planned_rel_chr or ent_grasp_otc_ok_chr or (rel_optin_chr and ent_rel_or_exp_chr and owner_chr is not None))
                    else live_arms_tcp
                )
                owner_rel_exp_chr = bool(rel_optin_chr and ent_rel_or_exp_chr and owner_chr is not None)
                if w86_optin_chr or is_planned_rel_chr or ent_grasp_otc_ok_chr or owner_rel_exp_chr:
                    need_anchor_chr = bool(
                        deep_cross_turn
                        or is_d2_chr
                        or is_planned_rel_chr
                        or (
                            (w86_optin_chr or ent_grasp_otc_ok_chr or owner_rel_exp_chr)
                            and (ent.is_fresh or (owner_chr is not None and ent.has_relative_goto))
                        )
                    )
                    if need_anchor_chr and (not self._has_verified_tcp_anchor(ent, chr_tcp_chk, chr_atcp_chk)):
                        continue
                elif deep_cross_turn and not (
                    (_is_finite_xyz(live_tcp) and _is_finite_xyz(ent.tcp_at_spawn))
                    or (bool(live_arms_tcp) and bool(ent.arms_tcp_at_spawn))
                ):
                    continue
                if self._tcp_drifted(
                    ent,
                    chr_tcp_chk,
                    chr_atcp_chk,
                    eff_drift,
                    has_relative_goto=ent.has_relative_goto,
                    relative_goto_arms=ent.relative_goto_arms,
                ):
                    continue
            if ent.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                gf_term = ((eff_chr_im is False) if w86_optin_chr else (not eff_chr_im)) or (
                    ((not w86_optin_chr) or (owner_chr is not None))
                    and orig_he is not None
                    and orig_he == eff_chr_he
                    and orig_ms is not None
                    and eff_chr_ms is not None
                    and orig_ms == eff_chr_ms
                    and (m_blk is not None or m_rch is not None)
                )
                if not (
                    eff_chr_ms is not None
                    and eff_chr_ms > 0
                    and ent.motion_seq == eff_chr_ms
                    and gf_term
                    and _grasp_fail_outcome_matched(ent, eff_chr_hold, eff_chr_ahold)
                ):
                    continue
            elif ent.branch_type in _BLOCKED_RETRACT_BRANCH_TYPES:
                if w86_optin_chr and owner_chr is None:
                    continue
                if not (
                    eff_chr_ms is not None
                    and eff_chr_ms > 0
                    and ent.motion_seq == eff_chr_ms
                    and orig_he is not None
                    and orig_he == eff_chr_he
                    and orig_ms is not None
                    and orig_ms == eff_chr_ms
                    and _blocked_retract_outcome_matched(m_blk, m_rch)
                ):
                    continue
            opt_chr = ContingencyOption(
                option_id=ent.req_id,
                scenario_label=ent.scenario_label,
                scenario_title=ent.branch_type,
                color_name="GREEN",
                code=ent.code,
                reply=Reply(text="", calls=[], finish_reason="tool_calls", usage={}),
                kind=ent.kind,
                extracted_actions=tuple(dict(a) for a in ent.canonical_actions),
            )
            arms_hold_chr_bool = (
                {str(k): bool(v) for k, v in eff_chr_ahold.items() if isinstance(v, bool)}
                if eff_chr_ahold
                else None
            )
            if _violates_holding_safety(
                opt_chr,
                holding=eff_chr_hold,
                post_tcp_xyz=live_tcp,
                arms_holding=arms_hold_chr_bool,
                arms_tcp=live_arms_tcp,
            ):
                if not self._visual_release_verify_eligible(
                    ent.code,
                    live_snap,
                    live_holding=eff_chr_hold,
                    live_arms_holding=eff_chr_ahold,
                    single_arm_topology=bool(self._cfg.single_arm_topology),
                ):
                    continue
            ready_total += 1
            branches.add(ent.branch_type)
            if is_d2_chr and self._cfg.depth2_chain_enabled:
                ready_depth2 += 1
            if ent.is_fresh:
                ready_fresh += 1
            if ent.branch_type in ("contingency_nominal", "fast_nominal"):
                ready_nominal += 1
            if ent.branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES or ent.branch_type == "contingency_recovery":
                ready_recovery += 1
        return {
            "ready_total": ready_total,
            "ready_fresh": ready_fresh,
            "ready_nominal": ready_nominal,
            "ready_recovery": ready_recovery,
            "ready_depth2": ready_depth2,
            "distinct_branches": len(branches),
        }

    def _dedupe_candidates(
        self,
        cands: List[CAGCandidate],
        *,
        live_tcp: Optional[Tuple[float, float, float]] = None,
        live_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
    ) -> List[CAGCandidate]:
        if len(cands) <= 1:
            return cands
        action_wrapped: List[ContingencyOption] = []
        action_by_id: Dict[str, int] = {}
        for i, c in enumerate(cands):
            if str(c.kind or "action") != "perception":
                oid = f"cag_{i}"
                action_by_id[oid] = i
                action_wrapped.append(self._to_contingency_option(c, oid))
        kept_action_indices: Set[int] = set()
        if len(action_wrapped) > 1:
            kept_opts, dropped = _dedupe_spatially_overlapping_options(
                action_wrapped, post_tcp=live_tcp, post_arms_tcp=live_arms_tcp
            )
            if dropped > 0:
                with self._lock:
                    self._spatial_dedup_dropped += int(dropped)
            for o in kept_opts:
                if o.option_id in action_by_id:
                    kept_action_indices.add(action_by_id[o.option_id])
        else:
            kept_action_indices.update(action_by_id.values())

        out: List[CAGCandidate] = []
        seen_perc_codes: Set[str] = set()
        for i, c in enumerate(cands):
            if str(c.kind or "action") == "perception":
                norm_code = " ".join(str(c.code or "").split())
                if norm_code in seen_perc_codes:
                    continue
                seen_perc_codes.add(norm_code)
                out.append(c)
            elif i in kept_action_indices:
                out.append(c)
        return out

    def consume(
        self,
        req_id: str,
        *,
        expected_hard_epoch: Optional[int] = None,
        expected_obs_epoch: Optional[int] = None,
        current_turn_seq: Optional[int] = None,
        current_motion_seq: Optional[int] = None,
        deadline: Optional[float] = None,
        now: Optional[float] = None,
        live_holding: Optional[bool] = None,
        live_arms_holding: Optional[Mapping[str, Optional[bool]]] = None,
        live_in_motion: Optional[bool] = None,
        check_holding: bool = False,
        live_tcp: Optional[Tuple[float, float, float]] = None,
        live_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        post_tcp_extra: Optional[Tuple[float, float, float]] = None,
        post_arms_tcp_extra: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        check_tcp: bool = False,
        ttl_s: Optional[float] = None,
        max_obs_age_s: Optional[float] = None,
        max_tcp_drift_m: Optional[float] = None,
        defer_evict_log: Optional[List[Tuple[_PoolEntry, str]]] = None,
        active_code: Optional[str] = None,
            allow_stale_contingency: Optional[bool] = None,
        allow_depth2_stale_exempt: bool = False,
        visual_release_verified_by_s1: bool = False,
        live_snap_for_vrv: Optional[LiveObsSnapshot] = None,
    ) -> Optional[CAGCandidate]:
        """guard, guard, guard, guard, guard, guard, guard, guard, guard:
        Detach & validate ALL caller flags & telemetry strictly BEFORE acquiring `_lock`, and atomically validate
        STRICTLY against private immutable `_PoolEntry` built-in primitives INSIDE `_lock`!"""
        # guard: Exact built-in `type(...) is bool` check BEFORE acquiring `self._lock`
        # (defeats custom `__bool__` AND spoofed `@property def __class__: return bool`!).
        if (
            type(check_holding) is not bool
            or type(check_tcp) is not bool
            or (live_in_motion is not None and type(live_in_motion) is not bool)
        ):
            return None
        req_id_s = _plain_str(req_id)
        exp_he_i: Optional[int] = _strict_int(expected_hard_epoch) if expected_hard_epoch is not None else None
        if expected_hard_epoch is not None and exp_he_i is None:
            return None
        exp_oe_i: Optional[int] = _strict_int(expected_obs_epoch) if expected_obs_epoch is not None else None
        if expected_obs_epoch is not None and exp_oe_i is None:
            return None
        cur_ts_i: Optional[int] = _strict_int(current_turn_seq) if current_turn_seq is not None else None
        if current_turn_seq is not None and cur_ts_i is None:
            return None
        cur_ms_i: Optional[int] = _strict_int(current_motion_seq) if current_motion_seq is not None else None
        if current_motion_seq is not None and cur_ms_i is None:
            return None
        dl_f: Optional[float] = _strict_finite_float(deadline) if deadline is not None else None
        if deadline is not None and dl_f is None:
            return None
        now_f: Optional[float] = _strict_finite_float(now) if now is not None else None
        if now is not None and now_f is None:
            return None
        eff_ttl_opt = _strict_finite_float(self._cfg.ttl_s if ttl_s is None else ttl_s)
        eff_obs_opt = _strict_finite_float(self._cfg.max_obs_age_s if max_obs_age_s is None else max_obs_age_s)
        eff_drift_opt = _strict_finite_float(self._cfg.max_tcp_drift_m if max_tcp_drift_m is None else max_tcp_drift_m)
        if eff_ttl_opt is None or eff_obs_opt is None or eff_drift_opt is None:
            return None
        eff_ttl = eff_ttl_opt
        eff_obs_age = eff_obs_opt
        eff_tcp_drift = eff_drift_opt

        # guard / CAG safety guard: Detach & validate ALL caller telemetry BEFORE acquiring `self._lock`.
        # When an authoritative outcome owner is attached, ALWAYS check its snapshot active_code and reject contradictory caller code!
        caller_rel_arms_pf: Optional[FrozenSet[str]] = None
        caller_grasp_otc_pf: Optional[FrozenSet[str]] = None
        caller_grasp_closed_pf: Optional[FrozenSet[str]] = None
        owner_rel_arms_pf: Optional[FrozenSet[str]] = None
        owner_grasp_otc_pf: Optional[FrozenSet[str]] = None
        owner_grasp_closed_pf: Optional[FrozenSet[str]] = None
        # CAG safety guard: Scope global CAG strictness (`w86_optin_c`) strictly to `depth2_chain_enabled`,
        # keeping `allow_planned_release_handoff` (`rel_optin_c`) scoped strictly to planned-release gating!
        w86_optin_c = bool(self._cfg.depth2_chain_enabled)
        rel_optin_c = bool(self._cfg.allow_planned_release_handoff or self._cfg.depth2_chain_enabled)
        eff_sa_c = bool(self._cfg.single_arm_topology and rel_optin_c)
        owner_rel_oe_pf: Optional[int] = None
        owner_rel_he_pf: Optional[int] = None
        owner_rel_ts_pf: Optional[int] = None
        owner_rel_ms_pf: Optional[int] = None
        owner_in_motion_pf: Optional[bool] = None
        owner_snap_pf: Any = None
        owner_rel_ref: Any = None
        owner_attached_pf = False
        owner_det_hold_pf: Optional[bool] = None
        owner_det_arms_hold_pf: Optional[Dict[str, bool]] = None
        owner_bad_hold_pf = False
        owner_det_tcp_pf: Optional[Tuple[float, float, float]] = None
        owner_det_arms_tcp_pf: Optional[Dict[str, Tuple[float, float, float]]] = None
        owner_bad_tcp_pf = False
        owner_ac_mismatch_pf = False
        owner_ac_unverified_pf = False
        owner_rel_intent_pf = False
        caller_rel_intent_pf = False
        bad_caller_ac_c = False
        if active_code is not None:
            if type(active_code) is not str:
                return None
            if rel_optin_c and not _is_valid_active_code_ast(active_code):
                bad_caller_ac_c = True
                if w86_optin_c:
                    return None
        if rel_optin_c:
            owner_rel = self._authoritative_outcome_owner
            owner_rel_ref = owner_rel
            # CAG safety: Capture authoritative owner snapshot (epoch, turn, motion_seq, is_in_motion,
            # holding, AND TCP telemetry!) BEFORE `self._lock` whenever CAG opt-in modes are active so stale caller
            # telemetry can NEVER bypass an authoritative owner drop, ongoing/superseded motion, or Depth-2 TCP drift!
            owner_attached_pf = owner_rel is not None
            if owner_attached_pf:
                try:
                    osnap = owner_rel.latest_snapshot()
                    owner_snap_pf = osnap
                    if osnap is None:
                        owner_ac_unverified_pf = True
                        if active_code is not None and active_code != "":
                            owner_ac_mismatch_pf = True
                    else:
                        o_oe = _strict_int(getattr(osnap, "obs_epoch", None))
                        o_he = _strict_int(getattr(osnap, "hard_epoch", None))
                        o_ts = _strict_int(getattr(osnap, "turn_seq", None))
                        o_ms = _strict_int(getattr(osnap, "motion_seq", None))
                        owner_rel_oe_pf = o_oe
                        owner_rel_he_pf = o_he
                        owner_rel_ts_pf = o_ts
                        owner_rel_ms_pf = o_ms
                        raw_oim = getattr(osnap, "is_in_motion", None)
                        if raw_oim is not None:
                            owner_in_motion_pf = _plain_bool(raw_oim)
                            if owner_in_motion_pf is None:
                                owner_bad_hold_pf = True
                        raw_oh = getattr(osnap, "holding", None)
                        if raw_oh is not None:
                            owner_det_hold_pf = _plain_bool(raw_oh)
                            if owner_det_hold_pf is None:
                                owner_bad_hold_pf = True
                        owner_det_arms_hold_pf, bad_oah = _detach_arms_holding_opt(getattr(osnap, "arms_holding", None))
                        if bad_oah:
                            owner_bad_hold_pf = True
                        # CAG safety guard: Independently validate owner aggregate-vs-arm holding consistency even when
                        # caller holding telemetry is omitted!
                        if (
                            owner_det_hold_pf is not None
                            and owner_det_arms_hold_pf is not None
                            and any(owner_det_arms_hold_pf.values()) != owner_det_hold_pf
                        ):
                            owner_bad_hold_pf = True
                        owner_det_tcp_pf, bad_otcp = _detach_opt_xyz(getattr(osnap, "tcp_xyz", None))
                        if bad_otcp:
                            owner_bad_tcp_pf = True
                        owner_det_arms_tcp_pf, bad_oatcp = _detach_arms_tcp(getattr(osnap, "arms_tcp", None))
                        if bad_oatcp:
                            owner_bad_tcp_pf = True
                        # CAG safety guard: Under CAG opt-in + attached owner, independently validate caller vs owner
                        # `active_code` BEFORE release-AST extraction and BEFORE `_entries.pop` (preserving `None`/`""`)!
                        o_ac = getattr(osnap, "active_code", None)
                        o_ac_valid = o_ac is None or (type(o_ac) is str and _is_valid_active_code_ast(o_ac))
                        if not o_ac_valid:
                            owner_ac_mismatch_pf = True
                        elif active_code is not None and active_code != "" and (type(o_ac) is not str or active_code != o_ac):
                            owner_ac_mismatch_pf = True
                        # CAG safety guard: Extract authoritative `owner_grasp_otc_pf`/`owner_grasp_closed_pf`
                        # unconditionally whenever `o_ac_valid` (enforcing `o_he`/`o_ts > 0` separately in pre-pop guard)!
                        if o_ac_valid and type(o_ac) is str:
                            _ora_pf, owner_grasp_otc_pf, owner_grasp_closed_pf = _analyze_gripper_ast(
                                o_ac, allow_single_arm=eff_sa_c
                            )
                            if (not owner_ac_mismatch_pf) and o_he is not None and o_ts is not None and o_ts > 0:
                                owner_rel_arms_pf = _ora_pf
                            owner_rel_intent_pf = bool(_ora_pf) or _code_has_release_intent(o_ac)
                except Exception:
                    owner_snap_pf = None
                    owner_rel_arms_pf = None
                    owner_grasp_otc_pf = None
                    owner_grasp_closed_pf = None
                    owner_rel_intent_pf = False
                    owner_ac_unverified_pf = True
                    owner_bad_hold_pf = True
                    owner_bad_tcp_pf = True
            elif active_code is not None:
                caller_rel_arms_pf, caller_grasp_otc_pf, caller_grasp_closed_pf = _analyze_gripper_ast(
                    active_code, allow_single_arm=eff_sa_c
                )
                caller_rel_intent_pf = bool(caller_rel_arms_pf) or _code_has_release_intent(active_code)
        if w86_optin_c and owner_attached_pf and owner_ac_mismatch_pf:
            return None
        det_hold: Optional[bool] = None
        if live_holding is not None:
            det_hold = _plain_bool(live_holding)
            if det_hold is None:
                return None
        det_arms_hold, bad_lah = _detach_arms_holding_opt(live_arms_holding)
        if bad_lah:
            return None
        det_hold_contra_c = bool(
            det_hold is not None
            and det_arms_hold is not None
            and any(det_arms_hold.values()) != det_hold
        )
        # CAG safety guard: Independently validate detached caller aggregate-vs-arm holding consistency under `w86_optin`
        # BEFORE acquiring `self._lock` and popping any candidate!
        if w86_optin_c and det_hold_contra_c:
            return None
        det_tcp, bad_ltcp = _detach_opt_xyz(live_tcp)
        if bad_ltcp:
            return None
        det_arms_tcp, bad_latcp = _detach_arms_tcp(live_arms_tcp)
        if bad_latcp:
            return None
        det_post_tcp, bad_ptcp = _detach_opt_xyz(post_tcp_extra)
        if bad_ptcp:
            return None
        det_post_arms_tcp, bad_patcp = _detach_arms_tcp(post_arms_tcp_extra)
        if bad_patcp:
            return None

        # CAG safety guard: Atomically pop & evict intrinsically invalid-TCP (`tcp_invalid=True`) AND definitively
        # obsolete (`hard_epoch_mismatch`, `depth2_disabled`, `superseded_turn`) candidates right after authoritative
        # snapshot validation, BEFORE ANY pre-pop non-destructive `return None` (while still preserving non-destructive
        # return on stale-caller vs valid-owner mismatch where `owner_rel_he_pf == peek0.hard_epoch`!).
        early_evict_entry: Optional[_PoolEntry] = None
        early_evict_reason: Optional[str] = None
        with self._lock:
            peek0 = self._entries.get(req_id_s)
            if peek0 is None:
                return None
            peek0_is_d2 = peek0.branch_type in _DEPTH2_BRANCH_TYPES
            peek0_is_deep = peek0.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            peek0_rel_eligible = (peek0.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
                peek0_is_d2 and self._cfg.depth2_chain_enabled
            )
            peek0_rel_or_exp = peek0_rel_eligible or (peek0.branch_type in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES)
            owner_present_l1 = bool(owner_attached_pf or self._authoritative_outcome_owner is not None)
            owner_live_ok_l1 = bool(
                owner_attached_pf
                and owner_rel_ref is not None
                and self._authoritative_outcome_owner is owner_rel_ref
                and owner_snap_pf is not None
                and getattr(owner_rel_ref, "_live_snap", None) is owner_snap_pf
                and getattr(owner_rel_ref, "_closed", None) is False
                and getattr(owner_rel_ref, "_context_invalidated", None) is False
            )
            if peek0.tcp_invalid:
                if (w86_optin_c or (rel_optin_c and peek0_rel_or_exp)) and owner_present_l1:
                    if (
                        (not owner_live_ok_l1)
                        or (rel_optin_c and peek0_rel_or_exp and owner_ac_unverified_pf)
                        or (exp_oe_i is not None and owner_rel_oe_pf != exp_oe_i)
                    ):
                        return None
                early_evict_reason = "tcp_drift"
            elif w86_optin_c or rel_optin_c:
                auth_he_l1: Optional[int] = None
                auth_ts_l1: Optional[int] = None
                if owner_present_l1:
                    if owner_live_ok_l1 and (exp_oe_i is None or owner_rel_oe_pf == exp_oe_i):
                        if owner_rel_he_pf is not None and (exp_he_i is None or exp_he_i == owner_rel_he_pf):
                            auth_he_l1 = owner_rel_he_pf
                        if (
                            owner_rel_ts_pf is not None
                            and owner_rel_ts_pf > 0
                            and (cur_ts_i is None or cur_ts_i == owner_rel_ts_pf)
                        ):
                            auth_ts_l1 = owner_rel_ts_pf
                else:
                    auth_he_l1 = exp_he_i
                    auth_ts_l1 = cur_ts_i if (cur_ts_i is not None and cur_ts_i > 0) else None
                if auth_he_l1 is not None and auth_he_l1 != peek0.hard_epoch:
                    early_evict_reason = "hard_epoch_mismatch"
                elif peek0_is_d2 and (not self._cfg.depth2_chain_enabled or not peek0.depth2_promoted):
                    early_evict_reason = "depth2_disabled"
                elif auth_ts_l1 is not None:
                    max_valid_turn_l1 = peek0.turn_seq + (
                        int(self._cfg.deep_max_turn_age)
                        if (self._cfg.dual_speed_enabled and peek0_is_deep)
                        else 0
                    )
                    enforce_turn_l1 = bool(
                        w86_optin_c
                        or peek0_is_d2
                        or (self._cfg.dual_speed_enabled and peek0_is_deep)
                        or (
                            rel_optin_c
                            and (
                                (peek0.holding_at_spawn is True and peek0.expected_holding is False)
                                or any(
                                    prev is True and (peek0.expected_arms_holding or {}).get(arm) is False
                                    for arm, prev in (peek0.arms_holding_at_spawn or {}).items()
                                )
                            )
                        )
                    )
                    if enforce_turn_l1 and (peek0.turn_seq <= 0 or auth_ts_l1 > max_valid_turn_l1):
                        early_evict_reason = "superseded_turn"
            if early_evict_reason is not None:
                early_evict_entry = self._entries.pop(req_id_s, None)
                if early_evict_entry is not None:
                    self._sync_fast_ready_meta_locked()
        if early_evict_entry is not None and early_evict_reason is not None:
            if defer_evict_log is not None:
                defer_evict_log.append((early_evict_entry, early_evict_reason))
            else:
                self._record_evict(early_evict_entry, early_evict_reason)
            return None
        # CAG safety guard: After definitive upfront obsolescence eviction, under standalone `w86_optin_c`
        # require valid `expected_hard_epoch` AND positive `current_turn_seq` non-destructively!
        if w86_optin_c and (not owner_attached_pf):
            if exp_he_i is None or cur_ts_i is None or cur_ts_i <= 0:
                return None

        evicted_reason: Optional[str] = None
        entry: Optional[_PoolEntry] = None
        with self._lock:
            auth_now = time.monotonic()
            # CAG safety guard: Peek candidate BEFORE `_entries.pop` to classify planned-release applicability
            # AND validate live owner identity/snapshot/closure/context validity non-destructively (so concurrent
            # snapshot replacement returns `None` without losing a still-valid candidate!).
            peek_ent = self._entries.get(req_id_s)
            if peek_ent is None:
                return None
            peek_is_d2 = peek_ent.branch_type in _DEPTH2_BRANCH_TYPES
            peek_rel_eligible = (peek_ent.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
                peek_is_d2 and self._cfg.depth2_chain_enabled
            )
            peek_otc_branch = (peek_ent.branch_type in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES) or (
                peek_is_d2 and self._cfg.depth2_chain_enabled
            )
            peek_rel_or_exp = peek_rel_eligible or peek_otc_branch
            # CAG safety guard: Whenever `rel_optin_c` is active on `peek_rel_or_exp` and an authoritative owner
            # exists/existed during preflight, verify owner identity, snapshot identity, closure, context validity, and
            # active_code retrieval BEFORE trusting preflight release classification (returning `None` non-destructively!).
            if (
                rel_optin_c
                and peek_rel_or_exp
                and (owner_attached_pf or self._authoritative_outcome_owner is not None)
            ):
                if (
                    (not owner_attached_pf)
                    or owner_rel_ref is None
                    or self._authoritative_outcome_owner is not owner_rel_ref
                    or owner_snap_pf is None
                    or owner_ac_unverified_pf
                    or getattr(owner_rel_ref, "_live_snap", None) is not owner_snap_pf
                    or getattr(owner_rel_ref, "_closed", None) is not False
                    or getattr(owner_rel_ref, "_context_invalidated", None) is not False
                    or (exp_oe_i is not None and owner_rel_oe_pf != exp_oe_i)
                ):
                    return None
            # CAG safety guard: Bind owner-backed open-then-close grasp exemption to authoritative owner epoch/turn/
            # motion/obs provenance so a stale caller + verified OTC AST can never bypass an advanced owner hard epoch!
            peek_grasp_otc_ok = bool(
                rel_optin_c
                and (
                    (
                        owner_attached_pf
                        and (not owner_ac_mismatch_pf)
                        and owner_rel_he_pf is not None
                        and owner_rel_he_pf == peek_ent.hard_epoch
                        and exp_he_i is not None
                        and exp_he_i == owner_rel_he_pf
                        and owner_rel_ts_pf is not None
                        and owner_rel_ts_pf > 0
                        and peek_ent.turn_seq == owner_rel_ts_pf
                        and cur_ts_i is not None
                        and cur_ts_i == owner_rel_ts_pf
                        and owner_in_motion_pf is False
                        and live_in_motion is False
                        and owner_rel_ms_pf is not None
                        and owner_rel_ms_pf > 0
                        and peek_ent.motion_seq > 0
                        and owner_rel_ms_pf == peek_ent.motion_seq
                        and cur_ms_i is not None
                        and cur_ms_i == owner_rel_ms_pf
                        and owner_rel_oe_pf is not None
                        and peek_ent.obs_epoch <= owner_rel_oe_pf
                        and exp_oe_i is not None
                        and exp_oe_i == owner_rel_oe_pf
                        and _is_verified_empty_grasp_match(
                            peek_ent,
                            owner_grasp_otc_pf,
                            owner_det_hold_pf,
                            owner_det_arms_hold_pf,
                            single_arm_topology=eff_sa_c,
                            closed_arms=owner_grasp_closed_pf,
                        )
                    )
                    or (
                        (not owner_attached_pf)
                        and (not bad_caller_ac_c)
                        and exp_he_i is not None
                        and exp_he_i == peek_ent.hard_epoch
                        and cur_ts_i is not None
                        and cur_ts_i > 0
                        and cur_ts_i == peek_ent.turn_seq
                        and live_in_motion is False
                        and cur_ms_i is not None
                        and cur_ms_i > 0
                        and peek_ent.motion_seq > 0
                        and cur_ms_i == peek_ent.motion_seq
                        and exp_oe_i is not None
                        and peek_ent.obs_epoch <= exp_oe_i
                        and _is_verified_empty_grasp_match(
                            peek_ent,
                            caller_grasp_otc_pf,
                            det_hold,
                            det_arms_hold,
                            single_arm_topology=eff_sa_c,
                            closed_arms=caller_grasp_closed_pf,
                        )
                    )
                )
            )
            peek_needs_rel_auth = self._candidate_needs_release_auth(
                peek_ent,
                owner_det_hold_pf if owner_attached_pf else det_hold,
                owner_det_arms_hold_pf if owner_attached_pf else det_arms_hold,
                owner_rel_arms_pf if owner_attached_pf else caller_rel_arms_pf,
                single_arm_topology=eff_sa_c,
                extra_holding=det_hold,
                extra_arms_holding=det_arms_hold,
            )
            peek_rel_cand = bool(
                rel_optin_c
                and (
                    (peek_ent.holding_at_spawn is True and peek_ent.expected_holding is False)
                    or any(
                        prev is True and (peek_ent.expected_arms_holding or {}).get(arm) is False
                        for arm, prev in (peek_ent.arms_holding_at_spawn or {}).items()
                    )
                    or (
                        peek_rel_eligible
                        and (
                            (
                                owner_attached_pf
                                and (
                                    (owner_rel_intent_pf and peek_needs_rel_auth and not peek_grasp_otc_ok)
                                    or owner_ac_mismatch_pf
                                    or owner_ac_unverified_pf
                                )
                            )
                            or (
                                (not owner_attached_pf)
                                and ((caller_rel_intent_pf and peek_needs_rel_auth and not peek_grasp_otc_ok) or bad_caller_ac_c)
                            )
                        )
                    )
                )
            )
            # CAG safety guard: Precompute intrinsic candidate spawn-TCP & Depth-2 holding-baseline usability
            # UPFRONT BEFORE any early non-destructive pre-pop `return None` (OTC grasp preservation, Depth-2/planned-
            # release settlement, or missing-field telemetry skips) so intrinsically unusable candidates are ALWAYS evicted!
            peek_is_deep_c = peek_ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            peek_cross_turn_deep = bool(
                w86_optin_c
                and peek_is_deep_c
                and peek_ent.kind != "perception"
                and (
                    (
                        self._cfg.dual_speed_enabled
                        and cur_ts_i is not None
                        and cur_ts_i > 0
                        and peek_ent.turn_seq < cur_ts_i
                    )
                    or (
                        owner_attached_pf
                        and owner_rel_ts_pf is not None
                        and owner_rel_ts_pf > 0
                        and peek_ent.turn_seq < owner_rel_ts_pf
                    )
                )
            )
            peek_has_hold_base = bool(
                (peek_ent.holding_at_spawn is not None)
                or any(sv is not None for sv in (peek_ent.arms_holding_at_spawn or {}).values())
                or (peek_ent.expected_holding is not None)
                or any(sv is not None for sv in (peek_ent.expected_arms_holding or {}).values())
            )
            peek_cand_spawn_tcp_ok = bool(
                (not peek_ent.tcp_invalid)
                and (
                    all(_is_finite_xyz(v) for v in peek_ent.arms_tcp_at_spawn.values())
                    if peek_ent.arms_tcp_at_spawn
                    else _is_finite_xyz(peek_ent.tcp_at_spawn)
                )
            )
            peek_cand_hold_base_ok = bool(
                (not peek_is_d2)
                or self._has_usable_holding_baseline(
                    peek_ent.holding_at_spawn,
                    peek_ent.arms_holding_at_spawn,
                    single_arm_topology=eff_sa_c,
                )
            )
            peek_otc_owner_struct_pf = bool(
                rel_optin_c
                and peek_otc_branch
                and owner_attached_pf
                and owner_grasp_otc_pf
                and _is_verified_empty_grasp_match(
                    peek_ent,
                    owner_grasp_otc_pf,
                    owner_det_hold_pf,
                    owner_det_arms_hold_pf,
                    single_arm_topology=eff_sa_c,
                    closed_arms=owner_grasp_closed_pf,
                    require_live_closed=False,
                )
            )
            peek_otc_caller_struct_pf = bool(
                rel_optin_c
                and peek_otc_branch
                and (not owner_attached_pf)
                and caller_grasp_otc_pf
                and _is_verified_empty_grasp_match(
                    peek_ent,
                    caller_grasp_otc_pf,
                    det_hold,
                    det_arms_hold,
                    single_arm_topology=eff_sa_c,
                    closed_arms=caller_grasp_closed_pf,
                    require_live_closed=False,
                )
            )
            # CAG safety guard: Do NOT require a spawn TCP anchor via `peek_rel_cand` for a non-fresh absolute pending
            # OTC grasp (`peek_otc_struct_pf` with no holding drop); only genuine planned-release drops/non-OTC releases
            # require a spawn TCP anchor unconditionally!
            peek_rel_drop_pf = bool(
                rel_optin_c
                and (
                    (peek_ent.holding_at_spawn is True and peek_ent.expected_holding is False)
                    or any(
                        prev is True and (peek_ent.expected_arms_holding or {}).get(arm) is False
                        for arm, prev in (peek_ent.arms_holding_at_spawn or {}).items()
                    )
                )
            )
            peek_otc_struct_pf = bool(peek_otc_owner_struct_pf or peek_otc_caller_struct_pf)
            peek_need_tcp_anchor_pf = bool(
                peek_rel_drop_pf
                or (peek_rel_cand and not peek_otc_struct_pf)
                or (peek_is_d2 and self._cfg.depth2_chain_enabled)
                or peek_cross_turn_deep
                or (
                    (
                        w86_optin_c
                        or peek_grasp_otc_ok
                        or peek_otc_struct_pf
                        or (rel_optin_c and peek_rel_or_exp and owner_attached_pf)
                    )
                    and (peek_ent.is_fresh or (owner_attached_pf and peek_ent.has_relative_goto))
                )
            )
            peek_cand_tcp_usable_pf = bool(
                (not peek_ent.tcp_invalid)
                and ((not (peek_need_tcp_anchor_pf or peek_ent.has_relative_goto)) or peek_cand_spawn_tcp_ok)
            )
            # CAG safety guard: For structurally matching OTC candidates across ALL
            # expected-holding-eligible branches, reject non-destructively BEFORE `_entries.pop` whenever motion is
            # not yet settled, provenance is missing/mismatched, OR physical grasp confirmation (`require_live_closed=True`)
            # is missing/unconfirmed — ONLY if candidate itself has usable spawn TCP & Depth-2 holding baseline!
            if peek_cand_tcp_usable_pf and peek_cand_hold_base_ok and (
                (
                    peek_otc_owner_struct_pf
                    and (
                        live_in_motion is not False
                        or owner_in_motion_pf is not False
                        or exp_he_i is None
                        or owner_rel_he_pf is None
                        or exp_he_i != owner_rel_he_pf
                        or peek_ent.hard_epoch != owner_rel_he_pf
                        or cur_ts_i is None
                        or cur_ts_i <= 0
                        or owner_rel_ts_pf is None
                        or owner_rel_ts_pf <= 0
                        or cur_ts_i != owner_rel_ts_pf
                        or peek_ent.turn_seq <= 0
                        or peek_ent.turn_seq != owner_rel_ts_pf
                        or cur_ms_i is None
                        or cur_ms_i <= 0
                        or owner_rel_ms_pf is None
                        or owner_rel_ms_pf <= 0
                        or cur_ms_i != owner_rel_ms_pf
                        or peek_ent.motion_seq <= 0
                        or peek_ent.motion_seq != owner_rel_ms_pf
                        or exp_oe_i is None
                        or owner_rel_oe_pf is None
                        or exp_oe_i != owner_rel_oe_pf
                        or peek_ent.obs_epoch > owner_rel_oe_pf
                        or (
                            not _is_verified_empty_grasp_match(
                                peek_ent,
                                owner_grasp_otc_pf,
                                owner_det_hold_pf,
                                owner_det_arms_hold_pf,
                                single_arm_topology=eff_sa_c,
                                closed_arms=owner_grasp_closed_pf,
                            )
                        )
                        or (
                            (peek_is_d2 or peek_is_deep_c or peek_rel_cand)
                            and det_hold is None
                            and det_arms_hold is None
                        )
                        or (
                            (det_hold is not None or det_arms_hold is not None)
                            and (
                                not _is_verified_empty_grasp_match(
                                    peek_ent,
                                    owner_grasp_otc_pf,
                                    det_hold,
                                    det_arms_hold,
                                    single_arm_topology=eff_sa_c,
                                    closed_arms=owner_grasp_closed_pf,
                                )
                            )
                        )
                    )
                )
                or (
                    peek_otc_caller_struct_pf
                    and (
                        live_in_motion is not False
                        or exp_he_i is None
                        or peek_ent.hard_epoch != exp_he_i
                        or cur_ts_i is None
                        or cur_ts_i <= 0
                        or peek_ent.turn_seq <= 0
                        or peek_ent.turn_seq != cur_ts_i
                        or cur_ms_i is None
                        or cur_ms_i <= 0
                        or peek_ent.motion_seq <= 0
                        or peek_ent.motion_seq != cur_ms_i
                        or exp_oe_i is None
                        or peek_ent.obs_epoch > exp_oe_i
                        or (
                            not _is_verified_empty_grasp_match(
                                peek_ent,
                                caller_grasp_otc_pf,
                                det_hold,
                                det_arms_hold,
                                single_arm_topology=eff_sa_c,
                                closed_arms=caller_grasp_closed_pf,
                            )
                        )
                    )
                )
            ):
                return None
            enforce_rel_or_w86_c = bool(w86_optin_c or peek_rel_cand)
            # CAG safety guard: Clamp `ts = max(auth_now, now_f)` and enforce future-timestamp
            # checks for ALL release-eligible & expected-holding-eligible entries under `rel_optin_c`!
            enforce_auth_time_c = bool(
                enforce_rel_or_w86_c or (rel_optin_c and (peek_rel_eligible or peek_otc_branch))
            )
            if enforce_auth_time_c:
                ts = max(auth_now, now_f) if now_f is not None else auth_now
            else:
                ts = auth_now if now_f is None else now_f
            if dl_f is not None and ts >= dl_f - 0.1:
                return None
            # CAG safety guard: Validate live owner identity, snapshot identity, closure, context validity, AND
            # caller-vs-owner `obs_epoch` parity (`exp_oe_i == owner_rel_oe_pf`) inside `self._lock` BEFORE `_entries.pop`
            # so stale caller obs or concurrent snapshot replacement returns `None` non-destructively!
            if enforce_rel_or_w86_c and (owner_attached_pf or self._authoritative_outcome_owner is not None):
                if (
                    (not owner_attached_pf)
                    or owner_rel_ref is None
                    or self._authoritative_outcome_owner is not owner_rel_ref
                    or owner_snap_pf is None
                    or getattr(owner_rel_ref, "_live_snap", None) is not owner_snap_pf
                    or getattr(owner_rel_ref, "_closed", None) is not False
                    or getattr(owner_rel_ref, "_context_invalidated", None) is not False
                    or (exp_oe_i is not None and owner_rel_oe_pf != exp_oe_i)
                    or ((peek_is_d2 or peek_rel_cand) and (exp_oe_i is None or owner_rel_oe_pf is None))
                ):
                    return None
            # CAG safety guard: Independently reject Depth-2 & planned-release candidates (standalone OR owner-backed)
            # BEFORE `_entries.pop` when `exp_oe_i` is missing or stale (`peek_ent.obs_epoch > exp_oe_i`)!
            if (peek_is_d2 or peek_rel_cand) and (exp_oe_i is None or peek_ent.obs_epoch > exp_oe_i):
                return None
            # CAG safety guard: Depth-2 consumption strictly requires a live authoritative owner — reject missing-owner
            # Depth-2 non-destructively BEFORE `_entries.pop` (100% parity with `select_eligible` & `count_healthy_ready`)!
            if peek_is_d2 and self._cfg.depth2_chain_enabled:
                if (
                    (not owner_attached_pf)
                    or owner_rel_ref is None
                    or self._authoritative_outcome_owner is not owner_rel_ref
                    or owner_snap_pf is None
                    or getattr(owner_rel_ref, "_live_snap", None) is not owner_snap_pf
                    or getattr(owner_rel_ref, "_closed", None) is not False
                    or getattr(owner_rel_ref, "_context_invalidated", None) is not False
                    or (exp_oe_i is not None and owner_rel_oe_pf != exp_oe_i)
                ):
                    return None
            # CAG safety guard: Validate required caller `exp_he_i` AND positive `cur_ts_i` BEFORE
            # `_entries.pop` for owner-backed `w86_optin_c`, owner-backed `rel_optin_c and peek_rel_or_exp`, AND all
            # `peek_rel_cand` so stale/missing caller epoch or turn returns `None` non-destructively!
            if ((w86_optin_c or (rel_optin_c and peek_rel_or_exp)) and owner_attached_pf) or peek_rel_cand:
                if exp_he_i is None or cur_ts_i is None or cur_ts_i <= 0:
                    return None
                if owner_attached_pf:
                    if (
                        owner_rel_he_pf is None
                        or exp_he_i != owner_rel_he_pf
                        or owner_rel_ts_pf is None
                        or owner_rel_ts_pf <= 0
                        or cur_ts_i != owner_rel_ts_pf
                    ):
                        return None
                elif peek_rel_cand and (
                    peek_ent.hard_epoch != exp_he_i
                    or peek_ent.turn_seq <= 0
                    or peek_ent.turn_seq != cur_ts_i
                ):
                    return None
            # CAG safety guard: Whenever `rel_optin_c` is active and an authoritative owner is attached, reject
            # `peek_rel_or_exp` entries BEFORE `_entries.pop` if owner active_code/release intent could not be established!
            if (
                rel_optin_c
                and peek_rel_or_exp
                and (owner_attached_pf or self._authoritative_outcome_owner is not None)
                and ((not owner_attached_pf) or owner_ac_unverified_pf)
            ):
                return None
            # CAG safety guard: For BOTH Depth-2 AND planned-release entries, validate caller `cur_ms_i`
            # & settled motion (`live_in_motion is False`) against authoritative owner snapshot (when attached) AND
            # `peek_ent` BEFORE `_entries.pop` — ONLY when candidate itself has usable spawn TCP & holding baseline!
            if (
                ((peek_is_d2 and self._cfg.depth2_chain_enabled) or peek_rel_cand)
                and peek_cand_tcp_usable_pf
                and peek_cand_hold_base_ok
            ):
                if (
                    live_in_motion is not False
                    or cur_ms_i is None
                    or cur_ms_i <= 0
                    or peek_ent.motion_seq <= 0
                    or cur_ms_i != peek_ent.motion_seq
                    or (
                        owner_attached_pf
                        and (
                            owner_in_motion_pf is not False
                            or owner_rel_ms_pf is None
                            or owner_rel_ms_pf <= 0
                            or owner_rel_ms_pf != peek_ent.motion_seq
                            or cur_ms_i != owner_rel_ms_pf
                        )
                    )
                ):
                    return None
            # CAG safety guard: Reject malformed caller `active_code`, owner `active_code` mismatch,
            # OR any caller-vs-owner contradiction (holding/presence, TCP, motion_seq, in_motion) non-destructively
            # BEFORE `_entries.pop` so stale/incomplete caller telemetry NEVER destructively evicts a valid entry!
            _pf_mb, _pf_mr, _pf_mhe, _pf_mms = _unpack_authenticated_motion_outcome(
                getattr(owner_rel_ref, "_prev_motion_outcome_tuple", None) if owner_rel_ref is not None else None
            )
            _pf_has_auth_gf_term = bool(
                exp_he_i is not None
                and cur_ms_i is not None
                and cur_ms_i > 0
                and _pf_mhe == exp_he_i
                and _pf_mms == cur_ms_i
                and _pf_mhe == peek_ent.hard_epoch
                and _pf_mms == peek_ent.motion_seq
                and (_pf_mb is not None or _pf_mr is not None)
            )
            caller_owner_motion_contra_pf = bool(
                owner_attached_pf
                and (
                    (
                        w86_optin_c
                        and (peek_ent.branch_type in _OUTCOME_GATED_RECOVERY_BRANCHES)
                        and (
                            cur_ms_i is None
                            or cur_ms_i <= 0
                            or owner_rel_ms_pf is None
                            or owner_rel_ms_pf <= 0
                            or cur_ms_i != owner_rel_ms_pf
                        )
                    )
                    or (
                        cur_ms_i is not None
                        and (cur_ms_i < 0 or owner_rel_ms_pf is None or cur_ms_i != owner_rel_ms_pf)
                    )
                    or (
                        live_in_motion is not None
                        and owner_in_motion_pf is not None
                        and live_in_motion != owner_in_motion_pf
                    )
                    or (
                        w86_optin_c
                        and (peek_ent.branch_type in _GRASP_FAIL_BRANCH_TYPES)
                        and owner_in_motion_pf is not None
                        and live_in_motion != owner_in_motion_pf
                        and (not _pf_has_auth_gf_term)
                    )
                )
            )
            caller_owner_hold_contra_pf = bool(
                owner_attached_pf
                and (
                    owner_bad_hold_pf
                    or (det_hold is not None and owner_det_hold_pf is not None and det_hold != owner_det_hold_pf)
                    or (
                        det_arms_hold is not None
                        and owner_det_arms_hold_pf is not None
                        and det_arms_hold != owner_det_arms_hold_pf
                    )
                    or (
                        det_arms_hold is not None
                        and owner_det_hold_pf is not None
                        and any(det_arms_hold.values()) != owner_det_hold_pf
                    )
                    or (
                        owner_det_arms_hold_pf is not None
                        and det_hold is not None
                        and any(owner_det_arms_hold_pf.values()) != det_hold
                    )
                    or (
                        (peek_is_d2 or peek_rel_cand)
                        and (det_hold != owner_det_hold_pf or det_arms_hold != owner_det_arms_hold_pf)
                    )
                    or (
                        (w86_optin_c or (rel_optin_c and peek_rel_or_exp))
                        and (
                            (owner_det_hold_pf is not None and det_hold is None)
                            or (
                                owner_det_arms_hold_pf is not None
                                and (
                                    det_arms_hold is None
                                    or any(
                                        det_arms_hold.get(ak) is None
                                        for ak, ov in owner_det_arms_hold_pf.items()
                                        if ov is not None
                                    )
                                )
                            )
                        )
                    )
                )
            )
            caller_owner_tcp_contra_pf = bool(
                owner_attached_pf
                and (
                    owner_bad_tcp_pf
                    or (det_tcp is not None and owner_det_tcp_pf is not None and det_tcp != owner_det_tcp_pf)
                    or (
                        det_arms_tcp is not None
                        and owner_det_arms_tcp_pf is not None
                        and det_arms_tcp != owner_det_arms_tcp_pf
                    )
                    or (
                        (w86_optin_c or (rel_optin_c and peek_rel_or_exp))
                        and (
                            (
                                self._has_verified_tcp_anchor(peek_ent, owner_det_tcp_pf, owner_det_arms_tcp_pf)
                                and (not self._has_verified_tcp_anchor(peek_ent, det_tcp, det_arms_tcp))
                            )
                            or (
                                owner_det_arms_tcp_pf is not None
                                and bool(peek_ent.arms_tcp_at_spawn)
                                and (
                                    det_arms_tcp is None
                                    or any(
                                        not _is_finite_xyz(det_arms_tcp.get(ak))
                                        for ak, ov in owner_det_arms_tcp_pf.items()
                                        if _is_finite_xyz(ov)
                                    )
                                )
                            )
                        )
                    )
                    or (
                        peek_is_d2
                        and self._cfg.depth2_chain_enabled
                        and (det_tcp != owner_det_tcp_pf or det_arms_tcp != owner_det_arms_tcp_pf)
                    )
                )
            )
            peek_need_hold_pf = bool(
                peek_rel_cand
                or (w86_optin_c and (peek_is_deep_c or peek_is_d2 or peek_has_hold_base))
                or (
                    rel_optin_c
                    and peek_rel_or_exp
                    and (
                        peek_is_deep_c
                        or (
                            peek_has_hold_base
                            and (owner_attached_pf or check_holding or det_hold is not None or det_arms_hold is not None)
                        )
                    )
                )
            )

            def _missing_req_hold_pf(
                h_val: Optional[bool],
                ah_val: Optional[Mapping[str, bool]],
            ) -> bool:
                return bool(
                    (h_val is None and ah_val is None)
                    or ((peek_ent.holding_at_spawn is not None or peek_ent.expected_holding is not None) and h_val is None)
                    or (
                        any(sv is not None for sv in (peek_ent.arms_holding_at_spawn or {}).values())
                        and (
                            ah_val is None
                            or any(
                                ah_val.get(ak) is None
                                for ak, sv in (peek_ent.arms_holding_at_spawn or {}).items()
                                if sv is not None
                            )
                        )
                    )
                    or (
                        any(sv is not None for sv in (peek_ent.expected_arms_holding or {}).values())
                        and (
                            ah_val is None
                            or any(
                                ah_val.get(ak) is None
                                for ak, sv in (peek_ent.expected_arms_holding or {}).items()
                                if sv is not None
                            )
                        )
                    )
                )

            # CAG safety guard: Never let missing TCP/holding/obs_epoch mask definitive `hard_epoch_mismatch`
            # or `superseded_turn` eviction (accounting for `deep_max_turn_age` on dual-speed `deep_subgoal_next`)!
            peek_max_valid_turn_pf = peek_ent.turn_seq + (
                int(self._cfg.deep_max_turn_age)
                if (self._cfg.dual_speed_enabled and peek_is_deep_c)
                else 0
            )
            peek_not_definitively_obsolete_pf = bool(
                (exp_he_i is None or exp_he_i == peek_ent.hard_epoch)
                and ((not owner_attached_pf) or owner_rel_he_pf is None or owner_rel_he_pf == peek_ent.hard_epoch)
                and (
                    (not (w86_optin_c or peek_is_d2 or peek_rel_cand or (self._cfg.dual_speed_enabled and peek_is_deep_c)))
                    or (
                        (cur_ts_i is None or cur_ts_i <= peek_max_valid_turn_pf)
                        and ((not owner_attached_pf) or owner_rel_ts_pf is None or owner_rel_ts_pf <= peek_max_valid_turn_pf)
                    )
                )
            )
            standalone_missing_field_pf = bool(
                peek_not_definitively_obsolete_pf
                and (
                    (
                        peek_need_tcp_anchor_pf
                        and peek_cand_spawn_tcp_ok
                        and peek_cand_hold_base_ok
                        and (
                            (not self._has_verified_tcp_anchor(peek_ent, det_tcp, det_arms_tcp))
                            or (
                                owner_attached_pf
                                and (not self._has_verified_tcp_anchor(peek_ent, owner_det_tcp_pf, owner_det_arms_tcp_pf))
                            )
                        )
                    )
                    or (
                        peek_need_hold_pf
                        and peek_cand_hold_base_ok
                        and peek_cand_tcp_usable_pf
                        and (
                            _missing_req_hold_pf(det_hold, det_arms_hold)
                            or (owner_attached_pf and _missing_req_hold_pf(owner_det_hold_pf, owner_det_arms_hold_pf))
                        )
                    )
                    # CAG safety guard: Under `w86_optin_c` (standalone OR owner-attached), or owner-backed
                    # `rel_optin_c and peek_rel_or_exp` with owner `obs_epoch=None`, reject missing `obs_epoch`
                    # non-destructively BEFORE `_entries.pop` for valid non-superseded entries (100% 3-way parity!)
                    or (
                        (
                            (w86_optin_c and (exp_oe_i is None or (owner_attached_pf and owner_rel_oe_pf is None)))
                            or (owner_attached_pf and rel_optin_c and peek_rel_or_exp and owner_rel_oe_pf is None)
                        )
                        and peek_cand_hold_base_ok
                        and peek_cand_tcp_usable_pf
                    )
                )
            )
            if (
                standalone_missing_field_pf
                or (
                    (w86_optin_c or (rel_optin_c and peek_rel_or_exp) or peek_rel_cand)
                    and (
                        det_hold_contra_c
                        or caller_owner_tcp_contra_pf
                        or caller_owner_hold_contra_pf
                        or caller_owner_motion_contra_pf
                    )
                )
            ) or (
                rel_optin_c
                and peek_rel_or_exp
                and (
                    bad_caller_ac_c
                    or det_hold_contra_c
                    or (owner_attached_pf and (owner_ac_mismatch_pf or caller_owner_hold_contra_pf))
                )
            ) or (
                peek_rel_cand and ((owner_attached_pf and (owner_ac_mismatch_pf or owner_ac_unverified_pf)) or det_hold_contra_c)
            ):
                return None
            entry = self._entries.pop(req_id_s, None)
            if entry is None:
                return None
            self._sync_fast_ready_meta_locked()
            is_d2_entry = entry.branch_type in _DEPTH2_BRANCH_TYPES
            if enforce_auth_time_c:
                if (
                    entry.done_ts > auth_now
                    or entry.obs_ts > auth_now
                    or entry.rgb_ts > auth_now
                    or (is_d2_entry and entry.spawn_ts > auth_now)
                ):
                    evicted_reason = "ttl_expired"
            # CAG safety guard: Use `enforce_auth_time_c` so `active_turn_cont` MUST match the live
            # authoritative owner's `turn_seq` across ALL release-eligible entries (never exempting via stale `cur_ts_i`!).
            owner_turn_cont_ok = True
            if enforce_auth_time_c and (owner_attached_pf or self._authoritative_outcome_owner is not None):
                owner_turn_cont_ok = bool(
                    owner_attached_pf
                    and owner_rel_ref is not None
                    and self._authoritative_outcome_owner is owner_rel_ref
                    and owner_snap_pf is not None
                    and getattr(owner_rel_ref, "_live_snap", None) is owner_snap_pf
                    and owner_rel_ts_pf is not None
                    and entry.turn_seq == owner_rel_ts_pf
                )
            active_turn_cont = (
                (not is_d2_entry)
                and (entry.used_synthetic_no_rgb is True)
                and (not entry.is_fresh)
                and entry.turn_seq > 0
                and (cur_ts_i is not None)
                and (entry.turn_seq == cur_ts_i)
                and owner_turn_cont_ok
            )
            do_holding_check = check_holding or (det_hold is not None) or (det_arms_hold is not None)
            do_tcp_check = (
                check_tcp
                or (det_tcp is not None)
                or (det_arms_tcp is not None)
                or (det_post_tcp is not None)
                or (det_post_arms_tcp is not None)
            )
            is_deep_entry = entry.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            is_deep_dual = self._cfg.dual_speed_enabled and is_deep_entry
            # CAG safety guard: Clamp caller-supplied `ttl_s` & `max_obs_age_s` against
            # configured ceilings for Depth-2, holding-drop, AND all `rel_or_exp` entries under `rel_optin_c`
            # (preserving tighter caller overrides & `deep_max_obs_age_s` semantics for `deep_subgoal_next`)!
            entry_rel_or_exp_c = (
                entry.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES
                or entry.branch_type in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES
                or (is_d2_entry and self._cfg.depth2_chain_enabled)
            )
            is_planned_rel_clamp_c = bool(
                rel_optin_c
                and (
                    (entry.holding_at_spawn is True and entry.expected_holding is False)
                    or any(
                        prev is True and (entry.expected_arms_holding or {}).get(arm) is False
                        for arm, prev in (entry.arms_holding_at_spawn or {}).items()
                    )
                    or entry_rel_or_exp_c
                )
            )
            # CAG safety guard: Never allow caller overrides to loosen configured global TTL ceiling for Depth-2 or planned release!
            if is_d2_entry:
                eff_ttl_c = min(float(self._cfg.ttl_s), float(self._cfg.depth2_max_ttl_s), eff_ttl)
            elif is_planned_rel_clamp_c:
                eff_ttl_c = min(float(self._cfg.ttl_s), eff_ttl)
            else:
                eff_ttl_c = eff_ttl
            # POOL-guard & CAG safety guard: Clamp obs-age ceiling for Depth-2 & `rel_or_exp` entries while
            # preserving `deep_max_obs_age_s` semantics for `deep_subgoal_next`!
            if is_d2_entry or (is_planned_rel_clamp_c and not is_deep_dual):
                eff_entry_obs_age = min(float(self._cfg.max_obs_age_s), eff_obs_age)
            elif is_deep_dual:
                eff_entry_obs_age = (
                    float(self._cfg.deep_max_obs_age_s)
                    if max_obs_age_s is None
                    else min(eff_obs_age, float(self._cfg.deep_max_obs_age_s))
                )
            else:
                eff_entry_obs_age = eff_obs_age
            if evicted_reason is not None:
                pass
            elif is_d2_entry and (not self._cfg.depth2_chain_enabled or not entry.depth2_promoted):
                evicted_reason = "depth2_disabled"
            # POOL-guard & CAG safety guard: Unconditionally enforce `expected_hard_epoch` match for
            # `deep_subgoal_next`, `depth2_chained`, AND ALL branches under `w86_optin_c`!
            elif ((is_deep_entry or is_d2_entry or w86_optin_c) and (exp_he_i is None or entry.hard_epoch != exp_he_i)) or (
                exp_he_i is not None and entry.hard_epoch != exp_he_i
            ):
                evicted_reason = "hard_epoch_mismatch"
            # CAG safety guard: Unconditionally require positive matching `current_turn_seq` for `depth2_chained`!
            elif is_d2_entry and (
                cur_ts_i is None
                or cur_ts_i <= 0
                or entry.turn_seq <= 0
                or entry.turn_seq != cur_ts_i
            ):
                evicted_reason = "superseded_turn"
            # POOL-guard & CAG safety guard: Unconditionally fail closed on missing/zero/negative/future/over-age
            # `current_turn_seq` (for dual-speed) AND authoritative owner `turn_seq` (for ALL `is_deep_entry` under
            # CAG opt-in + attached owner, even when `dual_speed_enabled=False`!)
            elif (
                is_deep_dual
                and (
                    cur_ts_i is None
                    or cur_ts_i <= 0
                    or entry.turn_seq <= 0
                    or entry.turn_seq > cur_ts_i
                    or (cur_ts_i - entry.turn_seq) > self._cfg.deep_max_turn_age
                )
            ) or (
                # CAG safety guard: Under `w86_optin`, EVERY non-dual-speed entry (standalone & owner-backed)
                # requires positive exact `current_turn_seq == entry.turn_seq > 0` (100% parity with `select_eligible` & `count_healthy_ready`!).
                (not is_deep_dual)
                and w86_optin_c
                and (
                    cur_ts_i is None
                    or cur_ts_i <= 0
                    or entry.turn_seq <= 0
                    or entry.turn_seq != cur_ts_i
                )
            ) or (
                is_deep_entry
                and w86_optin_c
                and (owner_attached_pf or self._authoritative_outcome_owner is not None)
                and (
                    owner_rel_ts_pf is None
                    or owner_rel_ts_pf <= 0
                    or entry.turn_seq <= 0
                    or entry.turn_seq > owner_rel_ts_pf
                    or (owner_rel_ts_pf - entry.turn_seq)
                    > (self._cfg.deep_max_turn_age if self._cfg.dual_speed_enabled else 0)
                )
            ) or (
                # CAG safety guard: Under CAG opt-in + attached authoritative owner, ALL non-deep entries MUST match
                # the live authoritative owner's positive `turn_seq` (no stale nominal consumption across turns!)
                (not is_deep_entry)
                and w86_optin_c
                and (owner_attached_pf or self._authoritative_outcome_owner is not None)
                and (
                    owner_rel_ts_pf is None
                    or owner_rel_ts_pf <= 0
                    or entry.turn_seq <= 0
                    or entry.turn_seq != owner_rel_ts_pf
                )
            ):
                evicted_reason = "superseded_turn"
            elif (
                (not math.isfinite(entry.done_ts))
                or entry.done_ts <= 0.0
                or entry.done_ts > ts
                or (ts - entry.done_ts) > eff_ttl_c
                or (is_d2_entry and ((not math.isfinite(entry.spawn_ts)) or entry.spawn_ts <= 0.0 or entry.spawn_ts > ts or (ts - entry.spawn_ts) > float(self._cfg.depth2_max_ttl_s)))
            ):
                evicted_reason = "ttl_expired"
            # guard & guard: ALWAYS reject future/negative/non-finite timestamps, and require > 0.0 for non-synthetic!
            elif (not math.isfinite(entry.rgb_ts)) or entry.rgb_ts < 0.0 or entry.rgb_ts > ts:
                evicted_reason = "obs_too_old"
            elif (not math.isfinite(entry.obs_ts)) or entry.obs_ts < 0.0 or entry.obs_ts > ts:
                evicted_reason = "obs_too_old"
            elif (not owner_turn_cont_ok) and entry.used_synthetic_no_rgb and (not entry.is_fresh) and (not is_d2_entry) and (not is_deep_entry):
                evicted_reason = "superseded_turn"
            elif (not active_turn_cont) and (not entry.used_synthetic_no_rgb) and (entry.rgb_ts <= 0.0 or entry.obs_ts <= 0.0):
                evicted_reason = "obs_too_old"
            elif (not active_turn_cont) and entry.rgb_ts > 0.0 and (ts - entry.rgb_ts) > eff_entry_obs_age:
                evicted_reason = "obs_too_old"
            elif (not active_turn_cont) and entry.obs_ts > 0.0 and (ts - entry.obs_ts) > eff_entry_obs_age:
                evicted_reason = "obs_too_old"
            elif entry.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                owner_gf = self._authoritative_outcome_owner
                auth_gf = owner_gf._prev_motion_outcome_tuple if owner_gf is not None else None
                m_blk_gf, m_rch_gf, m_he_gf, m_ms_gf = _unpack_authenticated_motion_outcome(auth_gf)
                has_auth_gf_term = (
                    exp_he_i is not None
                    and cur_ms_i is not None
                    and m_he_gf == exp_he_i
                    and m_ms_gf == cur_ms_i
                    and (m_blk_gf is not None or m_rch_gf is not None)
                )
                # guard & CAG safety guard: Fail closed on unknown `live_in_motion=None` unless an authoritative
                # terminal outcome exists, AND when CAG opt-in + owner are active also verify authoritative owner
                # `motion_seq` & terminal status (`owner_in_motion_pf is False` or authenticated terminal outcome)!
                gf_term_c = (live_in_motion is False) or has_auth_gf_term
                owner_gf_motion_ok = True
                if w86_optin_c and (owner_attached_pf or owner_gf is not None):
                    owner_gf_live = (
                        owner_attached_pf
                        and owner_rel_ref is not None
                        and self._authoritative_outcome_owner is owner_rel_ref
                        and owner_snap_pf is not None
                        and getattr(owner_rel_ref, "_live_snap", None) is owner_snap_pf
                        and getattr(owner_rel_ref, "_context_invalidated", None) is False
                        and getattr(owner_rel_ref, "_closed", None) is False
                    )
                    owner_gf_motion_ok = (
                        owner_gf_live
                        and owner_rel_he_pf == entry.hard_epoch
                        and owner_rel_ms_pf == entry.motion_seq
                        and ((owner_in_motion_pf is False) or has_auth_gf_term)
                    )
                if not (
                    gf_term_c
                    and owner_gf_motion_ok
                    and exp_he_i is not None
                    and entry.hard_epoch == exp_he_i
                    and cur_ms_i is not None
                    and cur_ms_i > 0
                    and entry.motion_seq == cur_ms_i
                    and _grasp_fail_outcome_matched(entry, det_hold, det_arms_hold)
                ):
                    evicted_reason = "outcome_mismatch"
            elif entry.branch_type in _BLOCKED_RETRACT_BRANCH_TYPES:
                # guard & CAG safety guard: Read verified owning scheduler's immutable outcome tuple directly AND,
                # under CAG opt-in, verify the live authoritative owner snapshot has NOT advanced past `entry.motion_seq`!
                owner = self._authoritative_outcome_owner
                auth_raw = owner._prev_motion_outcome_tuple if owner is not None else None
                m_blk_c, m_rch_c, m_orig_he, m_orig_ms = _unpack_authenticated_motion_outcome(auth_raw)
                owner_br_motion_ok = True
                if w86_optin_c and (owner_attached_pf or owner is not None):
                    owner_br_live = (
                        owner_attached_pf
                        and owner_rel_ref is not None
                        and self._authoritative_outcome_owner is owner_rel_ref
                        and owner_snap_pf is not None
                        and getattr(owner_rel_ref, "_live_snap", None) is owner_snap_pf
                        and getattr(owner_rel_ref, "_context_invalidated", None) is False
                        and getattr(owner_rel_ref, "_closed", None) is False
                    )
                    owner_br_motion_ok = (
                        owner_br_live
                        and owner_rel_he_pf == entry.hard_epoch
                        and owner_rel_ms_pf == entry.motion_seq
                    )
                if not (
                    owner_br_motion_ok
                    and exp_he_i is not None
                    and entry.hard_epoch == exp_he_i
                    and cur_ms_i is not None
                    and cur_ms_i > 0
                    and entry.motion_seq == cur_ms_i
                    and m_orig_he is not None
                    and m_orig_he == entry.hard_epoch
                    and m_orig_ms is not None
                    and m_orig_ms == entry.motion_seq
                    and _blocked_retract_outcome_matched(m_blk_c, m_rch_c)
                ):
                    evicted_reason = "outcome_mismatch"

            # Unified post-outcome holding & TCP checks (guard: ALWAYS enforce 15mm check for `has_relative_goto`!)
            if evicted_reason is None:
                # guard / CAG safety: Compute authoritative owner state FIRST so cross-turn deep TCP
                # validation, planned-release motion gating, and detached Depth-2 checks are 100% consistent!
                owner_present_now = owner_attached_pf or (self._authoritative_outcome_owner is not None)
                owner_snap_still_live = (
                    owner_attached_pf
                    and owner_rel_ref is not None
                    and self._authoritative_outcome_owner is owner_rel_ref
                    and owner_snap_pf is not None
                    and getattr(owner_rel_ref, "_live_snap", None) is owner_snap_pf
                    and getattr(owner_rel_ref, "_context_invalidated", None) is False
                    and getattr(owner_rel_ref, "_closed", None) is False
                )
                deep_action_cross_turn_c = (
                    is_deep_dual
                    and entry.kind != "perception"
                    and cur_ts_i is not None
                    and cur_ts_i > 0
                    and entry.turn_seq < cur_ts_i
                )
                owner_deep_cross_turn_c = bool(
                    w86_optin_c
                    and owner_present_now
                    and is_deep_entry
                    and entry.kind != "perception"
                    and owner_rel_ts_pf is not None
                    and owner_rel_ts_pf > 0
                    and entry.turn_seq < owner_rel_ts_pf
                )
                is_cross_turn_deep_c = bool(deep_action_cross_turn_c or owner_deep_cross_turn_c)
                # CAG safety guard: Use exact `deep_max_tcp_drift_m` (0.18m) consistently across `select_eligible`,
                # `count_healthy_ready`, AND `consume` for cross-turn deep physical actions (only tightening if caller
                # explicitly supplied a tighter `max_tcp_drift_m`!).
                deep_drift_lim_c = (
                    float(self._cfg.deep_max_tcp_drift_m)
                    if max_tcp_drift_m is None
                    else min(float(self._cfg.deep_max_tcp_drift_m), eff_tcp_drift)
                )
                if is_d2_entry:
                    # CAG safety guard: Never allow caller overrides to loosen configured global TCP drift ceiling for Depth-2!
                    eff_drift_c = min(float(self._cfg.max_tcp_drift_m), float(self._cfg.depth2_max_drift_m), eff_tcp_drift)
                elif is_cross_turn_deep_c and not entry.is_fresh and not entry.has_relative_goto:
                    eff_drift_c = deep_drift_lim_c if w86_optin_c else float(self._cfg.deep_max_tcp_drift_m)
                else:
                    eff_drift_c = min(float(self._cfg.max_tcp_drift_m), eff_tcp_drift) if (w86_optin_c or is_planned_rel_clamp_c) else eff_tcp_drift
                if w86_optin_c:
                    missing_cross_turn_anchor_c = (is_cross_turn_deep_c or is_d2_entry) and (
                        not self._has_verified_tcp_anchor(entry, det_tcp, det_arms_tcp)
                    )
                else:
                    missing_cross_turn_anchor_c = deep_action_cross_turn_c and not (
                        (_is_finite_xyz(det_tcp) and _is_finite_xyz(entry.tcp_at_spawn))
                        or (bool(det_arms_tcp) and bool(entry.arms_tcp_at_spawn))
                    )
                # CAG safety guard: Scope planned-release mandatory check strictly to `rel_optin_c` so
                # default-OFF (`allow_planned_release_handoff=False, depth2_chain_enabled=False`) has 100% `bf007c3` parity!
                requires_release_check_c = rel_optin_c and (
                    (entry.holding_at_spawn is True and entry.expected_holding is False)
                    or any(
                        prev is True and (entry.expected_arms_holding or {}).get(arm) is False
                        for arm, prev in (entry.arms_holding_at_spawn or {}).items()
                    )
                )
                # POOL-guard / CAG safety guard: Require live holding telemetry AND topology-aware Depth-2 baseline!
                missing_req_holding = (
                    (is_deep_entry or is_d2_entry or requires_release_check_c)
                    and (det_hold is None and det_arms_hold is None)
                ) or (
                    is_d2_entry
                    and not self._has_usable_holding_baseline(
                        entry.holding_at_spawn,
                        entry.arms_holding_at_spawn,
                        single_arm_topology=eff_sa_c,
                    )
                )
                entry_rel_arms_pf: Optional[FrozenSet[str]] = None
                entry_rel_eligible_c = (entry.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES) or (
                    is_d2_entry and self._cfg.depth2_chain_enabled
                )
                # CAG safety guard: Planned-release authorization MUST require settled motion
                # (`live_in_motion is False` AND `owner_in_motion_pf is False` when attached) AND exact
                # `cur_ms_i == owner_rel_ms_pf == entry.motion_seq` parity (zero `None`/`<= 0` wildcards!).
                if (
                    self._cfg.allow_planned_release_handoff
                    and entry_rel_eligible_c
                    and (live_in_motion is False)
                    and entry.turn_seq > 0
                    and exp_he_i is not None
                    and exp_he_i == entry.hard_epoch
                    and cur_ts_i is not None
                    and cur_ts_i == entry.turn_seq
                ):
                    if owner_attached_pf:
                        owner_rel_ms_ok = (
                            owner_rel_ms_pf is not None
                            and owner_rel_ms_pf > 0
                            and entry.motion_seq > 0
                            and owner_rel_ms_pf == entry.motion_seq
                            and cur_ms_i is not None
                            and cur_ms_i == owner_rel_ms_pf
                        )
                        if (
                            owner_snap_still_live
                            and (not owner_ac_mismatch_pf)
                            and owner_in_motion_pf is False
                            and owner_rel_ms_ok
                            and owner_rel_arms_pf is not None
                            and owner_rel_he_pf == entry.hard_epoch
                            and owner_rel_ts_pf == entry.turn_seq
                        ):
                            entry_rel_arms_pf = owner_rel_arms_pf
                    elif self._authoritative_outcome_owner is None and caller_rel_arms_pf is not None:
                        # CAG safety guard: Unconditionally require settled motion (`live_in_motion is False`),
                        # positive exact matching `cur_ms_i == entry.motion_seq > 0`, AND affirmative `expected_obs_epoch`
                        # (`exp_oe_i is not None and entry.obs_epoch <= exp_oe_i`) for ALL standalone planned-release handoffs!
                        if (
                            cur_ms_i is not None
                            and cur_ms_i > 0
                            and entry.motion_seq > 0
                            and cur_ms_i == entry.motion_seq
                            and exp_oe_i is not None
                            and entry.obs_epoch <= exp_oe_i
                        ):
                            entry_rel_arms_pf = caller_rel_arms_pf
                # CAG safety guard: Enforce live authoritative owner
                # AND positive exact caller/owner settled-motion & `motion_seq > 0` parity for Depth-2!
                d2_owner_motion_ok = (
                    (not is_d2_entry)
                    or (
                        owner_in_motion_pf is False
                        and owner_rel_ms_pf is not None
                        and owner_rel_ms_pf > 0
                        and entry.motion_seq > 0
                        and owner_rel_ms_pf == entry.motion_seq
                        and cur_ms_i is not None
                        and cur_ms_i == entry.motion_seq
                        and live_in_motion is False
                    )
                )
                entry_grasp_otc_ok_c = bool(
                    rel_optin_c
                    and (
                        (
                            owner_attached_pf
                            and owner_snap_still_live
                            and (not owner_ac_mismatch_pf)
                            and owner_rel_he_pf is not None
                            and owner_rel_he_pf == entry.hard_epoch
                            and exp_he_i is not None
                            and exp_he_i == owner_rel_he_pf
                            and owner_rel_ts_pf is not None
                            and owner_rel_ts_pf > 0
                            and entry.turn_seq == owner_rel_ts_pf
                            and cur_ts_i is not None
                            and cur_ts_i == owner_rel_ts_pf
                            and owner_in_motion_pf is False
                            and live_in_motion is False
                            and owner_rel_ms_pf is not None
                            and owner_rel_ms_pf > 0
                            and entry.motion_seq > 0
                            and owner_rel_ms_pf == entry.motion_seq
                            and cur_ms_i is not None
                            and cur_ms_i == owner_rel_ms_pf
                            and owner_rel_oe_pf is not None
                            and entry.obs_epoch <= owner_rel_oe_pf
                            and exp_oe_i is not None
                            and exp_oe_i == owner_rel_oe_pf
                            and _is_verified_empty_grasp_match(
                                entry,
                                owner_grasp_otc_pf,
                                owner_det_hold_pf,
                                owner_det_arms_hold_pf,
                                single_arm_topology=eff_sa_c,
                                closed_arms=owner_grasp_closed_pf,
                            )
                            and (
                                (det_hold is None and det_arms_hold is None)
                                or _is_verified_empty_grasp_match(
                                    entry,
                                    owner_grasp_otc_pf,
                                    det_hold,
                                    det_arms_hold,
                                    single_arm_topology=eff_sa_c,
                                    closed_arms=owner_grasp_closed_pf,
                                )
                            )
                        )
                        or (
                            self._authoritative_outcome_owner is None
                            and (not bad_caller_ac_c)
                            and exp_he_i is not None
                            and exp_he_i == entry.hard_epoch
                            and cur_ts_i is not None
                            and cur_ts_i > 0
                            and cur_ts_i == entry.turn_seq
                            and live_in_motion is False
                            and cur_ms_i is not None
                            and cur_ms_i > 0
                            and entry.motion_seq > 0
                            and cur_ms_i == entry.motion_seq
                            and exp_oe_i is not None
                            and entry.obs_epoch <= exp_oe_i
                            and _is_verified_empty_grasp_match(
                                entry,
                                caller_grasp_otc_pf,
                                det_hold,
                                det_arms_hold,
                                single_arm_topology=eff_sa_c,
                                closed_arms=caller_grasp_closed_pf,
                            )
                        )
                    )
                )
                entry_needs_rel_auth_c = self._candidate_needs_release_auth(
                    entry,
                    owner_det_hold_pf if owner_attached_pf else det_hold,
                    owner_det_arms_hold_pf if owner_attached_pf else det_arms_hold,
                    owner_rel_arms_pf if owner_attached_pf else caller_rel_arms_pf,
                    single_arm_topology=eff_sa_c,
                    extra_holding=det_hold,
                    extra_arms_holding=det_arms_hold,
                )
                has_ast_rel_c = bool(
                    rel_optin_c
                    and entry_rel_eligible_c
                    and entry_needs_rel_auth_c
                    and (not entry_grasp_otc_ok_c)
                    and (
                        (owner_attached_pf and owner_rel_intent_pf)
                        or (self._authoritative_outcome_owner is None and caller_rel_intent_pf)
                    )
                )
                # CAG safety guard: Reject any eligible branch with an authenticated release AST whenever release
                # authorization fails, independently of `spawn_held_c`!
                ast_rel_unmet_c = bool(
                    has_ast_rel_c
                    and entry_rel_arms_pf is None
                )
                is_planned_release_c = bool(
                    requires_release_check_c
                    or (entry_rel_arms_pf is not None)
                    or has_ast_rel_c
                )
                # CAG safety guard: Validate candidate `obs_epoch` provenance for
                # BOTH Depth-2 AND planned-release entries (owner-backed AND standalone!)!
                owner_oe_mismatch = bool(
                    ast_rel_unmet_c
                    or (exp_oe_i is not None and owner_attached_pf and owner_rel_oe_pf != exp_oe_i)
                    or (
                        rel_optin_c
                        and (is_d2_entry or is_planned_release_c)
                        and (
                            exp_oe_i is None
                            or entry.obs_epoch > exp_oe_i
                            or (owner_attached_pf and (owner_rel_oe_pf is None or owner_rel_oe_pf != exp_oe_i))
                            or (is_d2_entry and owner_rel_oe_pf is None)
                        )
                    )
                )
                owner_holding_failed = False
                if (w86_optin_c or is_planned_release_c or (rel_optin_c and entry_rel_or_exp_c)) and (owner_present_now or is_d2_entry):
                    # CAG safety guard: Reject ANY contradictory caller vs owner detached holding or arm map!
                    caller_owner_hold_contradict = (
                        (det_hold is not None and owner_det_hold_pf is not None and det_hold != owner_det_hold_pf)
                        or (
                            det_arms_hold is not None
                            and owner_det_arms_hold_pf is not None
                            and det_arms_hold != owner_det_arms_hold_pf
                        )
                        or (
                            det_arms_hold is not None
                            and owner_det_hold_pf is not None
                            and any(det_arms_hold.values()) != owner_det_hold_pf
                        )
                        or (
                            owner_det_arms_hold_pf is not None
                            and det_hold is not None
                            and any(owner_det_arms_hold_pf.values()) != det_hold
                        )
                        or (
                            (is_d2_entry or is_planned_release_c)
                            and (det_hold != owner_det_hold_pf or det_arms_hold != owner_det_arms_hold_pf)
                        )
                    )
                    if (
                        owner_bad_hold_pf
                        or owner_oe_mismatch
                        or (not owner_snap_still_live)
                        or (owner_rel_he_pf != entry.hard_epoch)
                        or (not d2_owner_motion_ok)
                        or caller_owner_hold_contradict
                    ):
                        owner_holding_failed = True
                    elif entry.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                        if (
                            not _grasp_fail_outcome_matched(entry, owner_det_hold_pf, owner_det_arms_hold_pf)
                            or self._holding_flipped(
                                entry,
                                owner_det_hold_pf,
                                owner_det_arms_hold_pf,
                                single_arm_topology=eff_sa_c,
                                allow_depth2=bool(self._cfg.depth2_chain_enabled),
                            )
                        ):
                            owner_holding_failed = True
                    else:
                        owner_has_hold = (owner_det_hold_pf is not None) or (owner_det_arms_hold_pf is not None)
                        entry_has_hold_baseline = (
                            (entry.holding_at_spawn is not None)
                            or any(sv is not None for sv in (entry.arms_holding_at_spawn or {}).values())
                            or (entry.expected_holding is not None)
                            or any(sv is not None for sv in (entry.expected_arms_holding or {}).values())
                        )
                        if is_d2_entry and ((not owner_has_hold) or owner_rel_ts_pf != entry.turn_seq):
                            owner_holding_failed = True
                        elif (is_planned_release_c or is_deep_entry) and (not owner_has_hold):
                            owner_holding_failed = True
                        elif (not owner_has_hold) and entry_has_hold_baseline:
                            owner_holding_failed = True
                        elif owner_has_hold and self._holding_flipped(
                            entry,
                            owner_det_hold_pf,
                            owner_det_arms_hold_pf,
                            planned_release_arms=entry_rel_arms_pf,  # type: ignore[arg-type]
                            single_arm_topology=eff_sa_c,
                            allow_depth2=bool(self._cfg.depth2_chain_enabled),
                        ):
                            owner_holding_failed = True
                # CAG safety guard: Enforce BOTH caller/post-state AND
                # authoritative owner TCP, and unconditionally require >=1 verified live TCP anchor for planned release!
                need_tcp_guard_c = bool(
                    is_d2_entry
                    or entry.has_relative_goto
                    or is_planned_release_c
                    or ((do_tcp_check or w86_optin_c or entry_grasp_otc_ok_c) and entry.is_fresh)
                    or is_cross_turn_deep_c
                    or (rel_optin_c and entry_rel_or_exp_c and owner_present_now)
                )
                need_owner_tcp_guard_c = bool(
                    need_tcp_guard_c
                    or entry.is_fresh
                    or owner_deep_cross_turn_c
                    or is_planned_release_c
                    or (rel_optin_c and entry_rel_or_exp_c and owner_present_now)
                )
                caller_has_tcp_anchor_c = self._has_verified_tcp_anchor(entry, det_tcp, det_arms_tcp)
                owner_has_tcp_anchor_c = False
                owner_tcp_failed = False
                if (
                    w86_optin_c
                    or is_planned_release_c
                    or (rel_optin_c and entry_rel_or_exp_c)
                ) and (owner_present_now or is_d2_entry) and need_owner_tcp_guard_c:
                    caller_owner_tcp_contradict = bool(
                        (det_tcp is not None and owner_det_tcp_pf is not None and det_tcp != owner_det_tcp_pf)
                        or (
                            det_arms_tcp is not None
                            and owner_det_arms_tcp_pf is not None
                            and det_arms_tcp != owner_det_arms_tcp_pf
                        )
                    )
                    if (
                        entry.tcp_invalid
                        or owner_bad_tcp_pf
                        or caller_owner_tcp_contradict
                        or (not owner_snap_still_live)
                        or owner_rel_he_pf != entry.hard_epoch
                        or (is_d2_entry and (owner_rel_ts_pf != entry.turn_seq or not d2_owner_motion_ok))
                    ):
                        owner_tcp_failed = True
                    else:
                        owner_has_tcp_anchor_c = self._has_verified_tcp_anchor(
                            entry, owner_det_tcp_pf, owner_det_arms_tcp_pf
                        )
                        require_owner_tcp_anchor = bool(
                            is_d2_entry
                            or is_planned_release_c
                            or deep_action_cross_turn_c
                            or owner_deep_cross_turn_c
                            or entry.has_relative_goto
                            or entry.is_fresh
                        )
                        # CAG safety guard: NEVER let caller `max_tcp_drift_m` override relax configured
                        # authoritative owner drift ceilings, and apply `deep_max_tcp_drift_m` whenever EITHER
                        # `deep_action_cross_turn_c` OR `owner_deep_cross_turn_c` is True!
                        if is_d2_entry:
                            owner_eff_drift_c = min(
                                float(self._cfg.max_tcp_drift_m),
                                float(self._cfg.depth2_max_drift_m),
                                eff_tcp_drift,
                            )
                        elif (deep_action_cross_turn_c or owner_deep_cross_turn_c) and not entry.is_fresh and not entry.has_relative_goto:
                            owner_eff_drift_c = deep_drift_lim_c
                        else:
                            owner_eff_drift_c = min(float(self._cfg.max_tcp_drift_m), eff_tcp_drift)
                        if (require_owner_tcp_anchor and not owner_has_tcp_anchor_c) or (
                            (owner_det_tcp_pf is not None or owner_det_arms_tcp_pf is not None)
                            and self._tcp_drifted(
                                entry,
                                owner_det_tcp_pf,
                                owner_det_arms_tcp_pf,
                                owner_eff_drift_c,
                                has_relative_goto=entry.has_relative_goto,
                                relative_goto_arms=entry.relative_goto_arms,
                            )
                        ):
                            owner_tcp_failed = True
                missing_release_tcp_anchor_c = bool(
                    is_planned_release_c
                    and not (caller_has_tcp_anchor_c or (owner_snap_still_live and owner_has_tcp_anchor_c))
                )
                # CAG safety guard: Under `w86_optin`, require holding validation for standalone (non-owner)
                # entries carrying any spawn/expected holding baseline independently of `check_holding`!
                standalone_hold_baseline_c = bool(
                    w86_optin_c
                    and (not owner_present_now)
                    and (
                        (entry.holding_at_spawn is not None)
                        or any(sv is not None for sv in (entry.arms_holding_at_spawn or {}).values())
                        or (entry.expected_holding is not None)
                        or any(sv is not None for sv in (entry.expected_arms_holding or {}).values())
                    )
                )
                # CAG safety guard: Under `w86_optin_c`, planned-release, or verified OTC, standalone fresh
                # entries require a verified live TCP anchor (1-to-1 parity with `select_eligible` & `count_healthy_ready`)!
                missing_standalone_fresh_anchor_c = bool(
                    (w86_optin_c or is_planned_release_c or entry_grasp_otc_ok_c)
                    and (not owner_present_now)
                    and entry.is_fresh
                    and (not caller_has_tcp_anchor_c)
                )
                if owner_holding_failed or ((w86_optin_c or is_planned_release_c) and owner_oe_mismatch) or (
                    (do_holding_check or is_deep_entry or is_d2_entry or is_planned_release_c or standalone_hold_baseline_c)
                    and (
                        missing_req_holding
                        or ((is_planned_release_c or standalone_hold_baseline_c) and det_hold is None and det_arms_hold is None)
                        or self._holding_flipped(
                            entry,
                            det_hold,
                            det_arms_hold,
                            planned_release_arms=entry_rel_arms_pf,  # type: ignore[arg-type]
                            single_arm_topology=eff_sa_c,
                            allow_depth2=bool(self._cfg.depth2_chain_enabled),
                        )
                    )
                ):
                    evicted_reason = "holding_flipped"
                # CAG safety guard: Unconditionally reject `entry.tcp_invalid`
                # independent of `need_tcp_guard_c`, and enforce TCP drift guard (caller + owner!)
                elif entry.tcp_invalid or owner_tcp_failed or (
                    need_tcp_guard_c
                    and (
                        missing_cross_turn_anchor_c
                        or missing_release_tcp_anchor_c
                        or missing_standalone_fresh_anchor_c
                        or entry.tcp_invalid
                        or self._tcp_drifted(
                            entry,
                            det_tcp,
                            det_arms_tcp,
                            eff_drift_c,
                            has_relative_goto=entry.has_relative_goto,
                            relative_goto_arms=entry.relative_goto_arms,
                        )
                        or (
                            (det_post_tcp is not None or det_post_arms_tcp is not None)
                            and self._tcp_drifted(
                                entry,
                                det_post_tcp if det_post_tcp is not None else det_tcp,
                                det_post_arms_tcp if det_post_arms_tcp is not None else det_arms_tcp,
                                eff_drift_c,
                                has_relative_goto=entry.has_relative_goto,
                                relative_goto_arms=entry.relative_goto_arms,
                            )
                        )
                    )
                ):
                    evicted_reason = "tcp_drift"
                elif allow_stale_contingency is False and (not entry.is_fresh):
                    d2_exempt_ok_c = bool(
                        is_d2_entry
                        and allow_depth2_stale_exempt
                        and self._cfg.depth2_chain_enabled
                        and self._cfg.depth2_exempt_stale_cap
                    )
                    if not d2_exempt_ok_c:
                        # Re-insert entry non-destructively so caller stale-cap rejection never destroys a valid pool entry
                        self._entries[req_id] = entry
                        self._sync_fast_ready_meta_locked()
                        return None
                if evicted_reason is None and (self._cfg.allow_visual_release_verify or visual_release_verified_by_s1):
                    eff_h_vrv_c = det_hold if det_hold is not None else (
                        owner_det_hold_pf if owner_present_now else None
                    )
                    eff_ah_vrv_c = det_arms_hold if det_arms_hold is not None else (
                        owner_det_arms_hold_pf if owner_present_now else None
                    )
                    eff_tcp_vrv_c = det_tcp if det_tcp is not None else (
                        owner_det_tcp_pf if owner_present_now else None
                    )
                    eff_atcp_vrv_c = det_arms_tcp if det_arms_tcp is not None else (
                        owner_det_arms_tcp_pf if owner_present_now else None
                    )
                    arms_h_vrv_bool = (
                        {str(k): bool(v) for k, v in eff_ah_vrv_c.items() if isinstance(v, bool)}
                        if isinstance(eff_ah_vrv_c, Mapping) and eff_ah_vrv_c
                        else None
                    )
                    opt_vrv_c = ContingencyOption(
                        option_id=entry.req_id,
                        scenario_label=entry.scenario_label,
                        scenario_title=entry.branch_type,
                        color_name="GREEN",
                        code=entry.code,
                        reply=Reply(text="", calls=[], finish_reason="tool_calls", usage={}),
                        kind=entry.kind,
                        extracted_actions=tuple(dict(a) for a in entry.canonical_actions),
                    )
                    if _violates_holding_safety(
                        opt_vrv_c,
                        holding=eff_h_vrv_c,
                        post_tcp_xyz=eff_tcp_vrv_c,
                        arms_holding=arms_h_vrv_bool,
                        arms_tcp=eff_atcp_vrv_c,
                    ):
                        snap_for_vrv_c = (
                            getattr(self._authoritative_outcome_owner, "_live_snap", None)
                            if self._authoritative_outcome_owner is not None
                            else live_snap_for_vrv
                        )
                        if not (
                            self._cfg.allow_visual_release_verify
                            and visual_release_verified_by_s1
                            and self._visual_release_verify_eligible(
                                entry.code,
                                snap_for_vrv_c,
                                live_holding=eff_h_vrv_c,
                                live_arms_holding=eff_ah_vrv_c,
                                single_arm_topology=bool(self._cfg.single_arm_topology),
                            )
                        ):
                            evicted_reason = "holding_safety_veto"
        if evicted_reason is not None:
            if defer_evict_log is not None:
                defer_evict_log.append((entry, evicted_reason))
            else:
                self._record_evict(entry, evicted_reason)
            return None
        # guard: Reconstruct a fresh detached `CAGCandidate` + fresh `Reply` strictly from `_PoolEntry`'s immutable template!
        return _materialize_candidate(entry)

    def remove_by_req_id(self, req_id: str) -> bool:
        """CAG safety: Atomically remove an entry by `req_id` (used for rollback on concurrent invalidation)."""
        rid = _plain_str(req_id)
        if not rid:
            return False
        with self._lock:
            removed = self._entries.pop(rid, None)
            if removed is None:
                return False
            self._sync_fast_ready_meta_locked()
            return True

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "cag_pool_size": len(self._entries),
                "cag_admitted_total": self._admitted_total,
                "cag_api_rejected": self._api_rejected,
                "cag_syntax_rejected": self._syntax_rejected,
                "cag_non_action_rejected": self._non_action_rejected,
                "cag_ik_rejected": self._ik_rejected,
                "cag_spatial_dedup_dropped": self._spatial_dedup_dropped,
                "cag_replay_rejected": self._replay_rejected,
                "cag_holding_vetoed": self._holding_vetoed,
                "visual_release_verify_admitted": self._visual_release_verify_admitted,
                "cag_deep_survived_cross_turn": self._deep_survived_cross_turn,
                "cag_deep_survived_perception_op": self._deep_survived_perception_op,
                "cag_pool_eviction_hist": dict(self._eviction_hist),
            }

