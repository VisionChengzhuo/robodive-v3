"""RoboDive v3 Native-HexaShell AgenticRtcGateway(Gateway).

Subclasses `hexashell.runtime.llm.Gateway` directly with 0-line diff on `hexashell/`.
Zero dependencies on legacy `robodive_v2/rtc/` or `robodive_v2/duplex/`.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import concurrent.futures
import contextlib
import copy
import inspect
import io
import json
import logging
import math
import os
import re
import ssl
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx
import numpy as np

from hexashell.runtime.llm import Gateway, GatewayError, Reply, _whole, read_usage
from robodive_v3.admission import LoadAdmissionController
from robodive_v3.async_rtc import AsyncTrajectoryStreamer, FreshCandidate

_ACTION_CALL_NAMES = frozenset(
    {
        "goto",
        "gripper",
        "both",
        "home",
        "arc",
        "push_arc",
        "move",
        "move_to",
        "move_arm",
        "grasp",
        "release",
        "open_gripper",
        "close_gripper",
        "set_gripper",
        "pick",
        "place",
        "eef",
    }
)
_WAIT_CALL_NAMES = frozenset({"wait", "sleep"})
_COMPOUND_STMT_TYPES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
)
_NUM_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NAMED_XYZ_RE = re.compile(
    rf"\b([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*[\(\[]\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*[\)\]]"
)
_CENTER_XYZ_RE = re.compile(
    rf"\b(?:center|pos|xyz|point|target)\s*[:=]\s*[\(\[]\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*[\)\]]",
    re.IGNORECASE,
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
        val = float(raw)
        return max(minimum, val) if math.isfinite(val) else max(minimum, float(default))
    except ValueError:
        return max(minimum, float(default))


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _callable_accepts_kwarg(fn: Any, kw: str) -> Optional[bool]:
    """CAG safety guard: Inspect callable signature once; returns `True`/`False` when inspectable,
    `None` for opaque/failing callables (never swallowing `CancelledError`)."""
    if fn is None or not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (asyncio.CancelledError, concurrent.futures.CancelledError):
        raise
    except Exception:
        return None
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if p.name == kw and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            return True
    return False


def _normalize_chat_url(base_url: str) -> str:
    u = str(base_url or "").strip().rstrip("/")
    if not u or u.endswith("/chat/completions"):
        return u
    return u + "/chat/completions"


def _as_finite_float(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def _as_xyz_tuple(v: Any) -> Optional[Tuple[float, float, float]]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        return None
    nums = [_as_finite_float(x) for x in v]
    if any(x is None for x in nums):
        return None
    return (float(nums[0]), float(nums[1]), float(nums[2]))  # type: ignore[arg-type]


def _call_func_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _safe_eval_ast(node: ast.AST, env: Mapping[str, Any], *, depth: int = 0) -> Any:
    """Strictly read-only static AST evaluator (zero eval, zero side effects, bounded depth)."""
    if depth > 12:
        return None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, (int, float)):
            fv = float(node.value)
            return fv if math.isfinite(fv) else None
        if isinstance(node.value, str):
            sv = node.value.strip().lower()
            if sv in ("left", "right"):
                return sv
        return None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp):
        fv = _as_finite_float(_safe_eval_ast(node.operand, env, depth=depth + 1))
        if fv is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return fv
        if isinstance(node.op, ast.USub):
            return -fv
        return None
    if isinstance(node, ast.BinOp):
        lv = _safe_eval_ast(node.left, env, depth=depth + 1)
        rv = _safe_eval_ast(node.right, env, depth=depth + 1)
        lf, rf = _as_finite_float(lv), _as_finite_float(rv)
        if lf is not None and rf is not None:
            if isinstance(node.op, ast.Add):
                res = lf + rf
            elif isinstance(node.op, ast.Sub):
                res = lf - rf
            elif isinstance(node.op, ast.Mult):
                res = lf * rf
            elif isinstance(node.op, ast.Div) and abs(rf) > 1e-12:
                res = lf / rf
            else:
                return None
            return res if math.isfinite(res) else None
        lxyz, rxyz = _as_xyz_tuple(lv), _as_xyz_tuple(rv)
        if lxyz is not None and rxyz is not None:
            if isinstance(node.op, ast.Add):
                return (lxyz[0] + rxyz[0], lxyz[1] + rxyz[1], lxyz[2] + rxyz[2])
            if isinstance(node.op, ast.Sub):
                return (lxyz[0] - rxyz[0], lxyz[1] - rxyz[1], lxyz[2] - rxyz[2])
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) > 6:
            return None
        return tuple(_safe_eval_ast(e, env, depth=depth + 1) for e in node.elts)
    if isinstance(node, ast.Subscript):
        base = _safe_eval_ast(node.value, env, depth=depth + 1)
        idx_val = _safe_eval_ast(node.slice, env, depth=depth + 1)
        if isinstance(base, (list, tuple)) and idx_val is not None:
            try:
                ii = int(idx_val)
                if -len(base) <= ii < len(base):
                    return base[ii]
            except Exception:
                return None
        return None
    if isinstance(node, ast.Attribute) and node.attr in ("center", "xyz", "pos", "position"):
        base = _safe_eval_ast(node.value, env, depth=depth + 1)
        return base if _as_xyz_tuple(base) is not None else None
    if isinstance(node, ast.Call):
        if _call_func_name(node).lower() in ("array", "asarray", "list", "tuple") and len(node.args) == 1:
            return _safe_eval_ast(node.args[0], env, depth=depth + 1)
        return None
    return None


def _extract_history_bindings(messages: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Read-only scan of prior tool stdout & assistant code in `messages` for pure-RGB self-measured 3D coords."""
    env: Dict[str, Any] = {}
    pending_measure_var: Optional[str] = None

    for m in messages:
        role = str(m.get("role") or "")
        if role == "tool":
            txt = str(m.get("content") or "")
            for match in _NAMED_XYZ_RE.finditer(txt):
                xyz = _as_xyz_tuple((float(match.group(2)), float(match.group(3)), float(match.group(4))))
                if xyz is not None:
                    env[match.group(1)] = xyz
            tool_center: Optional[Tuple[float, float, float]] = None
            for match in _CENTER_XYZ_RE.finditer(txt):
                xyz = _as_xyz_tuple((float(match.group(1)), float(match.group(2)), float(match.group(3))))
                if xyz is not None:
                    tool_center = xyz
            if pending_measure_var is not None and tool_center is not None:
                env[pending_measure_var] = tool_center
            pending_measure_var = None
        elif role == "assistant":
            pending_measure_var = None
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                if str(fn.get("name") or "").strip().lower() != "python":
                    continue
                raw_args = fn.get("arguments")
                code_str = ""
                if isinstance(raw_args, Mapping):
                    code_str = str(raw_args.get("code") or "")
                elif isinstance(raw_args, str) and raw_args.strip():
                    try:
                        code_str = str((json.loads(raw_args) or {}).get("code") or "")
                    except Exception:
                        code_str = ""
                if not code_str.strip():
                    continue
                try:
                    tree = ast.parse(code_str)
                except (SyntaxError, RecursionError, OverflowError):
                    continue
                for stmt in tree.body:
                    if isinstance(stmt, ast.Assign) and stmt.targets:
                        val = _safe_eval_ast(stmt.value, env)
                        for tgt in stmt.targets:
                            if isinstance(tgt, ast.Name):
                                if val is not None:
                                    env[tgt.id] = val
                                else:
                                    env.pop(tgt.id, None)
                                    if isinstance(stmt.value, ast.Call):
                                        if _call_func_name(stmt.value).lower() in ("measure", "locate", "center"):
                                            pending_measure_var = tgt.id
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
    return env


def _extract_arm_name(
    node: ast.Call,
    kw_map: Mapping[str, ast.AST],
    env: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    lookup = env or {}
    if "arm" in kw_map:
        v = _safe_eval_ast(kw_map["arm"], lookup)
        if isinstance(v, str) and v in ("left", "right"):
            return v
    if node.args:
        v0 = _safe_eval_ast(node.args[0], lookup)
        if isinstance(v0, str) and v0 in ("left", "right"):
            return v0
    if isinstance(node.func, ast.Attribute):
        owner = node.func.value
        if isinstance(owner, ast.Name):
            base = owner.id.strip().lower()
            if "left" in base:
                return "left"
            if "right" in base:
                return "right"
        elif isinstance(owner, ast.Attribute):
            attr = owner.attr.strip().lower()
            if attr in ("left", "right"):
                return attr
    return None



def _code_has_wait(code: str) -> bool:
    try:
        tree = ast.parse(str(code or "").strip())
    except Exception:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_func_name(node).lower() in _WAIT_CALL_NAMES:
            return True
    return False


def _parse_ctx_overflow_max_tokens(err_text: str, cur_max_tokens: int) -> Optional[int]:
    """Parse vLLM HTTP 400 context-length overflow error and compute a safe shrunk `max_tokens` ."""
    txt = str(err_text or "")
    low = txt.lower()
    is_ctx = ("maximum context length" in low) or (
        "max_tokens" in low and any(k in low for k in ("context", "exceed", "too large", "input tokens", "prompt"))
    )
    if not is_ctx:
        return None
    m = re.search(r"maximum context length is\s+(\d+)\s+tokens.*?(\d+)\s+input tokens", txt, flags=re.IGNORECASE | re.DOTALL)
    if m is None:
        m = re.search(r"maximum context length is\s+(\d+)\s+tokens.*?resulted in\s+(\d+)\s+tokens", txt, flags=re.IGNORECASE | re.DOTALL)
    if m is not None:
        try:
            ctx_lim = int(m.group(1))
            in_tok = int(m.group(2))
            avail = ctx_lim - in_tok - 128
            # spec: Never shrink max_tokens below 1536 (prevents 79-405 tok length truncations);
            # let HTTP 400 bubble cleanly to HexaShell to trigger fast enable_thinking=False compaction!
            if avail < 1536:
                return None
            shrunk = min(4096, avail)
            # spec: Real vLLM reports an early-exit lower bound ("at least N input tokens") when actual prompt is larger;
            # cap shrunk to <= max(1536, cur_max_tokens // 2) so retry aggressively clears the overflow!
            if "at least" in low and cur_max_tokens > 1536:
                shrunk = min(shrunk, max(1536, cur_max_tokens // 2))
            if cur_max_tokens > 0 and shrunk >= cur_max_tokens:
                shrunk = min(avail, cur_max_tokens - 256)
            if shrunk < 1536:
                return None
            return shrunk if (cur_max_tokens <= 0 or shrunk < cur_max_tokens) else None
        except (TypeError, ValueError):
            pass
    if cur_max_tokens > 1536:
        return max(1536, cur_max_tokens // 2)
    return None


def _analyze_python_code(
    code: str,
    history_env: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, bool, List[Tuple[float, float, float]], Optional[Tuple[float, float, float]], Optional[str]]:
    """Return `(syntax_ok, has_action, targets_xyz, first_angles_pyr, first_arm)` via static AST only."""
    src = str(code or "").strip()
    if not src:
        return False, False, [], None, None
    try:
        tree = ast.parse(src)
    except (SyntaxError, RecursionError, OverflowError):
        return False, False, [], None, None

    env: Dict[str, Any] = dict(history_env) if history_env else {}
    has_action = False
    targets: List[Tuple[float, float, float]] = []
    first_captured = False
    first_angles: Optional[Tuple[float, float, float]] = None
    first_arm: Optional[str] = None

    def _inspect_calls(expr: ast.AST) -> None:
        nonlocal has_action, first_captured, first_angles, first_arm
        for node in ast.walk(expr):
            if not isinstance(node, ast.Call):
                continue
            if _call_func_name(node).lower() not in _ACTION_CALL_NAMES:
                continue
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            # spec: `goto(..., dry_run=True)` (constant or bool variable) is a read-only IK probe, NOT a physical action!
            dr_node = kw_map.get("dry_run")
            dr_val = (
                dr_node.value
                if isinstance(dr_node, ast.Constant)
                else (env.get(dr_node.id) if isinstance(dr_node, ast.Name) else None)
            )
            if dr_val is True:
                continue
            has_action = True
            found_xyz: Optional[Tuple[float, float, float]] = None
            for arg in node.args[:2]:
                cand = _as_xyz_tuple(_safe_eval_ast(arg, env))
                if cand is not None:
                    found_xyz = cand
                    break
            if found_xyz is None and len(node.args) >= 3:
                a0_val = _safe_eval_ast(node.args[0], env)
                off = 1 if (isinstance(a0_val, str) and a0_val in ("left", "right")) else 0
                if len(node.args) >= off + 3:
                    sx = _as_finite_float(_safe_eval_ast(node.args[off], env))
                    sy = _as_finite_float(_safe_eval_ast(node.args[off + 1], env))
                    sz = _as_finite_float(_safe_eval_ast(node.args[off + 2], env))
                    if sx is not None and sy is not None and sz is not None:
                        found_xyz = (sx, sy, sz)
            if found_xyz is None:
                for key in ("pos", "target", "xyz", "to", "point"):
                    if key in kw_map:
                        cand = _as_xyz_tuple(_safe_eval_ast(kw_map[key], env))
                        if cand is not None:
                            found_xyz = cand
                            break
            if found_xyz is None and all(k in kw_map for k in ("x", "y", "z")):
                sx = _as_finite_float(_safe_eval_ast(kw_map["x"], env))
                sy = _as_finite_float(_safe_eval_ast(kw_map["y"], env))
                sz = _as_finite_float(_safe_eval_ast(kw_map["z"], env))
                if sx is not None and sy is not None and sz is not None:
                    found_xyz = (sx, sy, sz)
            if found_xyz is not None:
                targets.append(found_xyz)
                if not first_captured:
                    first_captured = True
                    first_arm = _extract_arm_name(node, kw_map, env)
                    if "angles" in kw_map:
                        ang = _as_xyz_tuple(_safe_eval_ast(kw_map["angles"], env))
                        if ang is not None:
                            first_angles = ang
                    elif any(k in kw_map for k in ("pitch", "yaw", "roll")):
                        pv = _as_finite_float(_safe_eval_ast(kw_map["pitch"], env)) if "pitch" in kw_map else 90.0
                        yv = _as_finite_float(_safe_eval_ast(kw_map["yaw"], env)) if "yaw" in kw_map else 0.0
                        rv = _as_finite_float(_safe_eval_ast(kw_map["roll"], env)) if "roll" in kw_map else 0.0
                        if pv is not None and yv is not None and rv is not None:
                            first_angles = (pv, yv, rv)

    def _visit(stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, _COMPOUND_STMT_TYPES):
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(stmt, attr, None)
                    if isinstance(sub, list) and sub and all(isinstance(x, ast.stmt) for x in sub):
                        _visit(sub)
                if isinstance(stmt, ast.Try):
                    for h in stmt.handlers:
                        if h.body:
                            _visit(h.body)
                continue
            if isinstance(stmt, ast.Assign) and stmt.targets:
                val = _safe_eval_ast(stmt.value, env)
                if val is None and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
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
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                lf, rf = _as_finite_float(env.get(stmt.target.id)), _as_finite_float(_safe_eval_ast(stmt.value, env))
                if lf is not None and rf is not None:
                    if isinstance(stmt.op, ast.Add):
                        env[stmt.target.id] = lf + rf
                    elif isinstance(stmt.op, ast.Sub):
                        env[stmt.target.id] = lf - rf
            _inspect_calls(stmt)

    _visit(tree.body)
    return True, has_action, targets, first_angles, first_arm


@dataclass
class _ClassifiedReply:
    racer_idx: int
    endpoint_url: str
    reply: Reply
    kind: str  # "perception" | "action" | "finish" | "syntax_error" | "no_tool"
    code: str = ""
    targets_xyz: List[Tuple[float, float, float]] = field(default_factory=list)
    angles_deg: Optional[Tuple[float, float, float]] = None
    arm: Optional[str] = None
    ik_result: Optional[Dict[str, Any]] = None
    ik_attempted: bool = False
    arrived_at: float = 0.0
    event: Dict[str, Any] = field(default_factory=dict)


_PERC_FAST_TRACK_FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "goto", "move", "move_to", "gripper", "open_gripper", "close_gripper",
    "set_gripper", "grasp", "release", "finish", "done", "wait", "sleep",
    "exec", "eval", "__import__",
})


def _is_pure_perception_fast_track_candidate(cand: Optional[_ClassifiedReply]) -> bool:
    """CAG: Fail-closed AST + tool-call validator confirming `cand` is a pure
    read-only perception cell (ZERO motion/gripper/finish/wait/exec calls)."""
    if cand is None or cand.kind != "perception":
        return False
    code = str(cand.code or "").strip()
    if not code:
        return False
    calls = list(cand.reply.calls or [])
    if not calls:
        return False
    for tc in calls:
        if not isinstance(tc, Mapping):
            return False
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
        if str(fn.get("name") or "").strip().lower() != "python":
            return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_node = node.func
            cname = ""
            if isinstance(fn_node, ast.Name):
                cname = fn_node.id.strip().lower()
            elif isinstance(fn_node, ast.Attribute):
                cname = fn_node.attr.strip().lower()
            if cname in _PERC_FAST_TRACK_FORBIDDEN_CALLS:
                return False
    return True


def classify_reply(
    reply: Reply,
    *,
    racer_idx: int = 0,
    endpoint_url: str = "",
    history_env: Optional[Mapping[str, Any]] = None,
    arrived_at: float = 0.0,
    event: Optional[Dict[str, Any]] = None,
) -> _ClassifiedReply:
    ev = dict(event or {})
    calls = list(reply.calls or [])
    if not calls:
        return _ClassifiedReply(racer_idx, endpoint_url, reply, "no_tool", arrived_at=arrived_at, event=ev)

    python_codes: List[str] = []
    has_finish = False
    syntax_bad = False
    for tc in calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
        name = str(fn.get("name") or "").strip().lower()
        raw_args = fn.get("arguments")
        parsed: Dict[str, Any] = {}
        if isinstance(raw_args, Mapping):
            parsed = dict(raw_args)
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, Mapping):
                    parsed = dict(loaded)
                else:
                    syntax_bad = True
            except Exception:
                syntax_bad = True
        if name == "python":
            code = str(parsed.get("code") or "")
            if not code.strip():
                syntax_bad = True
            else:
                python_codes.append(code)
        elif name == "finish":
            has_finish = True

    if python_codes:
        if syntax_bad:
            return _ClassifiedReply(racer_idx, endpoint_url, reply, "syntax_error", "\n".join(python_codes), arrived_at=arrived_at, event=ev)
        any_action = False
        all_targets: List[Tuple[float, float, float]] = []
        first_seen = False
        first_angles: Optional[Tuple[float, float, float]] = None
        first_arm: Optional[str] = None
        for single in python_codes:
            ok, has_act, targets, ang, arm_name = _analyze_python_code(single, history_env=history_env)
            if not ok:
                return _ClassifiedReply(racer_idx, endpoint_url, reply, "syntax_error", "\n".join(python_codes), arrived_at=arrived_at, event=ev)
            any_action = any_action or has_act
            if targets and not first_seen:
                first_seen = True
                first_angles = ang
                first_arm = arm_name
            all_targets.extend(targets)
        combined = "\n".join(python_codes)
        if has_finish:
            kind = "finish"
        elif any_action:
            kind = "action"
        elif _code_has_wait(combined):
            kind = "wait"
        else:
            kind = "perception"
        return _ClassifiedReply(
            racer_idx, endpoint_url, reply, kind, combined, all_targets, first_angles, first_arm, arrived_at=arrived_at, event=ev
        )

    if has_finish and not syntax_bad:
        return _ClassifiedReply(racer_idx, endpoint_url, reply, "finish", arrived_at=arrived_at, event=ev)
    if syntax_bad:
        return _ClassifiedReply(racer_idx, endpoint_url, reply, "syntax_error", arrived_at=arrived_at, event=ev)
    return _ClassifiedReply(racer_idx, endpoint_url, reply, "no_tool", arrived_at=arrived_at, event=ev)


_MULTI_EFFORT_TIERS: Tuple[str, ...] = ("low", "medium", "high")
_CONTACT_CALL_NAMES = frozenset({"gripper", "grasp", "release", "open_gripper", "close_gripper", "set_gripper"})
_STRATEGY_HINT_CLEARANCE = (
    "Strategy note: prioritize safe vertical and lateral clearance with clean end-effector alignment before contact."
)
_STRATEGY_HINT_DEEP_GEOM = (
    "Strategy note: verify 3D target geometry, approach clearance, grasp/contact feasibility, and recovery from any prior offset before committing."
)
_STRATEGY_HINT_DEEP_ALT = (
    "Strategy note: consider an alternative feasible approach direction or clearance recovery path if the direct trajectory risks collision or misalignment."
)


@dataclass(frozen=True)
class _EffortSlotSpec:
    """Stratified per-racer reasoning intensity & task-agnostic strategy spec (aligned with 27B chat_template.jinja)."""

    tier: str  # "low" | "medium" | "high"
    wire_effort: str  # "none" (enable_thinking=False) | "low" | "medium" | "xhigh"
    enable_thinking: bool
    max_tokens: int
    temperature: float
    strategy_label: str
    strategy_hint: str = ""


def _resolve_multi_effort_slot(
    racer_idx: int,
    live_k: int,
    *,
    low_enable_thinking: bool,
    low_max_tokens: int,
    med_max_tokens: int,
    high_max_tokens: int,
    strategy_diversity: bool,
) -> _EffortSlotSpec:
    """Stratify K parallel BoK racers across distinct reasoning intensities and task-agnostic strategies.

    Strictly emits only `SenseNova-RoboRSI-27B/chat_template.jinja`-valid effort controls:
    `enable_thinking=False` (NoThink), `"low"`, `"medium"`, or `"xhigh"` (NEVER invalid `"high"`).
    """
    low_spec = _EffortSlotSpec(
        tier="low",
        wire_effort=("low" if low_enable_thinking else "none"),
        enable_thinking=bool(low_enable_thinking),
        max_tokens=int(low_max_tokens),
        temperature=0.30,
        strategy_label="fast_reflex",
        strategy_hint="",
    )
    med_direct = _EffortSlotSpec(
        tier="medium",
        wire_effort="medium",
        enable_thinking=True,
        max_tokens=int(med_max_tokens),
        temperature=0.55,
        strategy_label="direct_nominal",
        strategy_hint="",
    )
    med_clearance = _EffortSlotSpec(
        tier="medium",
        wire_effort="medium",
        enable_thinking=True,
        max_tokens=int(med_max_tokens),
        temperature=0.70,
        strategy_label="clearance_align",
        strategy_hint=_STRATEGY_HINT_CLEARANCE if strategy_diversity else "",
    )
    high_geom = _EffortSlotSpec(
        tier="high",
        wire_effort="xhigh",
        enable_thinking=True,
        max_tokens=int(high_max_tokens),
        temperature=0.60,
        strategy_label="deep_geometry",
        strategy_hint=_STRATEGY_HINT_DEEP_GEOM if strategy_diversity else "",
    )
    high_alt = _EffortSlotSpec(
        tier="high",
        wire_effort="xhigh",
        enable_thinking=True,
        max_tokens=int(high_max_tokens),
        temperature=0.80,
        strategy_label="deep_alternative",
        strategy_hint=_STRATEGY_HINT_DEEP_ALT if strategy_diversity else "",
    )

    if live_k <= 1:
        return med_direct
    if live_k == 2:
        return med_direct if racer_idx == 0 else high_geom
    if live_k == 3:
        if racer_idx == 0:
            return low_spec
        if racer_idx == 1:
            return med_direct
        return high_geom
    if live_k == 4:
        if racer_idx == 0:
            return low_spec
        if racer_idx == 1:
            return med_direct
        if racer_idx == 2:
            return med_clearance
        return high_geom
    # live_k >= 5: 1 low + 2 diverse medium + 2 diverse high (xhigh)
    if racer_idx == 0:
        return low_spec
    if racer_idx == 1:
        return med_direct
    if racer_idx == 2:
        return med_clearance
    if racer_idx == 3:
        return high_geom
    return high_alt


def _append_trailing_strategy_hint(messages: Any, hint: str) -> Any:
    """Copy-on-write append a short task-agnostic hint at the tail (preserves vLLM KV prefix & role order)."""
    if not hint or not isinstance(messages, list) or not messages:
        return messages
    last = messages[-1]
    if not isinstance(last, Mapping):
        return messages
    role = str(last.get("role") or "").strip().lower()
    if role == "user":
        new_msgs = list(messages)
        new_last = dict(last)
        content = new_last.get("content")
        if isinstance(content, str):
            new_last["content"] = f"{content}\n\n{hint}" if content.strip() else hint
        elif isinstance(content, list):
            new_content = list(content)
            new_content.append({"type": "text", "text": hint})
            new_last["content"] = new_content
        else:
            return messages
        new_msgs[-1] = new_last
        return new_msgs
    if role == "tool":
        new_msgs = list(messages)
        new_msgs.append({"role": "user", "content": hint})
        return new_msgs
    return messages


_SIMPLE_GOTO_KWARGS = frozenset({"pos", "xyz", "target", "angles", "angles_deg", "rpy", "arm", "speed", "grip"})
_SIMPLE_ROBOT_ROOTS = frozenset({"robot", "session"})
_ARM_NAMES = frozenset({"left", "right"})
_RESERVED_GOTO_NAMES = frozenset({"robot", "session", "left", "right", "goto", "print"})


def _eval_simple_value(node: ast.AST, local_vars: Mapping[str, Any], depth: int = 0) -> Tuple[bool, Any]:
    """Strictly evaluate a pure constant / 3-tuple / local literal variable (depth <= 12; zero calls/attrs/control flow)."""
    if depth > 12:
        return False, None
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None or type(v) is str or type(v) is bool:
            return True, v
        fv = _as_finite_float(v)
        if fv is not None:
            return True, fv
        return False, None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        ok, inner = _eval_simple_value(node.operand, local_vars, depth + 1)
        if not ok or type(inner) is bool:
            return False, None
        fv = _as_finite_float(inner)
        if fv is None:
            return False, None
        return True, (-fv if isinstance(node.op, ast.USub) else fv)
    if isinstance(node, ast.Name):
        if node.id in local_vars:
            return True, local_vars[node.id]
        return False, None
    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) > 6:
            return False, None
        items: List[Any] = []
        for elt in node.elts:
            ok, val = _eval_simple_value(elt, local_vars, depth + 1)
            if not ok:
                return False, None
            items.append(val)
        return True, tuple(items)
    return False, None


def _as_xyz_tuple(val: Any) -> Optional[Tuple[float, float, float]]:
    if not isinstance(val, (tuple, list)) or len(val) != 3:
        return None
    out: List[float] = []
    for c in val:
        fv = _as_finite_float(c)
        if fv is None:
            return None
        out.append(fv)
    return (out[0], out[1], out[2])


def _parse_direct_goto_receiver(func: ast.AST) -> Optional[str]:
    """Return canonical receiver arm (`'left'`, `'right'`, or `'default'`) ONLY for direct allowlisted `goto` calls."""
    if isinstance(func, ast.Name):
        return "default" if func.id == "goto" else None
    if isinstance(func, ast.Attribute) and func.attr == "goto":
        recv = func.value
        if isinstance(recv, ast.Name):
            if recv.id in _SIMPLE_ROBOT_ROOTS:
                return "default"
            if recv.id in _ARM_NAMES:
                return recv.id
            return None
        if isinstance(recv, ast.Attribute) and isinstance(recv.value, ast.Name):
            if recv.value.id in _SIMPLE_ROBOT_ROOTS and recv.attr in _ARM_NAMES:
                return recv.attr
            return None
    return None


def _is_direct_readonly_state_call(call: ast.Call) -> bool:
    if call.args or call.keywords:
        return False
    if isinstance(call.func, ast.Attribute) and call.func.attr == "state":
        if isinstance(call.func.value, ast.Name) and call.func.value.id in _SIMPLE_ROBOT_ROOTS:
            return True
    return False


def _parse_simple_non_contact_goto(
    code: str,
) -> Optional[Tuple[str, Tuple[float, float, float], bool, Optional[Tuple[float, float, float]]]]:
    """Strict positive-allowlist AST verifier (guard).

    Returns `(canonical_arm, ast_xyz, has_orient_arg, ast_angles)` ONLY when the ENTIRE cell is provably
    straight-line `Expr`/`Assign` code (no `AnnAssign`, no reserved-name shadowing, no unresolved `Name`)
    containing **EXACTLY ONE** direct single-arm non-contact `goto` call whose target `(x,y,z)` and any
    orientation resolve strictly from literals or literal-bound local variables in the cell.
    Returns `None` (fail-closed) on any ambiguity, syntax/parse/recursion error, or unsupported construct.
    """
    if type(code) is not str or not code.strip() or len(code) > 4096:
        return None
    try:
        tree = ast.parse(code, mode="exec")
        if not tree.body or len(tree.body) > 12:
            return None

        local_vars: Dict[str, Any] = {}
        goto_matches: List[Tuple[str, Tuple[float, float, float], bool, Optional[Tuple[float, float, float]]]] = []

        def _validate_goto_call(
            call: ast.Call,
        ) -> Optional[Tuple[str, Tuple[float, float, float], bool, Optional[Tuple[float, float, float]]]]:
            recv_arm = _parse_direct_goto_receiver(call.func)
            if recv_arm is None:
                return None
            if any(isinstance(a, ast.Starred) for a in call.args):
                return None
            if len(call.args) > 2:
                return None
            for kw in call.keywords:
                if kw.arg is None or kw.arg not in _SIMPLE_GOTO_KWARGS:
                    return None

            kw_map: Dict[str, ast.AST] = {}
            for kw in call.keywords:
                assert kw.arg is not None
                if kw.arg in kw_map:
                    return None
                kw_map[kw.arg] = kw.value

            if "grip" in kw_map:
                g_node = kw_map["grip"]
                if not (
                    isinstance(g_node, ast.Constant)
                    and (g_node.value is None or (type(g_node.value) is str and not g_node.value.strip()))
                ):
                    return None

            canonical_arm = recv_arm
            if "arm" in kw_map:
                a_node = kw_map["arm"]
                if not (isinstance(a_node, ast.Constant) and type(a_node.value) is str):
                    return None
                kw_arm = a_node.value.strip().lower()
                if kw_arm not in _ARM_NAMES:
                    return None
                if recv_arm in _ARM_NAMES and recv_arm != kw_arm:
                    return None
                canonical_arm = kw_arm

            # Strictly resolve EVERY argument from literals or literal-bound local variables (reject unresolved Names!)
            for a in call.args:
                ok_v, _ = _eval_simple_value(a, local_vars)
                if not ok_v:
                    return None
            for k_name, k_val in kw_map.items():
                if k_name in ("grip", "arm"):
                    continue
                ok_v, _ = _eval_simple_value(k_val, local_vars)
                if not ok_v:
                    return None

            target_node: Optional[ast.AST] = None
            if call.args:
                target_node = call.args[0]
            for tk in ("pos", "xyz", "target"):
                if tk in kw_map:
                    if target_node is not None:
                        return None
                    target_node = kw_map[tk]
            if target_node is None:
                return None

            ok_t, t_val = _eval_simple_value(target_node, local_vars)
            if not ok_t:
                return None
            ast_xyz = _as_xyz_tuple(t_val)
            if ast_xyz is None:
                return None

            orient_node: Optional[ast.AST] = None
            if len(call.args) >= 2:
                orient_node = call.args[1]
            for ok_k in ("angles", "angles_deg", "rpy"):
                if ok_k in kw_map:
                    if orient_node is not None:
                        return None
                    orient_node = kw_map[ok_k]
            has_orient_arg = orient_node is not None
            ast_angles: Optional[Tuple[float, float, float]] = None
            if orient_node is not None:
                ok_o, o_val = _eval_simple_value(orient_node, local_vars)
                if not ok_o:
                    return None
                if o_val is None:
                    has_orient_arg = False
                else:
                    ast_angles = _as_xyz_tuple(o_val)
                    if ast_angles is None:
                        return None
            return (canonical_arm, ast_xyz, has_orient_arg, ast_angles)

        def _validate_call_expr(call: ast.Call) -> bool:
            if _is_direct_readonly_state_call(call):
                return True
            if isinstance(call.func, ast.Name) and call.func.id == "print":
                if call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
                    return False
                for a in call.args:
                    if isinstance(a, ast.Call):
                        if _is_direct_readonly_state_call(a):
                            continue
                        gm = _validate_goto_call(a)
                        if gm is None:
                            return False
                        goto_matches.append(gm)
                        continue
                    ok_v, _ = _eval_simple_value(a, local_vars)
                    if not ok_v:
                        return False
                return True
            gm = _validate_goto_call(call)
            if gm is not None:
                goto_matches.append(gm)
                return True
            return False

        for stmt in tree.body:
            if isinstance(stmt, ast.Expr):
                if not isinstance(stmt.value, ast.Call):
                    return None
                if not _validate_call_expr(stmt.value):
                    return None
            elif isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    return None
                var_name = stmt.targets[0].id
                if var_name in _RESERVED_GOTO_NAMES:
                    return None
                if isinstance(stmt.value, ast.Call):
                    if not _validate_call_expr(stmt.value):
                        return None
                    local_vars.pop(var_name, None)
                else:
                    ok_v, val = _eval_simple_value(stmt.value, local_vars)
                    if not ok_v:
                        return None
                    local_vars[var_name] = val
            else:
                # Reject AnnAssign (executable annotations) and all control-flow/other statements fail-closed
                return None

        if len(goto_matches) != 1:
            return None
        return goto_matches[0]
    except (SyntaxError, ValueError, RecursionError):
        return None


def _candidate_has_contact_transition(cand: _ClassifiedReply) -> bool:
    """Fail-closed positive-allowlist check (guard): True unless code is provably a single straight-line non-contact goto."""
    return _parse_simple_non_contact_goto(cand.code or "") is None


def _extract_candidate_consensus_sig(
    cand: _ClassifiedReply,
) -> Optional[Tuple[str, str, Tuple[float, float, float], Optional[Tuple[float, float, float]]]]:
    """Strict single-goto consensus signature (guard): returns `('goto', canonical_arm, xyz, angles_deg)` or `None`."""
    parsed = _parse_simple_non_contact_goto(cand.code or "")
    if parsed is None:
        return None
    ast_arm, ast_xyz, has_orient_arg, ast_angles = parsed
    if len(cand.targets_xyz) != 1:
        return None
    pt = _as_xyz_tuple(cand.targets_xyz[0])
    if pt is None:
        return None
    dx, dy, dz = ast_xyz[0] - pt[0], ast_xyz[1] - pt[1], ast_xyz[2] - pt[2]
    if (dx * dx + dy * dy + dz * dz) > 1e-8:
        return None
    pt = ast_xyz

    # Verify unambiguous arm identity between AST call and classifier metadata
    cls_arm = str(cand.arm or "").strip().lower()
    if ast_arm in _ARM_NAMES:
        if cls_arm and cls_arm != ast_arm:
            return None
        canonical_arm = ast_arm
    else:
        if cls_arm:
            return None
        canonical_arm = "default"

    ang_norm: Optional[Tuple[float, float, float]] = None
    if has_orient_arg:
        ang_norm = _as_xyz_tuple(cand.angles_deg)
        if ang_norm is None or ast_angles is None:
            return None
        if not _angles_within_deg(ast_angles, ang_norm, max_deg=1e-2):
            return None
        ang_norm = ast_angles
    elif cand.angles_deg is not None:
        return None

    return ("goto", canonical_arm, pt, ang_norm)


def _angles_within_deg(
    a: Optional[Tuple[float, float, float]],
    b: Optional[Tuple[float, float, float]],
    max_deg: float = 15.0,
) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    for va, vb in zip(a, b):
        diff = abs((va - vb + 180.0) % 360.0 - 180.0)
        if diff > max_deg:
            return False
    return True


def _has_tight_spatial_consensus(cands: Sequence[_ClassifiedReply], radius_m: float) -> bool:
    """True ONLY when >=2 single-target non-contact action candidates share arm/op, orientation (<=15 deg), and lie within `radius_m` 3D."""
    rad = _as_finite_float(radius_m)
    if rad is None or rad <= 0.0 or len(cands) < 2:
        return False
    sigs: List[Tuple[str, str, Tuple[float, float, float], Optional[Tuple[float, float, float]]]] = []
    for c in cands:
        sig = _extract_candidate_consensus_sig(c)
        if sig is None:
            return False
        sigs.append(sig)
    base_op, base_arm, _, _ = sigs[0]
    for op, arm, _, _ in sigs[1:]:
        if op != base_op or arm != base_arm:
            return False
    rad_sq = rad * rad
    for i in range(len(sigs)):
        x1, y1, z1 = sigs[i][2]
        ang1 = sigs[i][3]
        for j in range(i + 1, len(sigs)):
            x2, y2, z2 = sigs[j][2]
            dx, dy, dz = x1 - x2, y1 - y2, z1 - z2
            if (dx * dx + dy * dy + dz * dz) > rad_sq:
                return False
            if not _angles_within_deg(ang1, sigs[j][3], max_deg=15.0):
                return False
    return True


def _summarize_tier_latencies(samples: Mapping[str, Sequence[float]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for tier in _MULTI_EFFORT_TIERS:
        vals = sorted(v for v in samples.get(tier, ()) if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0)
        if not vals:
            out[tier] = {"count": 0, "mean_s": 0.0, "p50_s": 0.0}
        else:
            out[tier] = {
                "count": len(vals),
                "mean_s": round(sum(vals) / len(vals), 3),
                "p50_s": round(vals[len(vals) // 2], 3),
            }
    return out


def _select_action_unbiased(
    verdict: Any,
    n_cands: int,
    *,
    idle_margin: float,
    idle_min_prob: float,
) -> Tuple[Optional[int], bool]:
    """Unbiased margin-gated argmax over `cand_0..cand_{n-1}` (returns `(None, False)` on tie/timeout/invalid)."""
    if n_cands <= 1 or verdict is None or bool(getattr(verdict, "timed_out", False)):
        return None, False
    choice = str(getattr(verdict, "choice", "") or "").strip().lower()
    if not choice.startswith("cand_"):
        return None, False
    try:
        idx = int(choice.split("_", 1)[1])
    except (ValueError, IndexError):
        return None, False
    if idx < 0 or idx >= n_cands:
        return None, False
    probs = getattr(verdict, "probs", None)
    if not isinstance(probs, Mapping) or choice not in probs:
        return None, False
    cand_probs: Dict[int, float] = {}
    for k, v in probs.items():
        ks = str(k).strip().lower()
        if ks.startswith("cand_"):
            try:
                ci = int(ks.split("_", 1)[1])
                fv = float(v)
            except (TypeError, ValueError, IndexError):
                return None, False
            if not (math.isfinite(fv) and 0.0 <= fv <= 1.0):
                return None, False
            if 0 <= ci < n_cands:
                cand_probs[ci] = fv
    if idx not in cand_probs or len(cand_probs) < 2:
        return None, False
    ranked = sorted(cand_probs.items(), key=lambda kv: kv[1], reverse=True)
    best_idx, p_best = ranked[0]
    p_second = ranked[1][1]
    if best_idx != idx:
        return None, False
    if p_best >= float(idle_min_prob) and (p_best - p_second) >= float(idle_margin) - 1e-9:
        return best_idx, (best_idx != 0)
    return None, False


def _select_action_safe_macro_tiebreak(
    verdict: Any,
    action_cands: Sequence[Any],
    sel_opt: Optional[int],
    *,
    idle_min_prob: float,
    tiebreak_margin: float,
) -> Optional[Tuple[int, bool]]:
    """CAG: Accuracy-preserving BoK Visual S1 tiebreak favoring verified safe 2-4 primitive
    macro-chunks ONLY on genuine below-margin S1 ties (`sel_opt is None`), requiring promoted macro
    to satisfy `idle_min_prob` itself and handling exact ties index-independently."""
    n_cands = len(action_cands)
    if (
        sel_opt is not None
        or n_cands <= 1
        or verdict is None
        or bool(getattr(verdict, "timed_out", False))
        or isinstance(tiebreak_margin, bool)
        or isinstance(idle_min_prob, bool)
        or not isinstance(tiebreak_margin, (int, float))
        or not isinstance(idle_min_prob, (int, float))
    ):
        return None
    try:
        tb_raw_f = float(tiebreak_margin)
        min_prom_p = float(idle_min_prob)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(tb_raw_f) and tb_raw_f > 0.0 and math.isfinite(min_prom_p)):
        return None
    probs = getattr(verdict, "probs", None)
    if not isinstance(probs, Mapping):
        return None
    cand_probs: Dict[int, float] = {}
    p_none: Optional[float] = None
    seen_keys: set[str] = set()
    for k, v in probs.items():
        if type(k) is not str or isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError, OverflowError):
            return None
        if not (math.isfinite(fv) and 0.0 <= fv <= 1.0):
            return None
        # guard: Require exact canonical keys (`"none_replan"` or exact `f"cand_{ci}"`, no case/leading-zero drift)
        # so caller `probs.get(f"cand_{sel_opt}")` matches 1-to-1!
        if not k or k in seen_keys:
            return None
        seen_keys.add(k)
        if k == "none_replan":
            p_none = fv
        elif k.startswith("cand_"):
            suffix = k[5:]
            if not suffix.isascii() or not suffix.isdigit() or (len(suffix) > 1 and suffix.startswith("0")):
                return None
            ci = int(suffix)
            if 0 <= ci < n_cands and ci not in cand_probs:
                cand_probs[ci] = fv
            else:
                return None
        else:
            return None
    if len(cand_probs) != n_cands:
        return None
    eff_p_none = 0.0 if p_none is None else p_none
    if eff_p_none >= 0.25 or abs((sum(cand_probs.values()) + eff_p_none) - 1.0) > 1e-3:
        return None

    # guard: Validate exact canonical `verdict.choice` belongs to the max-probability tie set, then treat it as
    # top candidate and rank remaining alternatives independently of index order!
    raw_choice = getattr(verdict, "choice", None)
    if type(raw_choice) is not str or not raw_choice.startswith("cand_"):
        return None
    c_suf = raw_choice[5:]
    if not c_suf.isascii() or not c_suf.isdigit() or (len(c_suf) > 1 and c_suf.startswith("0")):
        return None
    best_idx = int(c_suf)
    if best_idx not in cand_probs:
        return None
    # guard: Include `eff_p_none` in `max_p` so a candidate never beats an argmax `none_replan`!
    max_p = max(eff_p_none, max(cand_probs.values()))
    p_best = cand_probs[best_idx]
    if p_best < max_p - 1e-9 or p_best < eff_p_none or p_best < min_prom_p:
        return None
    others = sorted(((j, pj) for j, pj in cand_probs.items() if j != best_idx), key=lambda kv: (-kv[1], kv[0]))
    if not others:
        return None

    from robodive_v3.cag_pool import classify_safe_macro_chunk

    tb_m = min(0.25, tb_raw_f)
    top_code = str(getattr(action_cands[best_idx], "code", "") or "")
    top_safe, top_n = classify_safe_macro_chunk(top_code)
    if top_safe:
        # Case B (symmetry rescue, guard): Index-independent — evaluate ALL runner-ups tied at max runner-up prob
        # within 1e-9 unconditionally regardless of whether `best_idx == 0` or `!= 0`!
        runner_up_p = others[0][1]
        if runner_up_p >= (p_best - tb_m - 1e-9):
            for sec_idx, p_sec in others:
                if p_sec < runner_up_p - 1e-9:
                    break
                sec_code = str(getattr(action_cands[sec_idx], "code", "") or "")
                sec_safe, sec_n = classify_safe_macro_chunk(sec_code)
                if (not sec_safe) and sec_n == 1:
                    return best_idx, (best_idx != 0)
        return None
    if top_n != 1:
        return None

    qual_macros: List[Tuple[float, int, int]] = []
    for j, pj in others:
        # guard: Promoted macro MUST itself satisfy `idle_min_prob`, beat/tie `eff_p_none`, and lie within `tb_m` of `p_best`!
        if pj < min_prom_p or pj < eff_p_none or pj < (p_best - tb_m - 1e-9):
            continue
        alt_code = str(getattr(action_cands[j], "code", "") or "")
        alt_safe, alt_n = classify_safe_macro_chunk(alt_code)
        if not alt_safe:
            continue
        qual_macros.append((pj, -abs(alt_n - 3), j))
    if not qual_macros:
        return None
    # guard: Index-independent promotion — abstain cleanly when >=2 distinct macros tie on (prob, len_score) within 1e-9!
    max_mp = max(x[0] for x in qual_macros)
    top_p_macros = [x for x in qual_macros if x[0] >= max_mp - 1e-9]
    max_len_score = max(x[1] for x in top_p_macros)
    best_tied = [x for x in top_p_macros if x[1] == max_len_score]
    if len(best_tied) != 1:
        return None
    win_p, win_score, best_alt_idx = best_tied[0]
    if any(j != best_alt_idx and score >= win_score and abs(pj - win_p) <= 1e-9 for pj, score, j in qual_macros):
        return None
    return best_alt_idx, (best_alt_idx != 0)


def _reasoning_depth_key(c: _ClassifiedReply) -> Tuple[int, int, int, float]:
    """Monotonic reasoning-depth sort key (tokens -> chars -> completion -> earlier arrival tie-break)."""
    usage = c.reply.usage or {}
    try:
        reas_tok = int(usage.get("reasoning", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        reas_tok = 0
    reas_chars = len(str(c.reply.reasoning or "").strip())
    try:
        comp_tok = int(usage.get("completion", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        comp_tok = 0
    return (reas_tok, reas_chars, comp_tok, -c.arrived_at)


_ALLOWED_LEDGER_OUTCOMES = frozenset(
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

_ALLOWED_S1_BACKENDS = frozenset({"decision2", "cloud", "local_vllm", "vllm_logprobs", "auto", "mock"})


def _sanitize_s1_backend(raw: Any) -> str:
    if type(raw) is not str:
        return ""
    norm = raw.strip().lower()
    return norm if norm in _ALLOWED_S1_BACKENDS else ""


_CANONICAL_ERR_REASONS = frozenset(
    {
        "TimeoutError",
        "EmptyVerdict",
        "NoPrimaryClient",
        "CancelledError",
        "ConnectionError",
        "ConnectError",
        "ReadTimeout",
        "WriteTimeout",
        "ConnectTimeout",
        "PoolTimeout",
        "HTTP_429",
        "HTTP_5XX",
        "HTTP_4XX",
        "HTTP_Error",
        "DailyQuotaExhausted",
        "NoLocalVLM",
        "InvalidTimeout",
        "BackendError",
    }
)


def _sanitize_err_reason(raw: Any, default: str = "BackendError") -> str:
    """GW-guard: Map arbitrary error/reason strings to a closed allowlist of canonical tokens (zero secret/URL leakage)."""
    fallback = default if default in _CANONICAL_ERR_REASONS else "BackendError"
    if not isinstance(raw, str):
        return fallback
    tok = raw.strip()
    if not tok:
        return fallback
    if tok in _CANONICAL_ERR_REASONS:
        return tok
    low = tok.lower()
    if low == "http_429":
        return "HTTP_429"
    if re.fullmatch(r"http_5\d\d", low):
        return "HTTP_5XX"
    if re.fullmatch(r"http_4\d\d", low):
        return "HTTP_4XX"
    if low.startswith("http_") or "httpstatuserror" in low or "httperror" in low:
        return "HTTP_Error"
    if low in ("no_local_vlm", "nolocalvlm"):
        return "NoLocalVLM"
    if low in ("invalid_timeout", "invalidtimeout"):
        return "InvalidTimeout"
    if "daily_quota" in low or "dailyquota" in low:
        return "DailyQuotaExhausted"
    if "cancel" in low:
        return "CancelledError"
    if "readtimeout" in low:
        return "ReadTimeout"
    if "writetimeout" in low:
        return "WriteTimeout"
    if "connecttimeout" in low:
        return "ConnectTimeout"
    if "pooltimeout" in low:
        return "PoolTimeout"
    if "timeout" in low:
        return "TimeoutError"
    if "connect" in low or "network" in low or "remoteprotocol" in low:
        return "ConnectionError"
    return fallback


def _summarize_action_ast_calls(code: str, max_len: int = 160) -> str:
    """GW-guard: Pure-AST fallback summary strictly over straight-line top-level statements (`Expr`/`Assign`/`AnnAssign`
    and direct `print(...)` wrappers). Never descends into `If`/`IfExp`/`BoolOp`/`For`/`While`/`Try`/`With`/
    comprehensions/`GeneratorExp`/`FunctionDef`/`AsyncFunctionDef`/`ClassDef`/`Lambda`, rejects `**kwargs` and
    non-constant `dry_run` conservatively, emits zero raw strings/comments, and avoids mid-call slicing."""
    src = str(code or "").strip()
    if not src:
        return ""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""

    def _extract_direct_calls(expr: Optional[ast.expr]) -> List[ast.Call]:
        if not isinstance(expr, ast.Call):
            return []
        if isinstance(expr.func, ast.Name) and expr.func.id == "print":
            if any(kw.arg is None for kw in expr.keywords):
                return []
            found: List[ast.Call] = []
            for arg in expr.args[:8]:
                if isinstance(arg, ast.Call):
                    found.append(arg)
            return found
        return [expr]

    parts: List[str] = []
    for stmt in tree.body[:32]:
        if len(parts) >= 3:
            break
        if isinstance(stmt, ast.Expr):
            expr_val: Optional[ast.expr] = stmt.value
        elif isinstance(stmt, ast.Assign):
            expr_val = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            expr_val = stmt.value
        else:
            # GW-guard: Stop immediately at any non-straight-line statement (raise/if/for/while/try/return/def/etc.)
            break
        for call_node in _extract_direct_calls(expr_val):
            if len(parts) >= 3:
                break
            fn_name = ""
            arm_tag = ""
            func = call_node.func
            if isinstance(func, ast.Attribute):
                fn_name = str(func.attr or "").strip().lower()
                if isinstance(func.value, ast.Name) and func.value.id.lower() in ("left", "right"):
                    arm_tag = f"[{func.value.id.lower()}]"
                elif isinstance(func.value, ast.Attribute) and func.value.attr.lower() in ("left", "right"):
                    arm_tag = f"[{func.value.attr.lower()}]"
            elif isinstance(func, ast.Name):
                fn_name = str(func.id or "").strip().lower()
            if fn_name not in ("goto", "gripper", "open_gripper", "close_gripper", "both", "home"):
                continue
            # Reject **kwargs unpacking conservatively (could hide dry_run=True or alter target/arm)
            if any(kw.arg is None for kw in call_node.keywords):
                continue
            grip = ""
            dry_run_state = "false"  # "false" | "true" | "unknown"
            for kw in call_node.keywords:
                if kw.arg == "grip" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    gv = kw.value.value.strip().lower()
                    if gv in ("open", "close"):
                        grip = gv
                elif kw.arg == "arm" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    av = kw.value.value.strip().lower()
                    if av in ("left", "right"):
                        arm_tag = f"[{av}]"
                elif kw.arg == "dry_run":
                    if isinstance(kw.value, ast.Constant) and type(kw.value.value) is bool:
                        dry_run_state = "true" if kw.value.value else "false"
                    else:
                        dry_run_state = "unknown"
            if dry_run_state == "unknown":
                continue
            dr_part = ", dry_run=True" if dry_run_state == "true" else ""
            if fn_name == "goto":
                g_part = f", grip='{grip}'" if grip else ""
                parts.append(f"goto{arm_tag}(...{g_part}{dr_part})")
            elif fn_name in ("gripper", "open_gripper", "close_gripper"):
                if not grip:
                    if fn_name == "open_gripper":
                        grip = "open"
                    elif fn_name == "close_gripper":
                        grip = "close"
                    elif call_node.args and isinstance(call_node.args[0], ast.Constant) and isinstance(call_node.args[0].value, str):
                        gv = call_node.args[0].value.strip().lower()
                        if gv in ("open", "close"):
                            grip = gv
                if grip:
                    parts.append(f"gripper{arm_tag}('{grip}'{dr_part})")
                elif dr_part:
                    parts.append(f"gripper{arm_tag}(dry_run=True)")
                else:
                    parts.append(f"gripper{arm_tag}()")
            else:
                parts.append(f"{fn_name}{arm_tag}(dry_run=True)" if dr_part else f"{fn_name}{arm_tag}()")

    if not parts:
        return ""
    out_parts: List[str] = []
    cur_len = 0
    for p in parts:
        add_len = len(p) + (4 if out_parts else 0)
        if out_parts and (cur_len + add_len) > max_len:
            break
        if not out_parts and len(p) > max_len:
            return ""
        out_parts.append(p)
        cur_len += add_len
    return " -> ".join(out_parts)


def _summarize_action_code_ast(
    code: str,
    *,
    history_env: Optional[Mapping[str, Any]] = None,
    max_len: int = 160,
) -> str:
    """CAG : Extract canonical AST `goto`/`gripper`/`both`/`home` summary (NEVER truncated `# comment` line-0!)."""
    src = str(code or "").strip()
    if not src:
        return ""
    try:
        from robodive_v3.contingency import extract_structured_actions

        acts = extract_structured_actions(src, history_env=history_env)
    except Exception:
        acts = ()
    parts: List[str] = []
    for act in list(acts)[:3]:
        if not isinstance(act, Mapping):
            continue
        fn = str(act.get("fn") or "").strip().lower()
        arm = str(act.get("arm") or "").strip().lower()
        arm_tag = f"[{arm}]" if arm in ("left", "right") else ""
        if fn == "goto":
            txyz = act.get("target_xyz")
            dxyz = act.get("delta_xyz")
            grip = str(act.get("grip_cmd") or "").strip().lower()
            g_part = f", grip='{grip}'" if grip in ("open", "close") else ""
            if isinstance(txyz, (list, tuple)) and len(txyz) >= 3 and not any(type(v) is bool for v in txyz[:3]):
                try:
                    x, y, z = float(txyz[0]), float(txyz[1]), float(txyz[2])
                    if all(math.isfinite(v) for v in (x, y, z)):
                        parts.append(f"goto{arm_tag}(({x:.3f}, {y:.3f}, {z:.3f}){g_part})")
                        continue
                except (TypeError, ValueError, OverflowError):
                    pass
            if isinstance(dxyz, (list, tuple)) and len(dxyz) >= 3 and not any(type(v) is bool for v in dxyz[:3]):
                try:
                    dx, dy, dz = float(dxyz[0]), float(dxyz[1]), float(dxyz[2])
                    if all(math.isfinite(v) for v in (dx, dy, dz)):
                        parts.append(f"goto{arm_tag}(by=({dx:+.3f}, {dy:+.3f}, {dz:+.3f}){g_part})")
                        continue
                except (TypeError, ValueError, OverflowError):
                    pass
            parts.append(f"goto{arm_tag}(...{g_part})")
        elif fn in ("gripper", "open_gripper", "close_gripper"):
            grip = str(act.get("grip_cmd") or "").strip().lower()
            if not grip:
                grip = "open" if fn == "open_gripper" else ("close" if fn == "close_gripper" else "")
            if grip in ("open", "close"):
                parts.append(f"gripper{arm_tag}('{grip}')")
            else:
                parts.append(f"gripper{arm_tag}()")
        elif fn in ("both", "home"):
            parts.append(f"{fn}{arm_tag}()")
    if parts:
        return " -> ".join(parts)[:max_len]
    return ""


def _classify_prev_turn_kind(messages: Sequence[Mapping[str, Any]]) -> str:
    """Task-agnostic classification of the most recent assistant REPL tool turn for Smart K=1 routing .

    Returns one of: `"start"`, `"action"`, `"measure"`, `"to_world"`, `"find_only"`, `"look_only"`, `"other_perc"`.
    """
    last_codes: List[str] = []
    found_assistant_tool = False
    for m in reversed(messages):
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls")
        if not isinstance(tcs, list) or not tcs:
            continue
        found_assistant_tool = True
        for tc in tcs:
            if not isinstance(tc, Mapping):
                return "action"
            fn = tc.get("function")
            if not isinstance(fn, Mapping):
                return "action"
            name = str(fn.get("name") or "").strip().lower()
            if name != "python":
                return "action"
            raw_args = fn.get("arguments")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                return "action"  # fail-safe: keep K=3 on unparseable prior turn
            if not isinstance(parsed, Mapping):
                return "action"
            code = str(parsed.get("code") or "").strip()
            if not code:
                return "action"
            last_codes.append(code)
        break

    if not found_assistant_tool:
        return "start"
    if not last_codes:
        return "action"

    called_names: set[str] = set()
    for code in last_codes:
        ok, has_action, _targets, _ang, _arm = _analyze_python_code(code)
        if not ok:
            return "action"  # fail-safe: keep K=3 after syntax error
        if has_action:
            return "action"
        try:
            tree = ast.parse(code)
        except (SyntaxError, RecursionError, OverflowError):
            return "action"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                cname = _call_func_name(node).lower()
                if cname:
                    called_names.add(cname)

    if "measure" in called_names:
        return "measure"
    if "to_world" in called_names or "to_pixel" in called_names:
        return "to_world"
    if "look" in called_names or "look_crop" in called_names:
        return "look_only"
    if "find" in called_names:
        return "find_only"
    return "other_perc"


def _select_fallback(cands: Sequence[_ClassifiedReply], strategy: str = "deepest_reas") -> Tuple[int, _ClassifiedReply]:
    """Select fallback without short-thinking bias; prioritizes IK-verified reachable candidates first."""
    if len(cands) == 1:
        return 0, cands[0]
    strat = str(strategy or "deepest_reas").strip().lower()
    if strat == "fastest":
        return 0, cands[0]
    reachable = [(i, c) for i, c in enumerate(cands) if isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is True]
    pool = reachable if reachable else list(enumerate(cands))
    pool.sort(key=lambda iv: _reasoning_depth_key(iv[1]))
    if strat == "deepest_reas":
        return pool[-1]
    return pool[len(pool) // 2]


def _extract_task(messages: Sequence[Mapping[str, Any]]) -> str:
    for m in messages[1:3]:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c[:360]
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, Mapping) and part.get("type") == "text":
                        return str(part.get("text") or "")[:360]
    return ""


@dataclass
class _EarlyLiveS2Handle:
    """In-flight speculative Early Live-S2 BoK pre-launch handle (CAG Track 7A guard)."""

    launch_id: int
    turn_seq: int
    hard_epoch: int
    motion_seq: int
    launched_ts: float
    eta_rem_s: float
    active_code: str
    tcp_xyz: Optional[Tuple[float, float, float]]
    arms_tcp: Dict[str, Tuple[float, float, float]]
    holding: Optional[bool]
    arms_holding: Dict[str, Optional[bool]]
    has_fresh_rgb: bool
    stop_event: threading.Event
    early_k: int = 1
    drain_done_event: threading.Event = field(default_factory=threading.Event)
    ready_lock: threading.Lock = field(default_factory=threading.Lock)
    ready_cands: List["_ClassifiedReply"] = field(default_factory=list)
    future: Optional[concurrent.futures.Future[List["_ClassifiedReply"]]] = None


@dataclass
class _EarlyHeadStartContext:
    """CAG guard: Freshness & cancellation ownership across live BoK for a verified Early-S2 head-start candidate."""

    handle: _EarlyLiveS2Handle
    cand: "_ClassifiedReply"
    saved_s: float
    expected_turn_seq: int
    validate_fn: Callable[[], Optional[str]]
    cag_cas: Optional[Tuple[int, int, int]] = None
    released: bool = False
    rejected_recorded: bool = False


_EARLY_RGB_KEYS: Tuple[str, ...] = (
    "primary",
    "primary_rgb",
    "head",
    "agentview",
    "wrist",
    "wrist_rgb",
    "right_wrist",
    "left_wrist",
    "left_wrist_rgb",
)

# CAG/7.3 Track 7.3A: Strictly closed key set for Early Live-S2 rejection telemetry (bounded cardinality <= 15).
_EARLY_S2_REJECT_REASONS: frozenset[str] = frozenset(
    {
        "launch_disabled",
        "launch_eta_too_large",
        "launch_predict_no_miss",
        "launch_dedup_or_epoch",
        "launch_obs_invalid",
        "consume_closed_or_stopped",
        "consume_max_age",
        "consume_epoch_or_turn_mismatch",
        "consume_tool_completion",
        "consume_outcome_seq",
        "consume_holding",
        "consume_drift",
        "consume_insufficient_cands",
        "consume_s1_replan",
        "consume_precommit_drift",
    }
)


def _encode_rgb_uint8_data_url(arr: Any, quality: int = 85) -> Optional[str]:
    """Strictly encode a valid uint8 (H, W, 3) pure RGB ndarray to a JPEG data URL (rejects depth/float/2D)."""
    if not isinstance(arr, np.ndarray):
        return None
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=max(50, min(95, int(quality))))
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _parse_finite_xyz_3(val: Any) -> Optional[Tuple[float, float, float]]:
    if isinstance(val, np.ndarray):
        if val.ndim != 1 or val.shape[0] < 3:
            return None
        seq = (val[0], val[1], val[2])
    elif isinstance(val, (list, tuple)) and len(val) >= 3:
        seq = (val[0], val[1], val[2])
    else:
        return None
    out: List[float] = []
    for c in seq:
        fv = _as_finite_float(c)
        if fv is None:
            return None
        out.append(fv)
    return (out[0], out[1], out[2])


def _xyz_dist_3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _parse_strict_arm_tcp_map(raw: Any) -> Tuple[bool, Dict[str, Tuple[float, float, float]]]:
    """guard: Strictly parse `{'left'|'right': (x,y,z)}` rejecting non-str/unknown/duplicate normalized keys or bad coords."""
    if raw is None:
        return True, {}
    if not isinstance(raw, Mapping):
        return False, {}
    out: Dict[str, Tuple[float, float, float]] = {}
    for ak, av in raw.items():
        if type(ak) is not str:
            return False, {}
        aks = ak.strip().lower()
        if aks not in ("left", "right") or aks in out:
            return False, {}
        pt = _parse_finite_xyz_3(av)
        if pt is None:
            return False, {}
        out[aks] = pt
    return True, out


def _parse_strict_arm_holding_map(
    raw: Any,
    *,
    allow_none_values: bool = False,
) -> Tuple[bool, Dict[str, Optional[bool]]]:
    """guard / CAG BUG-2B: Strictly parse `{'left'|'right': bool | None}` rejecting non-str/unknown/duplicate keys or invalid values."""
    if raw is None:
        return True, {}
    if not isinstance(raw, Mapping):
        return False, {}
    out: Dict[str, Optional[bool]] = {}
    for ak, av in raw.items():
        if type(ak) is not str:
            return False, {}
        if type(av) is not bool and not (allow_none_values and av is None):
            return False, {}
        aks = ak.strip().lower()
        if aks not in ("left", "right") or aks in out:
            return False, {}
        out[aks] = av
    return True, out


class AgenticRtcGateway(Gateway):
    """RoboDive v3 Native-HexaShell parallel racing + pure-RGB visual BoK gateway."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        endpoints: Optional[Sequence[str]] = None,
        reasoning_effort: str | None = "medium",
        max_tokens: int | None = 8192,
        request_timeout_s: float = 900.0,
        retries: int = 40,
        stream: bool = True,
        log: Callable[[dict], None] | None = None,
        ca_file: str | None = None,
        k: Optional[int] = None,
        action_m: Optional[int] = None,
        action_harvest_s: Optional[float] = None,
        perception_order: Optional[int] = None,
        perception_wait_s: Optional[float] = None,
        action_priority_after_perc: Optional[int] = None,
        fallback_strategy: Optional[str] = None,
        terminal_consensus_window_s: Optional[float] = None,
        idle_margin: Optional[float] = None,
        idle_min_prob: Optional[float] = None,
        bok_timeout_s: Optional[float] = None,
        bok_fallback_budget_s: Optional[float] = None,
        bok_solo_grace_s: Optional[float] = None,
        early_live_s2_enabled: Optional[bool] = None,
        early_live_s2_lead_s: Optional[float] = None,
        early_live_s2_max_age_s: Optional[float] = None,
        early_live_s2_k: Optional[int] = None,
        early_live_s2_max_tcp_drift_m: Optional[float] = None,
        early_live_s2_drain_s: Optional[float] = None,
        early_live_s2_fast_low: Optional[bool] = None,
        early_s2_transport_factory: Optional[Callable[[], httpx.AsyncBaseTransport]] = None,
        multi_effort_enabled: Optional[bool] = None,
        bok_low_enable_thinking: Optional[bool] = None,
        bok_low_max_tokens: Optional[int] = None,
        bok_med_max_tokens: Optional[int] = None,
        bok_high_max_tokens: Optional[int] = None,
        bok_deep_grace_s: Optional[float] = None,
        bok_consensus_m: Optional[float] = None,
        bok_strategy_diversity: Optional[bool] = None,
        admission: Optional[LoadAdmissionController] = None,
        decision2_client: Any = None,
        cag_decision2_client: Any = None,
        bok_fallback_client: Any = None,
        bok_s1_backend: str = "",
        cag_s1_backend: str = "",
        decision2_init_ok: Optional[bool] = None,
        decision2_init_error: str = "",
        render_overlay_fn: Optional[Callable[[Sequence[Dict[str, Any]]], Any]] = None,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        ik_prescreen_enabled: Optional[bool] = None,
        result_dir: Optional[str | Path] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
        async_rtc_enabled: Optional[bool] = None,
        prefetch_max_age_s: Optional[float] = None,
        inflight_drain_s: Optional[float] = None,
        prefetch_min_bok_cands: Optional[int] = None,
        prefetch_min_conf: Optional[float] = None,
        perc_fast_order: Optional[int] = None,
        slow_thinking_effort: Optional[str] = None,
        prefetch_selector_fn: Optional[Callable[..., Any]] = None,
        streamer: Optional[AsyncTrajectoryStreamer] = None,
        async_streamer: Optional[AsyncTrajectoryStreamer] = None,
        mc_mode: Optional[str] = None,
        mc_fixed_b: Optional[int] = None,
        mc_min_b: Optional[int] = None,
        mc_max_b: Optional[int] = None,
        contingency_preparer: Any = None,
        render_contingency_overlay_fn: Optional[Callable[[Sequence[Mapping[str, Any]]], Any]] = None,
        state_reader_fn: Optional[Callable[[], Optional[Mapping[str, Any]]]] = None,
        hetero_race_enabled: Optional[bool] = None,
        compaction_effort: Optional[str] = None,
        compaction_max_tokens: Optional[int] = None,
        smart_k1_enabled: Optional[bool] = None,
        turn1_deep_anchor: Optional[bool] = None,
        turn1_wait_s: Optional[float] = None,
        turn1_require_high: Optional[bool] = None,
        bok_fast_if_high_s: Optional[float] = None,
        fast_perc_enabled: Optional[bool] = None,
        fast_perc_allow_deep_streak: Optional[bool] = None,
        fast_perc_escalate_wait: Optional[bool] = None,
        cag_preserve_trailing_look: Optional[bool] = None,
        early_launch_mc: Optional[bool] = None,
        keep_mc_on_partial_move: Optional[bool] = None,
        cag_enabled: Optional[bool] = None,
        cag_engine: Any = None,
        cag_single_arm_topology_default: Optional[bool] = None,
        bok_perc_fast_track: Optional[bool] = None,
        bok_perc_fast_track_min_streak: Optional[int] = None,
        cag_pause_on_perc_streak: Optional[bool] = None,
    ) -> None:
        super().__init__(
            base_url,
            api_key,
            model,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            request_timeout_s=request_timeout_s,
            retries=retries,
            stream=stream,
            log=log,
            ca_file=ca_file,
        )
        self._api_key = api_key
        self._ca_file = ca_file
        self._async_transport = async_transport

        eps: List[str] = []
        for ep in (list(endpoints) if endpoints else [base_url]):
            u = _normalize_chat_url(ep)
            if u and u not in eps:
                eps.append(u)
        self._endpoints: List[str] = eps or [self.url]
        self._endpoint_cursor: int = 0

        # spec v3.6.1 defaults: Smart K=1 on pre-perc turns + K=3/M=3, exact median-of-3 perc harvest
        # (PERC_ORDER=2, PERC_WAIT=3.0s), NO_SHALLOW_CANCEL=1 (ACTION_HARVEST=6.0s, deepest_reas cand_0, BoK 0.30/0.65)!
        self._no_shallow_cancel = _env_bool("RTC_V36_NO_SHALLOW_CANCEL", True)
        self._smart_k1_enabled = (
            bool(smart_k1_enabled)
            if smart_k1_enabled is not None
            else _env_bool("RTC_V361_SMART_K1", True)
        )
        # spec v3.7.3 Turn-1 Deep-CoT Anti-Lock-In: exempt Turn 1 ("start", _native_rtc_turns == 0)
        # from SMART_K1=1, race up to 3 Turn-1 candidates, and pick deepest reasoning to prevent episode-long shallow-CoT lock-in!
        self._turn1_deep_anchor = (
            bool(turn1_deep_anchor)
            if turn1_deep_anchor is not None
            else _env_bool("RTC_V373_TURN1_DEEP_ANCHOR", True)
        )
        # CAG Track A opt-in levers (ALL default 0/False -> 100% bit-identical to CAG when unset):
        if turn1_wait_s is not None and not isinstance(turn1_wait_s, bool):
            raw_t1w = _as_finite_float(turn1_wait_s)
            self._turn1_wait_s = max(0.0, min(15.0, raw_t1w)) if raw_t1w is not None else 0.0
        else:
            raw_t1w = _env_float("RTC_TURN1_WAIT_S", 0.0, minimum=0.0)
            self._turn1_wait_s = max(0.0, min(15.0, raw_t1w)) if math.isfinite(raw_t1w) else 0.0
        self._turn1_require_high = (
            bool(turn1_require_high)
            if turn1_require_high is not None
            else _env_bool("RTC_TURN1_REQUIRE_HIGH", False)
        )
        if bok_fast_if_high_s is not None and not isinstance(bok_fast_if_high_s, bool):
            raw_fh = _as_finite_float(bok_fast_if_high_s)
            self._bok_fast_if_high_s = max(0.0, min(15.0, raw_fh)) if raw_fh is not None else 0.0
        else:
            raw_fh = _env_float("RTC_BOK_FAST_IF_HIGH_S", 0.0, minimum=0.0)
            self._bok_fast_if_high_s = max(0.0, min(15.0, raw_fh)) if math.isfinite(raw_fh) else 0.0
        self._bok_fast_if_high_exits = 0
        # spec v3.8 opt-in silky levers (default False -> zero drift to v3.7.3):
        # 1) RTC_V38_FAST_PERC=1 slashes non-Turn-1 read-only perception dead-air while keeping Turn-1 Anchor & Action K=5 BoK intact!
        # 2) RTC_MC_EARLY_LAUNCH=1 launches MC wave immediately at action return (before REPL parse/dispatch), gated by motion_confirmed!
        self._fast_perc_enabled = (
            bool(fast_perc_enabled)
            if fast_perc_enabled is not None
            else _env_bool("RTC_V38_FAST_PERC", False)
        )
        self._fast_perc_order_v38 = _env_int("RTC_V38_FAST_PERC_ORDER", 1, minimum=1)
        self._fast_perc_wait_s_v38 = _env_float("RTC_V38_FAST_PERC_WAIT_S", 1.5, minimum=0.0)
        # CAG opt-in levers (default False -> 100% bit-identical to CAG when unset):
        self._fast_perc_allow_deep_streak = (
            bool(fast_perc_allow_deep_streak)
            if fast_perc_allow_deep_streak is not None
            else _env_bool("RTC_FAST_PERC_ALLOW_DEEP_STREAK", False)
        )
        # CAG Track A opt-in (default False -> 100% `bf007c3` default-OFF parity even when `fast_perc_enabled=True`):
        self._fast_perc_escalate_wait = (
            bool(fast_perc_escalate_wait)
            if fast_perc_escalate_wait is not None
            else _env_bool("RTC_FAST_PERC_ESCALATE_WAIT", False)
        )
        self._cag_preserve_trailing_look = (
            bool(cag_preserve_trailing_look)
            if cag_preserve_trailing_look is not None
            else _env_bool("CAG_PRESERVE_TRAILING_LOOK", False)
        )
        self._early_launch_mc = (
            bool(early_launch_mc)
            if early_launch_mc is not None
            else _env_bool("RTC_MC_EARLY_LAUNCH", False)
        )
        # spec v3.8.1 opt-in: keep warm MC wave alive on cell-final recoverable partial moves (Move short of target / BLOCKED)
        # so S1 can immediately pick Option B (misalignment adjust) / Option C (contact retry).
        self._keep_mc_on_partial_move = (
            bool(keep_mc_on_partial_move)
            if keep_mc_on_partial_move is not None
            else _env_bool("RTC_MC_KEEP_ON_PARTIAL_MOVE", False)
        )
        self._hetero_race_enabled = (
            bool(hetero_race_enabled)
            if hetero_race_enabled is not None
            else _env_bool("RTC_V35_HETERO_RACE", False)
        )
        raw_comp_eff = compaction_effort if compaction_effort is not None else os.environ.get("RTC_V35_COMPACTION_EFFORT", "low")
        self._compaction_effort = str(raw_comp_eff or "low").strip().lower()
        self._compaction_max_tokens = (
            max(256, int(compaction_max_tokens))
            if compaction_max_tokens is not None
            else _env_int("RTC_V35_COMPACTION_MAX_TOKENS", 2048, minimum=256)
        )
        self._max_tokens_cap = _env_int("RTC_V35_MAX_TOKENS_CAP", 4096, minimum=0)
        default_k = 3
        self._k = max(1, int(k)) if k is not None else _env_int("RTC_NATIVE_K", default_k, minimum=1)
        default_m = 3
        self._action_m = max(1, int(action_m)) if action_m is not None else _env_int("RTC_NATIVE_ACTION_M", default_m, minimum=1)
        if action_harvest_s is not None:
            self._action_harvest_s = max(0.0, float(action_harvest_s))
        elif os.environ.get("RTC_V33_ACTION_HARVEST_S", "").strip():
            self._action_harvest_s = _env_float("RTC_V33_ACTION_HARVEST_S", 6.0, minimum=0.0)
        else:
            self._action_harvest_s = _env_float("RTC_NATIVE_ACTION_HARVEST_S", 6.0, minimum=0.0)
        if perception_order is not None:
            self._perception_order = max(1, int(perception_order))
        elif os.environ.get("RTC_V33_PERC_ORDER", "").strip():
            self._perception_order = _env_int("RTC_V33_PERC_ORDER", 2, minimum=1)
        else:
            self._perception_order = _env_int("RTC_NATIVE_PERCEPTION_ORDER", 2, minimum=1)
        if perception_wait_s is not None:
            self._perception_wait_s = max(0.0, float(perception_wait_s))
        elif os.environ.get("RTC_V33_PERC_WAIT_S", "").strip():
            self._perception_wait_s = _env_float("RTC_V33_PERC_WAIT_S", 3.0, minimum=0.0)
        else:
            self._perception_wait_s = _env_float("RTC_NATIVE_PERCEPTION_WAIT_S", 3.0, minimum=0.0)
        self._action_priority_after_perc = (
            max(0, int(action_priority_after_perc))
            if action_priority_after_perc is not None
            else _env_int("RTC_V3_ACTION_PRIORITY_AFTER_PERC", 4, minimum=0)
        )
        raw_fb = fallback_strategy if fallback_strategy is not None else os.environ.get("RTC_NATIVE_FALLBACK_STRATEGY", "deepest_reas")
        self._fallback_strategy = str(raw_fb or "deepest_reas").strip().lower()
        if self._fallback_strategy not in ("fastest", "median_reas", "deepest_reas"):
            self._fallback_strategy = "deepest_reas"
        self._terminal_consensus_window_s = max(0.0, float(terminal_consensus_window_s)) if terminal_consensus_window_s is not None else _env_float("RTC_TERMINAL_CONSENSUS_WINDOW_S", 6.0, minimum=0.0)
        # spec v3.7.3 4-choice calibrated Local-S1 BoK defaults (0.25 / 0.60, env-overridable)
        self._idle_margin = max(0.0, float(idle_margin)) if idle_margin is not None else _env_float("RTC_BEST_OF_K_IDLE_MARGIN", 0.25, minimum=0.0)
        self._idle_min_prob = max(0.0, float(idle_min_prob)) if idle_min_prob is not None else _env_float("RTC_BEST_OF_K_IDLE_MIN_PROB", 0.60, minimum=0.0)
        self._bok_timeout_s = max(0.5, float(bok_timeout_s)) if bok_timeout_s is not None else _env_float("RTC_DECISION2_BOK_TIMEOUT_S", 10.0, minimum=0.5)
        # CAG Track 7A guard (guard): Default OFF (0.0) for strict zero-regression parity; opt-in via RTC_BOK_FALLBACK_BUDGET_S=2.0
        if bok_fallback_budget_s is not None and not isinstance(bok_fallback_budget_s, bool):
            raw_fb_b = _as_finite_float(bok_fallback_budget_s)
            self._bok_fallback_budget_s = max(0.0, min(5.0, raw_fb_b)) if raw_fb_b is not None else 0.0
        else:
            raw_fb_b = _env_float("RTC_BOK_FALLBACK_BUDGET_S", 0.0, minimum=0.0)
            self._bok_fallback_budget_s = max(0.0, min(5.0, raw_fb_b)) if math.isfinite(raw_fb_b) else 0.0
        if bok_solo_grace_s is not None and not isinstance(bok_solo_grace_s, bool):
            raw_grace = _as_finite_float(bok_solo_grace_s)
            self._bok_solo_grace_s = max(0.0, min(5.0, raw_grace)) if raw_grace is not None else 1.5
        else:
            raw_grace = _env_float("CAG_BOK_SOLO_GRACE_S", 1.5, minimum=0.0)
            self._bok_solo_grace_s = max(0.0, min(5.0, raw_grace)) if math.isfinite(raw_grace) else 1.5

        # CAG Track 7A guard: Speculative Early Live-S2 Pre-Launch (default OFF -> 0 drift to CAG!)
        self._early_live_s2_enabled = (
            bool(early_live_s2_enabled)
            if early_live_s2_enabled is not None
            else _env_bool("RTC_CAG_EARLY_LIVE_S2", False)
        )
        if early_live_s2_lead_s is not None and not isinstance(early_live_s2_lead_s, bool):
            raw_lead = _as_finite_float(early_live_s2_lead_s)
            self._early_live_s2_lead_s = max(0.1, min(3.0, raw_lead)) if raw_lead is not None else 0.8
        else:
            raw_lead = _env_float("RTC_CAG_EARLY_LIVE_S2_LEAD_S", 0.8, minimum=0.1)
            self._early_live_s2_lead_s = max(0.1, min(3.0, raw_lead)) if math.isfinite(raw_lead) else 0.8
        if early_live_s2_max_age_s is not None and not isinstance(early_live_s2_max_age_s, bool):
            raw_age = _as_finite_float(early_live_s2_max_age_s)
            self._early_live_s2_max_age_s = max(0.5, min(15.0, raw_age)) if raw_age is not None else 6.0
        else:
            raw_age = _env_float("RTC_CAG_EARLY_LIVE_S2_MAX_AGE_S", 6.0, minimum=0.5)
            self._early_live_s2_max_age_s = max(0.5, min(15.0, raw_age)) if math.isfinite(raw_age) else 6.0
        if early_live_s2_k is not None and not isinstance(early_live_s2_k, bool) and isinstance(early_live_s2_k, int):
            self._early_live_s2_k = max(1, min(4, early_live_s2_k))
        else:
            self._early_live_s2_k = max(1, min(4, _env_int("RTC_CAG_EARLY_LIVE_S2_K", 2, minimum=1)))
        # guard: Strictly clamp TCP drift tolerance to [0.01, 0.06] m
        if early_live_s2_max_tcp_drift_m is not None and not isinstance(early_live_s2_max_tcp_drift_m, bool):
            raw_dr = _as_finite_float(early_live_s2_max_tcp_drift_m)
            self._early_live_s2_max_tcp_drift_m = max(0.01, min(0.06, raw_dr)) if raw_dr is not None else 0.06
        else:
            raw_dr = _env_float("RTC_CAG_EARLY_LIVE_S2_MAX_TCP_DRIFT_M", 0.06, minimum=0.01)
            self._early_live_s2_max_tcp_drift_m = max(0.01, min(0.06, raw_dr)) if math.isfinite(raw_dr) else 0.06
        if early_live_s2_drain_s is not None and not isinstance(early_live_s2_drain_s, bool):
            raw_dn = _as_finite_float(early_live_s2_drain_s)
            self._early_live_s2_drain_s = max(0.0, min(20.0, raw_dn)) if raw_dn is not None else 10.0
        else:
            raw_dn = _env_float("RTC_CAG_EARLY_LIVE_S2_DRAIN_S", 10.0, minimum=0.0)
            self._early_live_s2_drain_s = max(0.0, min(20.0, raw_dn)) if math.isfinite(raw_dn) else 10.0
        self._early_live_s2_fast_low = (
            bool(early_live_s2_fast_low)
            if early_live_s2_fast_low is not None
            else _env_bool("RTC_CAG_EARLY_LIVE_S2_FAST_LOW", False)
        )
        self._early_s2_transport_factory = early_s2_transport_factory

        # CAG Track A: Multi-Effort + Diverse-Strategy Parallel BoK (default OFF -> 0 drift to CAG dd2b07a!)
        self._multi_effort_enabled = (
            bool(multi_effort_enabled)
            if multi_effort_enabled is not None
            else _env_bool("RTC_BOK_MULTI_EFFORT", False)
        )
        self._bok_low_enable_thinking = (
            bool(bok_low_enable_thinking)
            if bok_low_enable_thinking is not None
            else _env_bool("RTC_BOK_LOW_ENABLE_THINKING", False)
        )
        default_low_mt = 1024 if self._bok_low_enable_thinking else 384
        if bok_low_max_tokens is not None and not isinstance(bok_low_max_tokens, bool) and isinstance(bok_low_max_tokens, int):
            self._bok_low_max_tokens = max(128, min(8192, bok_low_max_tokens))
        else:
            self._bok_low_max_tokens = max(128, min(8192, _env_int("RTC_BOK_LOW_MAX_TOKENS", default_low_mt, minimum=128)))
        if bok_med_max_tokens is not None and not isinstance(bok_med_max_tokens, bool) and isinstance(bok_med_max_tokens, int):
            self._bok_med_max_tokens = max(256, min(8192, bok_med_max_tokens))
        else:
            self._bok_med_max_tokens = max(256, min(8192, _env_int("RTC_BOK_MED_MAX_TOKENS", 1024, minimum=256)))
        if bok_high_max_tokens is not None and not isinstance(bok_high_max_tokens, bool) and isinstance(bok_high_max_tokens, int):
            self._bok_high_max_tokens = max(512, min(8192, bok_high_max_tokens))
        else:
            self._bok_high_max_tokens = max(512, min(8192, _env_int("RTC_BOK_HIGH_MAX_TOKENS", 2560, minimum=512)))
        if bok_deep_grace_s is not None and not isinstance(bok_deep_grace_s, bool):
            raw_dg = _as_finite_float(bok_deep_grace_s)
            self._bok_deep_grace_s = max(0.0, min(10.0, raw_dg)) if raw_dg is not None else 3.0
        else:
            raw_dg = _env_float("RTC_BOK_DEEP_GRACE_S", 3.0, minimum=0.0)
            self._bok_deep_grace_s = max(0.0, min(10.0, raw_dg)) if math.isfinite(raw_dg) else 3.0
        if bok_consensus_m is not None and not isinstance(bok_consensus_m, bool):
            raw_cm = _as_finite_float(bok_consensus_m)
            self._bok_consensus_m = max(0.005, min(0.15, raw_cm)) if raw_cm is not None else 0.025
        else:
            raw_cm = _env_float("RTC_BOK_CONSENSUS_M", 0.025, minimum=0.005)
            self._bok_consensus_m = max(0.005, min(0.15, raw_cm)) if math.isfinite(raw_cm) else 0.025
        self._bok_strategy_diversity = (
            bool(bok_strategy_diversity)
            if bok_strategy_diversity is not None
            else _env_bool("RTC_BOK_STRATEGY_DIVERSITY", True)
        )

        self._admission = admission
        self._decision2_client = decision2_client
        self._cag_decision2_client = cag_decision2_client if cag_decision2_client is not None else decision2_client
        self._bok_fallback_client = (
            bok_fallback_client
            if (bok_fallback_client is not None and bok_fallback_client is not decision2_client)
            else None
        )
        self._bok_s1_backend = _sanitize_s1_backend(bok_s1_backend)
        self._cag_s1_backend = _sanitize_s1_backend(cag_s1_backend)
        self._decision2_init_ok = (
            bool(self._decision2_client is not None or self._bok_fallback_client is not None)
            if decision2_init_ok is None
            else bool(decision2_init_ok)
        )
        self._decision2_init_error = str(decision2_init_error or "")
        self._render_overlay_fn = render_overlay_fn
        self._ik_check_fn = ik_check_fn
        self._ik_check_sig_fn: Any = None
        self._ik_check_accepts_arm: Optional[bool] = None
        self._ik_prescreen_enabled = bool(ik_prescreen_enabled) if ik_prescreen_enabled is not None else _env_bool("RTC_NATIVE_IK_PRESCREEN", True)
        self._result_dir: Optional[Path] = Path(result_dir) if result_dir is not None else None

        self._loop_lock = threading.Lock()
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._closed_s1_client_ids: set[int] = set()
        self._pending_s1_close_handles: Dict[int, concurrent.futures.Future[None]] = {}
        self._owner_batch_future: Optional[concurrent.futures.Future[None]] = None
        self._s1_close_errors = 0
        self._thread_local = threading.local()

        # Telemetry counters (non-silent, zero secrets)
        self._native_rtc_turns = 0
        self._perception_fast_returns = 0
        self._action_bok_calls = 0
        self._action_bok_ok = 0
        self._action_bok_errors = 0
        self._action_bok_last_error_type = ""
        self._action_bok_c0_chosen = 0
        self._action_bok_below_margin = 0
        self._action_bok_overruled_fastest = 0
        self._bok_safe_macro_tiebreak_wins = 0
        self._action_bok_primary_failures = 0
        self._action_bok_fallback_calls = 0
        self._action_bok_fallback_ok = 0
        self._action_bok_fallback_reserved_rescues = 0
        self._action_bok_last_fallback_reason = ""
        self._early_s2_lock = threading.Lock()
        self._early_s2_closed = False
        self._in_live_ask = False
        self._in_live_ask_count = 0
        self._early_s2_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._early_live_s2_handle: Optional[_EarlyLiveS2Handle] = None
        self._early_live_s2_consuming: Optional[_EarlyLiveS2Handle] = None
        self._early_live_s2_seq = 0
        self._early_live_s2_last_key: Optional[Tuple[int, int, int]] = None
        self._early_live_s2_launches = 0
        self._early_live_s2_hits = 0
        self._early_live_s2_headstart_merges = 0
        self._early_live_s2_cancelled_cag_hit = 0
        self._early_live_s2_cancelled_other = 0
        self._early_live_s2_rejected_stale = 0
        self._early_live_s2_s1_rejected = 0
        self._early_live_s2_wall_saved_s = 0.0
        self._early_live_s2_reject_hist: Dict[str, int] = {}
        self._action_bok_samples: List[Dict[str, Any]] = []
        self._syntax_rejected = 0
        self._no_tool_rejected = 0
        self._finish_deferred = 0
        self._finish_overruled = 0
        self._llm_race_wall_s = 0.0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._cancels_sent = 0
        self._overlay_render_ok_count = 0
        self._overlay_render_none_count = 0
        self._overlay_projected_primary_count = 0
        self._overlay_projected_wrist_count = 0
        self._overlay_raw_only_count = 0
        self._bok_skipped_insufficient_cands = 0
        self._bok_skipped_no_overlay = 0
        self._bok_skipped_no_client = 0
        self._bok_solo_grace_waits = 0
        self._bok_solo_grace_rescued = 0
        self._tier_stats_lock = threading.Lock()
        self._bok_effort_tier_selected: Dict[str, int] = {t: 0 for t in _MULTI_EFFORT_TIERS}
        self._bok_effort_tier_arrived: Dict[str, int] = {t: 0 for t in _MULTI_EFFORT_TIERS}
        self._bok_effort_tier_lat_samples: Dict[str, Deque[float]] = {t: deque(maxlen=256) for t in _MULTI_EFFORT_TIERS}
        self._bok_high_overruled_low = 0
        self._bok_consensus_early_exit = 0
        self._bok_deep_grace_waits = 0
        self._bok_deep_grace_rescued = 0
        self._ik_check_calls = 0
        self._ik_check_error = ""
        self._ik_rejected_unreachable = 0
        self._ik_promoted_reachable = 0
        self._consec_perception_turns = 0
        self._consec_perc_max = 0
        self._action_priority_triggered = 0
        self._perception_turns = 0
        self._action_turns = 0
        self._prefetch_hits = 0
        self._prefetch_bok_hits = 0
        self._prefetch_headstart_merges = 0
        self._prefetch_discarded_stale = 0
        self._perc_fast_returns = 0
        # CAG: Follow-up perception fast-track & CAG perception-streak pause (default OFF!)
        self._bok_perc_fast_track = (
            bool(bok_perc_fast_track)
            if bok_perc_fast_track is not None
            else _env_bool("BOK_PERC_FAST_TRACK", False)
        )
        raw_pft_min = (
            bok_perc_fast_track_min_streak
            if bok_perc_fast_track_min_streak is not None
            else _env_int("BOK_PERC_FAST_TRACK_MIN_STREAK", 1)
        )
        self._bok_perc_fast_track_min_streak = max(1, min(10, int(raw_pft_min)))
        self._cag_pause_on_perc_streak = (
            bool(cag_pause_on_perc_streak)
            if cag_pause_on_perc_streak is not None
            else _env_bool("CAG_PAUSE_ON_PERC_STREAK", False)
        )
        self._bok_perc_fast_track_hits = 0
        self._bok_perc_fast_track_fallbacks = 0
        self._overlap_saved_s = 0.0
        self._async_rtc_enabled = bool(async_rtc_enabled) if async_rtc_enabled is not None else _env_bool("RTC_V32_ASYNC", False)
        self._prefetch_max_age_s = max(0.1, float(prefetch_max_age_s)) if prefetch_max_age_s is not None else _env_float("RTC_V32_PREFETCH_MAX_AGE_S", 5.0, minimum=0.1)
        self._inflight_drain_s = max(0.0, float(inflight_drain_s)) if inflight_drain_s is not None else _env_float("RTC_V32_INFLIGHT_DRAIN_S", 4.0, minimum=0.0)
        self._prefetch_min_bok_cands = max(1, int(prefetch_min_bok_cands)) if prefetch_min_bok_cands is not None else _env_int("RTC_V33_PREFETCH_MIN_BOK_CANDS", 2, minimum=1)
        self._prefetch_min_conf = max(0.0, float(prefetch_min_conf)) if prefetch_min_conf is not None else _env_float("RTC_V33_PREFETCH_MIN_CONF", self._idle_min_prob, minimum=0.0)
        default_perc_fast = self._perception_order if self._no_shallow_cancel else (2 if self._async_rtc_enabled else 0)
        self._perc_fast_order = max(0, int(perc_fast_order)) if perc_fast_order is not None else _env_int("RTC_V33_PERC_ORDER", default_perc_fast, minimum=0)
        self._perc_fast_wait_s = _env_float("RTC_V35_PERC_FAST_WAIT_S", 0.0, minimum=0.0)
        self._slow_thinking_effort = str(slow_thinking_effort or os.environ.get("RTC_V33_SLOW_THINKING_EFFORT", "xhigh") or "xhigh").strip().lower()
        self._prefetch_selector_fn = prefetch_selector_fn
        self._slow_thinking_turns = 0
        self._prefetch_low_conf_rejects = 0
        self._compaction_guard_applied = 0
        self._ctx_overflow_retries = 0
        self._mc_bok_reuse_merges = 0
        self._smart_k1_turns = 0
        self._turn1_deep_anchor_reas_tok = 0
        self._mc_early_launches = 0
        self._conv_lock = threading.Lock()
        self._last_messages: Tuple[Dict[str, Any], ...] = ()
        self._progress_ledger_snap: Optional[Mapping[str, Any]] = None
        self._progress_ledger_last_outcome: str = ""
        self._last_tools: Tuple[Dict[str, Any], ...] = ()
        self._turn_seq: int = 0
        self._turn_epoch: int = 0
        self._committed_turn_seq: int = 0
        self._committed_messages: Tuple[Dict[str, Any], ...] = ()
        self._committed_tools: Tuple[Dict[str, Any], ...] = ()
        self._committed_task_txt: str = ""
        self._committed_active_code: str = ""
        self._committed_context_delivered: bool = True
        self._post_commit_owner_active: bool = False
        self._committed_last_cag_req_id: Optional[str] = None
        self._committed_last_cag_turn_seq: int = 0
        self._committed_last_cag_hard_epoch: Optional[int] = None
        self._provisional_turn_token: Optional[Tuple[int, int]] = None
        self._cag_commit_lock = threading.Lock()
        self._cag_commit_owner_tid: Optional[int] = None
        self._cag_live_pause_depth: int = 0
        self._cag_live_pause_tokens: Set[Tuple[int, int]] = set()
        self._cag_resume_pending: bool = False
        self._last_executed_cag_req_id: Optional[str] = None
        self._last_executed_cag_turn_seq: int = 0
        self._last_executed_cag_hard_epoch: Optional[int] = None
        self._render_contingency_overlay_fn = (
            render_contingency_overlay_fn if render_contingency_overlay_fn is not None else render_overlay_fn
        )
        self._state_reader_fn = state_reader_fn
        self._cag_s2_latencies: List[float] = []
        if cag_engine is not None:
            self._cag_engine: Any = cag_engine
        else:
            from dataclasses import replace as _dc_replace
            from robodive_v3.cag_engine import CAGConfig, CAGEngine

            cag_cfg = CAGConfig.from_env()
            if cag_enabled is not None:
                cag_cfg = _dc_replace(cag_cfg, enabled=bool(cag_enabled))
            # CAG: Auto-default `single_arm_topology = not two_hands` ONLY when env var is unset/blank!
            if (
                cag_single_arm_topology_default is not None
                and str(os.environ.get("CAG_SINGLE_ARM_TOPOLOGY", "")).strip() == ""
            ):
                cag_cfg = _dc_replace(cag_cfg, single_arm_topology=bool(cag_single_arm_topology_default))
            if cag_pause_on_perc_streak is not None:
                cag_cfg = _dc_replace(cag_cfg, pause_on_perc_streak=bool(cag_pause_on_perc_streak))
            if cag_cfg.enabled:
                self._cag_engine = CAGEngine(
                    cag_cfg,
                    endpoints=self._endpoints,
                    model=self.model,
                    api_key=self._api_key,
                    ca_file=self._ca_file,
                    admission=self._admission,
                    decision2_client=self._cag_decision2_client,
                    run_coro_fn=self._run_on_persistent_loop,
                    render_contingency_overlay_fn=self._render_contingency_overlay_fn,
                    ik_check_fn=self._ik_check_fn,
                    async_transport=self._async_transport,
                )
            else:
                self._cag_engine = None
        cag_active = self._cag_engine is not None and getattr(self._cag_engine, "enabled", False)

        raw_mc_mode = mc_mode if mc_mode is not None else os.environ.get("RTC_MC_MODE", "off")
        eff_mc_mode = str(raw_mc_mode or "off").strip().lower()
        if contingency_preparer is not None:
            self._contingency_preparer: Any = contingency_preparer
        elif (not cag_active) and eff_mc_mode in ("adaptive", "fixed"):
            from robodive_v3.contingency import ContingencyPreparer

            self._contingency_preparer = ContingencyPreparer(
                endpoints=self._endpoints,
                api_key=self._api_key,
                body_builder=self.body,
                pieces_factory=self.pieces,
                run_coro_fn=self._run_on_persistent_loop,
                decision2_client=self._cag_decision2_client,
                admission=self._admission,
                mc_mode=eff_mc_mode,
                fixed_b=mc_fixed_b,
                min_b=mc_min_b,
                max_b=mc_max_b,
                stream=self.stream,
                ca_file=self._ca_file,
                async_transport=self._async_transport,
            )
        else:
            self._contingency_preparer = None

        mc_active = self._contingency_preparer is not None and getattr(self._contingency_preparer, "enabled", False)
        coexist_bg_s2 = _env_bool("RTC_MC_COEXIST_BG_S2", False)
        chosen_streamer = async_streamer if async_streamer is not None else streamer
        if chosen_streamer is not None:
            self._streamer: Optional[AsyncTrajectoryStreamer] = chosen_streamer
        elif self._async_rtc_enabled:
            self._streamer = AsyncTrajectoryStreamer(
                endpoints=self._endpoints,
                api_key=self._api_key,
                body_builder=self.body,
                pieces_factory=self.pieces,
                classify_fn=classify_reply,
                history_bindings_fn=_extract_history_bindings,
                run_coro_fn=self._run_on_persistent_loop,
                decision2_client=self._cag_decision2_client,
                admission=self._admission,
                bok_timeout_s=self._bok_timeout_s,
                inflight_drain_s=self._inflight_drain_s,
                bg_s2_enabled=(True if ((not mc_active and not cag_active) or coexist_bg_s2) else False),
                stream=self.stream,
                ca_file=self._ca_file,
                async_transport=self._async_transport,
            )
        else:
            self._streamer = None
        self._streamer_context_unsynced: bool = False
        self._preparer_context_unsynced: bool = False

    def telemetry(self) -> Dict[str, Any]:
        with self._tier_stats_lock:
            tier_selected_snap = dict(self._bok_effort_tier_selected)
            tier_arrived_snap = dict(self._bok_effort_tier_arrived)
            tier_lat_snap = {t: list(dq) for t, dq in self._bok_effort_tier_lat_samples.items()}
            high_overruled_low_snap = self._bok_high_overruled_low
            consensus_early_exit_snap = self._bok_consensus_early_exit
            deep_grace_waits_snap = self._bok_deep_grace_waits
            deep_grace_rescued_snap = self._bok_deep_grace_rescued
        with self._early_s2_lock:
            early_launches_snap = self._early_live_s2_launches
            early_hits_snap = self._early_live_s2_hits
            early_hs_merges_snap = self._early_live_s2_headstart_merges
            early_cancel_cag_snap = self._early_live_s2_cancelled_cag_hit
            early_cancel_other_snap = self._early_live_s2_cancelled_other
            early_rejected_stale_snap = self._early_live_s2_rejected_stale
            early_s1_rejected_snap = self._early_live_s2_s1_rejected
            early_wall_saved_snap = self._early_live_s2_wall_saved_s
            early_reject_hist_snap = dict(self._early_live_s2_reject_hist)
        tier_lat_summary = _summarize_tier_latencies(tier_lat_snap)
        mc_tel = (
            self._contingency_preparer.telemetry()
            if self._contingency_preparer is not None
            else {
                "mc_mode": "off",
                "mc_model": "",
                "mc_dedicated_endpoints": False,
                "mc_fast_budget": False,
                "mc_disable_thinking": False,
                "mc_rounds": 0,
                "mc_hits": 0,
                "mc_replans": 0,
                "mc_explicit_replans": 0,
                "mc_low_conf_fallbacks": 0,
                "mc_hit_rate": 0.0,
                "mc_avg_hit_conf": 0.0,
                "mc_waves_started": 0,
                "mc_branches_spawned": 0,
                "mc_avg_branches": 0.0,
                "mc_options_ready": 0,
                "mc_options_with_trigger": 0,
                "mc_completion_rate": 0.0,
                "mc_branch_latency_ms": 0.0,
                "mc_ik_rejected": 0,
                "mc_api_rejected": 0,
                "mc_dedup_dropped": 0,
                "mc_spatial_dedup_dropped": 0,
                "mc_replay_rejected": 0,
                "mc_holding_vetoed": 0,
                "mc_holding_retry_suppressed": 0,
                "mc_consec_cap_skipped": 0,
                "mc_partial_move_kept": 0,
                "mc_max_consec_hits": 0,
                "mc_s1_calls": 0,
                "mc_s1_errors": 0,
                "mc_s1_latency_ms": 0.0,
                "mc_wall_saved_s": 0.0,
                "mc_prompt_tokens": 0,
                "mc_completion_tokens": 0,
                "mc_branch_hist": {},
                "mc_samples": [],
            }
        )
        return {
            "native_rtc_turns": self._native_rtc_turns,
            "perception_fast_returns": self._perception_fast_returns,
            "action_bok_calls": self._action_bok_calls,
            "action_bok_ok": self._action_bok_ok,
            "action_bok_errors": self._action_bok_errors,
            "action_bok_last_error_type": self._action_bok_last_error_type,
            "action_bok_c0_chosen": self._action_bok_c0_chosen,
            "action_bok_below_margin": self._action_bok_below_margin,
            "action_bok_overruled_fastest": self._action_bok_overruled_fastest,
            "bok_safe_macro_tiebreak_wins": self._bok_safe_macro_tiebreak_wins,
            "action_bok_primary_failures": self._action_bok_primary_failures,
            "action_bok_fallback_calls": self._action_bok_fallback_calls,
            "action_bok_fallback_ok": self._action_bok_fallback_ok,
            "action_bok_fallback_reserved_rescues": self._action_bok_fallback_reserved_rescues,
            "bok_fallback_budget_s": round(self._bok_fallback_budget_s, 3),
            "action_bok_last_fallback_reason": self._action_bok_last_fallback_reason,
            "early_live_s2_enabled": self._early_live_s2_enabled,
            "early_live_s2_fast_low": self._early_live_s2_fast_low,
            "early_live_s2_lead_s": round(self._early_live_s2_lead_s, 3),
            "early_live_s2_launches": early_launches_snap,
            "early_live_s2_hits": early_hits_snap,
            "early_live_s2_headstart_merges": early_hs_merges_snap,
            "early_live_s2_cancelled_cag_hit": early_cancel_cag_snap,
            "early_live_s2_cancelled_other": early_cancel_other_snap,
            "early_live_s2_rejected_stale": early_rejected_stale_snap,
            "early_live_s2_s1_rejected": early_s1_rejected_snap,
            "early_live_s2_wall_saved_s": round(early_wall_saved_snap, 3),
            "early_live_s2_reject_hist": early_reject_hist_snap,
            "s1_close_errors": self._s1_close_errors,
            "bok_s1_backend": self._bok_s1_backend,
            "cag_s1_backend": self._cag_s1_backend,
            "hybrid_s1_enabled": bool(
                self._decision2_client is not None
                and self._cag_decision2_client is not None
                and self._decision2_client is not self._cag_decision2_client
            ),
            "action_bok_samples": list(self._action_bok_samples[-10:]),
            "syntax_rejected": self._syntax_rejected,
            "no_tool_rejected": self._no_tool_rejected,
            "finish_deferred": self._finish_deferred,
            "finish_overruled": self._finish_overruled,
            "llm_race_wall_s": round(self._llm_race_wall_s, 4),
            "total_prompt_tokens": self._total_prompt_tokens + int(mc_tel.get("mc_prompt_tokens", 0) or 0),
            "total_completion_tokens": self._total_completion_tokens + int(mc_tel.get("mc_completion_tokens", 0) or 0),
            "cancels_sent": self._cancels_sent,
            "decision2_init_ok": self._decision2_init_ok,
            "decision2_init_error": self._decision2_init_error,
            "overlay_render_ok_count": self._overlay_render_ok_count,
            "overlay_render_none_count": self._overlay_render_none_count,
            "overlay_projected_primary_count": self._overlay_projected_primary_count,
            "overlay_projected_wrist_count": self._overlay_projected_wrist_count,
            "overlay_raw_only_count": self._overlay_raw_only_count,
            "bok_skipped_insufficient_cands": self._bok_skipped_insufficient_cands,
            "bok_skipped_no_overlay": self._bok_skipped_no_overlay,
            "bok_skipped_no_client": self._bok_skipped_no_client,
            "bok_solo_grace_waits": self._bok_solo_grace_waits,
            "bok_solo_grace_rescued": self._bok_solo_grace_rescued,
            "bok_multi_effort_enabled": self._multi_effort_enabled,
            "bok_deep_grace_s": round(self._bok_deep_grace_s, 3),
            "bok_fast_if_high_s": round(self._bok_fast_if_high_s, 3),
            "bok_fast_if_high_exits": int(self._bok_fast_if_high_exits),
            "bok_consensus_m": round(self._bok_consensus_m, 4),
            "bok_effort_tier_selected": tier_selected_snap,
            "bok_effort_tier_arrived": tier_arrived_snap,
            "bok_effort_tier_latencies": tier_lat_summary,
            "bok_high_overruled_low": high_overruled_low_snap,
            "bok_consensus_early_exit": consensus_early_exit_snap,
            "bok_deep_grace_waits": deep_grace_waits_snap,
            "bok_deep_grace_rescued": deep_grace_rescued_snap,
            "ik_check_calls": self._ik_check_calls,
            "ik_check_error": self._ik_check_error,
            "ik_rejected_unreachable": self._ik_rejected_unreachable,
            "ik_promoted_reachable": self._ik_promoted_reachable,
            "action_priority_triggered": self._action_priority_triggered,
            "consec_perc_max": self._consec_perc_max,
            "perception_turns": self._perception_turns,
            "action_turns": self._action_turns,
            "prefetch_hits": self._prefetch_hits,
            "prefetch_bok_hits": self._prefetch_bok_hits,
            "prefetch_headstart_merges": self._prefetch_headstart_merges,
            "prefetch_discarded_stale": self._prefetch_discarded_stale,
            "perc_fast_returns": self._perc_fast_returns,
            "d2_429_retries": sum(
                int(getattr(c, "d2_429_retries", 0) or 0) for c in self._iter_unique_s1_clients()
            ),
            "slow_thinking_turns": self._slow_thinking_turns,
            "prefetch_low_conf_rejects": self._prefetch_low_conf_rejects,
            "compaction_guard_applied": self._compaction_guard_applied,
            "ctx_overflow_retries": self._ctx_overflow_retries,
            "hetero_race_enabled": self._hetero_race_enabled,
            "mc_bok_reuse_merges": self._mc_bok_reuse_merges,
            "smart_k1_turns": self._smart_k1_turns,
            "turn1_deep_anchor": self._turn1_deep_anchor,
            "turn1_wait_s": round(self._turn1_wait_s, 3),
            "turn1_require_high": bool(self._turn1_require_high),
            "turn1_deep_anchor_reas_tok": self._turn1_deep_anchor_reas_tok,
            "fast_perc_enabled": self._fast_perc_enabled,
            "bok_perc_fast_track_hits": int(self._bok_perc_fast_track_hits),
            "bok_perc_fast_track_fallbacks": int(self._bok_perc_fast_track_fallbacks),
            "early_launch_mc": self._early_launch_mc,
            "mc_early_launches": self._mc_early_launches,
            "keep_mc_on_partial_move": self._keep_mc_on_partial_move,
            "overlap_saved_s": round(self._overlap_saved_s, 3),
            "wall_saved_s": round(
                self._overlap_saved_s
                + (float(self._streamer.telemetry().get("inflight_wall_saved_s", 0.0) or 0.0) if self._streamer is not None else 0.0),
                3,
            ),
            **(
                self._streamer.telemetry()
                if self._streamer is not None
                else {
                    "bg_stagger_requests": 0,
                    "bg_fresh_candidates": 0,
                    "in_motion_d2_checks": 0,
                    "in_motion_d2_ok": 0,
                    "in_motion_d2_errors": 0,
                    "in_motion_switches": 0,
                    "in_motion_early_stops": 0,
                    "in_motion_between_call_checks": 0,
                    "in_motion_between_call_switches": 0,
                    "micro_chunks_executed": 0,
                    "inflight_discrim_calls": 0,
                    "inflight_discrim_bg_calls": 0,
                    "inflight_discrim_ok": 0,
                    "inflight_discrim_errors": 0,
                    "inflight_discrim_timeouts": 0,
                    "inflight_switches": 0,
                    "inflight_early_stops": 0,
                    "inflight_slow_thinking": 0,
                    "inflight_early_stop_saved": 0,
                    "inflight_early_stop_steps_saved": 0,
                    "inflight_wall_saved_s": 0.0,
                }
            ),
            **mc_tel,
            **(
                self._cag_engine.telemetry()
                if self._cag_engine is not None
                else {
                    "cag_enabled": False,
                    "cag_spawned": 0,
                    "cag_completed": 0,
                    "cag_cancelled": 0,
                    "cag_rounds": 0,
                    "cag_hits": 0,
                    "cag_hits_fresh": 0,
                    "cag_hits_contingency": 0,
                    "cag_hits_joined": 0,
                    "cag_hit_rate": 0.0,
                    "cag_replans": 0,
                    "cag_low_conf": 0,
                    "cag_empty_misses": 0,
                    "cag_wall_saved_s": 0.0,
                    "d2_stale_cap_exempted": 0,
                    "visual_release_verify_admitted": 0,
                    "visual_release_verify_accepted": 0,
                    "visual_release_verify_rejected": 0,
                    "cag_perc_streak_paused": 0,
                }
            ),
        }

    @property
    def streamer(self) -> Optional[AsyncTrajectoryStreamer]:
        return self._streamer

    @property
    def contingency_preparer(self) -> Any:
        return self._contingency_preparer

    @property
    def cag_engine(self) -> Any:
        return self._cag_engine

    def _sync_cag_perc_streak_pause(self) -> None:
        """CAG: Pause/resume background action-CAG spawns based on consecutive perception streak."""
        cag = self._cag_engine
        if cag is None:
            return
        sched = getattr(cag, "scheduler", None)
        if sched is None or not hasattr(sched, "set_perc_streak_paused"):
            return
        cfg_c = getattr(cag, "config", None)
        pause_en = bool(getattr(cfg_c, "pause_on_perc_streak", False)) or bool(self._cag_pause_on_perc_streak)
        if not pause_en:
            return
        min_st = max(
            1,
            int(getattr(cfg_c, "pause_on_perc_streak_min", self._bok_perc_fast_track_min_streak) or 1),
        )
        should_pause = self._consec_perception_turns >= min_st
        try:
            sched.set_perc_streak_paused(should_pause)
        except Exception:
            pass

    def set_progress_ledger(self, ledger: Optional[Mapping[str, Any]]) -> None:
        """CAG (guard): Strictly sanitize & freeze episode progress ledger via `_sanitize_progress_ledger` before storing or forwarding."""
        sanitized_snap: Optional[Mapping[str, Any]] = None
        sanitized_outcome = ""
        if isinstance(ledger, Mapping):
            try:
                from robodive_v3.cag_pool import _sanitize_progress_ledger

                sanitized_snap = _sanitize_progress_ledger(ledger)
            except Exception:
                sanitized_snap = None
            raw_lo = ledger.get("last_outcome")
            if type(raw_lo) is str:
                cand_lo = raw_lo.strip().lower()
                if cand_lo in _ALLOWED_LEDGER_OUTCOMES:
                    sanitized_outcome = cand_lo
            if not sanitized_outcome and isinstance(sanitized_snap, Mapping):
                ms = sanitized_snap.get("milestones")
                if isinstance(ms, (list, tuple)) and ms and isinstance(ms[-1], Mapping):
                    m_out = ms[-1].get("outcome")
                    if type(m_out) is str and m_out in _ALLOWED_LEDGER_OUTCOMES:
                        sanitized_outcome = m_out
        with self._conv_lock:
            self._progress_ledger_snap = sanitized_snap
            self._progress_ledger_last_outcome = sanitized_outcome
        cag = self._cag_engine
        if cag is not None and hasattr(cag, "update_progress_ledger"):
            try:
                cag.update_progress_ledger(ledger)
            except Exception:
                pass

    def snapshot_conversation(self) -> Tuple[Tuple[Dict[str, Any], ...], Tuple[Dict[str, Any], ...]]:
        with self._conv_lock:
            return self._last_messages, self._last_tools

    def write_telemetry(self, result_dir: Optional[str | Path] = None) -> Optional[Path]:
        target_dir = Path(result_dir) if result_dir is not None else self._result_dir
        if target_dir is None:
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        out = target_dir / "native_rtc_telemetry.json"
        tmp = target_dir / ".native_rtc_telemetry.json.tmp"
        tmp.write_text(json.dumps(self.telemetry(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(out)
        if self._cag_engine is not None and getattr(self._cag_engine, "enabled", False):
            try:
                self._cag_engine.write_timeline(target_dir)
            except Exception:
                pass
        return out

    def _run_on_persistent_loop(self, coro: Any) -> Any:
        with self._loop_lock:
            if self._event_loop is None or self._event_loop.is_closed():
                self._event_loop = asyncio.new_event_loop()
            return self._event_loop.run_until_complete(coro)

    def _shutdown_early_live_s2(self) -> None:
        """guard: Atomically signal stop_event inside _early_s2_lock for active & consuming handles and join worker."""
        with self._early_s2_lock:
            self._early_s2_closed = True
            handles = [h for h in (self._early_live_s2_handle, self._early_live_s2_consuming) if h is not None]
            self._early_live_s2_handle = None
            self._early_live_s2_consuming = None
            executor = self._early_s2_executor
            self._early_s2_executor = None
            for handle in handles:
                try:
                    handle.stop_event.set()
                except Exception:
                    pass
        for handle in handles:
            if handle.future is not None:
                try:
                    handle.future.cancel()
                except Exception:
                    pass
        if executor is not None:
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass

    def close(self) -> None:
        self._shutdown_early_live_s2()
        if self._cag_engine is not None:
            try:
                self._cag_engine.close()
            except Exception:
                pass
        if self._contingency_preparer is not None:
            try:
                self._contingency_preparer.close()
            except Exception:
                pass
        if self._streamer is not None:
            try:
                self._streamer.close()
            except Exception:
                pass
        try:
            self.write_telemetry()
        except Exception:
            pass
        async def _await_res(aw: Any) -> None:
            await aw

        gw_log = logging.getLogger(__name__)

        def _finish_ok(cid: int, cf: concurrent.futures.Future[None]) -> None:
            with self._loop_lock:
                if self._pending_s1_close_handles.get(cid) is cf:
                    self._pending_s1_close_handles.pop(cid, None)
                self._closed_s1_client_ids.add(cid)
            if not cf.done():
                cf.set_result(None)

        def _finish_err(cid: int, cf: concurrent.futures.Future[None], exc: BaseException) -> None:
            with self._loop_lock:
                if self._pending_s1_close_handles.get(cid) is cf:
                    self._pending_s1_close_handles.pop(cid, None)
                self._s1_close_errors += 1
            gw_log.warning("Gateway S1 client close failed (%s)", type(exc).__name__)
            if not cf.done():
                cf.set_exception(exc if isinstance(exc, Exception) else RuntimeError(type(exc).__name__))

        def _bind_handle(handle: Any, cid: int, cf: concurrent.futures.Future[None]) -> None:
            def _on_done(h: Any) -> None:
                if h.cancelled():
                    _finish_err(cid, cf, asyncio.CancelledError())
                    return
                try:
                    exc = h.exception()
                except BaseException as inner_exc:
                    _finish_err(cid, cf, inner_exc)
                    return
                if exc is not None:
                    _finish_err(cid, cf, exc)
                else:
                    _finish_ok(cid, cf)

            handle.add_done_callback(_on_done)

        try:
            running_loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        # GW-guard & GW-guard: Initialize loop locals upfront & wait for any in-flight stopped-owner batch!
        loop: Optional[asyncio.AbstractEventLoop] = None
        loop_alive = False
        loop_stopped = False
        loop_running = False
        gate_timed_out = False
        batch_gate: Optional[concurrent.futures.Future[None]] = None
        claimed: List[Tuple[int, Any, concurrent.futures.Future[None]]] = []
        while True:
            with self._loop_lock:
                active_gate = self._owner_batch_future
                if active_gate is None:
                    loop = self._event_loop
                    loop_alive = loop is not None and not loop.is_closed()
                    loop_stopped = loop_alive and not loop.is_running()
                    loop_running = loop_alive and loop.is_running()
                    for c in self._iter_unique_s1_clients():
                        cid = id(c)
                        if cid not in self._closed_s1_client_ids and cid not in self._pending_s1_close_handles:
                            cf: concurrent.futures.Future[None] = concurrent.futures.Future()
                            self._pending_s1_close_handles[cid] = cf
                            claimed.append((cid, c, cf))
                    if loop_stopped and claimed:
                        batch_gate = concurrent.futures.Future()
                        self._owner_batch_future = batch_gate
                    break
            try:
                active_gate.result(timeout=10.0)
            except Exception as gate_exc:
                gate_timed_out = True
                with self._loop_lock:
                    self._s1_close_errors += 1
                gw_log.warning("Gateway close timed out waiting for owner batch (%s)", type(gate_exc).__name__)
                break

        def _release_batch_gate() -> None:
            if batch_gate is None:
                return
            with self._loop_lock:
                if self._owner_batch_future is batch_gate:
                    self._owner_batch_future = None
            if not batch_gate.done():
                batch_gate.set_result(None)

        stopped_owner_batch: List[Tuple[int, Any, concurrent.futures.Future[None]]] = []
        all_owner_closed = not gate_timed_out
        gate_handed_off = False
        try:
            for cid, s1_client, cf in claimed:
                if not hasattr(s1_client, "close"):
                    _finish_ok(cid, cf)
                    continue
                try:
                    res = s1_client.close()
                    if not inspect.isawaitable(res):
                        _finish_ok(cid, cf)
                        continue
                    if loop_stopped and loop is not None:
                        stopped_owner_batch.append((cid, res, cf))
                    elif loop_running and loop is not None:
                        if running_loop is loop:
                            task = loop.create_task(res if inspect.iscoroutine(res) else _await_res(res))
                            _bind_handle(task, cid, cf)
                        else:
                            fut = asyncio.run_coroutine_threadsafe(_await_res(res), loop)
                            _bind_handle(fut, cid, cf)
                    elif running_loop is not None:
                        task = running_loop.create_task(res if inspect.iscoroutine(res) else _await_res(res))
                        _bind_handle(task, cid, cf)
                    else:
                        asyncio.run(_await_res(res))
                        _finish_ok(cid, cf)
                except (Exception, asyncio.CancelledError) as exc:
                    all_owner_closed = False
                    _finish_err(cid, cf, exc)

            # guard & GW-guard: Serialize ALL stopped-owner-loop closes in ONE batch & aggregate per-client failures!
            if stopped_owner_batch and loop is not None:
                batch_ok = [True]

                async def _run_batch() -> None:
                    for b_cid, b_aw, b_cf in stopped_owner_batch:
                        try:
                            await b_aw
                            _finish_ok(b_cid, b_cf)
                        except (Exception, asyncio.CancelledError) as b_exc:
                            batch_ok[0] = False
                            _finish_err(b_cid, b_cf, b_exc)

                if running_loop is None:
                    try:
                        loop.run_until_complete(_run_batch())
                    except (Exception, asyncio.CancelledError) as exc:
                        batch_ok[0] = False
                        all_owner_closed = False
                        for b_cid, _, b_cf in stopped_owner_batch:
                            if not b_cf.done():
                                _finish_err(b_cid, b_cf, exc)
                    all_owner_closed = all_owner_closed and batch_ok[0]
                else:
                    # Worker thread keeps b_cf & batch_gate active until worker actually exits!
                    def _worker() -> None:
                        try:
                            loop.run_until_complete(_run_batch())
                        except BaseException as exc:
                            batch_ok[0] = False
                            for b_cid, _, b_cf in stopped_owner_batch:
                                if not b_cf.done():
                                    _finish_err(b_cid, b_cf, exc)
                        finally:
                            _release_batch_gate()

                    try:
                        th = threading.Thread(target=_worker, daemon=True)
                        th.start()
                        gate_handed_off = True
                    except Exception as start_exc:
                        batch_ok[0] = False
                        all_owner_closed = False
                        for b_cid, b_aw, b_cf in stopped_owner_batch:
                            if inspect.iscoroutine(b_aw):
                                try:
                                    b_aw.close()
                                except Exception:
                                    pass
                            if not b_cf.done():
                                _finish_err(b_cid, b_cf, start_exc)
                    if gate_handed_off:
                        th.join(timeout=10.0)
                        if th.is_alive():
                            all_owner_closed = False
                            gw_log.warning("Gateway stopped-owner-loop close worker still running after timeout")
                        else:
                            all_owner_closed = all_owner_closed and batch_ok[0]
        finally:
            if not gate_handed_off:
                _release_batch_gate()

        if loop_stopped and loop is not None and all_owner_closed and self._try_detach_stopped_owner_loop(loop):
            try:
                loop.close()
            except Exception as exc:
                with self._loop_lock:
                    self._s1_close_errors += 1
                gw_log.warning("Gateway loop close failed (%s)", type(exc).__name__)
        super().close()

    async def aclose(self) -> None:
        """GW-guard/b/c & guard: Async cleanup with guaranteed off-loop Early Live-S2 worker termination,
        atomic cid reservation, serialized stopped-owner-loop batch, and Future-safe asyncio.wait draining."""
        await asyncio.to_thread(self._shutdown_early_live_s2)
        async def _await_res(aw: Any) -> None:
            await aw

        cur_loop = asyncio.get_running_loop()
        gw_log = logging.getLogger(__name__)

        def _finish_ok(cid: int, cf: concurrent.futures.Future[None]) -> None:
            with self._loop_lock:
                if self._pending_s1_close_handles.get(cid) is cf:
                    self._pending_s1_close_handles.pop(cid, None)
                self._closed_s1_client_ids.add(cid)
            if not cf.done():
                cf.set_result(None)

        def _finish_err(cid: int, cf: concurrent.futures.Future[None], exc: BaseException) -> None:
            with self._loop_lock:
                if self._pending_s1_close_handles.get(cid) is cf:
                    self._pending_s1_close_handles.pop(cid, None)
                self._s1_close_errors += 1
            gw_log.warning("Gateway S1 client aclose failed (%s)", type(exc).__name__)
            if not cf.done():
                cf.set_exception(exc if isinstance(exc, Exception) else RuntimeError(type(exc).__name__))

        # GW-guard: Wait for any in-flight stopped-owner batch before inspecting loop.is_running or claiming clients!
        batch_gate: Optional[concurrent.futures.Future[None]] = None
        pre_existing: List[concurrent.futures.Future[None]] = []
        claimed: List[Tuple[int, Any, concurrent.futures.Future[None]]] = []
        while True:
            with self._loop_lock:
                active_gate = self._owner_batch_future
                if active_gate is None:
                    loop = self._event_loop
                    loop_alive = loop is not None and not loop.is_closed()
                    loop_stopped = loop_alive and not loop.is_running()
                    loop_running = loop_alive and loop.is_running()
                    pre_existing = list(self._pending_s1_close_handles.values())
                    for c in self._iter_unique_s1_clients():
                        cid = id(c)
                        if cid not in self._closed_s1_client_ids and cid not in self._pending_s1_close_handles:
                            cf: concurrent.futures.Future[None] = concurrent.futures.Future()
                            self._pending_s1_close_handles[cid] = cf
                            claimed.append((cid, c, cf))
                    if loop_stopped and loop is not cur_loop and claimed:
                        batch_gate = concurrent.futures.Future()
                        self._owner_batch_future = batch_gate
                    break
            await asyncio.shield(asyncio.wrap_future(active_gate, loop=cur_loop))

        def _release_batch_gate() -> None:
            if batch_gate is None:
                return
            with self._loop_lock:
                if self._owner_batch_future is batch_gate:
                    self._owner_batch_future = None
            if not batch_gate.done():
                batch_gate.set_result(None)

        stopped_owner_batch: List[Tuple[int, Any, concurrent.futures.Future[None]]] = []
        started_cids: set[int] = set()
        owner_driven_cids: set[int] = set()
        all_owner_closed = True
        gate_handed_off = False
        try:
            for cid, s1_client, cf in claimed:
                started_cids.add(cid)
                if not hasattr(s1_client, "close"):
                    _finish_ok(cid, cf)
                    continue
                try:
                    res = s1_client.close()
                    if not inspect.isawaitable(res):
                        _finish_ok(cid, cf)
                        continue
                    if loop_alive and loop is not None and loop is not cur_loop:
                        if loop_stopped:
                            # Remain unsettled until serialized batch executes (still tracked in claimed if cancelled before batch!)
                            started_cids.discard(cid)
                            stopped_owner_batch.append((cid, res, cf))
                        elif loop_running:
                            # GW-guard: Owner-loop cfut completion callback exclusively owns settling (cid, cf);
                            # waiter CancelledError during shield NEVER pops the reservation while cfut is live!
                            cfut = asyncio.run_coroutine_threadsafe(_await_res(res), loop)
                            owner_driven_cids.add(cid)

                            def _on_cfut_done(
                                f: Any,
                                _cid: int = cid,
                                _cf: concurrent.futures.Future[None] = cf,
                            ) -> None:
                                if f.cancelled():
                                    _finish_err(_cid, _cf, asyncio.CancelledError())
                                    return
                                try:
                                    exc_f = f.exception()
                                except BaseException as inner_exc:
                                    _finish_err(_cid, _cf, inner_exc)
                                    return
                                if exc_f is not None:
                                    _finish_err(_cid, _cf, exc_f)
                                else:
                                    _finish_ok(_cid, _cf)

                            cfut.add_done_callback(_on_cfut_done)
                            await asyncio.shield(asyncio.wrap_future(cfut, loop=cur_loop))
                        else:
                            await res
                            _finish_ok(cid, cf)
                    else:
                        await res
                        _finish_ok(cid, cf)
                except Exception as exc:
                    all_owner_closed = False
                    if cid not in owner_driven_cids:
                        _finish_err(cid, cf, exc)
                except asyncio.CancelledError as exc:
                    all_owner_closed = False
                    if cid not in owner_driven_cids:
                        _finish_err(cid, cf, exc)
                    raise

            # guard & GW-guard: Serialize ALL stopped-owner-loop closes in ONE executor batch & release batch_gate strictly on exit!
            if stopped_owner_batch and loop is not None:
                for b_cid, _, _ in stopped_owner_batch:
                    started_cids.add(b_cid)
                    owner_driven_cids.add(b_cid)

                async def _run_batch_async() -> None:
                    for b_cid, b_aw, b_cf in stopped_owner_batch:
                        try:
                            await b_aw
                            _finish_ok(b_cid, b_cf)
                        except (Exception, asyncio.CancelledError) as b_exc:
                            _finish_err(b_cid, b_cf, b_exc)

                batch_state = ["queued"]  # GW-guard: queued -> running -> done | abandoned (under _loop_lock)

                def _run_batch_sync() -> None:
                    with self._loop_lock:
                        if batch_state[0] != "queued":
                            return
                        batch_state[0] = "running"
                    try:
                        loop.run_until_complete(_run_batch_async())
                    except BaseException as exc:
                        for b_cid, _, b_cf in stopped_owner_batch:
                            if not b_cf.done():
                                _finish_err(b_cid, b_cf, exc)
                    finally:
                        with self._loop_lock:
                            batch_state[0] = "done"
                        _release_batch_gate()

                try:
                    batch_fut = cur_loop.run_in_executor(None, _run_batch_sync)
                    gate_handed_off = True

                    def _on_batch_done(f: Any) -> None:
                        with self._loop_lock:
                            can_settle = batch_state[0] != "running"
                            if batch_state[0] == "queued":
                                batch_state[0] = "abandoned"
                        if not can_settle:
                            return
                        _release_batch_gate()
                        if f.cancelled():
                            err_b: BaseException = asyncio.CancelledError()
                        else:
                            try:
                                exc_b = f.exception()
                            except BaseException as inner_exc:
                                exc_b = inner_exc
                            err_b = exc_b if exc_b is not None else RuntimeError("UnsettledBatchClose")
                        for b_cid, _, b_cf in stopped_owner_batch:
                            if not b_cf.done():
                                _finish_err(b_cid, b_cf, err_b)

                    batch_fut.add_done_callback(_on_batch_done)
                    await asyncio.shield(batch_fut)
                except Exception as exc:
                    all_owner_closed = False
                    with self._loop_lock:
                        abandoned = batch_state[0] == "queued"
                        if abandoned:
                            batch_state[0] = "abandoned"
                        elif batch_state[0] == "running":
                            gate_handed_off = True
                    if abandoned:
                        gate_handed_off = False
                        for b_cid, b_aw, b_cf in stopped_owner_batch:
                            if inspect.iscoroutine(b_aw):
                                try:
                                    b_aw.close()
                                except Exception:
                                    pass
                            if not b_cf.done():
                                _finish_err(b_cid, b_cf, exc)
                if any((not b_cf.done()) or b_cf.exception() is not None for _, _, b_cf in stopped_owner_batch):
                    all_owner_closed = False
        finally:
            if not gate_handed_off:
                _release_batch_gate()
            # GW-guard: If aclose exits early (e.g. CancelledError mid-loop), settle EVERY unstarted reservation!
            for u_cid, _, u_cf in claimed:
                if u_cid not in started_cids and not u_cf.done():
                    _finish_err(u_cid, u_cf, asyncio.CancelledError())

        # guard: Drain pre-existing concurrent.futures.Futures via wrap_future directly into asyncio.wait (NO create_task!)
        if pre_existing:
            drain_futs: List[asyncio.Future[Any]] = [asyncio.wrap_future(h, loop=cur_loop) for h in pre_existing]
            await asyncio.wait(drain_futs)
            for f in drain_futs:
                if f.cancelled() or f.exception() is not None:
                    all_owner_closed = False

        if (
            loop_stopped
            and loop is not None
            and loop is not cur_loop
            and all_owner_closed
            and self._try_detach_stopped_owner_loop(loop)
        ):
            try:
                loop.close()
            except Exception as exc:
                with self._loop_lock:
                    self._s1_close_errors += 1
                gw_log.warning("Gateway loop close failed (%s)", type(exc).__name__)

    def _iter_unique_s1_clients(self) -> List[Any]:
        seen: set[int] = set()
        out: List[Any] = []
        for client in (self._decision2_client, self._cag_decision2_client, self._bok_fallback_client):
            if client is not None and id(client) not in seen:
                seen.add(id(client))
                out.append(client)
        return out

    def _try_detach_stopped_owner_loop(self, loop: asyncio.AbstractEventLoop) -> bool:
        """GW-guard: Atomically authorize detaching & closing owner loop ONLY when identity matches,
        zero pending close handles exist, and EVERY unique S1 client is confirmed closed."""
        with self._loop_lock:
            if (
                self._event_loop is loop
                and not loop.is_closed()
                and not loop.is_running()
                and self._owner_batch_future is None
                and not self._pending_s1_close_handles
                and all(id(c) in self._closed_s1_client_ids for c in self._iter_unique_s1_clients())
            ):
                self._event_loop = None
                return True
            return False

    def _pick_race_endpoints(self, count: int) -> List[str]:
        eps = list(self._endpoints)
        start = self._endpoint_cursor % len(eps)
        self._endpoint_cursor = (self._endpoint_cursor + 1) % len(eps)
        eps = eps[start:] + eps[:start]
        if self._admission is not None and len(eps) > 1:
            eps.sort(key=lambda u: (self._admission.waiting(u), self._admission.running(u) or 0.0))
        return [eps[i % len(eps)] for i in range(count)]

    def _try_consume_prefetch(
        self,
        messages: list[dict],
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
        *,
        _accounting_out: Optional[List[Callable[[], None]]] = None,
        _log_out: Optional[List[Dict[str, Any]]] = None,
        _expected_turn_seq: Optional[int] = None,
        _expected_turn_epoch: Optional[int] = None,
    ) -> Tuple[Optional[Reply], List[_ClassifiedReply]]:
        """Wave-v3.3 Zero-Bypass Visual BoK Prefetch / Head-Start Merge:
        - Case A (>= prefetch_min_bok_cands fresh post-motion ACTION cands): full IK + Visual BoK -> (Reply, [])
        - Case B (1 .. min_bok-1 fresh post-motion ACTION cands): NEVER return raw -> merge as head-start -> (None, surv)
        - Case C (perception-only / stale / all IK-unreachable): discard -> (None, [])"""
        if self._prefetch_selector_fn is not None and not stop():
            try:
                hook_res = self._prefetch_selector_fn(messages, deadline, stop=stop)
                if isinstance(hook_res, tuple) and len(hook_res) == 2 and (hook_res[0] is not None or hook_res[1]):
                    if stop():
                        return None, []
                    hook_reply, hook_hs = hook_res
                    if hook_reply is not None:
                        hook_cls = classify_reply(hook_reply, history_env=_extract_history_bindings(messages))
                        hook_kind = hook_cls.kind
                        hook_sec = float(getattr(hook_reply, "seconds", 0.0) or 0.0)

                        def _apply_hook_pf_counters() -> None:
                            self._prefetch_hits += 1
                            self._prefetch_bok_hits += 1
                            est_full = (
                                hook_sec
                                if hook_sec > 0.05
                                else ((self._llm_race_wall_s / float(self._native_rtc_turns)) if self._native_rtc_turns > 0 else 4.0)
                            )
                            self._overlap_saved_s += max(0.0, min(15.0, est_full))
                            self._native_rtc_turns += 1
                            if hook_kind == "perception":
                                self._perception_turns += 1
                                self._consec_perception_turns += 1
                                self._consec_perc_max = max(self._consec_perc_max, self._consec_perception_turns)
                            else:
                                self._action_turns += 1
                                self._consec_perception_turns = 0
                            self._sync_cag_perc_streak_pause()

                        if _accounting_out is not None:
                            _accounting_out.append(_apply_hook_pf_counters)
                        else:
                            _apply_hook_pf_counters()
                    return hook_reply, hook_hs
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception:
                pass
        if self._streamer is None or self._streamer_context_unsynced:
            return None, []
        with self._conv_lock:
            if self._provisional_turn_token is not None:
                return None, []
            pf_req_ts = self._turn_seq
            pf_cur_ep = self._turn_epoch
        if (_expected_turn_seq is not None and pf_req_ts != _expected_turn_seq) or (
            _expected_turn_epoch is not None and pf_cur_ep != _expected_turn_epoch
        ):
            return None, []
        if stop():
            self._cleanup_streamer_if_turn_current(
                expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=False
            )
            return None, []
        fresh = self._streamer.get_fresh_candidates(
            max_age_s=self._prefetch_max_age_s,
            required_turn_seq=pf_req_ts,
            limit=3,
        )
        wait_s = 0.0
        if not fresh and self._inflight_drain_s > 0.0:
            drain_budget = min(self._inflight_drain_s, max(0.0, deadline - time.monotonic() - 1.0))
            if drain_budget > 0.0 and self._streamer.has_hot_inflight(required_turn_seq=pf_req_ts):
                t_wait = time.monotonic()
                fresh = self._streamer.wait_for_fresh_candidates(
                    timeout_s=drain_budget,
                    max_age_s=self._prefetch_max_age_s,
                    required_turn_seq=pf_req_ts,
                    limit=3,
                    stop=stop,
                )
                wait_s = max(0.0, time.monotonic() - t_wait)
        if stop() or not fresh:
            self._cleanup_streamer_if_turn_current(
                expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=False
            )
            return None, []
        # Convert fresh candidates to _ClassifiedReply for unified IK + Decision2 visual verification
        wrapped: List[_ClassifiedReply] = []
        for idx, fc in enumerate(fresh):
            wrapped.append(
                _ClassifiedReply(
                    racer_idx=idx,
                    endpoint_url=fc.endpoint_url,
                    reply=fc.reply,
                    kind=fc.kind,
                    code=fc.code,
                    targets_xyz=list(fc.targets_xyz),
                    angles_deg=fc.angles_deg,
                    arm=fc.arm,
                    arrived_at=fc.created_at,
                    event={"kind": "request", "attempt": 1, "status": 200, "seconds": round(wait_s, 3), "usage": fc.reply.usage or {}, "native_rtc": True, "prefetch_hit": True, "prefetch_wait_s": round(wait_s, 3)},
                )
            )
        actions = [c for c in wrapped if c.kind == "action"]
        if not actions:
            # Case C: perception-only bg candidates — discard cleanly (never serve blind perception!)
            self._prefetch_discarded_stale += len(wrapped)
            self._cleanup_streamer_if_turn_current(
                expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=True
            )
            return None, []

        # spec Anti-Replay & Per-Arm Gripper-Holding Safety Gate for AsyncTrajectoryStreamer prefetch too!
        st_tseq = int(getattr(self._streamer, "_current_turn_seq", -1))
        st_active_code = (
            str(getattr(self._streamer, "_active_reply_code", "") or "").strip()
            if st_tseq == pf_req_ts
            else ""
        )
        post_info = self._collect_post_state_info(messages)
        if st_active_code or post_info.get("holding") is True or post_info.get("arms_holding"):
            from robodive_v3.contingency import (
                ContingencyOption,
                _is_stale_replay_option,
                _violates_holding_safety,
                extract_structured_actions,
            )

            hist_env = _extract_history_bindings(messages)
            act_actions = extract_structured_actions(st_active_code, history_env=hist_env) if st_active_code else ()
            post_tcp = post_info.get("tcp_xyz")
            post_holding = post_info.get("holding") if isinstance(post_info.get("holding"), bool) else None
            post_ah = post_info.get("arms_holding") if isinstance(post_info.get("arms_holding"), Mapping) else None
            post_at = post_info.get("arms_tcp") if isinstance(post_info.get("arms_tcp"), Mapping) else None
            filtered_actions: List[_ClassifiedReply] = []
            for c in actions:
                tmp_opt = ContingencyOption(
                    option_id="PF",
                    scenario_label="nominal_success",
                    scenario_title="prefetch",
                    color_name="green",
                    code=c.code,
                    reply=c.reply,
                    kind=c.kind,
                    extracted_actions=extract_structured_actions(c.code, history_env=hist_env),
                    targets_xyz=tuple(c.targets_xyz),
                    angles_deg=c.angles_deg,
                    arm=c.arm,
                )
                if st_active_code and _is_stale_replay_option(
                    tmp_opt,
                    active_code=st_active_code,
                    active_actions=act_actions,
                    post_tcp_xyz=post_tcp,
                    arms_tcp=post_at,
                    holding=post_holding,
                ):
                    self._prefetch_discarded_stale += 1
                    continue
                if _violates_holding_safety(
                    tmp_opt,
                    holding=post_holding,
                    post_tcp_xyz=post_tcp,
                    arms_holding=post_ah,
                    arms_tcp=post_at,
                ):
                    self._prefetch_discarded_stale += 1
                    continue
                filtered_actions.append(c)
            actions = filtered_actions
            if not actions:
                self._cleanup_streamer_if_turn_current(
                    expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=True
                )
                return None, []

        # Run IK pre-screen on prefetched action candidates
        surv = self._run_ik_prescreen(actions, strict_w86_ik=False)
        if surv and all(isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is False for c in surv):
            self._prefetch_discarded_stale += len(actions)
            self._cleanup_streamer_if_turn_current(
                expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=True
            )
            return None, []

        if len(surv) < self._prefetch_min_bok_cands:
            # Case B: fewer than min_bok_cands (e.g. 1 raw candidate) -> NEVER bypass Ord/BoK!
            # Inject as head-start candidate(s) into live race harvest pool!
            self._cleanup_streamer_if_turn_current(
                expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=True
            )
            for _pf_c in surv:
                _pf_c.event["prefetch_headstart"] = True
            return None, surv

        # Case A: >= prefetch_min_bok_cands fresh post-motion ACTION cands -> S1 confidence-gated Visual BoK!
        # NEVER bypass S1 visual verification when `prefetch_min_bok_cands >= 2`.
        if (self._decision2_client is None and self._bok_fallback_client is None) or len(surv) < 2:
            if self._prefetch_min_bok_cands >= 2:
                self._cleanup_streamer_if_turn_current(
                    expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=True
                )
                for _pf_c in surv[:1]:
                    _pf_c.event["prefetch_headstart"] = True
                return None, surv[:1]
            chosen = surv[0]
        else:
            chosen = self._run_on_persistent_loop(
                self._select_action(
                    messages,
                    surv,
                    deadline=deadline,
                    allow_reject_none=True,
                    min_conf_for_accept=self._prefetch_min_conf,
                    _strict_w86_ik=False,
                )
            )
            if chosen is None or stop():
                # S1 rejected all prefetched candidates (`none_replan`), tie/low-confidence, stopped, or no overlay -> live S2!
                if chosen is None:
                    self._prefetch_low_conf_rejects += 1
                self._cleanup_streamer_if_turn_current(
                    expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=True
                )
                return None, []

        self._cleanup_streamer_if_turn_current(
            expected_turn_seq=pf_req_ts, expected_turn_epoch=pf_cur_ep, clear_pool=True
        )
        cand_sec = float(getattr(chosen.reply, "seconds", 0.0) or 0.0)
        pf_ev = dict(chosen.event) if chosen.event else None

        def _apply_pf_hit_counters() -> None:
            self._prefetch_hits += 1
            self._prefetch_bok_hits += 1
            est_full = (
                cand_sec
                if cand_sec > 0.05
                else ((self._llm_race_wall_s / float(self._native_rtc_turns)) if self._native_rtc_turns > 0 else 4.0)
            )
            self._overlap_saved_s += max(0.0, min(15.0, est_full - wait_s))
            self._native_rtc_turns += 1
            self._action_turns += 1
            self._consec_perception_turns = 0
            self._sync_cag_perc_streak_pause()

        if _accounting_out is not None:
            _accounting_out.append(_apply_pf_hit_counters)
            if _log_out is not None and pf_ev:
                _log_out.append(pf_ev)
        else:
            _apply_pf_hit_counters()
            if pf_ev:
                self.log(pf_ev)
        return chosen.reply, []

    @classmethod
    def _has_trailing_tool_error_or_perception(
        cls,
        messages: Sequence[Mapping[str, Any]],
        *,
        allow_partial_move: bool = False,
        allow_mid_preempt: bool = False,
    ) -> bool:
        return bool(
            cls._classify_trailing_tool_status(
                messages,
                allow_partial_move=allow_partial_move,
                allow_mid_preempt=allow_mid_preempt,
            )
        )

    @staticmethod
    def _classify_trailing_tool_status(
        messages: Sequence[Mapping[str, Any]],
        *,
        allow_partial_move: bool = False,
        allow_mid_preempt: bool = False,
        preserve_trailing_look: bool = False,
    ) -> str:
        """F05/spec/v3.8.1: Detect if the just-executed cell raised an error/blocked/dropped or emitted perception stdout.

        Audited against real HexaShell LIBERO-Pro 2.0 `cells.jsonl`:
        - Plain post-motion `Move: at ...`, `Grip: ...`, `[picture attached: agentview, wrist, side by side]`,
          `state`, and `camera` outputs pass cleanly so S1 can select from the warm contingency wave.
        - Real HexaShell exceptions (`Traceback (cell lines):`), hard failures (`dropped`/`not executed`/`refused`),
          3D perception outputs (`Thing#`, `Mask#`, `Spot (`), and cropped/annotated looks (`(crop)`/`(grid)`/`(marks)`)
          ALWAYS strictly reject so live S2 always reads the new stdout.
        - When `allow_partial_move=True` (opt-in `RTC_MC_KEEP_ON_PARTIAL_MOVE=1` AND `prep.has_partial_move_wave`),
          non-exception partial-move markers (`short of target`, `blocked`, `"reached": false`, `"ok": false`) are
          permitted so S1 can immediately select Option B/C recovery branches.
        """
        trailing_tools: List[str] = []
        for m in reversed(messages):
            if not isinstance(m, Mapping):
                continue
            role = str(m.get("role") or "").strip().lower()
            if role == "tool":
                # GW-guard: Fail-closed on structured error flags or non-"text" error blocks before perception inspection!
                if m.get("is_error") or m.get("error"):
                    return "error"
                content = m.get("content")
                if isinstance(content, str):
                    trailing_tools.append(content)
                elif isinstance(content, Mapping):
                    if str(content.get("type") or "").strip().lower() == "error" or content.get("error"):
                        return "error"
                    # GW-guard: Preserve ALL mapping fields (e.g. sibling `stderr`) so errors are never masked by truthy `text`!
                    trailing_tools.append(str(content))
                elif isinstance(content, list):
                    parts: List[str] = []
                    for p in content:
                        if isinstance(p, Mapping):
                            if str(p.get("type") or "").strip().lower() == "error" or p.get("error"):
                                return "error"
                            if str(p.get("type") or "") == "text":
                                parts.append(str(p) if any(k not in ("type", "text") for k in p) else str(p.get("text") or ""))
                    trailing_tools.append("\n".join(parts))
                elif content is not None:
                    trailing_tools.append(str(content))
            elif role == "assistant":
                break
        if not trailing_tools:
            return ""
        hard_exc_markers = (
            "traceback (most recent call last)",
            "traceback (cell lines)",
            "roboterror",
            "callfailed",
            "runtimeerror",
            "syntaxerror",
            "attributeerror",
            "typeerror",
            "valueerror",
            "nameerror",
            "not reachable",
            "not closed",
        )
        mid_preempt_markers = (
            "dropped",
            "not executed",
            "notexecuted",
            "refused",
        )
        partial_move_markers = (
            "blocked",
            "short of target",
            '"ok": false',
            '"reached": false',
        )
        err_markers = hard_exc_markers
        if not allow_mid_preempt:
            err_markers = err_markers + mid_preempt_markers
        if not allow_partial_move:
            err_markers = err_markers + partial_move_markers
        coord_perc_markers = (
            "thinglist(",
            "mask(",
            "center=",
            "bbox=",
            "things[",
            "thing#",
            "mask#",
            "spot (",
        )
        look_annot_markers = (
            "(crop)",
            "(grid)",
            "(marks)",
        )
        lows = [txt.lower() for txt in trailing_tools]
        # GW-guard: Fail-closed priority — check ALL trailing tool messages for hard error markers OR standalone
        # Python `*Error:` / `*Exception:` lines (even without a `Traceback` header!) BEFORE perception stdout!
        if any(any(tok in low for tok in err_markers) for low in lows) or any(
            re.search(r"\b[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)\s*:", txt) is not None for txt in trailing_tools
        ):
            return "error"
        if any(any(tok in low for tok in coord_perc_markers) for low in lows):
            return "perception"
        _pic_detect_re = re.compile(r"\[\s*picture")
        has_look_annot = any(any(tok in low for tok in look_annot_markers) for low in lows)
        has_pic_tag = any(_pic_detect_re.search(low) is not None for low in lows)
        if not preserve_trailing_look:
            if has_look_annot:
                return "perception"
            return ""
        if has_look_annot or has_pic_tag:
            # CAG R4 (`CAG_PRESERVE_TRAILING_LOOK=1`):
            # - guard: Strictly reject ALL failure/partial-move markers (incl. whitespace-tolerant JSON) regardless of `allow_partial_move`.
            # - guard & guard: Full-line `^...$` positive allowlist matching ONLY exact recognized successful HexaShell
            #   motion stdout lines BEFORE standalone trailing `[picture attached: ...]` line(s) (plain or annotated).
            _strict_fail_re = re.compile(
                r'(?:"ok"\s*:\s*false|"reached"\s*:\s*false|'
                r"\bblocked\b(?!\s*[:=]\s*false\b)|"
                r"\b(?:failed|refused|dropped|not\s+executed|notexecuted|short\s+of\s+target|"
                r"unreached|error|not\s+closed|not\s+reachable)\b)",
                re.IGNORECASE,
            )
            if any(_strict_fail_re.search(low) is not None for low in lows):
                return "perception"
            _num_s = r"[-+]?\d+(?:\.\d+)?"
            _int_s = r"[-+]?\d+"
            _nn_i = r"\d+"
            _nn_f = r"\d+(?:\.\d+)?"
            _vec3_s = rf"\(\s*{_num_s}\s*,\s*{_num_s}\s*,\s*{_num_s}\s*\)"
            _arm_s = r"(?:\s+(?:left|right))?"
            _steps_left_s = rf"(?:\s+\[{_nn_i}\s+steps?\s+left\])?"
            _pos_move_res = (
                re.compile(
                    rf"^\s*move{_arm_s}:\s+at\s+{_vec3_s}\s+pitch\s+{_int_s}\s+yaw\s+{_int_s}\s+roll\s+{_int_s}"
                    rf"\s+±{_nn_f}\s*mm\s+{_nn_f}°\s+{_nn_i}\s+steps?"
                    rf"(?:\s+\((?:line|swing|arc|straight|direct|joint|auto|holding|open|opened|closed|reached)\))?{_steps_left_s}\s*$"
                ),
                re.compile(
                    rf"^\s*move{_arm_s}:\s+at\s+{_vec3_s}"
                    rf"(?:(?:\s*,\s*|\s+)(?:reached=true|blocked=false|holding=(?:true|false)))*\s*$"
                ),
                re.compile(rf"^\s*move{_arm_s}:\s+reached(?:\s+target|\s+at\s+{_vec3_s})?\s*$"),
            )
            _pos_grip_res = (
                re.compile(
                    rf"^\s*grip{_arm_s}:\s+(?:"
                    rf"open\s+{_nn_f}\s+\(gap\s+~{_nn_f}\s*cm\)|"
                    rf"closed\s+on\s+something\s+~{_nn_f}\s*cm\s+wide\s+\(holding\)|"
                    rf"closed\s+fully\s+\(empty\s*-\s*unless\s+it\s+is\s+something\s+thin\s+like\s+cloth\s+or\s+paper:\s+check\s+a\s+picture\)"
                    rf")\s+{_nn_i}\s+steps?{_steps_left_s}\s*$"
                ),
                re.compile(
                    rf"^\s*grip{_arm_s}:\s+(?:opened|closed(?:\s+\(holding\))?|holding=(?:true|false))\s*$"
                ),
            )
            _pos_home_both_res = (
                re.compile(rf"^\s*both:\s+{_nn_i}\s+steps?\s+together{_steps_left_s}\s*$"),
                re.compile(
                    rf"^\s*home{_arm_s}:\s+(?:at\s+{_vec3_s}(?:\s+pitch\s+{_int_s}\s+yaw\s+{_int_s}\s+roll\s+{_int_s}"
                    rf"\s+±{_nn_f}\s*mm\s+{_nn_f}°\s+{_nn_i}\s+steps?)?{_steps_left_s}|{_nn_i}\s+steps?{_steps_left_s}|reached|done|ok)\s*$"
                ),
            )
            _small_mm_s = r"(?:[0-9]|[1-5][0-9]|60)"
            _small_deg_s = r"(?:[0-9]|[12][0-9]|30)"
            _benign_note_re = re.compile(
                rf"^\s*note:\s+exact\s+pose\s+out\s+of\s+reach;\s+going\s+to\s+the\s+closest\s+reachable\s+pose\s+"
                rf"\({_small_mm_s}\s+mm,\s+{_small_deg_s}°\s+off\)"
                rf"(?:;\s+it\s+tilts\s+what\s+it\s+holds\s+by\s+{_small_deg_s}°)?\s*$"
            )
            _cam_item = r"[a-z0-9_]+(?:\s+\((?:crop|grid|marks|\d+x\d+)\))*"
            _pure_pic_re = re.compile(
                rf"^\s*\[picture\s+attached:\s+{_cam_item}(?:\s*,\s*{_cam_item})*(?:,\s*side\s+by\s+side)?\]\s*$"
            )
            seen_motion = False
            seen_pic = False
            prev_was_move = False
            for low in lows:
                for raw_line in low.splitlines():
                    if not raw_line.strip():
                        continue
                    if _pure_pic_re.match(raw_line) is not None:
                        if not seen_motion:
                            return "perception"
                        seen_pic = True
                        prev_was_move = False
                        continue
                    if "[picture" in raw_line:
                        return "perception"
                    if any(rx.match(raw_line) is not None for rx in _pos_move_res):
                        if seen_pic:
                            return "perception"
                        seen_motion = True
                        prev_was_move = True
                    elif any(rx.match(raw_line) is not None for rx in _pos_grip_res) or any(
                        rx.match(raw_line) is not None for rx in _pos_home_both_res
                    ):
                        if seen_pic:
                            return "perception"
                        seen_motion = True
                        prev_was_move = False
                    elif prev_was_move and _benign_note_re.match(raw_line) is not None:
                        if seen_pic:
                            return "perception"
                        prev_was_move = False
                    else:
                        return "perception"
            if not (seen_motion and seen_pic):
                return "perception"
        return ""

    @property
    def reasoning_effort(self) -> Optional[str]:
        """CAG safety guard: Thread-local slow-thinking effort overlay without mutating shared base effort."""
        tl = getattr(self, "_thread_local", None)
        if tl is not None:
            st_ov = getattr(tl, "slow_thinking_effort_override", None)
            if isinstance(st_ov, str) and st_ov.strip():
                return st_ov
        return getattr(self, "_base_reasoning_effort", None)

    @reasoning_effort.setter
    def reasoning_effort(self, value: Optional[str]) -> None:
        self._base_reasoning_effort = value

    def body(self, messages: Any, tools: Any, tool_choice: str = "auto") -> Dict[str, Any]:
        """Override Gateway.body with thread-local compaction guard (`enable_thinking=False` + `<=2048`),
        normal tool-turn `max_tokens <= 4096` cap, and 400 context-overflow shrink override ."""
        out = dict(super().body(messages, tools, tool_choice))
        override = getattr(self._thread_local, "compaction_override", None)
        if isinstance(override, Mapping):
            eff = str(override.get("reasoning_effort") or "").strip().lower()
            ctk = dict(out.get("chat_template_kwargs") or {})
            if eff in ("low", "medium", "xhigh"):
                out["reasoning_effort"] = eff
                ctk["reasoning_effort"] = eff
            if override.get("enable_thinking") is False:
                ctk["enable_thinking"] = False
            if ctk:
                out["chat_template_kwargs"] = ctk
            cap_mt = override.get("max_tokens")
            if cap_mt is not None:
                try:
                    cap_int = int(cap_mt)
                except (TypeError, ValueError):
                    cap_int = 0
                if cap_int > 0:
                    try:
                        cur_mt = int(out.get("max_tokens") or 0)
                    except (TypeError, ValueError):
                        cur_mt = 0
                    out["max_tokens"] = min(cur_mt, cap_int) if cur_mt > 0 else cap_int
        elif self._max_tokens_cap > 0 and self._k > 1:
            # spec: Cap normal tool-turn max_tokens (default 4096) on parallel runs (preserving k=1 exact baseline parity!)
            try:
                cur_mt = int(out.get("max_tokens") or 0)
            except (TypeError, ValueError):
                cur_mt = 0
            if cur_mt > self._max_tokens_cap:
                out["max_tokens"] = self._max_tokens_cap
        ctx_ov = getattr(self._thread_local, "ctx_max_tokens_override", None)
        if ctx_ov is not None:
            try:
                ctx_int = int(ctx_ov)
            except (TypeError, ValueError):
                ctx_int = 0
            if ctx_int > 0:
                out["max_tokens"] = ctx_int
        cag_cfg_b = getattr(self._cag_engine, "config", None) if self._cag_engine is not None else None
        safe_v2_on_b = bool(getattr(cag_cfg_b, "safe_macro_chunk_v2", False))
        if (
            self._cag_engine is not None
            and getattr(self._cag_engine, "enabled", False)
            and (safe_v2_on_b or getattr(cag_cfg_b, "macro_chunk", False))
            and tools
            and tool_choice != "none"
            and not isinstance(override, Mapping)
        ):
            from robodive_v3.cag_pool import MACRO_CHUNK_GUIDANCE, SAFE_MACRO_CHUNK_V2_GUIDANCE

            eff_macro_txt = SAFE_MACRO_CHUNK_V2_GUIDANCE.strip() if safe_v2_on_b else MACRO_CHUNK_GUIDANCE
            msgs_in = out.get("messages")
            # guard: Content-authoritative deduplication — inspect actual outgoing system messages
            # (works cleanly across worker threads and preserves 100% vLLM prefix-cache reuse when present).
            already_in_sys = False
            if safe_v2_on_b and isinstance(msgs_in, list):
                for _m in msgs_in:
                    if not isinstance(_m, Mapping) or str(_m.get("role") or "").strip().lower() != "system":
                        continue
                    _sc = _m.get("content")
                    if isinstance(_sc, str) and eff_macro_txt in _sc:
                        already_in_sys = True
                        break
                    if isinstance(_sc, list):
                        _blk_texts: List[str] = []
                        for _blk in _sc:
                            if isinstance(_blk, Mapping) and isinstance(_blk.get("text"), str):
                                _bt = _blk["text"]
                                if eff_macro_txt in _bt:
                                    already_in_sys = True
                                    break
                                _blk_texts.append(_bt)
                        if not already_in_sys and _blk_texts:
                            if eff_macro_txt in "".join(_blk_texts) or eff_macro_txt in "\n".join(_blk_texts):
                                already_in_sys = True
                        if already_in_sys:
                            break
            if not already_in_sys and isinstance(msgs_in, list) and msgs_in:
                msgs_copy = list(msgs_in)
                last_m = msgs_copy[-1]
                if isinstance(last_m, Mapping) and str(last_m.get("role") or "").strip().lower() == "user":
                    tail_u = dict(last_m)
                    prev_c = tail_u.get("content")
                    if isinstance(prev_c, list):
                        tail_u["content"] = list(prev_c) + [{"type": "text", "text": eff_macro_txt}]
                    elif isinstance(prev_c, str) and prev_c:
                        tail_u["content"] = prev_c + "\n" + eff_macro_txt
                    else:
                        tail_u["content"] = eff_macro_txt
                    msgs_copy[-1] = tail_u
                else:
                    msgs_copy.append({"role": "user", "content": eff_macro_txt})
                out["messages"] = msgs_copy
        return out

    def _collect_post_state_info(self, messages: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Collect authoritative live post-motion TCP, gripper holding state, and concise tool feedback ."""
        info: Dict[str, Any] = {}
        if self._state_reader_fn is not None:
            try:
                st = self._state_reader_fn()
                if isinstance(st, Mapping):
                    info.update(st)
            except Exception:
                pass
        if "tcp_xyz" not in info and self._streamer is not None:
            try:
                lo = self._streamer.latest_obs() if hasattr(self._streamer, "latest_obs") else None
                if lo is not None and getattr(lo, "tcp_xyz", None) is not None:
                    info["tcp_xyz"] = lo.tcp_xyz
            except Exception:
                pass
        # Extract concise Move/Grip lines from trailing tool text (never base64!)
        trailing_texts: List[str] = []
        for m in reversed(messages):
            role = str(m.get("role") or "").strip().lower()
            if role == "tool":
                c = m.get("content")
                if isinstance(c, str):
                    trailing_texts.append(c)
                elif isinstance(c, list):
                    trailing_texts.append(
                        "\n".join(str(p.get("text") or "") for p in c if isinstance(p, Mapping) and p.get("type") == "text")
                    )
            elif role == "assistant":
                break
        if trailing_texts:
            combined = "\n".join(reversed(trailing_texts))
            low = combined.lower()
            if "holding" not in info or info.get("holding") is None:
                idx_hold = low.rfind("(holding)")
                idx_slip = max(low.rfind("slipped out"), low.rfind("closed empty"), low.rfind("grip: opened"))
                if idx_hold >= 0 and idx_hold > idx_slip:
                    info["holding"] = True
                elif idx_slip >= 0:
                    info["holding"] = False
            mg_lines = [
                ln.strip()
                for ln in combined.splitlines()
                if ln.strip().startswith(("Move:", "Move left:", "Move right:", "Grip:", "Grip left:", "Grip right:", "note:"))
            ]
            tool_sum = " | ".join(mg_lines[-3:])[:160]
            if tool_sum:
                base_sum = str(info.get("summary") or "").strip()
                info["summary"] = f"{base_sum} | {tool_sum}".strip(" |") if base_sum else tool_sum
        return info

    def _try_consume_contingency(
        self,
        messages: list[dict],
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
        *,
        _accounting_out: Optional[List[Callable[[], None]]] = None,
        _log_out: Optional[List[Dict[str, Any]]] = None,
        _expected_turn_seq: Optional[int] = None,
        _expected_turn_epoch: Optional[int] = None,
    ) -> Tuple[Optional[Reply], str, List[_ClassifiedReply]]:
        """Wave-v3.4/v3.5 S2-Serves-S1 fast multiple-choice selection over pre-computed contingency options."""
        prep = self._contingency_preparer
        if prep is None or not getattr(prep, "enabled", False) or self._preparer_context_unsynced:
            return None, "", []
        with self._conv_lock:
            if self._provisional_turn_token is not None:
                return None, "", []
            mc_req_ts = self._turn_seq
            mc_cur_ep = self._turn_epoch
        if (_expected_turn_seq is not None and mc_req_ts != _expected_turn_seq) or (
            _expected_turn_epoch is not None and mc_cur_ep != _expected_turn_epoch
        ):
            return None, "", []
        has_pm_fn = getattr(prep, "has_partial_move_wave", None)
        allow_partial = bool(
            self._keep_mc_on_partial_move
            and callable(has_pm_fn)
            and has_pm_fn(mc_req_ts)
        )
        if self._has_trailing_tool_error_or_perception(messages, allow_partial_move=allow_partial):
            self._invalidate_preparer_wave_if_turn_current(
                expected_turn_seq=mc_req_ts, expected_turn_epoch=mc_cur_ep
            )
            return None, "", []
        post_state_info = self._collect_post_state_info(messages)
        sel_kwargs: Dict[str, Any] = {
            "required_turn_seq": mc_req_ts,
            "task_description": _extract_task(messages),
            "ik_check_fn": (self._ik_check_fn if self._ik_prescreen_enabled else None),
            "overlay_fn": self._render_contingency_overlay_fn,
            "deadline": deadline,
            "stop": stop,
        }
        try:
            import inspect as _inspect

            sig = _inspect.signature(prep.select_or_fallback)
            if "post_state_info" in sig.parameters or any(
                p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                sel_kwargs["post_state_info"] = post_state_info
        except (TypeError, ValueError):
            sel_kwargs["post_state_info"] = post_state_info
        res = prep.select_or_fallback(**sel_kwargs)
        om = getattr(prep, "_last_overlay_meta", None)
        if isinstance(om, Mapping) and om:
            self._overlay_render_ok_count += 1
            if om.get("projected_primary"):
                self._overlay_projected_primary_count += 1
            if om.get("projected_wrist"):
                self._overlay_projected_wrist_count += 1
            if om.get("raw_only"):
                self._overlay_raw_only_count += 1
            prep._last_overlay_meta = {}
        if res is None:
            return None, "", []
        if not res.hit or res.chosen_option is None:
            # spec Zero-Waste MC->BoK Reuse: ONLY reuse IK-valid action options on S1 timeout / HTTP_429 /
            # below-threshold (already filtered by ContingencyPreparer; NEVER on explicit s1_replan/s1_replan_veto!).
            # Cap so at least 2 fresh live racers (e.g. 1x low + 1x medium) ALWAYS run alongside reused MC option(s).
            reusable = list(getattr(res, "fallback_action_options", ()) or ())
            if reusable and self._k >= 2:
                max_reuse = 1 if self._k <= 3 else 2
                reused_wrapped: List[_ClassifiedReply] = []
                for idx, opt in enumerate(reusable[:max_reuse]):
                    if opt.kind != "action" or opt.ik_valid is False:
                        continue
                    ik_res = {"ok": True, "err_mm": opt.ik_err_mm, "reason": opt.ik_reason or "ok"} if opt.ik_valid is True else None
                    reused_wrapped.append(
                        _ClassifiedReply(
                            racer_idx=-(idx + 1),
                            endpoint_url=opt.endpoint_url,
                            reply=opt.reply,
                            kind="action",
                            code=opt.code,
                            targets_xyz=list(opt.targets_xyz),
                            angles_deg=opt.angles_deg,
                            arm=opt.arm,
                            ik_result=ik_res,
                            arrived_at=opt.created_at,
                            event={
                                "kind": "request",
                                "attempt": 1,
                                "status": 200,
                                "seconds": round(opt.gen_latency_s, 3),
                                "usage": opt.reply.usage or {},
                                "native_rtc": True,
                                "mc_bok_reused": True,
                                "mc_option_id": opt.option_id,
                            },
                        )
                    )
                if reused_wrapped:
                    return None, "", reused_wrapped
            return None, "", []
        opt = res.chosen_option
        mc_ws_f = max(0.0, float(getattr(res, "wall_saved_s", 0.0) or 0.0))
        mc_wd_f = float(getattr(res, "wait_drain_s", 0.0) or 0.0)
        mc_s1_ms_f = float(getattr(res, "s1_latency_ms", 0.0) or 0.0)
        mc_kind = getattr(opt, "kind", "action")
        mc_log_ev = {
            "kind": "request",
            "attempt": 1,
            "status": 200,
            "seconds": round(mc_wd_f + mc_s1_ms_f / 1000.0, 3),
            "usage": opt.reply.usage or {},
            "native_rtc": True,
            "contingency_hit": True,
            "mc_option_id": opt.option_id,
            "mc_scenario": opt.scenario_label,
            "mc_s1_ms": round(mc_s1_ms_f, 1),
            "mc_saved_s": round(mc_ws_f, 3),
        }

        def _apply_mc_hit_counters() -> None:
            self._overlap_saved_s += mc_ws_f
            self._native_rtc_turns += 1
            if mc_kind == "action":
                self._action_turns += 1
                self._consec_perception_turns = 0
            elif mc_kind == "perception":
                self._perception_turns += 1
                self._consec_perception_turns += 1
                if self._consec_perception_turns > self._consec_perc_max:
                    self._consec_perc_max = self._consec_perception_turns
            self._sync_cag_perc_streak_pause()

        if _accounting_out is not None:
            _accounting_out.append(_apply_mc_hit_counters)
            if _log_out is not None:
                _log_out.append(mc_log_ev)
        else:
            _apply_mc_hit_counters()
            self.log(mc_log_ev)
        return opt.reply, opt.code, []

    def _maybe_early_launch_mc(
        self,
        conv_wire: Tuple[Dict[str, Any], ...],
        tools: Tuple[Dict[str, Any], ...],
        task_txt: str,
        cls_reply: _ClassifiedReply,
        *,
        stop: Callable[[], bool] = lambda: False,
    ) -> None:
        """v3.8 : Fire MC wave immediately on action commit (before REPL parse/dispatch) for +0.3-0.8s head-start.

        The early wave is tagged `early_launched=True, motion_confirmed=False`; `PreemptibleSessionProxy` confirms
        it when physical motion starts, and `select_or_fallback` discards unconfirmed waves with 0ms wait.
        """
        if not self._early_launch_mc or stop():
            return
        prep = self._contingency_preparer
        if prep is None or not getattr(prep, "enabled", False) or self._preparer_context_unsynced:
            return
        if cls_reply.kind != "action" or not str(cls_reply.code or "").strip():
            return
        try:
            from robodive_v3.async_rtc import LatestObsSlot
            from robodive_v3.contingency import _is_early_launch_safe_action_cell, extract_structured_actions

            if not _is_early_launch_safe_action_cell(cls_reply.code):
                return
            cur_tcp: Optional[Tuple[float, float, float]] = None
            is_dual = False
            if self._state_reader_fn is not None:
                try:
                    st_info = self._state_reader_fn()
                    if isinstance(st_info, Mapping):
                        raw_t = st_info.get("tcp_xyz")
                        if isinstance(raw_t, (list, tuple)) and len(raw_t) >= 3:
                            pt = (float(raw_t[0]), float(raw_t[1]), float(raw_t[2]))
                            if all(math.isfinite(v) for v in pt):
                                cur_tcp = pt
                        if isinstance(st_info.get("arms_tcp"), Mapping) and st_info["arms_tcp"]:
                            is_dual = True
                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                    raise
                except Exception:
                    pass
            hist_env = _extract_history_bindings(conv_wire)
            acts = extract_structured_actions(cls_reply.code, history_env=hist_env)
            motion_acts = [a for a in acts if a.get("fn") in ("goto", "gripper", "both")]
            op_name = str(motion_acts[0].get("fn") if motion_acts else "goto")
            has_grip_arg = any(
                a.get("fn") == "gripper" or (a.get("fn") == "goto" and a.get("grip_cmd") is not None)
                for a in motion_acts
            )
            move_dist_m = 0.0
            delta_z_m = 0.0
            for a in motion_acts:
                if a.get("fn") != "goto":
                    continue
                if a.get("target_xyz") and cur_tcp is not None:
                    tx, ty, tz = float(a["target_xyz"][0]), float(a["target_xyz"][1]), float(a["target_xyz"][2])
                    move_dist_m = max(move_dist_m, math.dist(cur_tcp, (tx, ty, tz)))
                    delta_z_m = min(delta_z_m, tz - cur_tcp[2])
                    break
                if isinstance(a.get("by_xyz"), (list, tuple)) and len(a["by_xyz"]) >= 3:
                    dx, dy, dz = float(a["by_xyz"][0]), float(a["by_xyz"][1]), float(a["by_xyz"][2])
                    move_dist_m = max(move_dist_m, math.dist((0.0, 0.0, 0.0), (dx, dy, dz)))
                    delta_z_m = min(delta_z_m, dz)
                    break
            slot = LatestObsSlot(
                obs_ts=time.monotonic(),
                tcp_xyz=cur_tcp,
                task_description=task_txt,
                conv_wire=conv_wire,
                tools=tools,
            )
            ctx = prep.build_complexity_context(
                op_name=op_name,
                move_dist_m=move_dist_m,
                delta_z_m=delta_z_m,
                has_grip_arg=has_grip_arg,
                cell_motion_count=max(1, len(motion_acts)),
                is_dual_arm=is_dual,
            )
            summary = cls_reply.code.splitlines()[0][:120]
            b_started = prep.start_wave(slot, ctx, action_summary=summary, early_launch=True)
            if b_started and int(b_started) > 0:
                self._mc_early_launches += 1
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            raise
        except Exception:
            pass

    @staticmethod
    def _warn_safe(msg: str, *args: Any) -> None:
        """CAG safety guard: Best-effort warning logger that NEVER swallows `CancelledError`."""
        try:
            logging.getLogger(__name__).warning(msg, *args)
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            raise
        except Exception:
            pass

    @contextlib.contextmanager
    def _acquire_cag_commit_lock(self):
        """CAG safety guard: Non-reentrant commit lock with same-thread reentrancy detection across ALL commit/drop sites
        so synchronous callbacks (e.g. `drop_depth2`, `self.log`, `update_context`) can NEVER deadlock."""
        tid = threading.get_ident()
        with self._conv_lock:
            if self._cag_commit_owner_tid == tid:
                raise GatewayError("reentrant ask() during active CAG commit", "reentrant_commit")
        with self._cag_commit_lock:
            with self._conv_lock:
                self._cag_commit_owner_tid = tid
            try:
                yield
            finally:
                with self._conv_lock:
                    if self._cag_commit_owner_tid == tid:
                        self._cag_commit_owner_tid = None

    def _drop_depth2_if_turn_current(
        self,
        reason: str,
        *,
        expected_turn_seq: Optional[int] = None,
        expected_turn_epoch: Optional[int] = None,
        cag_override: Any = None,
    ) -> bool:
        """CAG safety guard: Serialize Depth-2 drop under `_acquire_cag_commit_lock` and guard by
        BOTH `expected_turn_seq` AND `expected_turn_epoch`!"""
        cag = cag_override if cag_override is not None else self._cag_engine
        if cag is None or not hasattr(cag, "drop_depth2"):
            return False
        with self._acquire_cag_commit_lock():
            if expected_turn_seq is not None or expected_turn_epoch is not None:
                with self._conv_lock:
                    if expected_turn_seq is not None and self._turn_seq != expected_turn_seq:
                        return False
                    if expected_turn_epoch is not None and self._turn_epoch != expected_turn_epoch:
                        return False
            try:
                cag.drop_depth2(reason)
                return True
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception as exc_d:
                self._warn_safe("drop_depth2(%s) failed (%s)", reason, type(exc_d).__name__)
                return False

    def _claim_next_turn_seq(
        self,
        expected_base_turn_seq: int,
        *,
        expected_base_turn_epoch: Optional[int] = None,
        drop_d2_reason: Optional[str] = None,
        last_msgs_snap: Optional[Tuple[Dict[str, Any], ...]] = None,
        last_tools_snap: Optional[Tuple[Dict[str, Any], ...]] = None,
        provisional: bool = False,
        _commit_locked: bool = False,
    ) -> Tuple[int, int]:
        """CAG safety guard: Atomically verify `(self._turn_seq, self._turn_epoch)`
        under `_acquire_cag_commit_lock -> _conv_lock` and return immutable ownership token `(new_ts, claim_ep)` so
        rollback ABA can NEVER let a superseded provisional claim commit or erase a newer claim!"""
        lock_cm = contextlib.nullcontext() if _commit_locked else self._acquire_cag_commit_lock()
        with lock_cm:
            try:
                self._retry_pending_cag_resume_locked()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception as exc_rr:
                self._warn_safe("claim retry_pending_cag_resume failed (%s)", type(exc_rr).__name__)
            with self._conv_lock:
                if (
                    self._provisional_turn_token is not None
                    or self._turn_seq != expected_base_turn_seq
                    or (expected_base_turn_epoch is not None and self._turn_epoch != expected_base_turn_epoch)
                ):
                    raise GatewayError("stale concurrent ask superseded by newer commit", "superseded")
            if drop_d2_reason is not None and self._cag_engine is not None and hasattr(self._cag_engine, "drop_depth2"):
                try:
                    self._cag_engine.drop_depth2(drop_d2_reason)
                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                    raise
                except Exception as exc_d:
                    self._warn_safe("drop_depth2(%s) failed (%s)", drop_d2_reason, type(exc_d).__name__)
                    raise GatewayError("Depth-2 cleanup failed before turn claim", "superseded") from exc_d
            with self._conv_lock:
                # CAG safety guard: Re-verify BOTH `_turn_seq` AND `_turn_epoch` AFTER `drop_depth2`!
                if self._turn_seq != expected_base_turn_seq or (
                    expected_base_turn_epoch is not None and self._turn_epoch != expected_base_turn_epoch
                ):
                    raise GatewayError("stale concurrent ask superseded by newer commit", "superseded")
                if self._provisional_turn_token is None:
                    self._committed_turn_seq = self._turn_seq
                    self._committed_messages = self._last_messages
                    self._committed_tools = self._last_tools
                    self._committed_last_cag_req_id = self._last_executed_cag_req_id
                    self._committed_last_cag_turn_seq = self._last_executed_cag_turn_seq
                    self._committed_last_cag_hard_epoch = self._last_executed_cag_hard_epoch
                self._turn_seq += 1
                self._turn_epoch += 1
                new_ts = self._turn_seq
                claim_ep = self._turn_epoch
                if last_msgs_snap is not None:
                    self._last_messages = last_msgs_snap
                if last_tools_snap is not None:
                    self._last_tools = last_tools_snap
                self._last_executed_cag_req_id = None
                self._last_executed_cag_turn_seq = new_ts
                self._last_executed_cag_hard_epoch = None
                if provisional:
                    self._provisional_turn_token = (new_ts, claim_ep)
                else:
                    self._provisional_turn_token = None
                    self._committed_turn_seq = new_ts
                    self._committed_messages = self._last_messages
                    self._committed_tools = self._last_tools
                    self._committed_last_cag_req_id = self._last_executed_cag_req_id
                    self._committed_last_cag_turn_seq = self._last_executed_cag_turn_seq
                    self._committed_last_cag_hard_epoch = self._last_executed_cag_hard_epoch
                return new_ts, claim_ep

    def _mark_turn_committed_locked(
        self,
        turn_seq: int,
        last_msgs_snap: Tuple[Dict[str, Any], ...],
        last_tools_snap: Tuple[Dict[str, Any], ...],
        claim_epoch: Optional[int] = None,
        task_txt: Optional[str] = None,
        active_code: Optional[str] = None,
    ) -> None:
        if claim_epoch is None or self._provisional_turn_token == (turn_seq, claim_epoch):
            self._provisional_turn_token = None
        self._committed_turn_seq = turn_seq
        self._committed_messages = last_msgs_snap
        self._committed_tools = last_tools_snap
        self._committed_last_cag_req_id = self._last_executed_cag_req_id
        self._committed_last_cag_turn_seq = self._last_executed_cag_turn_seq
        self._committed_last_cag_hard_epoch = self._last_executed_cag_hard_epoch
        if task_txt is not None:
            self._committed_task_txt = str(task_txt)
        if active_code is not None:
            self._committed_active_code = str(active_code)
        self._committed_context_delivered = False
        self._post_commit_owner_active = True
        self._turn_epoch += 1

    def _cleanup_streamer_if_turn_current(
        self,
        *,
        expected_turn_seq: int,
        expected_turn_epoch: int,
        clear_pool: bool = True,
    ) -> None:
        """CAG safety guard: Gate destructive streamer cleanup on ownership revalidation under commit lock."""
        st = self._streamer
        if st is None:
            return
        with self._acquire_cag_commit_lock():
            with self._conv_lock:
                if (
                    self._provisional_turn_token is not None
                    or self._turn_seq != expected_turn_seq
                    or self._turn_epoch != expected_turn_epoch
                ):
                    return
            try:
                st.cancel_draining()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception as exc_cd:
                self._warn_safe("streamer cancel_draining failed (%s)", type(exc_cd).__name__)
            if clear_pool:
                try:
                    st.clear_pool()
                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                    raise
                except Exception as exc_cp:
                    self._warn_safe("streamer clear_pool failed (%s)", type(exc_cp).__name__)

    def _invalidate_preparer_wave_if_turn_current(
        self,
        *,
        expected_turn_seq: int,
        expected_turn_epoch: int,
    ) -> None:
        """CAG safety guard: Gate destructive contingency wave invalidation on ownership revalidation under commit lock."""
        prep = self._contingency_preparer
        if prep is None or not hasattr(prep, "invalidate_wave"):
            return
        with self._acquire_cag_commit_lock():
            with self._conv_lock:
                if (
                    self._provisional_turn_token is not None
                    or self._turn_seq != expected_turn_seq
                    or self._turn_epoch != expected_turn_epoch
                ):
                    return
            try:
                prep.invalidate_wave()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception as exc_iw:
                self._warn_safe("preparer invalidate_wave failed (%s)", type(exc_iw).__name__)

    def _sync_streamer_context_isolated(
        self,
        msgs: Tuple[Dict[str, Any], ...],
        tools: Tuple[Dict[str, Any], ...],
        *,
        task_txt: str,
        turn_seq: int,
        active_code: str,
        cancel_and_clear: bool = False,
    ) -> None:
        """CAG safety guard: Isolate streamer cleanup and context restoration in separate `try/except` blocks;
        on `CancelledError` or ordinary restoration failure mark `_streamer_context_unsynced = True`."""
        st = self._streamer
        if st is None:
            return
        if cancel_and_clear:
            try:
                st.cancel_draining()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                self._streamer_context_unsynced = True
                raise
            except Exception as exc_cd:
                self._warn_safe("streamer cancel_draining failed (%s)", type(exc_cd).__name__)
            try:
                st.clear_pool()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                self._streamer_context_unsynced = True
                raise
            except Exception as exc_cp:
                self._warn_safe("streamer clear_pool failed (%s)", type(exc_cp).__name__)
        try:
            st.update_context(
                msgs,
                tools,
                task_description=task_txt,
                turn_seq=turn_seq,
                active_reply_code=active_code,
            )
            self._streamer_context_unsynced = False
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            self._streamer_context_unsynced = True
            raise
        except Exception as exc_uc:
            self._streamer_context_unsynced = True
            self._warn_safe("streamer update_context failed (%s); marking unsynced", type(exc_uc).__name__)
            try:
                st.cancel_draining()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception:
                pass
            try:
                st.clear_pool()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception:
                pass

    def _sync_preparer_context_isolated(
        self,
        msgs: Tuple[Dict[str, Any], ...],
        tools: Tuple[Dict[str, Any], ...],
        *,
        task_txt: str,
        turn_seq: int,
        active_code: str,
        reset_consec: bool = False,
        s2_latency_s: Optional[float] = None,
        invalidate_first: bool = False,
    ) -> None:
        """CAG safety guard: Isolate contingency preparer cleanup/reset and context update in separate
        `try/except` blocks; on `CancelledError` or ordinary failure mark `_preparer_context_unsynced = True`."""
        prep = self._contingency_preparer
        if prep is None:
            return
        if invalidate_first and hasattr(prep, "invalidate_wave"):
            try:
                prep.invalidate_wave()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                self._preparer_context_unsynced = True
                raise
            except Exception as exc_iw:
                self._warn_safe("preparer invalidate_wave failed (%s)", type(exc_iw).__name__)
        if reset_consec and hasattr(prep, "reset_consec_hits"):
            try:
                prep.reset_consec_hits()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                self._preparer_context_unsynced = True
                raise
            except Exception as exc_rc:
                self._warn_safe("preparer reset_consec_hits failed (%s)", type(exc_rc).__name__)
        uc_kw: Dict[str, Any] = {
            "task_description": task_txt,
            "turn_seq": turn_seq,
            "active_reply_code": active_code,
        }
        if s2_latency_s is not None:
            uc_kw["s2_latency_s"] = s2_latency_s
        try:
            prep.update_context(msgs, tools, **uc_kw)
            self._preparer_context_unsynced = False
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            self._preparer_context_unsynced = True
            raise
        except Exception as exc_pc:
            self._preparer_context_unsynced = True
            self._warn_safe("preparer update_context failed (%s); marking unsynced", type(exc_pc).__name__)
            if hasattr(prep, "invalidate_wave"):
                try:
                    prep.invalidate_wave()
                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                    raise
                except Exception:
                    pass

    def _abort_post_commit_cancelled_locked(
        self,
        *,
        owned_cag: Optional[Tuple[Optional[int], Optional[int], Optional[int]]],
        reason: str = "live_commit_aborted",
        invalidate_producers: bool = True,
    ) -> None:
        """CAG safety guard: On post-finalization CancelledError before reply delivery, mark committed
        context undelivered and BOTH producers unsynced BEFORE cleanup, independently execute every producer/scheduler
        invalidation even if an earlier call raises CancelledError, and propagate any nested cancellation."""
        with self._conv_lock:
            self._committed_context_delivered = False
        if invalidate_producers:
            if self._contingency_preparer is not None:
                self._preparer_context_unsynced = True
            if self._streamer is not None:
                self._streamer_context_unsynced = True
        ab_cancel_exc: Optional[BaseException] = None
        if invalidate_producers:
            if self._contingency_preparer is not None and hasattr(self._contingency_preparer, "invalidate_wave"):
                try:
                    self._contingency_preparer.invalidate_wave()
                except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_iw_c:
                    if ab_cancel_exc is None:
                        ab_cancel_exc = exc_iw_c
                except Exception:
                    pass
            if self._streamer is not None:
                try:
                    self._streamer.cancel_draining()
                except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_cd_c:
                    if ab_cancel_exc is None:
                        ab_cancel_exc = exc_cd_c
                except Exception:
                    pass
                try:
                    self._streamer.clear_pool()
                except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_cp_c:
                    if ab_cancel_exc is None:
                        ab_cancel_exc = exc_cp_c
                except Exception:
                    pass
        if self._cag_engine is not None and owned_cag is not None:
            try:
                self._invalidate_scheduler_if_owned(
                    self._get_cag_scheduler(),
                    reason,
                    expected_hard_epoch=owned_cag[0],
                    expected_turn_seq=owned_cag[1],
                    expected_committed_seq=owned_cag[2],
                )
            except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_is_c:
                if ab_cancel_exc is None:
                    ab_cancel_exc = exc_is_c
            except Exception:
                pass
        if ab_cancel_exc is not None:
            raise ab_cancel_exc

    def _get_cag_scheduler(self, cag: Any = None) -> Any:
        """CAG safety guard: Safe scheduler accessor returning `None` when CAG engine or scheduler is absent."""
        eng = self._cag_engine if cag is None else cag
        if eng is None:
            return None
        return getattr(eng, "scheduler", None)

    def _retry_pending_cag_resume_locked(self) -> None:
        """CAG safety guard: Retry any pending CAG scheduler resume when live-pause depth is zero under commit lock."""
        if self._cag_resume_pending and self._cag_live_pause_depth == 0:
            sched_r = self._get_cag_scheduler()
            if sched_r is not None and hasattr(sched_r, "resume_after_live_s2"):
                sched_r.resume_after_live_s2()
            self._cag_resume_pending = False

    def _release_cag_live_pause_locked(self, token: Tuple[int, int]) -> None:
        """CAG safety guard: Idempotently release a provisional claim token's CAG live-pause contribution
        under commit lock, and retry any pending `_cag_resume_pending` when pause depth is zero."""
        had_tok = token in self._cag_live_pause_tokens
        if had_tok:
            self._cag_live_pause_tokens.discard(token)
            self._cag_live_pause_depth = len(self._cag_live_pause_tokens)
        if self._cag_live_pause_depth == 0 and (had_tok or self._cag_resume_pending):
            sched_r = self._get_cag_scheduler()
            if sched_r is not None and hasattr(sched_r, "resume_after_live_s2"):
                self._cag_resume_pending = True
                sched_r.resume_after_live_s2()
            self._cag_resume_pending = False

    def _rollback_turn_claim(self, claimed_token: Tuple[int, int]) -> None:
        # CAG safety guard: Only the exact CURRENT provisional `(turn_seq, claim_epoch)` token owner can
        # restore committed state; run cleanup & restoration in separate `try/except` blocks and mark any producer whose
        # restoration fails as unsynced/disabled until its next successful `update_context`!
        cur_tid_rb = threading.get_ident()
        with self._conv_lock:
            already_owned = self._cag_commit_owner_tid == cur_tid_rb
        rb_cm = contextlib.nullcontext() if already_owned else self._acquire_cag_commit_lock()
        with rb_cm:
            restored: Optional[Tuple[int, Tuple[Dict[str, Any], ...], Tuple[Dict[str, Any], ...], str, str, bool]] = None
            with self._conv_lock:
                c_ts, c_ep = claimed_token
                if (
                    self._provisional_turn_token == claimed_token
                    and self._turn_seq == c_ts
                    and self._turn_epoch == c_ep
                ):
                    self._provisional_turn_token = None
                    self._turn_seq = self._committed_turn_seq
                    self._last_messages = self._committed_messages
                    self._last_tools = self._committed_tools
                    self._last_executed_cag_req_id = self._committed_last_cag_req_id
                    self._last_executed_cag_turn_seq = self._committed_last_cag_turn_seq
                    self._last_executed_cag_hard_epoch = self._committed_last_cag_hard_epoch
                    self._turn_epoch += 1
                    restored = (
                        self._committed_turn_seq,
                        self._committed_messages,
                        self._committed_tools,
                        self._committed_task_txt,
                        self._committed_active_code,
                        self._committed_context_delivered,
                    )
            if restored is not None:
                r_ts, r_msgs, r_tools, r_task, r_code, r_delivered = restored
                # CAG safety guard: Release any live-pause contribution owned by the rolled-back/superseded
                # token; republish committed context ONLY when `_committed_context_delivered` is True (if the prior
                # committed turn aborted before delivery, keep producers unsynced & cleared instead of republishing!).
                rb_cancel_exc: Optional[BaseException] = None
                try:
                    self._release_cag_live_pause_locked(claimed_token)
                except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_rp_c:
                    rb_cancel_exc = exc_rp_c
                except Exception as exc_rp:
                    self._warn_safe("rollback release_cag_live_pause failed (%s)", type(exc_rp).__name__)
                if r_delivered:
                    try:
                        self._sync_streamer_context_isolated(
                            r_msgs,
                            r_tools,
                            task_txt=r_task,
                            turn_seq=r_ts,
                            active_code=r_code,
                            cancel_and_clear=True,
                        )
                    except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_sc:
                        if rb_cancel_exc is None:
                            rb_cancel_exc = exc_sc
                    try:
                        self._sync_preparer_context_isolated(
                            r_msgs,
                            r_tools,
                            task_txt=r_task,
                            turn_seq=r_ts,
                            active_code=r_code,
                            invalidate_first=True,
                        )
                    except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_pc:
                        if rb_cancel_exc is None:
                            rb_cancel_exc = exc_pc
                else:
                    if self._streamer is not None:
                        self._streamer_context_unsynced = True
                        try:
                            self._streamer.cancel_draining()
                        except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_sc1:
                            if rb_cancel_exc is None:
                                rb_cancel_exc = exc_sc1
                        except Exception:
                            pass
                        try:
                            self._streamer.clear_pool()
                        except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_sc2:
                            if rb_cancel_exc is None:
                                rb_cancel_exc = exc_sc2
                        except Exception:
                            pass
                    if self._contingency_preparer is not None:
                        self._preparer_context_unsynced = True
                        if hasattr(self._contingency_preparer, "invalidate_wave"):
                            try:
                                self._contingency_preparer.invalidate_wave()
                            except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc_pc1:
                                if rb_cancel_exc is None:
                                    rb_cancel_exc = exc_pc1
                            except Exception:
                                pass
                if rb_cancel_exc is not None:
                    raise rb_cancel_exc

    def _try_consume_cag(
        self,
        messages: list[dict],
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
    ) -> Tuple[Optional[Reply], str, str, List[_ClassifiedReply]]:
        """Clock-2 CAG zero-wait / pre-selected / in-flight-join visual selection (4-tuple compatibility wrapper).
        CAG safety guard: Drops uncommitted Depth-2 state on direct wrapper hits since caller does not invoke `on_cag_turn_committed`."""
        reply, code, source, hs_list, _cand, _ws = self._try_consume_cag_with_meta(
            messages, deadline, stop=stop, _drop_d2_on_hit=True
        )
        return reply, code, source, hs_list

    def _try_consume_cag_with_meta(
        self,
        messages: list[dict],
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
        *,
        _accounting_out: Optional[List[Callable[[], None]]] = None,
        _log_out: Optional[List[Dict[str, Any]]] = None,
        _drop_d2_on_hit: bool = False,
        _d2_dropped_ok_out: Optional[List[bool]] = None,
        _sel_turn_seq_out: Optional[List[int]] = None,
        _sel_hard_epoch_out: Optional[List[int]] = None,
        _sel_committed_seq_out: Optional[List[int]] = None,
        _expected_base_turn_seq: Optional[int] = None,
        _expected_base_turn_epoch: Optional[int] = None,
    ) -> Tuple[Optional[Reply], str, str, List[_ClassifiedReply], Any, float]:
        """Clock-2 CAG zero-wait / pre-selected / in-flight-join visual selection returning local `(reply, code, source, hs, cand, wall_saved_s)`."""
        cag = self._cag_engine
        # CAG safety guard: Use caller's entry `(turn_seq, turn_epoch)` when provided so a stalled ask
        # can NEVER rebase onto a newer committed turn OR invalidate a newly committed turn sharing the same sequence!
        if _expected_base_turn_seq is not None and _expected_base_turn_epoch is not None:
            base_turn_seq_cag = int(_expected_base_turn_seq)
            base_turn_epoch_cag: Optional[int] = int(_expected_base_turn_epoch)
        elif _expected_base_turn_seq is not None:
            base_turn_seq_cag = int(_expected_base_turn_seq)
            base_turn_epoch_cag = None
        else:
            with self._conv_lock:
                base_turn_seq_cag = self._turn_seq
                base_turn_epoch_cag = self._turn_epoch
        d2_handled = False
        d2_drop_confirmed = False
        d2_drop_reason = "parent_not_committed"
        try:
            sched = self._get_cag_scheduler(cag)
            if cag is None or not getattr(cag, "enabled", False) or sched is None:
                d2_handled = True
                return None, "", "", [], None, 0.0
            if self._native_rtc_turns < 1:
                return None, "", "", [], None, 0.0
            # CAG safety guard: Verify `_committed_context_delivered`, `_provisional_turn_token`,
            # `_turn_seq`, AND `_turn_epoch` under `_acquire_cag_commit_lock` BEFORE consuming `mid_preempt` or
            # admitting/promoting ANY speculative CAG action!
            mid_preempted = False
            with self._acquire_cag_commit_lock():
                with self._conv_lock:
                    ctx_undelivered = not self._committed_context_delivered
                    turn_mismatch_cag = (
                        self._provisional_turn_token is not None
                        or self._turn_seq != base_turn_seq_cag
                        or (base_turn_epoch_cag is not None and self._turn_epoch != base_turn_epoch_cag)
                    )
                if ctx_undelivered or turn_mismatch_cag:
                    if ctx_undelivered and (not turn_mismatch_cag) and hasattr(cag, "drop_depth2"):
                        try:
                            cag.drop_depth2("cag_commit_aborted")
                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                            raise
                        except Exception:
                            pass
                    d2_handled = True
                    return None, "", "", [], None, 0.0
                if hasattr(cag, "consume_mid_preempt_flag"):
                    mid_preempted, _mp_reason = cag.consume_mid_preempt_flag()
            # Hard-invalidate on real Python exceptions; soft-invalidate zero-motion perception stdout (still returning None so live S2 consumes fresh 3D coords)!
            trailing_status = self._classify_trailing_tool_status(
                messages,
                allow_partial_move=True,
                allow_mid_preempt=mid_preempted,
                preserve_trailing_look=self._cag_preserve_trailing_look,
            )
            if trailing_status == "error":
                d2_drop_reason = "parent_trailing_error"
                # CAG safety guard: Guard `cancel_pre_arrival_s1`, Depth-2 drop, AND invalidation by `(turn_seq, turn_epoch)`!
                with self._acquire_cag_commit_lock():
                    with self._conv_lock:
                        still_cur_err = (self._turn_seq == base_turn_seq_cag) and (
                            base_turn_epoch_cag is None or self._turn_epoch == base_turn_epoch_cag
                        )
                    if still_cur_err:
                        if hasattr(cag, "cancel_pre_arrival_s1"):
                            try:
                                cag.cancel_pre_arrival_s1("cancel_exception")
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                raise
                            except Exception as exc:
                                self._warn_safe("cancel_pre_arrival_s1(error) failed (%s)", type(exc).__name__)
                        if hasattr(cag, "drop_depth2"):
                            try:
                                cag.drop_depth2("parent_trailing_error")
                                d2_handled = True
                                d2_drop_confirmed = True
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                raise
                            except Exception as exc_d:
                                self._warn_safe("drop_depth2(trailing_error) failed (%s)", type(exc_d).__name__)
                        sched_err = self._get_cag_scheduler(cag)
                        if sched_err is not None and sched_err is sched:
                            sched_err.invalidate_hard("trailing_error_or_perception")
                        cag.consumer.reset_consec()
                    else:
                        d2_handled = True
                return None, "", "", [], None, 0.0
            if trailing_status == "perception":
                d2_drop_reason = "parent_trailing_perception"
                # CAG safety guard: Guard `cancel_pre_arrival_s1`, Depth-2 drop, AND invalidation by `(turn_seq, turn_epoch)`!
                with self._acquire_cag_commit_lock():
                    with self._conv_lock:
                        still_cur_perc = (self._turn_seq == base_turn_seq_cag) and (
                            base_turn_epoch_cag is None or self._turn_epoch == base_turn_epoch_cag
                        )
                    if still_cur_perc:
                        if hasattr(cag, "cancel_pre_arrival_s1"):
                            try:
                                cag.cancel_pre_arrival_s1("cancel_non_motion")
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                raise
                            except Exception as exc:
                                self._warn_safe("cancel_pre_arrival_s1(perception) failed (%s)", type(exc).__name__)
                        if hasattr(cag, "drop_depth2"):
                            try:
                                cag.drop_depth2("parent_trailing_perception")
                                d2_handled = True
                                d2_drop_confirmed = True
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                raise
                            except Exception as exc_d:
                                self._warn_safe("drop_depth2(trailing_perception) failed (%s)", type(exc_d).__name__)
                        sched_perc = self._get_cag_scheduler(cag)
                        if sched_perc is not None and sched_perc is sched:
                            if hasattr(sched_perc, "invalidate_perception_soft"):
                                sched_perc.invalidate_perception_soft("trailing_perception_stdout")
                            else:
                                sched_perc.invalidate_hard("trailing_error_or_perception")
                        cag.consumer.reset_consec()
                    else:
                        d2_handled = True
                return None, "", "", [], None, 0.0

            post_state = self._collect_post_state_info(messages)
            history_env = _extract_history_bindings(messages)
            sched_cur = self._get_cag_scheduler(cag)
            if (
                self._cag_engine is not cag
                or not getattr(cag, "enabled", False)
                or sched_cur is None
                or sched_cur is not sched
            ):
                d2_drop_reason = "parent_epoch_or_turn"
                return None, "", "", [], None, 0.0
            snap = sched_cur.latest_snapshot()
            if snap is None or bool(getattr(sched_cur, "_context_invalidated", False)):
                d2_drop_reason = "parent_epoch_or_turn"
                return None, "", "", [], None, 0.0
            _raw_snap_he = getattr(snap, "hard_epoch", None)
            sel_snap_he: Optional[int] = _raw_snap_he if (type(_raw_snap_he) is int and _raw_snap_he >= 0) else None
            _raw_snap_ts = getattr(snap, "turn_seq", None)
            sel_snap_ts: Optional[int] = _raw_snap_ts if (type(_raw_snap_ts) is int and _raw_snap_ts >= 0) else None
            _raw_snap_cseq = getattr(snap, "committed_seq", None)
            sel_snap_cseq: Optional[int] = _raw_snap_cseq if (type(_raw_snap_cseq) is int and _raw_snap_cseq >= 0) else None
            # CAG safety guard: Validate ALL THREE ownership fields (`turn_seq`, `hard_epoch`,
            # `committed_seq`) with nonnegative exact `int` bounds for real schedulers (and `turn_seq`/`hard_epoch`
            # when explicitly present on mock snapshots), failing closed to live inference on invalid metadata!
            _is_real_cag_sched = hasattr(sched_cur, "_state_lock") and hasattr(sched_cur, "_live_snap")
            if _is_real_cag_sched:
                if sel_snap_ts is None or sel_snap_he is None or sel_snap_cseq is None:
                    d2_drop_reason = "parent_epoch_or_turn"
                    return None, "", "", [], None, 0.0
            elif hasattr(snap, "turn_seq") and (sel_snap_ts is None or sel_snap_he is None):
                d2_drop_reason = "parent_epoch_or_turn"
                return None, "", "", [], None, 0.0
            if _expected_base_turn_seq is not None and sel_snap_ts is not None and sel_snap_ts != base_turn_seq_cag:
                d2_drop_reason = "parent_epoch_or_turn"
                return None, "", "", [], None, 0.0
            # CAG safety guard: Snapshot `_cag_s2_latencies` once before median computation (zero concurrent IndexError!)
            _cag_lats = list(self._cag_s2_latencies)
            est_s2 = (
                sorted(_cag_lats)[len(_cag_lats) // 2]
                if _cag_lats
                else 5.0
            )
            sel_next_turn_seq = base_turn_seq_cag + 1
            sel_kwargs: Dict[str, Any] = {
                "turn_seq": sel_next_turn_seq,
                "active_code": snap.active_code,
                "active_actions": snap.active_actions,
                "post_state_info": post_state,
                "history_env": history_env,
                "estimated_live_s2_s": est_s2,
                "deadline": deadline,
                "stop": stop,
            }
            _accepts_prefer_rec = False
            _accepts_tool_ok = False
            try:
                import inspect as _inspect

                _sel_sig = _inspect.signature(cag.consumer.select_or_join)
                _has_varkw = any(
                    p.kind == _inspect.Parameter.VAR_KEYWORD for p in _sel_sig.parameters.values()
                )
                _accepts_prefer_rec = ("prefer_recovery" in _sel_sig.parameters) or _has_varkw
                _accepts_tool_ok = ("tool_completion_ok" in _sel_sig.parameters) or _has_varkw
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception:
                _accepts_prefer_rec = False
                _accepts_tool_ok = False
                # G-guard: If signature inspection fails, fail closed by cancelling any pending Pre-Arrival S1 / Depth-2
                # and skipping CAG consumption cleanly so execution falls back to Live BoK!
                d2_drop_reason = "parent_epoch_or_turn"
                with self._acquire_cag_commit_lock():
                    with self._conv_lock:
                        still_cur_sig = (self._turn_seq == base_turn_seq_cag) and (
                            base_turn_epoch_cag is None or self._turn_epoch == base_turn_epoch_cag
                        )
                    if still_cur_sig and hasattr(cag, "cancel_pre_arrival_s1"):
                        try:
                            cag.cancel_pre_arrival_s1("cancel_other")
                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                            raise
                        except Exception as exc_c:
                            self._warn_safe("cancel_pre_arrival_s1(sig_err) failed (%s)", type(exc_c).__name__)
                    elif not still_cur_sig:
                        d2_handled = True
                return None, "", "", [], None, 0.0
            if _accepts_prefer_rec:
                sel_kwargs["prefer_recovery"] = mid_preempted
            if _accepts_tool_ok:
                # G-guard: Fail closed (`tool_completion_ok = False`) on any inspection/parsing error!
                try:
                    _host_ok = bool(
                        getattr(snap, "motion_seq", 0) > 0
                        and getattr(snap, "last_motion_outcome_seq", 0) == getattr(snap, "motion_seq", 0)
                        and getattr(snap, "is_in_motion", True) is False
                        and getattr(snap, "last_motion_reached", None) is True
                        and getattr(snap, "last_motion_blocked", None) is False
                    )
                    sel_kwargs["tool_completion_ok"] = bool(
                        self._has_positive_post_motion_tool_completion(
                            messages,
                            allow_host_verified_neutral_only=_host_ok,
                        )
                    )
                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                    raise
                except Exception as exc:
                    self._warn_safe("tool_completion_ok check failed (%s); failing closed", type(exc).__name__)
                    sel_kwargs["tool_completion_ok"] = False

            if hasattr(cag, "promote_depth2_if_clean"):
                # CAG safety guard: Serialize promotion & verify turn ownership (`self._turn_seq == base_turn_seq_cag`
                # and `snap.turn_seq == base_turn_seq_cag`) so a superseded ask can NEVER promote a newer turn's wave!
                with self._acquire_cag_commit_lock():
                    with self._conv_lock:
                        turn_still_owned_prom = (self._turn_seq == base_turn_seq_cag) and (
                            base_turn_epoch_cag is None or self._turn_epoch == base_turn_epoch_cag
                        )
                        last_cag_rid = self._last_executed_cag_req_id
                        last_cag_ts = self._last_executed_cag_turn_seq
                        last_cag_he = self._last_executed_cag_hard_epoch
                    if not turn_still_owned_prom:
                        d2_handled = True
                        return None, "", "", [], None, 0.0
                    if sel_snap_ts is not None and sel_snap_ts == base_turn_seq_cag:
                        try:
                            prom_kw: Dict[str, Any] = {
                                "live_snap": snap,
                                "active_code": snap.active_code,
                                "active_actions": snap.active_actions,
                                "post_state_info": post_state,
                                "tool_completion_ok": sel_kwargs.get("tool_completion_ok", False),
                                "prefer_recovery": mid_preempted,
                            }
                            if _callable_accepts_kwarg(cag.promote_depth2_if_clean, "executed_parent_req_id") is not False:
                                if (
                                    last_cag_rid is not None
                                    and last_cag_ts == sel_snap_ts
                                    and sel_snap_he is not None
                                    and last_cag_he == sel_snap_he
                                ):
                                    prom_kw["executed_parent_req_id"] = last_cag_rid
                                else:
                                    prom_kw["executed_parent_req_id"] = ""
                            if _callable_accepts_kwarg(cag.promote_depth2_if_clean, "deadline") is not False:
                                prom_kw["deadline"] = deadline
                            if _callable_accepts_kwarg(cag.promote_depth2_if_clean, "stop") is not False:
                                prom_kw["stop"] = stop
                            cag.promote_depth2_if_clean(**prom_kw)
                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                            raise
                        except Exception as exc:
                            self._warn_safe("promote_depth2_if_clean failed (%s)", type(exc).__name__)
                            prom_drop_ok = False
                            if hasattr(cag, "drop_depth2"):
                                try:
                                    cag.drop_depth2("parent_epoch_or_turn")
                                    prom_drop_ok = True
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc_d:
                                    self._warn_safe("drop_depth2(promote_err) failed (%s)", type(exc_d).__name__)
                            # CAG safety guard: Fail closed if promotion cleanup failed so no partially promoted
                            # candidate can ever be selected by `select_or_join`!
                            if not prom_drop_ok:
                                self._invalidate_scheduler_if_owned(
                                    sched_cur,
                                    "d2_promote_cleanup_failed",
                                    expected_hard_epoch=sel_snap_he,
                                    expected_turn_seq=sel_snap_ts,
                                    expected_committed_seq=sel_snap_cseq,
                                )
                                d2_drop_reason = "parent_exception"
                                return None, "", "", [], None, 0.0
            res = cag.consumer.select_or_join(**sel_kwargs)
            if res.hit and res.chosen is not None:
                ch = res.chosen
                # Stage fallible conversions & log event BEFORE mutating turn counters (CAG safety guard)!
                ch_ws = float(getattr(res, "wall_saved_s", 0.0) or 0.0)
                ch_kind = str(getattr(ch, "kind", "action") or "action")
                p_tok_i = int(getattr(ch, "prompt_tokens", 0) or 0)
                c_tok_i = int(getattr(ch, "completion_tokens", 0) or 0)
                s1_ms_f = float(getattr(res, "s1_latency_ms", 0.0) or 0.0)
                wait_join_f = float(getattr(res, "wait_join_s", 0.0) or 0.0)
                conf_f = float(getattr(res, "conf", 0.0) or 0.0)
                margin_f = float(getattr(res, "margin", 0.0) or 0.0)
                log_ev = {
                    "kind": "request",
                    "attempt": 1,
                    "status": 200,
                    "seconds": round((s1_ms_f / 1000.0) + wait_join_f, 4),
                    "usage": ch.reply.usage or {},
                    "native_rtc": True,
                    "cag_hit": True,
                    "cag_kind": ch_kind,
                    "cag_decision": res.decision,
                    "cag_source": res.source,
                    "cag_req_id": ch.req_id,
                    "cag_branch_type": ch.branch_type,
                    "cag_conf": round(conf_f, 4),
                    "cag_margin": round(margin_f, 4),
                    "cag_s1_ms": round(s1_ms_f, 2),
                    "cag_wait_join_s": round(wait_join_f, 3),
                    "cag_saved_s": round(ch_ws, 3),
                }

                def _apply_cag_turn_counters() -> None:
                    self._native_rtc_turns += 1
                    if ch_kind == "perception":
                        self._perception_turns += 1
                        self._consec_perception_turns += 1
                        self._consec_perc_max = max(self._consec_perc_max, self._consec_perception_turns)
                    else:
                        self._action_turns += 1
                        self._consec_perception_turns = 0
                    self._sync_cag_perc_streak_pause()
                    self._overlap_saved_s += ch_ws
                    self._total_prompt_tokens += p_tok_i
                    self._total_completion_tokens += c_tok_i

                if _accounting_out is not None:
                    _accounting_out.append(_apply_cag_turn_counters)
                    if _log_out is not None:
                        _log_out.append(log_ev)
                    if _sel_turn_seq_out is not None:
                        _sel_turn_seq_out.append(sel_next_turn_seq)
                    if _sel_hard_epoch_out is not None and sel_snap_he is not None:
                        _sel_hard_epoch_out.append(sel_snap_he)
                    if _sel_committed_seq_out is not None and sel_snap_cseq is not None:
                        _sel_committed_seq_out.append(sel_snap_cseq)
                else:
                    _apply_cag_turn_counters()
                    try:
                        self.log(log_ev)
                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                        raise
                    except Exception as exc_log:
                        self._warn_safe("cag hit log failed (%s)", type(exc_log).__name__)
                if not _drop_d2_on_hit:
                    d2_handled = True
                return ch.reply, ch.code, res.source, [], ch, ch_ws

            # Normal CAG miss: drop Depth-2 immediately (serialized & `(turn_seq, turn_epoch)`-guarded!) BEFORE fallback paths!
            if self._drop_depth2_if_turn_current(
                "parent_not_committed",
                expected_turn_seq=base_turn_seq_cag,
                expected_turn_epoch=base_turn_epoch_cag,
                cag_override=cag,
            ):
                d2_handled = True
                d2_drop_confirmed = True
            # CAG safety guard: Re-verify scheduler attachment & full live `(hard_epoch, turn_seq, committed_seq)`
            # BEFORE reusing miss candidates as live BoK head-start actions!
            hs_list: List[_ClassifiedReply] = []
            sched_post = self._get_cag_scheduler(cag)
            snap_post_miss = (
                sched_post.latest_snapshot()
                if (
                    self._cag_engine is cag
                    and getattr(cag, "enabled", False)
                    and sched_post is not None
                    and sched_post is sched_cur
                )
                else None
            )
            _spm_he = getattr(snap_post_miss, "hard_epoch", None) if snap_post_miss is not None else None
            _spm_ts = getattr(snap_post_miss, "turn_seq", None) if snap_post_miss is not None else None
            _spm_cs = getattr(snap_post_miss, "committed_seq", None) if snap_post_miss is not None else None
            miss_he_ok = (
                snap_post_miss is not None
                and sched_post is sched_cur
                and (not bool(getattr(sched_post, "_context_invalidated", False)))
                and self._valid_ownership_int(sel_snap_he)
                and self._valid_ownership_int(sel_snap_ts)
                and sel_snap_ts == base_turn_seq_cag
                and self._valid_ownership_int(sel_snap_cseq)
                and self._valid_ownership_int(_spm_he)
                and _spm_he == sel_snap_he
                and self._valid_ownership_int(_spm_ts)
                and _spm_ts == sel_snap_ts
                and self._valid_ownership_int(_spm_cs)
                and _spm_cs == sel_snap_cseq
            )
            if miss_he_ok:
                for idx, cand in enumerate(res.reusable_candidates or []):
                    # CAG: Defense-in-depth — NEVER promote an unverified/rejected VRV release
                    # candidate into Live Action BoK `head_start_actions`!
                    if bool(getattr(cand, "requires_visual_release_verify", False)):
                        continue
                    cand_he_m = getattr(cand, "hard_epoch", None)
                    if type(cand_he_m) is not int or cand_he_m != sel_snap_he:
                        continue
                    # CAG safety guard: Verify candidate turn provenance against current snapshot before stamping
                    # `(cag_hard_epoch, cag_turn_seq, cag_committed_seq)` so earlier-turn stale candidates can NEVER pass!
                    cand_ts_m = getattr(cand, "turn_seq", None)
                    if type(cand_ts_m) is not int or cand_ts_m <= 0:
                        continue
                    if hasattr(cag, "_cand_turn_provenance_ok"):
                        if not cag._cand_turn_provenance_ok(cand, sel_snap_ts + 1):
                            continue
                    elif cand_ts_m not in (sel_snap_ts, sel_snap_ts + 1):
                        continue
                    cls_c = classify_reply(
                        cand.reply,
                        racer_idx=-(idx + 1),
                        endpoint_url=cand.endpoint,
                        history_env=history_env,
                        arrived_at=cand.done_ts,
                    )
                    if cls_c.kind == "action":
                        cls_c.event["cag_hard_epoch"] = sel_snap_he
                        cls_c.event["cag_turn_seq"] = sel_snap_ts
                        cls_c.event["cag_committed_seq"] = sel_snap_cseq
                        hs_list.append(cls_c)
            return None, "", "", hs_list, None, 0.0
        except BaseException:
            d2_drop_reason = "parent_exception"
            raise
        finally:
            if (not d2_handled) and cag is not None and hasattr(cag, "drop_depth2"):
                if self._drop_depth2_if_turn_current(
                    d2_drop_reason,
                    expected_turn_seq=base_turn_seq_cag,
                    expected_turn_epoch=base_turn_epoch_cag,
                    cag_override=cag,
                ):
                    d2_drop_confirmed = True
            if _d2_dropped_ok_out is not None and d2_drop_confirmed:
                _d2_dropped_ok_out.append(True)

    def _sync_cag_after_live_turn(
        self,
        last_msgs_snap: Tuple[Dict[str, Any], ...],
        last_tools_snap: Tuple[Dict[str, Any], ...],
        *,
        task_txt: str,
        cls_reply: _ClassifiedReply,
        el_s: float,
        turn_seq: Optional[int] = None,
        expected_turn_epoch: Optional[int] = None,
        expected_hard_epoch: Optional[int] = None,
        expected_turn_seq: Optional[int] = None,
        expected_committed_seq: Optional[int] = None,
        source: Optional[str] = None,
        record_latency: bool = True,
        _commit_locked: bool = False,
        _post_commit_out: Optional[List[Callable[[], None]]] = None,
    ) -> Optional[Tuple[Optional[int], Optional[int], Optional[int]]]:
        cag = self._cag_engine
        sched = self._get_cag_scheduler(cag)
        if cag is None or not getattr(cag, "enabled", False) or sched is None:
            # CAG safety guard: Never silently return when a reused CAG head-start candidate requires epoch verification!
            if expected_hard_epoch is not None:
                raise GatewayError("reused CAG candidate invalidated after engine disabled", "superseded")
            return None
        from robodive_v3.contingency import _extract_code_summary, extract_structured_actions

        # CAG safety guard: Serialize live-turn sync under
        # `_acquire_cag_commit_lock`, verify `(turn_seq, expected_turn_epoch)` token, fail closed on missing atomic
        # hard_epoch CAS or failed `drop_depth2`, keep timeline logging non-fatal, re-verify post-callback
        # epoch/turn/committed_seq for reused CAG actions, and invalidate scheduler on any unexpected commit failure!
        lock_cm = contextlib.nullcontext() if _commit_locked else self._acquire_cag_commit_lock()
        with lock_cm:
            try:
                self._retry_pending_cag_resume_locked()
            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                raise
            except Exception as exc_rr:
                self._warn_safe("claim retry_pending_cag_resume failed (%s)", type(exc_rr).__name__)
            with self._conv_lock:
                cur_ts_sync = self._turn_seq
                cur_ep_sync = self._turn_epoch
            eff_ts_sync = cur_ts_sync if turn_seq is None else int(turn_seq)
            if (turn_seq is not None and eff_ts_sync != cur_ts_sync) or (
                expected_turn_epoch is not None and cur_ep_sync != expected_turn_epoch
            ):
                raise GatewayError("stale live turn superseded by newer commit", "superseded")
            sched_cur = self._get_cag_scheduler(cag)
            if (
                self._cag_engine is not cag
                or not getattr(cag, "enabled", False)
                or sched_cur is None
                or sched_cur is not sched
            ):
                if expected_hard_epoch is not None:
                    raise GatewayError("reused CAG candidate invalidated after scheduler detached", "superseded")
                return None
            _snap_sync = sched_cur.latest_snapshot()
            # CAG safety guard: Require BOTH `_state_lock` AND `_live_snap` for atomic scheduler verification/finalization!
            is_real_live_sched = bool(
                hasattr(sched_cur, "_state_lock") and hasattr(sched_cur, "_live_snap")
            )
            if expected_hard_epoch is not None:
                _ss_he = getattr(_snap_sync, "hard_epoch", None) if _snap_sync is not None else None
                _ss_ts = getattr(_snap_sync, "turn_seq", None) if _snap_sync is not None else None
                _ss_cs = getattr(_snap_sync, "committed_seq", None) if _snap_sync is not None else None
                if (
                    (not self._valid_ownership_int(expected_hard_epoch))
                    or (expected_turn_seq is not None and not self._valid_ownership_int(expected_turn_seq))
                    or (expected_committed_seq is not None and not self._valid_ownership_int(expected_committed_seq))
                    or _snap_sync is None
                    or bool(getattr(sched_cur, "_closed", False))
                    or bool(getattr(sched_cur, "_context_invalidated", False))
                    or (not self._valid_ownership_int(_ss_he))
                    or _ss_he != expected_hard_epoch
                    or (expected_turn_seq is not None and ((not self._valid_ownership_int(_ss_ts)) or _ss_ts != expected_turn_seq))
                    or (
                        expected_committed_seq is not None
                        and ((not self._valid_ownership_int(_ss_cs)) or _ss_cs != expected_committed_seq)
                    )
                ):
                    raise GatewayError("stale reused CAG candidate invalidated before live commit", "superseded")
                if (
                    (not is_real_live_sched)
                    or _callable_accepts_kwarg(sched_cur.update_conversation_context, "expected_hard_epoch") is not True
                    or (
                        expected_turn_seq is not None
                        and _callable_accepts_kwarg(sched_cur.update_conversation_context, "expected_turn_seq")
                        is not True
                    )
                    or (
                        expected_committed_seq is not None
                        and _callable_accepts_kwarg(
                            sched_cur.update_conversation_context, "expected_committed_seq"
                        )
                        is not True
                    )
                ):
                    raise GatewayError("scheduler lacks atomic CAS for reused CAG candidate", "superseded")
            code = str(cls_reply.code or "")
            src_lbl = (
                str(source)
                if (source is not None and str(source).strip())
                else ("live_s2_bok" if cls_reply.kind == "action" else f"live_s2_{cls_reply.kind}")
            )
            _skip_abort_inv_live = False
            # CAG safety guard: Populate `verified_live_owned` ONLY after validating all 3 ownership fields via
            # `_valid_ownership_int` AND verifying `owned_ts_live == eff_ts_sync` (and `expected_hard_epoch` match),
            # regardless of CAG feature activation, so abort invalidation NEVER touches a foreign turn's snapshot!
            owned_he_live: Optional[int] = None
            owned_ts_live: Optional[int] = None
            owned_cseq_live: Optional[int] = None
            verified_live_owned: Optional[Tuple[int, int, int]] = None
            try:
                if hasattr(cag, "drop_depth2"):
                    try:
                        cag.drop_depth2("parent_not_committed")
                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                        raise
                    except Exception as exc_d2s:
                        self._warn_safe("drop_depth2(live_sync) failed (%s)", type(exc_d2s).__name__)
                        raise GatewayError("Depth-2 cleanup failed during live commit", "superseded") from exc_d2s
                ucc_live_kw: Dict[str, Any] = {
                    "task_description": task_txt,
                    "turn_seq": eff_ts_sync,
                    "active_code": code,
                    "active_summary": _extract_code_summary(code) if code else "",
                    "active_actions": extract_structured_actions(code) if code else (),
                    "committed": True,
                }
                if expected_hard_epoch is not None:
                    ucc_live_kw["expected_hard_epoch"] = int(expected_hard_epoch)
                if expected_turn_seq is not None:
                    ucc_live_kw["expected_turn_seq"] = int(expected_turn_seq)
                if expected_committed_seq is not None:
                    ucc_live_kw["expected_committed_seq"] = int(expected_committed_seq)
                if (
                    self._cag_engine is not cag
                    or not getattr(cag, "enabled", False)
                    or self._get_cag_scheduler(cag) is not sched_cur
                ):
                    raise GatewayError("CAG scheduler detached during live commit", "superseded")
                snap_live_out = sched_cur.update_conversation_context(
                    last_msgs_snap,
                    last_tools_snap,
                    **ucc_live_kw,
                )
                if expected_hard_epoch is not None and snap_live_out is None:
                    # CAG safety guard: Scheduler already holds newer authoritative state; do NOT destroy it with `invalidate_hard`!
                    _skip_abort_inv_live = True
                    raise GatewayError("stale reused CAG candidate invalidated during live commit", "superseded")
                if snap_live_out is not None:
                    _oh = getattr(snap_live_out, "hard_epoch", None)
                    _ot = getattr(snap_live_out, "turn_seq", None)
                    _oc = getattr(snap_live_out, "committed_seq", None)
                    owned_he_live = _oh if self._valid_ownership_int(_oh) else owned_he_live
                    owned_ts_live = _ot if self._valid_ownership_int(_ot) else owned_ts_live
                    owned_cseq_live = _oc if self._valid_ownership_int(_oc) else owned_cseq_live
                if (
                    self._valid_ownership_int(owned_he_live)
                    and self._valid_ownership_int(owned_ts_live)
                    and self._valid_ownership_int(owned_cseq_live)
                    and owned_ts_live == eff_ts_sync
                    and (expected_hard_epoch is None or owned_he_live == expected_hard_epoch)
                ):
                    verified_live_owned = (owned_he_live, owned_ts_live, owned_cseq_live)
                _cag_cfg_s = getattr(cag, "config", None)
                cag_w86_sync = bool(
                    getattr(_cag_cfg_s, "depth2_chain_enabled", False)
                    or getattr(_cag_cfg_s, "allow_planned_release_handoff", False)
                )
                if (expected_hard_epoch is not None or cag_w86_sync) and verified_live_owned is None:
                    _skip_abort_inv_live = True
                    raise GatewayError("missing CAG ownership metadata after live context update", "superseded")
                cag.consumer.reset_consec()
                nc_kw: Dict[str, Any] = {"turn_seq": eff_ts_sync, "source": src_lbl}
                _eff_snap_nc = snap_live_out if snap_live_out is not None else _snap_sync
                if _eff_snap_nc is not None and _callable_accepts_kwarg(cag.note_cell_committed, "expected_hard_epoch") is True:
                    _sync_he = getattr(_eff_snap_nc, "hard_epoch", None)
                    if self._valid_ownership_int(_sync_he):
                        nc_kw["expected_hard_epoch"] = _sync_he
                if _eff_snap_nc is not None and _callable_accepts_kwarg(cag.note_cell_committed, "expected_committed_seq") is True:
                    _sync_cseq = getattr(_eff_snap_nc, "committed_seq", None)
                    if self._valid_ownership_int(_sync_cseq):
                        nc_kw["expected_committed_seq"] = _sync_cseq
                cell_idx = cag.note_cell_committed(**nc_kw)
                _tel_mseq = int(getattr(_eff_snap_nc, "motion_seq", 0) or 0)
                _tel_el_s = float(el_s)
                _tel_t_now = time.monotonic()

                def _emit_live_cag_telemetry() -> None:
                    if record_latency:
                        self._cag_s2_latencies.append(_tel_el_s)
                        if len(self._cag_s2_latencies) > 20:
                            self._cag_s2_latencies = self._cag_s2_latencies[-20:]
                    try:
                        cag.timeline.log_s0(
                            event="cell",
                            cell_idx=cell_idx,
                            turn_seq=eff_ts_sync,
                            motion_seq=_tel_mseq,
                            op="cell",
                            t_start=(max(cag.timeline.ep_t0, _tel_t_now - _tel_el_s) if record_latency else _tel_t_now),
                            t_end=_tel_t_now,
                            steps=0,
                            source=src_lbl,
                        )
                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                        raise
                    except Exception as exc_tl:
                        self._warn_safe("live post-commit timeline failed (%s)", type(exc_tl).__name__)

                sched_still_attached = (
                    self._cag_engine is cag
                    and getattr(cag, "enabled", False)
                    and self._get_cag_scheduler(cag) is sched_cur
                )
                if sched_still_attached and (self._native_rtc_turns >= 1 or eff_ts_sync >= 1):
                    sched_cur.arm()
                # CAG safety guard: Re-verify scheduler attachment & epoch/turn/committed_seq
                # AFTER post-commit callbacks AND return `verified_live_owned` exclusively (never unverified ownership!).
                out_cseq_l = getattr(snap_live_out, "committed_seq", None)
                sched_post_attached = (
                    self._cag_engine is cag
                    and getattr(cag, "enabled", False)
                    and self._get_cag_scheduler(cag) is sched_cur
                )
                if expected_hard_epoch is not None:
                    if not sched_post_attached:
                        raise GatewayError("CAG scheduler detached during post-commit callbacks", "superseded")
                    post_snap_l = sched_cur.latest_snapshot()
                    _pl_he = getattr(post_snap_l, "hard_epoch", None) if post_snap_l is not None else None
                    _pl_ts = getattr(post_snap_l, "turn_seq", None) if post_snap_l is not None else None
                    _pl_cs = getattr(post_snap_l, "committed_seq", None) if post_snap_l is not None else None
                    # CAG Turn-1/non-action live-commit fix: `update_conversation_context` legitimately sets
                    # `_context_invalidated=True` (without bumping `hard_epoch`) on non-action cells when dual-speed
                    # cross-turn survival is OFF; verify `post_snap_l.active_code == code` so any `invalidate_hard`
                    # (which bumps `hard_epoch` AND clears `active_code=""`) still fails closed!
                    _deep_surv_l = bool(
                        getattr(_cag_cfg_s, "dual_speed_enabled", False)
                        and int(getattr(_cag_cfg_s, "deep_max_turn_age", 0) or 0) > 0
                    )
                    _allow_non_action_ctx_pause_l = (not _deep_surv_l) and self._cag_is_non_action_code(code)
                    _ctx_inv_unexpected_l = bool(getattr(sched_cur, "_context_invalidated", False)) and (
                        (not _allow_non_action_ctx_pause_l)
                        or str(getattr(post_snap_l, "active_code", "") or "") != code
                    )
                    if (
                        post_snap_l is None
                        or bool(getattr(sched_cur, "_closed", False))
                        or _ctx_inv_unexpected_l
                        or (not self._valid_ownership_int(_pl_he))
                        or _pl_he != expected_hard_epoch
                        or (not self._valid_ownership_int(_pl_ts))
                        or _pl_ts != eff_ts_sync
                        or (not self._valid_ownership_int(out_cseq_l))
                        or (not self._valid_ownership_int(_pl_cs))
                        or _pl_cs != out_cseq_l
                    ):
                        _skip_abort_inv_live = True
                        raise GatewayError("stale reused CAG candidate invalidated during post-commit callbacks", "superseded")
                elif cag_w86_sync and (not sched_post_attached):
                    raise GatewayError("CAG scheduler detached during post-commit callbacks", "superseded")
                # CAG safety guard: Stage latency & timeline emission until atomic finalization succeeds!
                if _post_commit_out is not None:
                    _post_commit_out.append(_emit_live_cag_telemetry)
                else:
                    _emit_live_cag_telemetry()
                return verified_live_owned
            except BaseException:
                if (not _skip_abort_inv_live) and verified_live_owned is not None:
                    self._invalidate_scheduler_if_owned(
                        sched_cur,
                        "live_commit_aborted",
                        expected_hard_epoch=verified_live_owned[0],
                        expected_turn_seq=verified_live_owned[1],
                        expected_committed_seq=verified_live_owned[2],
                    )
                raise

    @staticmethod
    def _valid_ownership_int(v: Any) -> bool:
        """CAG safety guard: Exact nonnegative `int` check (rejecting `bool`, `float`, `str`, `None`, and `< 0`)."""
        return type(v) is int and v >= 0

    @staticmethod
    def _cag_is_non_action_code(active_code: Optional[str]) -> bool:
        """True iff `active_code` matches `CAGEngine.update_conversation_context`'s `is_non_action_cell`
        predicate (non-empty non-action code such as `robot.look`, `robot.find(...)`, `robot.finish`, which
        legitimately sets/preserves `sched._context_invalidated=True` without bumping `hard_epoch`)."""
        raw = str(active_code or "").strip()
        if not raw:
            return False
        from robodive_v3.cag_pool import _classify_code_kind

        return _classify_code_kind(raw) != "action"

    def _invalidate_scheduler_if_owned(
        self,
        sched: Any,
        reason: str,
        *,
        expected_hard_epoch: Optional[int] = None,
        expected_turn_seq: Optional[int] = None,
        expected_committed_seq: Optional[int] = None,
    ) -> None:
        """CAG safety guard: Atomically invalidate `sched` ONLY if it still owns the exact snapshot committed by this
        invocation (using conditional CAS inside `sched._state_lock`), never falling back to unconditional invalidation
        when ownership cannot be verified."""
        if sched is None or not hasattr(sched, "invalidate_hard"):
            return
        # CAG safety guard: Require ALL THREE ownership fields `(hard_epoch, turn_seq, committed_seq)` as
        # exact nonnegative ints — never accept bools, negatives, or partial ownership!
        if (
            (not self._valid_ownership_int(expected_hard_epoch))
            or (not self._valid_ownership_int(expected_turn_seq))
            or (not self._valid_ownership_int(expected_committed_seq))
        ):
            return
        try:
            if _callable_accepts_kwarg(sched.invalidate_hard, "expected_committed_seq") is True:
                sched.invalidate_hard(
                    reason,
                    expected_hard_epoch=expected_hard_epoch,
                    expected_turn_seq=expected_turn_seq,
                    expected_committed_seq=expected_committed_seq,
                )
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            raise
        except Exception:
            pass

    def _finalize_live_turn_atomic(
        self,
        turn_seq: int,
        last_msgs_snap: Tuple[Dict[str, Any], ...],
        last_tools_snap: Tuple[Dict[str, Any], ...],
        *,
        claim_epoch: int,
        owned_cag: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None,
        req_cag_he: Optional[int] = None,
        cag_synced: bool = True,
        task_txt: Optional[str] = None,
        active_code: Optional[str] = None,
    ) -> None:
        """CAG safety guard: Atomically verify live scheduler snapshot & commit gateway turn (`_state_lock -> _conv_lock`).

        - When `req_cag_he is not None` (reused CAG candidate) OR CAG features (`depth2_chain_enabled` or
          `allow_planned_release_handoff`) are active on `self._cag_engine` (and `cag_synced=True`), fail closed
          if the scheduler lacks `_state_lock`/`_live_snap` or ownership metadata `(hard_epoch, turn_seq, committed_seq)`
          is missing/mismatched — NEVER falling back to `_conv_lock` alone!
        - When CAG features are OFF (default-OFF `bf007c3` parity) and `req_cag_he is None`, commit under `_conv_lock`.
        """
        cag = self._cag_engine
        _cag_cfg = getattr(cag, "config", None) if cag is not None else None
        cag_w86_cfg = bool(
            cag_synced
            and cag is not None
            and (
                getattr(_cag_cfg, "depth2_chain_enabled", False)
                or getattr(_cag_cfg, "allow_planned_release_handoff", False)
            )
        )
        cag_w86_active = bool(cag_w86_cfg and (getattr(cag, "enabled", False) or owned_cag is not None))
        if req_cag_he is not None or cag_w86_active:
            sched = getattr(cag, "scheduler", None) if cag is not None else None
            if not (
                cag is not None
                and getattr(cag, "enabled", False)
                and sched is not None
                and hasattr(sched, "_state_lock")
                and hasattr(sched, "_live_snap")
            ):
                raise GatewayError(
                    "scheduler lacks atomic lock+snapshot verification for live commit",
                    "superseded",
                )
            exp_he = owned_cag[0] if owned_cag is not None else None
            exp_ts = owned_cag[1] if owned_cag is not None else None
            exp_cseq = owned_cag[2] if owned_cag is not None else None
            if (
                (not self._valid_ownership_int(exp_he))
                or (req_cag_he is not None and ((not self._valid_ownership_int(req_cag_he)) or exp_he != req_cag_he))
                or (not self._valid_ownership_int(exp_ts))
                or (not self._valid_ownership_int(turn_seq))
                or exp_ts != turn_seq
                or (not self._valid_ownership_int(exp_cseq))
            ):
                raise GatewayError(
                    "missing CAG ownership metadata for Depth-2 live commit",
                    "superseded",
                )
            _act_code_exp = str(active_code or "")
            _deep_surv_fin = bool(
                getattr(_cag_cfg, "dual_speed_enabled", False)
                and int(getattr(_cag_cfg, "deep_max_turn_age", 0) or 0) > 0
            )
            # CAG Turn-1/non-action live-commit fix: `update_conversation_context` legitimately sets
            # `sched._context_invalidated=True` on non-action cells when dual-speed survival is OFF (and preserves a
            # pre-existing `_context_invalidated=True` across non-action cells on non-CAS live turns when ON). Require
            # exact `(hard_epoch, turn_seq, committed_seq)` AND `fin_snap.active_code == _act_code_exp` so any real
            # `invalidate_hard` (which bumps `hard_epoch` AND clears `active_code=""`) STILL fails closed!
            _allow_non_action_ctx_pause = self._cag_is_non_action_code(_act_code_exp) and (
                req_cag_he is None or (not _deep_surv_fin)
            )
            with sched._state_lock:
                fin_snap = sched._live_snap
                _fs_he = getattr(fin_snap, "hard_epoch", None) if fin_snap is not None else None
                _fs_ts = getattr(fin_snap, "turn_seq", None) if fin_snap is not None else None
                _fs_cs = getattr(fin_snap, "committed_seq", None) if fin_snap is not None else None
                _ctx_inv_unexpected = bool(getattr(sched, "_context_invalidated", False)) and (
                    (not _allow_non_action_ctx_pause)
                    or str(getattr(fin_snap, "active_code", "") or "") != _act_code_exp
                )
                if (
                    fin_snap is None
                    or bool(getattr(sched, "_closed", False))
                    or _ctx_inv_unexpected
                    or (not self._valid_ownership_int(_fs_he))
                    or _fs_he != exp_he
                    or (not self._valid_ownership_int(_fs_ts))
                    or _fs_ts != turn_seq
                    or (not self._valid_ownership_int(_fs_cs))
                    or _fs_cs != exp_cseq
                ):
                    raise GatewayError("stale live turn invalidated before commit", "superseded")
                with self._conv_lock:
                    self._mark_turn_committed_locked(
                        turn_seq,
                        last_msgs_snap,
                        last_tools_snap,
                        claim_epoch=claim_epoch,
                        task_txt=task_txt,
                        active_code=active_code,
                    )
        else:
            with self._conv_lock:
                self._mark_turn_committed_locked(
                    turn_seq,
                    last_msgs_snap,
                    last_tools_snap,
                    claim_epoch=claim_epoch,
                    task_txt=task_txt,
                    active_code=active_code,
                )

    def _check_cag_predict_likely_miss(self, eta_rem_s: float) -> bool:
        """Consult `cag_engine.predict_likely_miss(eta_rem_s=...)` (Track 7B contract) or fall back to pool readiness."""
        cag = self._cag_engine
        if cag is None or not getattr(cag, "enabled", False):
            return True
        pred_fn = getattr(cag, "predict_likely_miss", None)
        if callable(pred_fn):
            try:
                sig = inspect.signature(pred_fn)
                params = sig.parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                if has_varkw or "eta_rem_s" in params:
                    return bool(pred_fn(eta_rem_s=eta_rem_s))
                return bool(pred_fn())
            except Exception:
                return False
        pool = getattr(cag, "pool", None)
        if pool is not None:
            try:
                if hasattr(pool, "snapshot_ready"):
                    ready = pool.snapshot_ready()
                    return len(ready) == 0
                if hasattr(pool, "ready_count"):
                    return int(pool.ready_count()) == 0
            except Exception:
                return False
        return True

    def _read_cag_hard_epoch(self) -> Optional[int]:
        """guard / CAG: Fail-closed read of CAG scheduler hard_epoch via `latest_snapshot` (fallback legacy `sched.hard_epoch`)."""
        cag = self._cag_engine
        if cag is None or not getattr(cag, "enabled", False):
            return 0
        sched = getattr(cag, "scheduler", None)
        if sched is None:
            return None
        try:
            latest_fn = getattr(sched, "latest_snapshot", None)
            if callable(latest_fn):
                snap = latest_fn()
                if snap is None:
                    return None
                raw_snap = getattr(snap, "hard_epoch", None)
                return raw_snap if (type(raw_snap) is int and raw_snap >= 0) else None
            raw = getattr(sched, "hard_epoch")
        except Exception:
            return None
        return raw if (type(raw) is int and raw >= 0) else None

    def _read_cag_epoch_and_motion_seq(self) -> Optional[Tuple[int, int]]:
        """CAG Track 7.3A / guard: Atomic fail-closed read of `(hard_epoch, motion_seq)` strictly from `latest_snapshot`."""
        cag = self._cag_engine
        if cag is None or not getattr(cag, "enabled", False):
            return (0, 0)
        sched = getattr(cag, "scheduler", None)
        if sched is None:
            return None
        try:
            latest_fn = getattr(sched, "latest_snapshot", None)
            if not callable(latest_fn):
                return None
            snap = latest_fn()
            if snap is None:
                return None
            raw_he = getattr(snap, "hard_epoch", None)
            raw_ms = getattr(snap, "motion_seq", None)
        except Exception:
            return None
        if type(raw_he) is int and raw_he >= 0 and type(raw_ms) is int and raw_ms > 0:
            return (raw_he, raw_ms)
        return None

    def _extract_active_action_code(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """guard: Extract non-empty active action code from CAG snapshot (when enabled) or last assistant python call."""
        cag = self._cag_engine
        if cag is not None and getattr(cag, "enabled", False):
            sched = getattr(cag, "scheduler", None)
            if sched is None:
                return ""
            try:
                snap = sched.latest_snapshot()
                return str(getattr(snap, "active_code", "") or "").strip()
            except Exception:
                return ""
        for m in reversed(messages):
            if not isinstance(m, Mapping) or str(m.get("role") or "").strip().lower() != "assistant":
                continue
            tcs = m.get("tool_calls")
            if not isinstance(tcs, list):
                break
            parts: List[str] = []
            for tc in tcs:
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, Mapping):
                    continue
                if str(fn.get("name") or "").strip().lower() not in ("python", "run_python", "exec_python"):
                    continue
                raw_args = fn.get("arguments")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed = None
                if isinstance(parsed, Mapping) and type(parsed.get("code")) is str and parsed["code"].strip():
                    parts.append(parsed["code"].strip())
            return "\n".join(parts).strip()
        return ""

    def _has_positive_post_motion_tool_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        allow_host_verified_neutral_only: bool = False,
    ) -> bool:
        """guard / CAG: Strict positive-allowlist JSON + AST MoveResult + full-line anchored completion check (fail-closed)."""
        if self._classify_trailing_tool_status(messages, allow_partial_move=True, allow_mid_preempt=False) != "":
            return False

        allowed_status_vals = frozenset({"ok", "reached", "done", "completed", "success"})
        allowed_xyz_keys = frozenset({"at", "tcp", "tcp_xyz", "pos", "xyz"})
        allowed_nonneg_float_keys = frozenset({"width_m", "seconds", "elapsed_s", "duration_s", "err_m", "err_mm"})
        allowed_flat_keys = (
            frozenset({"reached", "blocked", "ok", "status", "holding", "arm", "arms_holding", "arms_tcp", "steps"})
            | allowed_xyz_keys
            | allowed_nonneg_float_keys
        )
        neg_text_re = re.compile(
            r"(?:"
            r'(?:"blocked"|\bblocked\b)\s*[:=]\s*true\b|'
            r'(?:"reached"|\breached\b)\s*[:=]\s*false\b|'
            r'(?:"ok"|\bok\b)\s*[:=]\s*false\b|'
            r"\bshort\s+of\s+target\b|\bunreached\b|\bqueued\b|\bpending\b|\bcancel(?:led|ed)?\b|"
            r"\bin[\s_]progress\b|\bunknown\b|\bremove\s*\(|\berror\b|\babort|\bfail|\btimeout\b|\btimed_out\b|"
            r"\bdry[\s_-]?run\b|\bnot\s+(?:executed|closed|opened|reached)\b|\bdid\s+not\s+close\b|"
            r"\bdropped\b|\bslipped\b|\bshifted\b|\btraceback\b|\brefused\b"
            r")",
            re.IGNORECASE,
        )
        bare_blocked_re = re.compile(r'\bblocked\b(?!"?\s*[:=]\s*false\b)', re.IGNORECASE)
        _num = r"[-+]?\d+(?:\.\d+)?"
        _int_s = r"[-+]?\d+"
        _nonneg_i = r"\d+"
        _nonneg_f = r"\d+(?:\.\d+)?"
        _vec3 = rf"\(\s*{_num}\s*,\s*{_num}\s*,\s*{_num}\s*\)"
        _arm_opt = r"(?:\s+(?:left|right))?"
        _steps_left_opt = rf"(?:\s+\[{_nonneg_i}\s+steps?\s+left\])?"
        pos_move_at_hdr_re = re.compile(rf"^\s*Move(?:\s+(?P<arm>left|right))?:\s+at\s+{_vec3}(?P<tail>.*)$")
        pos_move_at_sep_re = re.compile(r"^(?:\s*,\s*|\s+)([A-Za-z_]+=[^,\s]+)(.*)$")
        pos_move_at_kv_re = re.compile(r"^(?:reached=True|blocked=False|holding=(?:True|False))$")
        pos_move_reached_re = re.compile(
            rf"^\s*Move{_arm_opt}:\s+reached(?:\s+target|\s+at\s+{_vec3})?\s*$"
        )
        # CAG BUG-4 / guard: Exact anchored HexaShell `Move.__repr__` (`self.ok == True`) with closed positive annotation allowlist
        pos_hex_move_re = re.compile(
            rf"^\s*Move(?:\s+(?P<arm>left|right))?:\s+at\s+{_vec3}\s+pitch\s+{_int_s}\s+yaw\s+{_int_s}\s+roll\s+{_int_s}"
            rf"\s+±{_nonneg_f}\s*mm\s+{_nonneg_f}°\s+{_nonneg_i}\s+steps?"
            rf"(?:\s+\((?P<tag>line|swing|arc|straight|direct|joint|auto|holding|open|opened|closed|reached)\))?{_steps_left_opt}\s*$"
        )
        pos_grip_re = re.compile(
            rf"^\s*Grip(?:\s+(?P<arm>left|right))?:\s+(?P<gstate>opened|closed(?:\s+\(holding\))?|holding=(?:True|False))\s*$"
        )
        # CAG BUG-4: Exact anchored HexaShell `Grip.__repr__` (positive completed open/close; rejects NOT closed / did not close / closing)
        pos_hex_grip_re = re.compile(
            rf"^\s*Grip(?:\s+(?P<arm>left|right))?:\s+(?P<gstate>"
            rf"open\s+{_nonneg_f}\s+\(gap\s+~{_nonneg_f}\s*cm\)|"
            rf"closed\s+on\s+something\s+~{_nonneg_f}\s*cm\s+wide\s+\(holding\)|"
            rf"closed\s+fully\s+\(empty\s*-\s*unless\s+it\s+is\s+something\s+thin\s+like\s+cloth\s+or\s+paper:\s+check\s+a\s+picture\)"
            rf")\s+{_nonneg_i}\s+steps?{_steps_left_opt}\s*$"
        )
        # Neutral HexaShell metadata lines (never satisfy `found_positive` alone; strictly closed camera-label allowlist!)
        _cam_tok = r"(?:primary|head|agentview|wrist|left_wrist|right_wrist|front|side|top|overhead|eye_in_hand|camera(?:_[0-9]{1,2}|[0-9]{1,2})?)"
        neutral_hex_both_re = re.compile(rf"^\s*Both:\s+{_nonneg_i}\s+steps?\s+together{_steps_left_opt}\s*$")
        # CAG: Strictly closed camera allowlist + optional `(WxH)` + trailing `, side by side` (keep `(grid)`/`marks`/`outlines`/`crop` fail-closed!)
        neutral_hex_pic_re = re.compile(
            rf"^\s*\[picture\s+attached:\s+{_cam_tok}(?:\s*,\s*{_cam_tok})*"
            rf"(?:\s+\(\d+x\d+\))?"
            rf"(?:,\s+side\s+by\s+side)?"
            rf"\]\s*$"
        )
        # CAG: Strictly anchored read-only `robot.state` lines (`hexashell/robot/results.py`; rejects `(blocked?)`)
        neutral_hex_state_step_re = re.compile(
            rf"^\s*step\s+[1-9]\d*\s+of\s+[1-9]\d*\s+\({_nonneg_i}\s+left\)\s*$"
        )
        neutral_hex_arm_state_re = re.compile(
            rf"^\s*(?P<arm>left|right|arm):\s+(?:grasp\s+point|TCP)\s+{_vec3}\s+pitch\s+{_int_s}\s+yaw\s+{_int_s}\s+roll\s+{_int_s}"
            rf"\s+gripper\s+(?P<gstate>closed,\s+holding|closed\s+fully\s+\(empty,\s+or\s+something\s+thin\)|open\s+{_nonneg_f})"
            rf"\s+\((?:home|{_nonneg_i}\s+cm\s+/\s+{_nonneg_i}°\s+from\s+home)\)\s*$"
        )
        # CAG safety guard: Strictly anchored harmless kinematic `note:` lines with bounded IK deviation (<= 60mm, <= 30°),
        # ONLY valid immediately after a positive `Move`!
        _small_mm = r"(?:[0-9]|[1-5][0-9]|60)"
        _small_deg = r"(?:[0-9]|[12][0-9]|30)"
        benign_move_note_res = (
            re.compile(
                rf"^\s*note:\s+exact\s+pose\s+out\s+of\s+reach;\s+going\s+to\s+the\s+closest\s+reachable\s+pose\s+"
                rf"\({_small_mm}\s+mm,\s+{_small_deg}°\s+off\)"
                rf"(?:;\s+it\s+tilts\s+what\s+it\s+holds\s+by\s+{_small_deg}°)?\s*$"
            ),
            re.compile(
                rf"^\s*note:\s+kept\s+the\s+fingers'\s+heading,\s+yaw\s+{_int_s}:\s+yaw\s+{_int_s}\s+names\s+the\s+same\s+grasp\s+"
                rf"half\s+a\s+turn\s+round,\s+and\s+turning\s+there\s+would\s+take\s+what\s+it\s+holds\s+half\s+a\s+turn\s+round\s+"
                rf"\(with\s+roll=0\s+too,\s+it\s+turns\)\s*$"
            ),
            re.compile(
                rf"^\s*note:\s+fingers\s+turned\s+half\s+a\s+turn\s+\(the\s+same\s+grasp\s+for\s+an\s+empty\s+gripper\),\s+"
                rf"so\s+the\s+wrist\s+camera\s+sees\s+upside\s+down:\s+pass\s+yaw={_int_s}\s+from\s+now\s+on\s+-\s+"
                rf"once\s+the\s+gripper\s+closes,\s+yaw={_int_s}\s+is\s+taken\s+as\s+yaw={_int_s}\s+"
                rf"\(with\s+roll=0\s+too,\s+it\s+turns\s+the\s+wrist\s+half\s+a\s+turn\)\s*$"
            ),
        )
        neutral_hex_footer_re = re.compile(
            rf"^\s*[—-]\s+step\s+{_nonneg_i}\s+of\s+{_nonneg_i}\s*·\s*reply\s+{_nonneg_i}\s+of\s+{_nonneg_i}\s*$"
        )
        # CAG: For host-verified silent `goto; look` completion, require at least 1 executed physics step (`step >= 1`).
        pos_step_hex_footer_re = re.compile(
            r"^\s*[—-]\s+step\s+[1-9]\d*\s+of\s+[1-9]\d*\s*·\s*reply\s+[1-9]\d*\s+of\s+[1-9]\d*\s*$"
        )

        def _no_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            seen_norm: set[str] = set()
            for k, v in pairs:
                if type(k) is not str:
                    raise ValueError("non_str_json_key")
                nk = k.strip().lower()
                if k in out or nk in seen_norm:
                    raise ValueError("duplicate_json_key")
                seen_norm.add(nk)
                out[k] = v
            return out

        def _match_move_at_line(ls: str) -> Tuple[bool, str, Optional[bool]]:
            m_hdr = pos_move_at_hdr_re.fullmatch(ls)
            if m_hdr is None:
                return False, "arm", None
            arm_k = (m_hdr.group("arm") or "arm").strip().lower()
            tail = m_hdr.group("tail")
            seen_keys: set[str] = set()
            hold_v: Optional[bool] = None
            while tail.strip():
                m_kv = pos_move_at_sep_re.match(tail)
                if m_kv is None:
                    return False, "arm", None
                tok, tail = m_kv.group(1), m_kv.group(2)
                if pos_move_at_kv_re.fullmatch(tok) is None:
                    return False, "arm", None
                k_name, k_val = tok.split("=", 1)
                if k_name in seen_keys:
                    return False, "arm", None
                seen_keys.add(k_name)
                if k_name == "holding":
                    hold_v = k_val == "True"
            return True, arm_k, hold_v

        def _validate_completion_fields(obj: Any, *, require_blocked_false: bool) -> bool:
            """Strictly type-check every allowlisted completion field (rejects unknown/nested dicts like 'arms')."""
            if not isinstance(obj, Mapping) or not obj:
                return False
            if not set(obj.keys()).issubset(allowed_flat_keys):
                return False
            if obj.get("reached") is not True:
                return False
            if require_blocked_false:
                if obj.get("blocked") is not False:
                    return False
            elif "blocked" in obj and obj.get("blocked") is not False:
                return False
            if "ok" in obj and obj.get("ok") is not True:
                return False
            if "status" in obj:
                sv = obj.get("status")
                if type(sv) is not str or sv.strip().lower() not in allowed_status_vals:
                    return False
            if "holding" in obj and type(obj.get("holding")) is not bool:
                return False
            if "arm" in obj:
                av = obj.get("arm")
                if type(av) is not str or av.strip().lower() not in ("left", "right"):
                    return False
            if "steps" in obj:
                st = obj.get("steps")
                if type(st) is not int or st < 0:
                    return False
            for k in allowed_xyz_keys:
                if k in obj and _as_xyz_tuple(obj.get(k)) is None:
                    return False
            for k in allowed_nonneg_float_keys:
                if k in obj:
                    fv = _as_finite_float(obj.get(k))
                    if fv is None or fv < 0.0:
                        return False
            if "arms_holding" in obj:
                ah = obj.get("arms_holding")
                if not isinstance(ah, Mapping) or not ah:
                    return False
                seen_ah: set[str] = set()
                for ak, av in ah.items():
                    if type(ak) is not str or type(av) is not bool:
                        return False
                    nk = ak.strip().lower()
                    if nk not in ("left", "right") or nk in seen_ah:
                        return False
                    seen_ah.add(nk)
            if "arms_tcp" in obj:
                at = obj.get("arms_tcp")
                if not isinstance(at, Mapping) or not at:
                    return False
                seen_at: set[str] = set()
                for ak, av in at.items():
                    if type(ak) is not str or _as_xyz_tuple(av) is None:
                        return False
                    nk = ak.strip().lower()
                    if nk not in ("left", "right") or nk in seen_at:
                        return False
                    seen_at.add(nk)
            return True

        def _parse_moveresult_line(ls: str) -> Optional[Dict[str, Any]]:
            """Strictly parse `MoveResult(kw=literal, ...)` via AST with zero positional args and exact field types."""
            if not (ls.startswith("MoveResult(") and ls.endswith(")")) or len(ls) > 512:
                return None
            try:
                node = ast.parse(ls, mode="eval").body
            except (SyntaxError, ValueError, RecursionError):
                return None
            if not isinstance(node, ast.Call):
                return None
            if not (isinstance(node.func, ast.Name) and node.func.id == "MoveResult"):
                return None
            if node.args or not node.keywords:
                return None
            # Reject non-str keys, duplicate normalized keys, or dict unpacking in any nested AST Dict literal
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    seen_dk: set[str] = set()
                    for dk in sub.keys:
                        if dk is None:
                            return None
                        try:
                            dk_val = ast.literal_eval(dk)
                        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                            return None
                        if type(dk_val) is not str:
                            return None
                        nk = dk_val.strip().lower()
                        if nk in seen_dk:
                            return None
                        seen_dk.add(nk)
            parsed_kw: Dict[str, Any] = {}
            for kw in node.keywords:
                if kw.arg is None or kw.arg in parsed_kw:
                    return None
                try:
                    val = ast.literal_eval(kw.value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    return None
                parsed_kw[kw.arg] = val
            return parsed_kw if _validate_completion_fields(parsed_kw, require_blocked_false=False) else None

        # Collect contiguous trailing tool messages in chronological order so cross-message holding/grip tracking is exact!
        trailing_tool_msgs: List[Mapping[str, Any]] = []
        for m in reversed(messages):
            if not isinstance(m, Mapping):
                continue
            role = str(m.get("role") or "").strip().lower()
            if role == "tool":
                trailing_tool_msgs.append(m)
            elif role == "assistant":
                break
        trailing_tool_msgs.reverse()

        found_tool = False
        found_positive = False
        found_host_verified_neutral = False
        saw_disallowed_neutral = False
        # CAG safety guard: Persist explicit per-arm holding across all trailing tool messages in the turn
        # and enforce symmetric unnamed ("arm") vs named ("left"/"right") consistency!
        turn_arm_holding: Dict[str, bool] = {}

        def _check_or_record_holding(arm_k: str, h_val: Optional[bool], *, is_grip_transition: bool = False) -> bool:
            if is_grip_transition:
                if not _check_unnamed_vs_named():
                    return False
                if h_val is None:
                    return True
                turn_arm_holding[arm_k] = h_val
                if arm_k in ("left", "right") and "arm" in turn_arm_holding:
                    turn_arm_holding.pop("arm", None)
                return True
            if h_val is None:
                return True
            if arm_k in turn_arm_holding and turn_arm_holding[arm_k] != h_val:
                return False
            if arm_k in ("left", "right") and turn_arm_holding.get("arm") is False and h_val is True:
                return False
            if arm_k == "arm" and h_val is False and any(v is True for v in turn_arm_holding.values()):
                return False
            turn_arm_holding[arm_k] = h_val
            return True

        def _check_unnamed_vs_named() -> bool:
            named_vals = [v for k, v in turn_arm_holding.items() if k in ("left", "right")]
            if not named_vals:
                return True
            if turn_arm_holding.get("arm") is True and not any(v is True for v in named_vals):
                return False
            if turn_arm_holding.get("arm") is False and any(v is True for v in named_vals):
                return False
            return True

        for m in trailing_tool_msgs:
            found_tool = True
            msg_has_positive = False
            last_was_positive_move = False
            msg_has_pic = False
            msg_has_state = False
            msg_has_pos_step_footer = False
            msg_has_other_neutral = False
            content = m.get("content")
            if isinstance(content, str):
                txt = content
            elif isinstance(content, list):
                txt = "\n".join(
                    str(p.get("text") or "") for p in content if isinstance(p, Mapping) and p.get("type") == "text"
                )
            else:
                txt = ""
            stripped = txt.strip()
            if not stripped:
                return False
            # guard: Whole-message negative guard BEFORE any JSON/positive/neutral matching!
            if neg_text_re.search(stripped) is not None or bare_blocked_re.search(stripped) is not None:
                return False
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed_full = json.loads(stripped, object_pairs_hook=_no_dup_pairs)
                except Exception:
                    return False
                if not _validate_completion_fields(parsed_full, require_blocked_false=True):
                    return False
                pf_arm = str(parsed_full.get("arm") or "arm").strip().lower()
                if type(parsed_full.get("holding")) is bool:
                    if not _check_or_record_holding(pf_arm, bool(parsed_full["holding"])):
                        return False
                if isinstance(parsed_full.get("arms_holding"), Mapping):
                    for ak_f, av_f in parsed_full["arms_holding"].items():
                        if not _check_or_record_holding(str(ak_f).strip().lower(), bool(av_f)):
                            return False
                if not _check_unnamed_vs_named():
                    return False
                found_positive = True
                continue
            for line in stripped.splitlines():
                ls = line.strip()
                if not ls:
                    continue
                if ls.startswith("{") and ls.endswith("}"):
                    try:
                        parsed_ln = json.loads(ls, object_pairs_hook=_no_dup_pairs)
                    except Exception:
                        return False
                    if not _validate_completion_fields(parsed_ln, require_blocked_false=True):
                        return False
                    ln_arm = str(parsed_ln.get("arm") or "arm").strip().lower()
                    if type(parsed_ln.get("holding")) is bool:
                        if not _check_or_record_holding(ln_arm, bool(parsed_ln["holding"])):
                            return False
                    if isinstance(parsed_ln.get("arms_holding"), Mapping):
                        for ak_j, av_j in parsed_ln["arms_holding"].items():
                            if not _check_or_record_holding(str(ak_j).strip().lower(), bool(av_j)):
                                return False
                    msg_has_positive = True
                    last_was_positive_move = False
                    continue
                if neg_text_re.search(ls) is not None or bare_blocked_re.search(ls) is not None:
                    return False
                m_hex_move = pos_hex_move_re.fullmatch(ls)
                m_move_at_ok, m_move_at_arm, m_move_at_h = (
                    _match_move_at_line(ls) if m_hex_move is None else (False, "arm", None)
                )
                if m_hex_move is not None:
                    hm_arm = (m_hex_move.group("arm") or "arm").strip().lower()
                    hm_tag = m_hex_move.group("tag")
                    hm_h = True if hm_tag == "holding" else (False if hm_tag in ("open", "opened") else None)
                    if not _check_or_record_holding(hm_arm, hm_h):
                        return False
                    msg_has_positive = True
                    last_was_positive_move = True
                elif m_move_at_ok:
                    if not _check_or_record_holding(m_move_at_arm, m_move_at_h):
                        return False
                    msg_has_positive = True
                    last_was_positive_move = True
                elif pos_move_reached_re.fullmatch(ls) is not None:
                    msg_has_positive = True
                    last_was_positive_move = True
                elif (m_hex_grip := pos_hex_grip_re.fullmatch(ls)) is not None:
                    hg_arm = (m_hex_grip.group("arm") or "arm").strip().lower()
                    hg_st = m_hex_grip.group("gstate")
                    hg_h = "(holding)" in hg_st
                    if not _check_or_record_holding(hg_arm, hg_h, is_grip_transition=True):
                        return False
                    msg_has_positive = True
                    last_was_positive_move = False
                elif (m_grip := pos_grip_re.fullmatch(ls)) is not None:
                    g_arm = (m_grip.group("arm") or "arm").strip().lower()
                    g_st = m_grip.group("gstate")
                    g_h: Optional[bool] = (
                        True
                        if ("(holding)" in g_st or g_st == "holding=True")
                        else (False if (g_st == "opened" or g_st == "holding=False") else None)
                    )
                    if not _check_or_record_holding(g_arm, g_h, is_grip_transition=True):
                        return False
                    msg_has_positive = True
                    last_was_positive_move = False
                elif (mr_kw := _parse_moveresult_line(ls)) is not None:
                    mr_arm = str(mr_kw.get("arm") or "arm").strip().lower()
                    if type(mr_kw.get("holding")) is bool:
                        if not _check_or_record_holding(mr_arm, bool(mr_kw["holding"])):
                            return False
                    if isinstance(mr_kw.get("arms_holding"), Mapping):
                        for ak_m, av_m in mr_kw["arms_holding"].items():
                            if not _check_or_record_holding(str(ak_m).strip().lower(), bool(av_m)):
                                return False
                    msg_has_positive = True
                    last_was_positive_move = False
                elif last_was_positive_move and any(rx.fullmatch(ls) is not None for rx in benign_move_note_res):
                    # Harmless HexaShell kinematic note directly attached to a positive `Move` line (keep flag True for multi-note moves)
                    pass
                elif neutral_hex_pic_re.fullmatch(ls) is not None:
                    msg_has_pic = True
                    last_was_positive_move = False
                elif (m_arm_st := neutral_hex_arm_state_re.fullmatch(ls)) is not None:
                    st_arm = m_arm_st.group("arm").strip().lower()
                    st_h = m_arm_st.group("gstate").startswith("closed,")
                    if not _check_or_record_holding(st_arm, st_h):
                        return False
                    msg_has_state = True
                    last_was_positive_move = False
                elif neutral_hex_state_step_re.fullmatch(ls) is not None:
                    last_was_positive_move = False
                elif neutral_hex_footer_re.fullmatch(ls) is not None:
                    last_was_positive_move = False
                    if pos_step_hex_footer_re.fullmatch(ls) is not None:
                        msg_has_pos_step_footer = True
                    else:
                        msg_has_other_neutral = True
                elif neutral_hex_both_re.fullmatch(ls) is not None:
                    msg_has_other_neutral = True
                    last_was_positive_move = False
                else:
                    # Fail closed on ANY unrecognized/malformed non-empty line!
                    return False
            if not _check_unnamed_vs_named():
                return False
            if msg_has_positive:
                found_positive = True
            else:
                if msg_has_other_neutral:
                    saw_disallowed_neutral = True
                elif allow_host_verified_neutral_only and (msg_has_pic or msg_has_state) and msg_has_pos_step_footer:
                    found_host_verified_neutral = True
        if not _check_unnamed_vs_named():
            return False
        return found_tool and (found_positive or (found_host_verified_neutral and not saw_disallowed_neutral))

    def _extract_early_obs_rgb_urls(self, obs_rgb: Optional[Mapping[str, Any]]) -> List[str]:
        """guard: Extract up to 3 strictly uint8 pure-RGB JPEG data URLs using a closed RGB key allowlist."""
        raw_frames: List[Any] = []
        if isinstance(obs_rgb, Mapping):
            for key in _EARLY_RGB_KEYS:
                if key in obs_rgb and obs_rgb[key] is not None:
                    raw_frames.append(obs_rgb[key])
        elif (sched_rgb := self._get_cag_scheduler()) is not None:
            try:
                snap = sched_rgb.latest_snapshot()
                for attr in ("primary_rgb", "wrist_rgb", "left_wrist_rgb"):
                    v = getattr(snap, attr, None)
                    if v is not None:
                        raw_frames.append(v)
            except Exception:
                pass
        urls: List[str] = []
        for arr in raw_frames:
            url = _encode_rgb_uint8_data_url(arr, quality=85)
            if url is not None:
                urls.append(url)
                if len(urls) >= 3:
                    break
        return urls

    def _extract_early_obs_state(
        self,
        obs_state: Optional[Mapping[str, Any]],
    ) -> Tuple[bool, Optional[Tuple[float, float, float]], Dict[str, Tuple[float, float, float]], Optional[bool], Dict[str, Optional[bool]]]:
        """guard/CAG BUG-2B: Extract strictly validated `(blocked_or_invalid, tcp_xyz, arms_tcp, holding, arms_holding)`."""
        blocked = False
        tcp_xyz: Optional[Tuple[float, float, float]] = None
        arms_tcp: Dict[str, Tuple[float, float, float]] = {}
        holding: Optional[bool] = None
        arms_holding: Dict[str, Optional[bool]] = {}

        # Always check scheduler snapshot for blocked/unreached/corrupt arm maps even when obs_state is provided!
        sched_snap: Any = None
        sched_obs = self._get_cag_scheduler()
        if sched_obs is not None:
            try:
                sched_snap = sched_obs.latest_snapshot()
            except Exception:
                return True, None, {}, None, {}
        if sched_snap is not None:
            if (
                getattr(sched_snap, "last_motion_blocked", None) is True
                or getattr(sched_snap, "blocked", None) is True
                or getattr(sched_snap, "last_motion_reached", None) is False
                or getattr(sched_snap, "reached", None) is False
            ):
                blocked = True
            ok_stcp, sched_atcp = _parse_strict_arm_tcp_map(getattr(sched_snap, "arms_tcp", None))
            ok_shold, sched_ahold = _parse_strict_arm_holding_map(
                getattr(sched_snap, "arms_holding", None), allow_none_values=True
            )
            if not (ok_stcp and ok_shold):
                return True, None, {}, None, {}
        else:
            sched_atcp = {}
            sched_ahold = {}

        if isinstance(obs_state, Mapping):
            if (
                obs_state.get("last_motion_blocked") is True
                or obs_state.get("blocked") is True
                or obs_state.get("last_motion_reached") is False
                or obs_state.get("reached") is False
            ):
                blocked = True
            tcp_xyz = _parse_finite_xyz_3(obs_state.get("tcp_xyz"))
            ok_atcp, arms_tcp = _parse_strict_arm_tcp_map(obs_state.get("arms_tcp"))
            ok_ahold, arms_holding = _parse_strict_arm_holding_map(
                obs_state.get("arms_holding"), allow_none_values=True
            )
            if not (ok_atcp and ok_ahold):
                return True, None, {}, None, {}
            raw_h = obs_state.get("holding")
            if type(raw_h) is bool:
                holding = raw_h
        elif sched_snap is not None:
            tcp_xyz = _parse_finite_xyz_3(getattr(sched_snap, "tcp_xyz", None))
            arms_tcp = sched_atcp
            arms_holding = sched_ahold
            raw_h = getattr(sched_snap, "holding", None)
            if type(raw_h) is bool:
                holding = raw_h
        return blocked, tcp_xyz, arms_tcp, holding, arms_holding

    def cancel_early_live_s2(
        self,
        reason: str = "",
        *,
        expected_turn_seq: Optional[int] = None,
        expected_turn_epoch: Optional[int] = None,
    ) -> bool:
        """guard / CAG safety guard: Atomically signal stop_event & detach BOTH active & consuming handles inside
        `_early_s2_lock`. When `expected_turn_seq`/`expected_turn_epoch` are supplied, serialize ownership revalidation
        under `_acquire_cag_commit_lock` so a superseded ask cannot cancel a newer turn's Early Live-S2 handle."""
        use_cas = expected_turn_seq is not None or expected_turn_epoch is not None
        cm = self._acquire_cag_commit_lock() if use_cas else contextlib.nullcontext()
        with cm:
            if use_cas:
                with self._conv_lock:
                    if (
                        self._provisional_turn_token is not None
                        or (expected_turn_seq is not None and self._turn_seq != expected_turn_seq)
                        or (expected_turn_epoch is not None and self._turn_epoch != expected_turn_epoch)
                    ):
                        return False
            with self._early_s2_lock:
                handles: List[_EarlyLiveS2Handle] = []
                if self._early_live_s2_handle is not None:
                    handles.append(self._early_live_s2_handle)
                    self._early_live_s2_handle = None
                if self._early_live_s2_consuming is not None:
                    handles.append(self._early_live_s2_consuming)
                    self._early_live_s2_consuming = None
                for handle in handles:
                    try:
                        handle.stop_event.set()
                    except Exception:
                        pass
                if handles:
                    if str(reason or "").strip().lower() == "cag_hit":
                        self._early_live_s2_cancelled_cag_hit += 1
                    else:
                        self._early_live_s2_cancelled_other += 1
        if not handles:
            return False
        for handle in handles:
            if handle.future is not None:
                try:
                    handle.future.cancel()
                except Exception:
                    pass
        return True

    def _record_early_s2_reject(self, reason: str, *, _locked: bool = False) -> None:
        """CAG Track 7.2A: Thread-safe bounded-key rejection counter for Early Live-S2 diagnostics."""
        if reason not in _EARLY_S2_REJECT_REASONS:
            return
        if _locked:
            self._early_live_s2_reject_hist[reason] = self._early_live_s2_reject_hist.get(reason, 0) + 1
            return
        with self._early_s2_lock:
            self._early_live_s2_reject_hist[reason] = self._early_live_s2_reject_hist.get(reason, 0) + 1

    def maybe_prelaunch_early_live_s2(
        self,
        eta_rem_s: float,
        *,
        obs_rgb: Optional[Mapping[str, Any]] = None,
        obs_state: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """CAG Track 7A guard: Speculatively pre-launch Live-S2 BoK when motion nears completion (`eta_rem_s <= lead_s`)
        and CAG predicts a likely miss (`predict_likely_miss`). Thread-safe, deduped per `(turn_seq, hard_epoch)`, Pure RGB."""
        if (not self._early_live_s2_enabled) or self._k < 2 or self._native_rtc_turns < 1:
            self._record_early_s2_reject("launch_disabled")
            return False
        # guard: Never touch/close an externally owned loop-bound async_transport on a separate worker loop!
        if self._async_transport is not None and self._early_s2_transport_factory is None:
            self._record_early_s2_reject("launch_disabled")
            return False
        # guard: Never pre-launch if live S1 verification or overlay rendering is unavailable!
        if (self._decision2_client is None and self._bok_fallback_client is None) or self._render_overlay_fn is None:
            self._record_early_s2_reject("launch_disabled")
            return False
        eta_f = _as_finite_float(eta_rem_s)
        if eta_f is None or eta_f < 0.0 or eta_f > self._early_live_s2_lead_s:
            self._record_early_s2_reject("launch_eta_too_large")
            return False
        with self._early_s2_lock:
            if self._early_s2_closed or self._in_live_ask:
                self._record_early_s2_reject("launch_disabled", _locked=True)
                return False

        if not self._check_cag_predict_likely_miss(eta_f):
            self._record_early_s2_reject("launch_predict_no_miss")
            return False

        with self._conv_lock:
            last_msgs = self._last_messages
            last_tools = self._last_tools
            cur_turn_seq = self._turn_seq
        if not last_msgs or not last_tools:
            self._record_early_s2_reject("launch_dedup_or_epoch")
            return False

        # guard / CAG: Fail closed if CAG `(hard_epoch, motion_seq)` cannot be authoritatively read!
        ep_mseq = self._read_cag_epoch_and_motion_seq()
        if ep_mseq is None:
            self._record_early_s2_reject("launch_dedup_or_epoch")
            return False
        hard_epoch, cur_motion_seq = ep_mseq

        dedup_key = (cur_turn_seq, hard_epoch, cur_motion_seq)
        with self._early_s2_lock:
            if self._early_s2_closed or self._in_live_ask:
                self._record_early_s2_reject("launch_disabled", _locked=True)
                return False
            if self._early_live_s2_last_key == dedup_key:
                self._record_early_s2_reject("launch_dedup_or_epoch", _locked=True)
                return False

        # guard: Require non-empty active_code, unblocked state, comparable proprioception, and valid pure-RGB uint8 frames!
        active_code = self._extract_active_action_code(last_msgs)
        if not active_code:
            self._record_early_s2_reject("launch_obs_invalid")
            return False
        blocked, tcp_xyz, arms_tcp, holding, arms_holding = self._extract_early_obs_state(obs_state)
        if blocked:
            self._record_early_s2_reject("launch_obs_invalid")
            return False
        has_single_state = (tcp_xyz is not None) and (holding is not None)
        # guard: Restore exact arm key-set parity while allowing explicit `None` for idle arms (requiring at least one measured arm when scalar `holding is None`)
        has_dual_state = (
            bool(arms_tcp)
            and bool(arms_holding)
            and set(arms_holding.keys()) == set(arms_tcp.keys())
            and (any(type(v) is bool for v in arms_holding.values()) or holding is not None)
        )
        if not (has_single_state or has_dual_state):
            self._record_early_s2_reject("launch_obs_invalid")
            return False
        rgb_urls = self._extract_early_obs_rgb_urls(obs_rgb)
        if not rgb_urls:
            self._record_early_s2_reject("launch_obs_invalid")
            return False

        # Build copy-on-write speculative prompt with fresh pure RGB + verified proprioception (never mutates self._last_messages!)
        state_bits: List[str] = [f"eta~{eta_f:.2f}s"]
        if tcp_xyz is not None:
            state_bits.append(f"tcp=({tcp_xyz[0]:.3f},{tcp_xyz[1]:.3f},{tcp_xyz[2]:.3f})")
        if holding is not None:
            state_bits.append(f"holding={holding}")
        if arms_holding:
            ah_s = ",".join(
                f"{k}:{'unmeasured' if v is None else v}" for k, v in sorted(arms_holding.items())
            )
            state_bits.append(f"arms_holding={{{ah_s}}}")
        note_text = (
            f"Motion nearing completion ({', '.join(state_bits)}). "
            "Based on the latest camera images, emit the next valid manipulation Python tool call."
        )
        user_content: List[Dict[str, Any]] = [{"type": "text", "text": note_text}]
        for url in rgb_urls:
            user_content.append({"type": "image_url", "image_url": {"url": url}})

        early_messages = [dict(m) for m in last_msgs]
        if early_messages and str(early_messages[-1].get("role") or "").strip().lower() == "user":
            prev_content = early_messages[-1].get("content")
            if isinstance(prev_content, list):
                merged_content = list(prev_content) + user_content
            elif isinstance(prev_content, str) and prev_content.strip():
                merged_content = [{"type": "text", "text": prev_content}] + user_content
            else:
                merged_content = user_content
            early_messages[-1]["content"] = merged_content
        else:
            early_messages.append({"role": "user", "content": user_content})
        early_tools = [dict(t) for t in last_tools]
        try:
            early_body = dict(self.body(early_messages, early_tools, "auto"))
        except Exception:
            self._record_early_s2_reject("launch_obs_invalid")
            return False

        early_k = max(1, min(self._k, self._early_live_s2_k))
        with self._early_s2_lock:
            race_eps = self._pick_race_endpoints(early_k)
        early_low_think_ov: Optional[bool] = False if self._early_live_s2_fast_low else None
        payloads_meta: List[Tuple[bytes, str, str, str]] = [
            self._build_racer_payload_with_meta(
                early_body, i, early_k, low_enable_thinking_override=early_low_think_ov
            )
            for i in range(early_k)
        ]
        history_env = _extract_history_bindings(early_messages)

        stale_handle: Optional[_EarlyLiveS2Handle] = None
        with self._early_s2_lock:
            if self._early_s2_closed or self._in_live_ask:
                self._record_early_s2_reject("launch_disabled", _locked=True)
                return False
            with self._conv_lock:
                turn_changed = self._turn_seq != cur_turn_seq
            if turn_changed:
                self._record_early_s2_reject("launch_dedup_or_epoch", _locked=True)
                return False
            if self._early_live_s2_last_key == dedup_key:
                self._record_early_s2_reject("launch_dedup_or_epoch", _locked=True)
                return False
            stale_handle = self._early_live_s2_handle
            self._early_live_s2_seq += 1
            launch_id = self._early_live_s2_seq
            handle = _EarlyLiveS2Handle(
                launch_id=launch_id,
                turn_seq=cur_turn_seq,
                hard_epoch=hard_epoch,
                motion_seq=cur_motion_seq,
                launched_ts=time.monotonic(),
                eta_rem_s=eta_f,
                active_code=active_code,
                tcp_xyz=tcp_xyz,
                arms_tcp=dict(arms_tcp),
                holding=holding,
                arms_holding=dict(arms_holding),
                has_fresh_rgb=True,
                stop_event=threading.Event(),
                early_k=early_k,
            )
            if self._early_s2_executor is None:
                self._early_s2_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="early-live-s2"
                )
            try:
                fut = self._early_s2_executor.submit(
                    self._run_early_live_s2_worker,
                    handle,
                    race_eps,
                    payloads_meta,
                    history_env,
                )
            except Exception:
                self._record_early_s2_reject("launch_obs_invalid", _locked=True)
                return False
            handle.future = fut
            self._early_live_s2_handle = handle
            self._early_live_s2_last_key = dedup_key
            self._early_live_s2_launches += 1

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
        return True

    def _run_early_live_s2_worker(
        self,
        handle: _EarlyLiveS2Handle,
        race_eps: Sequence[str],
        payloads_meta: Sequence[Tuple[bytes, str, str, str]],
        history_env: Mapping[str, Any],
    ) -> List[_ClassifiedReply]:
        """Isolated background worker executing speculative Early Live-S2 racers with worker-owned transport (guard)."""
        def _stopped() -> bool:
            return handle.stop_event.is_set() or self._early_s2_closed

        if _stopped():
            return []

        async def _run() -> List[_ClassifiedReply]:
            client_kwargs: Dict[str, Any] = {
                "headers": {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                "timeout": None,
                "trust_env": False,
            }
            # guard: Always create a fresh worker-owned transport (NEVER share externally owned self._async_transport!)
            if self._early_s2_transport_factory is not None:
                client_kwargs["transport"] = self._early_s2_transport_factory()
            else:
                client_kwargs["verify"] = (
                    ssl.create_default_context(cafile=str(Path(self._ca_file).expanduser())) if self._ca_file else True
                )
            req_to = min(float(self.request_timeout_s), max(12.0, self._early_live_s2_drain_s + 4.0))
            target_action_cands = 2
            worker_cancel = False

            def _task_stopped() -> bool:
                return worker_cancel or handle.drain_done_event.is_set() or _stopped()

            results: List[_ClassifiedReply] = []
            async with httpx.AsyncClient(**client_kwargs) as client:
                pending: set[asyncio.Task[Tuple[int, Optional[_ClassifiedReply], Optional[str]]]] = set()
                for idx, (ep_url, (pl, eff, tier, strat)) in enumerate(zip(race_eps, payloads_meta)):
                    t = asyncio.create_task(
                        self._stream_one(
                            client,
                            idx,
                            ep_url,
                            pl,
                            req_to,
                            _task_stopped,
                            history_env,
                            racer_effort=eff,
                            effort_tier=tier,
                            strategy_label=strat,
                        )
                    )
                    pending.add(t)
                dl = time.monotonic() + req_to
                try:
                    while pending:
                        if _stopped() or handle.drain_done_event.is_set() or time.monotonic() >= dl:
                            break
                        done_set, pending = await asyncio.wait(pending, timeout=0.05, return_when=asyncio.FIRST_COMPLETED)
                        for dt in done_set:
                            try:
                                _st, cls, _err = dt.result()
                            except (asyncio.CancelledError, Exception):
                                continue
                            if cls is not None and cls.kind == "action" and not _stopped():
                                cls.event["early_live_s2"] = True
                                cls.event["early_launch_id"] = handle.launch_id
                                results.append(cls)
                                with handle.ready_lock:
                                    if not handle.drain_done_event.is_set():
                                        handle.ready_cands.append(cls)
                        # CAG: 2-of-K early action return — as soon as >= 2 valid action candidates
                        # finish (when K > 2), immediately signal cancel on stragglers and return without blocking!
                        if len(payloads_meta) > target_action_cands and len(results) >= target_action_cands:
                            worker_cancel = True
                            break
                finally:
                    worker_cancel = True
                    for t in list(pending):
                        if not t.done():
                            t.cancel()
                    if pending:
                        try:
                            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=0.5)
                        except Exception:
                            pass
            if _stopped():
                return []
            results.sort(key=lambda c: (c.arrived_at, c.racer_idx))
            return results

        try:
            return asyncio.run(_run())
        except Exception:
            return []

    def _release_early_headstart_ctx(self, ctx: Optional[_EarlyHeadStartContext]) -> None:
        """CAG guard: Idempotently release consuming-handle ownership after live BoK finishes or aborts."""
        if ctx is None:
            return
        try:
            ctx.handle.drain_done_event.set()
        except Exception:
            pass
        try:
            ctx.handle.stop_event.set()
        except Exception:
            pass
        with self._early_s2_lock:
            if self._early_live_s2_consuming is ctx.handle:
                self._early_live_s2_consuming = None
        ctx.released = True

    def _try_consume_early_live_s2(
        self,
        messages: list[dict],
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
        *,
        allow_headstart: bool = False,
        _accounting_out: Optional[List[Callable[[], None]]] = None,
        _log_out: Optional[List[Dict[str, Any]]] = None,
        _cag_cas_out: Optional[List[Tuple[int, int, int]]] = None,
        _expected_turn_seq: Optional[int] = None,
        _expected_turn_epoch: Optional[int] = None,
    ) -> Tuple[Optional[Reply], List[_ClassifiedReply], Optional[_EarlyHeadStartContext]]:
        """guard/CAG: Strict fail-closed speculative Early Live-S2 consumption.

        - `>= 2` verified safe action candidates -> affirmative live post-motion RGB S1 commit `(Reply, [], None)`.
        - `1` verified safe IK-ok action candidate (when `allow_headstart=True` and `early_k >= 2`) -> NEVER commit raw;
          return `(None, [cand], hs_ctx)` keeping `_early_live_s2_consuming` ownership & freshness validation live across
          the `K-1` live BoK race (while cancelling remaining slow Early-S2 stragglers via `drain_done_event`).
        - `0` verified safe action candidates (or any state/epoch/safety/IK failure) -> fail closed `(None, [], None)`.
        """
        # CAG safety guard: Serialize ownership verification + handle detachment under `_acquire_cag_commit_lock`
        # when entry `(turn_seq, turn_epoch)` is provided, releasing locks immediately before awaiting inference!
        use_early_cas = _expected_turn_seq is not None or _expected_turn_epoch is not None
        early_cm = self._acquire_cag_commit_lock() if use_early_cas else contextlib.nullcontext()
        with early_cm:
            with self._conv_lock:
                if (
                    self._provisional_turn_token is not None
                    or (_expected_turn_seq is not None and self._turn_seq != _expected_turn_seq)
                    or (_expected_turn_epoch is not None and self._turn_epoch != _expected_turn_epoch)
                ):
                    return None, [], None
            with self._early_s2_lock:
                if self._early_s2_closed:
                    return None, [], None
                handle = self._early_live_s2_handle
                self._early_live_s2_handle = None
                if handle is None:
                    return None, [], None
                # guard: Keep handle registered while draining & verifying so cancel_early_live_s2 / shutdown can always cancel it!
                self._early_live_s2_consuming = handle

        handed_off_ctx = False

        def _reject_stale(reason: str = "") -> Tuple[Optional[Reply], List[_ClassifiedReply], Optional[_EarlyHeadStartContext]]:
            try:
                handle.drain_done_event.set()
            except Exception:
                pass
            try:
                handle.stop_event.set()
            except Exception:
                pass
            if handle.future is not None:
                try:
                    handle.future.cancel()
                except Exception:
                    pass
            with self._early_s2_lock:
                self._early_live_s2_rejected_stale += 1
                if reason:
                    self._record_early_s2_reject(reason, _locked=True)
            return None, [], None

        consume_entry_ts = time.monotonic()
        last_val_reason: List[str] = [""]
        pinned_sched_cas: List[Optional[Tuple[int, int, int]]] = [None]

        def _val_fail(reason: str) -> None:
            last_val_reason[0] = reason
            return None

        def _validate_fresh_now(expected_turn_seq: Optional[int] = None) -> Optional[
            Tuple[
                Dict[str, Any],
                str,
                Tuple[
                    Optional[bool],
                    Optional[Tuple[float, float, float]],
                    Dict[str, Optional[bool]],
                    Dict[str, Tuple[float, float, float]],
                ],
                Optional[Tuple[int, int, int]],
            ]
        ]:
            last_val_reason[0] = ""
            with self._early_s2_lock:
                if self._early_s2_closed:
                    return _val_fail("consume_closed_or_stopped")
            if stop() or handle.stop_event.is_set():
                return _val_fail("consume_closed_or_stopped")
            exp_tseq = handle.turn_seq if expected_turn_seq is None else expected_turn_seq
            if self._turn_seq != exp_tseq:
                return _val_fail("consume_epoch_or_turn_mismatch")
            cur_hard_epoch = self._read_cag_hard_epoch()
            if cur_hard_epoch is None or cur_hard_epoch != handle.hard_epoch:
                return _val_fail("consume_epoch_or_turn_mismatch")
            now_v = time.monotonic()
            # CAG: Pin `max_age_s` to consume-entry so stationary drain/S1 time does not spuriously expire fresh handles
            # (with a hard outer ceiling + post-drain/pre-commit state parity guards!).
            if (consume_entry_ts - handle.launched_ts) > self._early_live_s2_max_age_s:
                return _val_fail("consume_max_age")
            outer_max_age_s = max(25.0, self._early_live_s2_max_age_s + self._early_live_s2_drain_s + 10.0)
            if (now_v - handle.launched_ts) > outer_max_age_s:
                return _val_fail("consume_max_age")
            if now_v >= (deadline - 0.5):
                return _val_fail("consume_closed_or_stopped")

            # guard: Fetch ONE single authoritative snapshot when CAG enabled; fail closed on None / missing status / mismatch!
            _missing = object()
            snap_blocked: Any = _missing
            snap_reached: Any = _missing
            snap_in_motion: Any = _missing
            snap_pl: Any = None
            active_code_now = ""
            host_verified_motion_ok = False
            sched_cas_v: Optional[Tuple[int, int, int]] = None
            if self._cag_engine is not None and getattr(self._cag_engine, "enabled", False):
                sched_v = getattr(self._cag_engine, "scheduler", None)
                if sched_v is None:
                    return _val_fail("consume_outcome_seq")
                if bool(getattr(sched_v, "_closed", False)) or bool(getattr(sched_v, "_context_invalidated", False)):
                    return _val_fail("consume_epoch_or_turn_mismatch")
                try:
                    sched_snap_v = sched_v.latest_snapshot()
                except Exception:
                    return _val_fail("consume_outcome_seq")
                if sched_snap_v is None:
                    return _val_fail("consume_outcome_seq")
                snap_ep = getattr(sched_snap_v, "hard_epoch", _missing)
                # guard / CAG safety guard: Require exact nonnegative `int` ownership fields unconditionally!
                if (not self._valid_ownership_int(snap_ep)) or snap_ep != handle.hard_epoch:
                    return _val_fail("consume_epoch_or_turn_mismatch")
                has_sl_v = hasattr(sched_v, "_state_lock")
                has_ls_v = hasattr(sched_v, "_live_snap")
                is_real_sched_v = has_sl_v and has_ls_v
                if not is_real_sched_v:
                    # CAG safety guard: Apply the exact same capability policy as `_pin_enabled_cag_cas` — reject
                    # partial schedulers (e.g. `_live_snap` without `_state_lock`) or CAG opt-in without atomicity!
                    _cag_cfg_v = getattr(self._cag_engine, "config", None)
                    _w86_cfg_v = bool(
                        getattr(_cag_cfg_v, "depth2_chain_enabled", False)
                        or getattr(_cag_cfg_v, "allow_planned_release_handoff", False)
                    )
                    if has_sl_v or has_ls_v or _w86_cfg_v:
                        return _val_fail("consume_epoch_or_turn_mismatch")
                if is_real_sched_v:
                    snap_ts_v = getattr(sched_snap_v, "turn_seq", _missing)
                    snap_cseq_v = getattr(sched_snap_v, "committed_seq", _missing)
                    if (
                        (not self._valid_ownership_int(snap_ts_v))
                        or snap_ts_v != handle.turn_seq
                        or (not self._valid_ownership_int(snap_cseq_v))
                    ):
                        return _val_fail("consume_epoch_or_turn_mismatch")
                    cur_cas_v = (snap_ep, snap_ts_v, snap_cseq_v)
                    if pinned_sched_cas[0] is None:
                        pinned_sched_cas[0] = cur_cas_v
                    elif pinned_sched_cas[0] != cur_cas_v:
                        return _val_fail("consume_epoch_or_turn_mismatch")
                    sched_cas_v = pinned_sched_cas[0]
                active_code_now = str(getattr(sched_snap_v, "active_code", "") or "").strip()
                if not active_code_now or active_code_now != handle.active_code:
                    return _val_fail("consume_outcome_seq")
                # Also cross-check trailing assistant code in messages if present
                msg_code = ""
                for m_a in reversed(messages):
                    if not isinstance(m_a, Mapping) or str(m_a.get("role") or "").strip().lower() != "assistant":
                        continue
                    tcs_a = m_a.get("tool_calls")
                    if isinstance(tcs_a, list):
                        parts_a: List[str] = []
                        for tc_a in tcs_a:
                            if not isinstance(tc_a, Mapping):
                                continue
                            fn_a = tc_a.get("function")
                            if not isinstance(fn_a, Mapping):
                                continue
                            if str(fn_a.get("name") or "").strip().lower() not in ("python", "run_python", "exec_python"):
                                continue
                            raw_a = fn_a.get("arguments")
                            try:
                                parsed_a = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                            except Exception:
                                parsed_a = None
                            if isinstance(parsed_a, Mapping) and type(parsed_a.get("code")) is str and parsed_a["code"].strip():
                                parts_a.append(parsed_a["code"].strip())
                        msg_code = "\n".join(parts_a).strip()
                    break
                if msg_code and msg_code != handle.active_code:
                    return _val_fail("consume_outcome_seq")
                # CAG BUG-1 / CAG: Read authoritative `last_motion_blocked`/`last_motion_reached` (fallback legacy `blocked`/`reached`)
                # from ONE single atomic `sched_snap_v`; enforce strict causal binding to `handle.motion_seq`!
                raw_lm_blocked = getattr(sched_snap_v, "last_motion_blocked", _missing)
                raw_lm_reached = getattr(sched_snap_v, "last_motion_reached", _missing)
                raw_b_legacy = getattr(sched_snap_v, "blocked", _missing)
                raw_r_legacy = getattr(sched_snap_v, "reached", _missing)
                if raw_b_legacy is True or raw_r_legacy is False:
                    return _val_fail("consume_outcome_seq")
                snap_blocked = raw_lm_blocked if raw_lm_blocked is not _missing else raw_b_legacy
                snap_reached = raw_lm_reached if raw_lm_reached is not _missing else raw_r_legacy
                snap_in_motion = getattr(sched_snap_v, "is_in_motion", _missing)
                snap_pl = getattr(sched_snap_v, "progress_ledger", None)
                if snap_blocked is not False or snap_reached is not True:
                    return _val_fail("consume_outcome_seq")
                if snap_in_motion is not _missing and snap_in_motion is not False:
                    return _val_fail("consume_outcome_seq")
                raw_exact_outcome_seq = getattr(sched_snap_v, "last_motion_outcome_seq", _missing)
                raw_lm_seq = (
                    raw_exact_outcome_seq
                    if raw_exact_outcome_seq is not _missing
                    else getattr(sched_snap_v, "last_motion_seq", _missing)
                )
                raw_m_seq = getattr(sched_snap_v, "motion_seq", _missing)
                # guard / CAG: Unconditionally enforce strict positive int sequence parity whenever
                # `handle.motion_seq > 0` (every CAG-backed handle!) OR any sequence/outcome attr is present!
                if (
                    handle.motion_seq > 0
                    or raw_lm_blocked is not _missing
                    or raw_lm_reached is not _missing
                    or raw_lm_seq is not _missing
                    or raw_m_seq is not _missing
                ):
                    if (
                        type(raw_lm_seq) is not int
                        or raw_lm_seq <= 0
                        or type(raw_m_seq) is not int
                        or raw_m_seq <= 0
                        or raw_lm_seq != raw_m_seq
                        or (handle.motion_seq > 0 and raw_lm_seq != handle.motion_seq)
                    ):
                        return _val_fail("consume_outcome_seq")
                ok_sah_v, sched_ah_v = _parse_strict_arm_holding_map(
                    getattr(sched_snap_v, "arms_holding", None), allow_none_values=True
                )
                ok_sat_v, _sched_at_v = _parse_strict_arm_tcp_map(getattr(sched_snap_v, "arms_tcp", None))
                if not (ok_sah_v and ok_sat_v):
                    return _val_fail("consume_holding")
                # guard: Strictly require exact `last_motion_outcome_seq` (NEVER legacy `last_motion_seq` alias!) for neutral-only completion!
                host_verified_motion_ok = (
                    raw_lm_reached is True
                    and raw_lm_blocked is False
                    and snap_in_motion is False
                    and type(raw_exact_outcome_seq) is int
                    and raw_exact_outcome_seq > 0
                    and raw_exact_outcome_seq == raw_m_seq
                    and handle.motion_seq > 0
                    and raw_exact_outcome_seq == handle.motion_seq
                )
            else:
                # CAG safety guard: A CAG-launched handle (`handle.motion_seq > 0`) MUST fail closed if CAG becomes disabled/unavailable before consume!
                if handle.motion_seq > 0:
                    return _val_fail("consume_outcome_seq")
                sched_ah_v: Dict[str, Optional[bool]] = {}
                active_code_now = self._extract_active_action_code(messages)
                if not active_code_now or active_code_now != handle.active_code:
                    return _val_fail("consume_outcome_seq")

            if not self._has_positive_post_motion_tool_completion(
                messages,
                allow_host_verified_neutral_only=host_verified_motion_ok,
            ):
                return _val_fail("consume_tool_completion")

            post_info = self._collect_post_state_info(messages)
            with self._conv_lock:
                gw_pl = self._progress_ledger_snap
            pl_blocked_true = (isinstance(snap_pl, Mapping) and snap_pl.get("blocked") is True) or (
                isinstance(gw_pl, Mapping) and gw_pl.get("blocked") is True
            )
            pl_blocked_false = (isinstance(snap_pl, Mapping) and snap_pl.get("blocked") is False) or (
                isinstance(gw_pl, Mapping) and gw_pl.get("blocked") is False
            )
            pl_reached_false = (isinstance(snap_pl, Mapping) and snap_pl.get("reached") is False) or (
                isinstance(gw_pl, Mapping) and gw_pl.get("reached") is False
            )
            pl_reached_true = (isinstance(snap_pl, Mapping) and snap_pl.get("reached") is True) or (
                isinstance(gw_pl, Mapping) and gw_pl.get("reached") is True
            )
            if post_info.get("blocked") is True or pl_blocked_true:
                return _val_fail("consume_outcome_seq")
            if post_info.get("reached") is False or pl_reached_false:
                return _val_fail("consume_outcome_seq")
            # Fail closed unless authoritative status explicitly confirms NOT blocked and reached!
            if not (snap_blocked is False or post_info.get("blocked") is False or pl_blocked_false):
                return _val_fail("consume_outcome_seq")
            if not (snap_reached is True or post_info.get("reached") is True or pl_reached_true):
                return _val_fail("consume_outcome_seq")
            max_drift = min(0.06, self._early_live_s2_max_tcp_drift_m)
            # guard/CAG BUG-2B: Strict comparable proprioception allowing `Optional[bool]` (None = idle/unmeasured arm),
            # failing closed on any measured-arm holding flip, unexpected `None -> True` grasp, unknown/dup arm keys, or snapshot contradiction!
            post_holding = post_info.get("holding") if type(post_info.get("holding")) is bool else None
            post_tcp = _parse_finite_xyz_3(post_info.get("tcp_xyz"))
            ok_pah, post_ah = _parse_strict_arm_holding_map(post_info.get("arms_holding"), allow_none_values=True)
            ok_pat, post_at = _parse_strict_arm_tcp_map(post_info.get("arms_tcp"))
            if not ok_pah:
                return _val_fail("consume_holding")
            if not ok_pat:
                return _val_fail("consume_drift")

            # Cross-check snapshot arms_holding against launch & post_info (catch unexpected grasp or contradiction!)
            for ak, sv in sched_ah_v.items():
                if sv is True and handle.arms_holding.get(ak) is not True:
                    return _val_fail("consume_holding")
                if type(sv) is bool and ak in post_ah and type(post_ah[ak]) is bool and post_ah[ak] != sv:
                    return _val_fail("consume_holding")

            if handle.arms_tcp or handle.arms_holding:
                if not post_ah:
                    return _val_fail("consume_holding")
                if not post_at:
                    return _val_fail("consume_drift" if handle.arms_tcp else "consume_holding")
                for ak, hv in handle.arms_holding.items():
                    pv = post_ah.get(ak)
                    if hv is True:
                        if pv is not True:
                            return _val_fail("consume_holding")
                    elif hv is False:
                        if pv is not False:
                            return _val_fail("consume_holding")
                    else:
                        # hv is None (idle/unmeasured at launch): fail closed on unexpected grasp `None -> True`!
                        if pv is True or sched_ah_v.get(ak) is True:
                            return _val_fail("consume_holding")
                for ak, av in post_ah.items():
                    if ak not in handle.arms_holding and av is True:
                        return _val_fail("consume_holding")
                if handle.arms_tcp:
                    if set(post_at.keys()) != set(handle.arms_tcp.keys()):
                        return _val_fail("consume_drift")
                    for ak, hpt in handle.arms_tcp.items():
                        ppt = _parse_finite_xyz_3(post_at.get(ak))
                        if ppt is None or _xyz_dist_3(hpt, ppt) > max_drift:
                            return _val_fail("consume_drift")
            # guard: Decouple scalar `handle.holding` from `handle.tcp_xyz` so `holding=None -> post_holding=True` NEVER slips past when `tcp_xyz` is set!
            if handle.holding is not None:
                if post_holding is None or post_holding != handle.holding:
                    return _val_fail("consume_holding")
                if handle.holding is False and (
                    any(v is True for v in post_ah.values()) or any(v is True for v in sched_ah_v.values())
                ):
                    return _val_fail("consume_holding")
            elif not any(hv is True for hv in handle.arms_holding.values()) and post_holding is True:
                return _val_fail("consume_holding")
            if handle.tcp_xyz is not None:
                # CAG: On dual-arm setups, `handle.tcp_xyz` records the moving arm (e.g. `left`) while
                # `post_tcp` always aliases the default arm (`right`). Skip scalar comparison ONLY when
                # `handle.tcp_xyz` is an exact arm-copy alias (`<= 1e-4m`) of an arm `ak` in `handle.arms_tcp`
                # that stayed within `max_drift`, AND `post_tcp` (if present) is an exact arm-copy alias of `post_at`.
                alias_eps = 1e-4
                scalar_covered_by_arms = (
                    bool(handle.arms_tcp)
                    and any(
                        _xyz_dist_3(handle.tcp_xyz, hpt) <= alias_eps
                        and (ak in post_at)
                        and _xyz_dist_3(handle.tcp_xyz, post_at[ak]) <= max_drift
                        for ak, hpt in handle.arms_tcp.items()
                    )
                    and (
                        post_tcp is None
                        or any(_xyz_dist_3(post_tcp, ppt) <= alias_eps for ppt in post_at.values())
                    )
                )
                if not scalar_covered_by_arms:
                    if post_tcp is None or _xyz_dist_3(handle.tcp_xyz, post_tcp) > max_drift:
                        return _val_fail("consume_drift")
            return post_info, active_code_now, (post_holding, post_tcp, dict(post_ah), dict(post_at)), sched_cas_v

        try:
            # 1) Pre-drain validation
            pre_val = _validate_fresh_now()
            if pre_val is None:
                return _reject_stale(last_val_reason[0] or "consume_closed_or_stopped")

            # 2) Collect completed candidates (or bounded cooperative drain) + CAG incremental partial harvest!
            fut = handle.future
            if fut is None:
                return _reject_stale("consume_insufficient_cands")
            raw_cands: Optional[List[_ClassifiedReply]] = None
            if fut.done():
                try:
                    raw_cands = fut.result(timeout=0.0)
                except Exception:
                    raw_cands = None
            elif self._early_live_s2_drain_s > 0.0 and not stop():
                drain_end = min(
                    time.monotonic() + self._early_live_s2_drain_s,
                    deadline - 1.5,
                )
                while time.monotonic() < drain_end and not stop() and not handle.stop_event.is_set():
                    rem = max(0.0, drain_end - time.monotonic())
                    try:
                        raw_cands = fut.result(timeout=min(0.05, rem))
                        break
                    except concurrent.futures.TimeoutError:
                        continue
                    except Exception:
                        raw_cands = None
                        break
            # Stop any remaining slow in-flight Early-S2 stragglers cleanly without tripping external `stop_event`!
            with handle.ready_lock:
                handle.drain_done_event.set()
                if not raw_cands and not handle.stop_event.is_set() and not self._early_s2_closed:
                    partial_snap = list(handle.ready_cands)
                else:
                    partial_snap = []
            if partial_snap:
                partial_snap.sort(key=lambda c: (c.arrived_at, c.racer_idx))
                raw_cands = partial_snap
            if not raw_cands:
                return _reject_stale("consume_insufficient_cands")

            # 3) Post-drain revalidation (guard) BEFORE safety filtering, head-start merge, or S1!
            post_drain_val = _validate_fresh_now()
            if post_drain_val is None:
                return _reject_stale(last_val_reason[0] or "consume_closed_or_stopped")
            post_info, active_code, post_norm, _post_sched_cas = post_drain_val
            post_holding, post_tcp, post_ah, post_at = post_norm

            actions = [c for c in raw_cands if c.kind == "action"]
            if not actions:
                return _reject_stale("consume_insufficient_cands")

            # Anti-Replay & Holding Safety Gate
            from robodive_v3.contingency import (
                ContingencyOption,
                _is_stale_replay_option,
                _violates_holding_safety,
                extract_structured_actions,
            )

            hist_env = _extract_history_bindings(messages)
            act_actions = extract_structured_actions(active_code, history_env=hist_env)
            clean_at = dict(post_at)
            clean_ah: Dict[str, bool] = {k: v for k, v in post_ah.items() if type(v) is bool}
            safe_actions: List[_ClassifiedReply] = []
            for c in actions:
                tmp_opt = ContingencyOption(
                    option_id="ELS2",
                    scenario_label="nominal_success",
                    scenario_title="early_live_s2",
                    color_name="green",
                    code=c.code,
                    reply=c.reply,
                    kind=c.kind,
                    extracted_actions=extract_structured_actions(c.code, history_env=hist_env),
                    targets_xyz=tuple(c.targets_xyz),
                    angles_deg=c.angles_deg,
                    arm=c.arm,
                )
                if _is_stale_replay_option(
                    tmp_opt,
                    active_code=active_code,
                    active_actions=act_actions,
                    post_tcp_xyz=post_tcp,
                    arms_tcp=clean_at or None,
                    holding=post_holding,
                ):
                    continue
                if _violates_holding_safety(
                    tmp_opt,
                    holding=post_holding,
                    post_tcp_xyz=post_tcp,
                    arms_holding=clean_ah or None,
                    arms_tcp=clean_at or None,
                ):
                    continue
                safe_actions.append(c)
            actions = safe_actions
            if not actions:
                return _reject_stale("consume_insufficient_cands")

            actions = self._run_ik_prescreen(actions, strict_w86_ik=False)
            if not actions or all(isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is False for c in actions):
                return _reject_stale("consume_insufficient_cands")

            # guard: Require affirmative LIVE post-motion RGB S1 verification (NEVER commit blind / NEVER merge unverified!)
            if (self._decision2_client is None and self._bok_fallback_client is None) or self._render_overlay_fn is None:
                return _reject_stale("consume_insufficient_cands")

            # CAG: Zero-bypass Head-Start Merge when exactly 1 verified safe action candidate is ready at drain expiry!
            # Preserve CAG guard fail-closed invariant when launched with `early_k < 2` (`early_live_s2_k=1`),
            # AND CAG guard affirmative IK requirement whenever IK prescreen is active!
            if len(actions) < 2:
                hs_cand = actions[0]
                hs_ik_active = bool(self._ik_prescreen_enabled and self._ik_check_fn is not None)
                hs_ik_ok = (
                    (isinstance(hs_cand.ik_result, Mapping) and hs_cand.ik_result.get("ok") is True)
                    if hs_ik_active
                    else not (isinstance(hs_cand.ik_result, Mapping) and hs_cand.ik_result.get("ok") is False)
                )
                if not allow_headstart or handle.early_k < 2 or not hs_ik_ok:
                    return _reject_stale("consume_insufficient_cands")
                hs_saved_s = min(15.0, max(0.0, consume_entry_ts - handle.launched_ts))
                with self._early_s2_lock:
                    if (
                        self._early_s2_closed
                        or self._early_live_s2_consuming is not handle
                        or handle.stop_event.is_set()
                    ):
                        self._early_live_s2_rejected_stale += 1
                        self._record_early_s2_reject("consume_closed_or_stopped", _locked=True)
                        return None, [], None
                expected_live_turn_seq = handle.turn_seq + 1
                max_drift_hs = min(0.06, self._early_live_s2_max_tcp_drift_m)

                def _validate_hs_still_fresh() -> Optional[str]:
                    val_now = _validate_fresh_now(expected_turn_seq=expected_live_turn_seq)
                    if val_now is None:
                        return last_val_reason[0] or "consume_precommit_drift"
                    _fi, _fc, f_norm, _f_cas = val_now
                    f_holding, f_tcp, f_ah, f_at = f_norm
                    if f_holding != post_holding or f_ah != post_ah:
                        return "consume_precommit_drift"
                    if (f_tcp is None) != (post_tcp is None):
                        return "consume_precommit_drift"
                    if f_tcp is not None and post_tcp is not None and _xyz_dist_3(post_tcp, f_tcp) > max_drift_hs:
                        return "consume_precommit_drift"
                    if set(f_at.keys()) != set(post_at.keys()):
                        return "consume_precommit_drift"
                    for ak in post_at:
                        if _xyz_dist_3(post_at[ak], f_at[ak]) > max_drift_hs:
                            return "consume_precommit_drift"
                    return None

                hs_usage = hs_cand.reply.usage or {}
                self._total_prompt_tokens += int(hs_usage.get("prompt", 0) or 0)
                self._total_completion_tokens += int(hs_usage.get("completion", 0) or 0)
                hs_cand.event["early_live_s2_headstart"] = True
                hs_cand.event["early_live_s2_saved_s"] = round(hs_saved_s, 3)
                hs_ctx = _EarlyHeadStartContext(
                    handle=handle,
                    cand=hs_cand,
                    saved_s=hs_saved_s,
                    expected_turn_seq=expected_live_turn_seq,
                    validate_fn=_validate_hs_still_fresh,
                    cag_cas=pinned_sched_cas[0],
                )
                handed_off_ctx = True
                return None, [hs_cand], hs_ctx

            t_before_s1 = time.monotonic()
            if self._fallback_strategy == "deepest_reas":
                actions.sort(
                    key=lambda c: (
                        1 if (isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is True) else 0,
                        _reasoning_depth_key(c),
                    ),
                    reverse=True,
                )
            chosen = self._run_on_persistent_loop(
                self._select_action(
                    messages,
                    actions,
                    deadline=deadline,
                    allow_reject_none=True,
                    min_conf_for_accept=self._prefetch_min_conf,
                    _strict_w86_ik=False,
                )
            )
            if chosen is None:
                with self._early_s2_lock:
                    self._early_live_s2_s1_rejected += 1
                    self._record_early_s2_reject("consume_s1_replan", _locked=True)
                return None, [], None

            # 4) Final pre-commit revalidation + guard post-drain vs pre-commit state drift guard + atomic cancel-vs-commit!
            final_val = _validate_fresh_now()
            if final_val is None:
                return _reject_stale(last_val_reason[0] or "consume_precommit_drift")
            _final_info, _final_code, final_norm, final_sched_cas = final_val
            final_holding, final_tcp, final_ah, final_at = final_norm
            max_drift_final = min(0.06, self._early_live_s2_max_tcp_drift_m)
            if final_holding != post_holding or final_ah != post_ah:
                return _reject_stale("consume_precommit_drift")
            if (final_tcp is None) != (post_tcp is None):
                return _reject_stale("consume_precommit_drift")
            if final_tcp is not None and post_tcp is not None and _xyz_dist_3(post_tcp, final_tcp) > max_drift_final:
                return _reject_stale("consume_precommit_drift")
            if set(final_at.keys()) != set(post_at.keys()):
                return _reject_stale("consume_precommit_drift")
            for ak in post_at:
                if _xyz_dist_3(post_at[ak], final_at[ak]) > max_drift_final:
                    return _reject_stale("consume_precommit_drift")

            # Honest pre-consume overlap saved: exclude serial drain wait after `consume_entry_ts`!
            saved_s = min(15.0, max(0.0, min(consume_entry_ts, t_before_s1) - handle.launched_ts))
            with self._early_s2_lock:
                if (
                    self._early_s2_closed
                    or self._early_live_s2_consuming is not handle
                    or handle.stop_event.is_set()
                ):
                    self._early_live_s2_rejected_stale += 1
                    self._record_early_s2_reject("consume_closed_or_stopped", _locked=True)
                    return None, [], None
                self._early_live_s2_consuming = None
            usage = chosen.reply.usage or {}
            e_ptok_i = int(usage.get("prompt", 0) or 0)
            e_ctok_i = int(usage.get("completion", 0) or 0)
            ev = dict(chosen.event or {})
            ev["early_live_s2_hit"] = True
            ev["early_live_s2_saved_s"] = round(saved_s, 3)

            def _apply_early_hit_counters() -> None:
                with self._early_s2_lock:
                    self._early_live_s2_hits += 1
                    self._early_live_s2_wall_saved_s += saved_s
                self._overlap_saved_s += saved_s
                self._native_rtc_turns += 1
                self._action_turns += 1
                self._consec_perception_turns = 0
                self._sync_cag_perc_streak_pause()
                self._total_prompt_tokens += e_ptok_i
                self._total_completion_tokens += e_ctok_i

            if _cag_cas_out is not None and pinned_sched_cas[0] is not None:
                _cag_cas_out.append(pinned_sched_cas[0])
            if _accounting_out is not None:
                _accounting_out.append(_apply_early_hit_counters)
                if _log_out is not None:
                    _log_out.append(ev)
            else:
                _apply_early_hit_counters()
                self.log(ev)
            return chosen.reply, [], None
        finally:
            try:
                handle.drain_done_event.set()
            except Exception:
                pass
            if not handed_off_ctx:
                try:
                    handle.stop_event.set()
                except Exception:
                    pass
                with self._early_s2_lock:
                    if self._early_live_s2_consuming is handle:
                        self._early_live_s2_consuming = None

    def ask(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
        tool_choice: str = "auto",
    ) -> Reply:
        # CAG safety guard: Refcount `_in_live_ask_count` AND isolate per-invocation thread-local
        # request overrides (`slow_thinking_effort_override`, `compaction_override`, `ctx_max_tokens_override`)
        # so a same-thread reentrant `ask` can NEVER inherit an outer call's override!
        prev_tl_st = getattr(self._thread_local, "slow_thinking_effort_override", None)
        prev_tl_comp = getattr(self._thread_local, "compaction_override", None)
        prev_tl_ctx = getattr(self._thread_local, "ctx_max_tokens_override", None)
        self._thread_local.slow_thinking_effort_override = None
        self._thread_local.compaction_override = None
        self._thread_local.ctx_max_tokens_override = None
        with self._early_s2_lock:
            self._in_live_ask_count += 1
            self._in_live_ask = True
        try:
            return self._ask_impl(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
        finally:
            self._thread_local.slow_thinking_effort_override = prev_tl_st
            self._thread_local.compaction_override = prev_tl_comp
            self._thread_local.ctx_max_tokens_override = prev_tl_ctx
            with self._early_s2_lock:
                self._in_live_ask_count = max(0, self._in_live_ask_count - 1)
                self._in_live_ask = self._in_live_ask_count > 0

    def _pin_enabled_cag_cas(
        self, *, expected_turn_seq: Optional[int] = None
    ) -> Tuple[bool, Optional[Tuple[int, int, int]]]:
        """CAG safety guard: Pin an enabled real CAG scheduler's `(hard_epoch, turn_seq, committed_seq)`
        CAS tuple BEFORE speculative MC/prefetch selection, requiring exact `ts == expected_turn_seq` parity!"""
        cag = self._cag_engine
        if cag is None or not getattr(cag, "enabled", False):
            return False, None
        sched = getattr(cag, "scheduler", None)
        if sched is None:
            return True, None
        has_state_lock = hasattr(sched, "_state_lock")
        has_live_snap = hasattr(sched, "_live_snap")
        if not (has_state_lock and has_live_snap):
            # CAG safety guard: Reject enabled schedulers with partial atomic capabilities (e.g. `_live_snap` without
            # `_state_lock`) or when CAG opt-in flags are enabled; preserve ONLY default-OFF legacy mock schedulers!
            _cag_cfg_p = getattr(cag, "config", None)
            _w86_cfg_p = bool(
                getattr(_cag_cfg_p, "depth2_chain_enabled", False)
                or getattr(_cag_cfg_p, "allow_planned_release_handoff", False)
            )
            if has_state_lock or has_live_snap or _w86_cfg_p:
                return True, None
            return False, None
        with sched._state_lock:
            snap = getattr(sched, "_live_snap", None)
            armed = bool(getattr(sched, "armed", False))
            closed = bool(getattr(sched, "_closed", False))
            invalidated = bool(getattr(sched, "_context_invalidated", False))
            if closed or invalidated:
                return True, None
            if snap is None:
                return (armed or self._native_rtc_turns >= 1), None
            he = getattr(snap, "hard_epoch", None)
            ts = getattr(snap, "turn_seq", None)
            cs = getattr(snap, "committed_seq", None)
            if (
                self._valid_ownership_int(he)
                and self._valid_ownership_int(ts)
                and self._valid_ownership_int(cs)
                and (expected_turn_seq is None or (self._valid_ownership_int(expected_turn_seq) and ts == expected_turn_seq))
            ):
                return True, (he, ts, cs)
            return True, None

    def _ask_impl(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
        tool_choice: str = "auto",
    ) -> Reply:
        # CAG safety guard: Capture `ask_entry_turn_seq` BEFORE building local snapshots so a stalled
        # ask can NEVER rebase onto a newer turn during snapshot construction, and fail fast on same-thread reentry!
        cur_tid = threading.get_ident()
        with self._conv_lock:
            if self._cag_commit_owner_tid == cur_tid:
                raise GatewayError("reentrant ask() during active CAG commit", "reentrant_commit")
            if self._post_commit_owner_active:
                raise GatewayError("concurrent post-commit owner active during ask admission", "superseded")
            entry_ts_0 = self._turn_seq
            entry_ep_0 = self._turn_epoch
            prev_prov_tok = self._provisional_turn_token
        if prev_prov_tok is not None:
            # CAG safety guard: Verify stop & exact deadline viability (`1.0s` when parallel inference required,
            # else `0.1s`) BEFORE superseding an active provisional turn AND recheck under commit lock right before
            # `_rollback_turn_claim(prev_prov_tok)` so a stopped/non-viable ask can NEVER destroy a viable turn!
            parallel_required_sup = bool(
                self._k > 1
                and tools
                and tool_choice != "none"
                and not bool(getattr(self._thread_local, "compaction_override", False))
            )
            min_rem_sup = 1.0 if parallel_required_sup else 0.1
            if stop():
                raise GatewayError("stopped while waiting for the model", "stopped")
            if (not math.isfinite(deadline)) or (deadline - time.monotonic()) <= min_rem_sup:
                raise GatewayError("not enough time before the episode deadline", "deadline")
            # CAG safety guard: Hold commit lock across verification + rollback + post-rollback admission so if
            # the provisional owner committed or changed before we rolled it back, we fail closed (`superseded`)
            # instead of silently rebasing older messages onto a newly committed turn!
            with self._acquire_cag_commit_lock():
                if stop():
                    raise GatewayError("stopped while waiting for the model", "stopped")
                if (not math.isfinite(deadline)) or (deadline - time.monotonic()) <= min_rem_sup:
                    raise GatewayError("not enough time before the episode deadline", "deadline")
                with self._conv_lock:
                    if self._post_commit_owner_active:
                        raise GatewayError("concurrent post-commit owner active during ask admission", "superseded")
                    still_same_prov = (
                        self._provisional_turn_token == prev_prov_tok
                        and self._turn_seq == entry_ts_0
                        and self._turn_epoch == entry_ep_0
                    )
                if not still_same_prov:
                    raise GatewayError("concurrent provisional turn changed before ask admission", "superseded")
                self._rollback_turn_claim(prev_prov_tok)
                with self._conv_lock:
                    if self._provisional_turn_token is not None or self._post_commit_owner_active:
                        raise GatewayError("concurrent provisional turn active during ask admission", "superseded")
                    ask_entry_turn_seq = self._turn_seq
                    ask_entry_turn_epoch = self._turn_epoch
        else:
            ask_entry_turn_seq = entry_ts_0
            ask_entry_turn_epoch = entry_ep_0
        # CAG safety guard: Reject already-stopped asks BEFORE entering the outer CAG cleanup `try/finally` scope so
        # a stopped ask NEVER drops the current committed parent's Depth-2 chain without owning the turn!
        if stop():
            raise GatewayError("stopped while waiting for the model", "stopped")
        last_msgs_snap = tuple(dict(m) for m in messages)
        last_tools_snap = tuple(dict(t) for t in (tools or []))
        cag_head_start: List[_ClassifiedReply] = []
        cag_d2_handled = False
        cag_d2_dropped_ok: List[bool] = []
        cag_d2_drop_reason = "parent_not_committed"
        try:
            task_txt = _extract_task(messages)

            slow_thinking_active = False
            slow_claim_tok: Optional[Tuple[int, int]] = None
            slow_turn_seq = 0
            slow_claim_ep = 0
            if (
                self._streamer is not None
                and tools
                and tool_choice != "none"
                and not stop()
                and hasattr(self._streamer, "consume_slow_thinking_request")
            ):
                # CAG safety guard: Perform `consume_slow_thinking_request` AND provisional turn claim
                # atomically within ONE single commit-lock acquisition so no concurrent ask can steal the turn!
                try:
                    with self._acquire_cag_commit_lock():
                        with self._conv_lock:
                            slow_req_ok = (
                                self._provisional_turn_token is None
                                and self._turn_seq == ask_entry_turn_seq
                                and self._turn_epoch == ask_entry_turn_epoch
                                and (not self._streamer_context_unsynced)
                            )
                        if slow_req_ok:
                            try:
                                slow_thinking_active = bool(self._streamer.consume_slow_thinking_request())
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                raise
                            except Exception:
                                slow_thinking_active = False
                        if slow_thinking_active:
                            cag_d2_drop_reason = "live_s2_preempt"
                            slow_turn_seq, slow_claim_ep = self._claim_next_turn_seq(
                                ask_entry_turn_seq,
                                expected_base_turn_epoch=ask_entry_turn_epoch,
                                drop_d2_reason="live_s2_preempt",
                                last_msgs_snap=last_msgs_snap,
                                last_tools_snap=last_tools_snap,
                                provisional=True,
                                _commit_locked=True,
                            )
                            slow_claim_tok = (slow_turn_seq, slow_claim_ep)
                            cag_d2_handled = True
                            self.cancel_early_live_s2("slow_thinking")
                            if self._cag_engine is not None and hasattr(self._cag_engine, "cancel_pre_arrival_s1"):
                                try:
                                    self._cag_engine.cancel_pre_arrival_s1("cancel_other")
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc:
                                    self._warn_safe("cancel_pre_arrival_s1(slow_thinking) failed (%s)", type(exc).__name__)
                            _slow_init_prep_done = False
                            _slow_init_st_done = False
                            try:
                                self._sync_preparer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=slow_turn_seq,
                                    active_code="",
                                )
                                _slow_init_prep_done = True
                                self._sync_streamer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=slow_turn_seq,
                                    active_code="",
                                    cancel_and_clear=True,
                                )
                                _slow_init_st_done = True
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                if (not _slow_init_prep_done) and self._contingency_preparer is not None:
                                    self._preparer_context_unsynced = True
                                if (not _slow_init_st_done) and self._streamer is not None:
                                    self._streamer_context_unsynced = True
                                raise
                except BaseException:
                    if slow_claim_tok is not None:
                        self._rollback_turn_claim(slow_claim_tok)
                    raise

            if slow_thinking_active:
                try:
                    prev_st_effort = getattr(self._thread_local, "slow_thinking_effort_override", None)
                    t0 = time.monotonic()
                    try:
                        if self._slow_thinking_effort:
                            self._thread_local.slow_thinking_effort_override = self._slow_thinking_effort
                        reply = super().ask(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
                    finally:
                        el_s = max(0.0, time.monotonic() - t0)
                        self._thread_local.slow_thinking_effort_override = prev_st_effort
                    cls_slow = classify_reply(reply, history_env=_extract_history_bindings(messages))
                    with self._acquire_cag_commit_lock():
                        if stop():
                            raise GatewayError("stopped while waiting for the model", "stopped")
                        with self._conv_lock:
                            if self._turn_seq != slow_turn_seq or self._turn_epoch != slow_claim_ep:
                                raise GatewayError("stale slow-thinking turn superseded by newer commit", "superseded")
                        # CAG safety guard: Pre-parse token counts, commit scheduler context,
                        # invalidate scheduler if preparer/streamer fails, then mark committed & apply pure counters!
                        try:
                            slow_ptok = int((reply.usage or {}).get("prompt", 0) or 0)
                        except (TypeError, ValueError, OverflowError):
                            slow_ptok = 0
                        try:
                            slow_ctok = int((reply.usage or {}).get("completion", 0) or 0)
                        except (TypeError, ValueError, OverflowError):
                            slow_ctok = 0
                        slow_owned_cag: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None
                        slow_cag_tel_cbs: List[Callable[[], None]] = []
                        if self._cag_engine is not None:
                            slow_owned_cag = self._sync_cag_after_live_turn(
                                last_msgs_snap,
                                last_tools_snap,
                                task_txt=task_txt,
                                cls_reply=cls_slow,
                                el_s=el_s,
                                turn_seq=slow_turn_seq,
                                expected_turn_epoch=slow_claim_ep,
                                _commit_locked=True,
                                _post_commit_out=slow_cag_tel_cbs,
                            )
                        try:
                            self._finalize_live_turn_atomic(
                                slow_turn_seq,
                                last_msgs_snap,
                                last_tools_snap,
                                claim_epoch=slow_claim_ep,
                                owned_cag=slow_owned_cag,
                                task_txt=task_txt,
                                active_code=cls_slow.code,
                            )
                        except BaseException:
                            if self._cag_engine is not None and slow_owned_cag is not None:
                                self._invalidate_scheduler_if_owned(
                                    self._get_cag_scheduler(),
                                    "live_commit_aborted",
                                    expected_hard_epoch=slow_owned_cag[0],
                                    expected_turn_seq=slow_owned_cag[1],
                                    expected_committed_seq=slow_owned_cag[2],
                                )
                            raise
                        slow_claim_tok = None
                        # CAG safety guard: Apply ALL pure committed counters (incl. `_llm_race_wall_s`)
                        # IMMEDIATELY after finalization (before fallible telemetry/producer callbacks)!
                        self._llm_race_wall_s += el_s
                        self._slow_thinking_turns += 1
                        self._native_rtc_turns += 1
                        self._total_prompt_tokens += slow_ptok
                        self._total_completion_tokens += slow_ctok
                        if cls_slow.kind == "action":
                            self._action_turns += 1
                            self._consec_perception_turns = 0
                        elif cls_slow.kind == "perception":
                            self._perception_turns += 1
                            self._consec_perception_turns += 1
                            self._consec_perc_max = max(self._consec_perc_max, self._consec_perception_turns)
                        self._sync_cag_perc_streak_pause()
                        _slow_prep_done = False
                        _slow_st_done = False
                        try:
                            for tel_cb in slow_cag_tel_cbs:
                                tel_cb()
                            self._sync_preparer_context_isolated(
                                last_msgs_snap,
                                last_tools_snap,
                                task_txt=task_txt,
                                turn_seq=slow_turn_seq,
                                active_code=cls_slow.code,
                                reset_consec=True,
                                s2_latency_s=el_s,
                            )
                            _slow_prep_done = True
                            if not self._preparer_context_unsynced:
                                try:
                                    self._maybe_early_launch_mc(last_msgs_snap, last_tools_snap, task_txt, cls_slow, stop=stop)
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc_elms:
                                    self._warn_safe("post-commit slow early launch mc failed (%s)", type(exc_elms).__name__)
                            self._sync_streamer_context_isolated(
                                last_msgs_snap,
                                last_tools_snap,
                                task_txt=task_txt,
                                turn_seq=slow_turn_seq,
                                active_code=cls_slow.code,
                                cancel_and_clear=False,
                            )
                            _slow_st_done = True
                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                            if (not _slow_prep_done) and self._contingency_preparer is not None:
                                self._preparer_context_unsynced = True
                            if (not _slow_st_done) and self._streamer is not None:
                                self._streamer_context_unsynced = True
                            self._abort_post_commit_cancelled_locked(owned_cag=slow_owned_cag)
                            raise
                        else:
                            with self._conv_lock:
                                self._committed_context_delivered = True
                        finally:
                            with self._conv_lock:
                                self._post_commit_owner_active = False
                    return reply
                except BaseException:
                    if slow_claim_tok is not None:
                        self._rollback_turn_claim(slow_claim_tok)
                    raise

            if (
                self._cag_engine is not None
                and getattr(self._cag_engine, "enabled", False)
                and tools
                and tool_choice != "none"
                and not stop()
            ):
                cag_acct_cbs: List[Callable[[], None]] = []
                cag_log_evs: List[Dict[str, Any]] = []
                cag_sel_tseq: List[int] = []
                cag_sel_he: List[int] = []
                cag_sel_cseq: List[int] = []
                (
                    cag_reply,
                    cag_code,
                    cag_source,
                    cag_head_start,
                    chosen_cag_cand,
                    chosen_cag_ws,
                ) = self._try_consume_cag_with_meta(
                    messages,
                    deadline,
                    stop=stop,
                    _accounting_out=cag_acct_cbs,
                    _log_out=cag_log_evs,
                    _d2_dropped_ok_out=cag_d2_dropped_ok,
                    _sel_turn_seq_out=cag_sel_tseq,
                    _sel_hard_epoch_out=cag_sel_he,
                    _sel_committed_seq_out=cag_sel_cseq,
                    _expected_base_turn_seq=ask_entry_turn_seq,
                    _expected_base_turn_epoch=ask_entry_turn_epoch,
                )
                if cag_reply is not None:
                    from robodive_v3.contingency import _extract_code_summary, extract_structured_actions

                    # CAG safety guard: Serialize CAG commit under `_acquire_cag_commit_lock`,
                    # verify `(turn_seq, turn_epoch)` & selection snapshot's exact `(hard_epoch, turn_seq, committed_seq)`!
                    cag_stale_turn = False
                    with self._acquire_cag_commit_lock():
                        with self._conv_lock:
                            cur_cag_ts = self._turn_seq
                            cur_cag_ep = self._turn_epoch
                        expected_sel_ts = cag_sel_tseq[0] if cag_sel_tseq else (ask_entry_turn_seq + 1)
                        cag_hit_eng = self._cag_engine
                        cag_hit_sched = self._get_cag_scheduler(cag_hit_eng)
                        cag_sched_detached_c = bool(
                            cag_hit_eng is None
                            or not getattr(cag_hit_eng, "enabled", False)
                            or cag_hit_sched is None
                        )
                        cur_sched_snap_c = None if cag_sched_detached_c else cag_hit_sched.latest_snapshot()
                        # CAG safety guard: Require BOTH `_state_lock` AND `_live_snap` (fail closed whenever
                        # CAG opt-in is active OR either attribute is missing on a real/partial scheduler — zero
                        # non-atomic fallback; preserve legacy default-OFF `bf007c3` mock path ONLY when all CAG
                        # features are OFF and scheduler is a plain mock without `_state_lock`/`_live_snap`!).
                        _cag_cfg_c = getattr(cag_hit_eng, "config", None) if cag_hit_eng is not None else None
                        cag_w86_optin_c = bool(
                            getattr(_cag_cfg_c, "depth2_chain_enabled", False)
                            or getattr(_cag_cfg_c, "allow_planned_release_handoff", False)
                        )
                        has_sched_lock_c = bool(cag_hit_sched is not None and hasattr(cag_hit_sched, "_state_lock"))
                        has_live_snap_c = bool(cag_hit_sched is not None and hasattr(cag_hit_sched, "_live_snap"))
                        is_real_sched_c = bool(has_sched_lock_c and has_live_snap_c)
                        missing_atomic_cag_cap = (cag_w86_optin_c or has_sched_lock_c or has_live_snap_c) and (not is_real_sched_c)
                        _attr_missing = object()
                        cand_he_raw = (
                            getattr(chosen_cag_cand, "hard_epoch", _attr_missing)
                            if chosen_cag_cand is not None
                            else _attr_missing
                        )
                        if cand_he_raw is _attr_missing:
                            eff_cand_he = (cag_sel_he[0] if cag_sel_he else None) if (not is_real_sched_c) else None
                        else:
                            eff_cand_he = cand_he_raw if self._valid_ownership_int(cand_he_raw) else None
                        sched_ts_raw = (
                            getattr(cur_sched_snap_c, "turn_seq", _attr_missing)
                            if cur_sched_snap_c is not None
                            else _attr_missing
                        )
                        if sched_ts_raw is _attr_missing:
                            sched_ts_ok = not is_real_sched_c
                        else:
                            sched_ts_ok = self._valid_ownership_int(sched_ts_raw) and (sched_ts_raw == cur_cag_ts)
                        cand_ts_raw = (
                            getattr(chosen_cag_cand, "turn_seq", _attr_missing)
                            if chosen_cag_cand is not None
                            else _attr_missing
                        )
                        next_cand_ts = cur_cag_ts + 1
                        if cand_ts_raw is _attr_missing:
                            cand_ts_ok = not is_real_sched_c
                        elif type(cand_ts_raw) is not int or cand_ts_raw <= 0:
                            cand_ts_ok = False
                        elif cag_hit_eng is not None and hasattr(cag_hit_eng, "_cand_turn_provenance_ok"):
                            cand_ts_ok = bool(cag_hit_eng._cand_turn_provenance_ok(chosen_cag_cand, next_cand_ts))
                        else:
                            cand_ts_ok = cand_ts_raw in (cur_cag_ts, next_cand_ts)
                        # CAG safety guard: On real schedulers, require exact nonnegative `int` selection
                        # `committed_seq` parity so no intervening context replacement can be silently overwritten!
                        eff_sel_cseq: Optional[int] = cag_sel_cseq[0] if cag_sel_cseq else None
                        cur_cseq_c = getattr(cur_sched_snap_c, "committed_seq", None) if cur_sched_snap_c is not None else None
                        sel_cseq_ok = (not is_real_sched_c) or (
                            self._valid_ownership_int(eff_sel_cseq)
                            and cur_sched_snap_c is not None
                            and self._valid_ownership_int(cur_cseq_c)
                            and cur_cseq_c == eff_sel_cseq
                        )
                        snap_he_raw_c = (
                            getattr(cur_sched_snap_c, "hard_epoch", _attr_missing)
                            if cur_sched_snap_c is not None
                            else _attr_missing
                        )
                        legacy_no_he_c = (
                            (not is_real_sched_c)
                            and (not cag_w86_optin_c)
                            and (cand_he_raw is _attr_missing)
                            and (snap_he_raw_c is _attr_missing)
                        )
                        he_mismatch_c = (not legacy_no_he_c) and (
                            (not self._valid_ownership_int(eff_cand_he))
                            or (not self._valid_ownership_int(snap_he_raw_c))
                            or snap_he_raw_c != eff_cand_he
                        )
                        sel_he_ok = (not is_real_sched_c) or (
                            bool(cag_sel_he)
                            and self._valid_ownership_int(eff_cand_he)
                            and self._valid_ownership_int(cag_sel_he[0])
                            and eff_cand_he == cag_sel_he[0]
                        )
                        sched_invalid_or_he = (
                            cag_sched_detached_c
                            or missing_atomic_cag_cap
                            or cur_sched_snap_c is None
                            or bool(getattr(cag_hit_sched, "_context_invalidated", False))
                            or he_mismatch_c
                            or (not sel_he_ok)
                            or (not sched_ts_ok)
                            or (not cand_ts_ok)
                            or (not sel_cseq_ok)
                        )
                        if stop():
                            cag_d2_handled = True
                            raise GatewayError("stopped while waiting for the model", "stopped")
                        if expected_sel_ts != cur_cag_ts + 1 or cur_cag_ep != ask_entry_turn_epoch:
                            cag_stale_turn = True
                            cag_d2_handled = True
                        elif sched_invalid_or_he:
                            cag_stale_turn = True
                            cag_d2_handled = False
                        else:
                            next_turn_seq = cur_cag_ts + 1
                            snap_committed_cag: Any = None
                            verified_cag_owned: Optional[Tuple[int, int, int]] = None
                            cag_committed_ok = False
                            try:
                                ucc_kw: Dict[str, Any] = {
                                    "task_description": task_txt,
                                    "turn_seq": next_turn_seq,
                                    "active_code": cag_code,
                                    "active_summary": _extract_code_summary(cag_code) if cag_code else "",
                                    "active_actions": extract_structured_actions(cag_code) if cag_code else (),
                                    "committed": True,
                                }
                                # CAG safety guard: For real schedulers (`_state_lock` present), NEVER degrade silently
                                # to an unconditional write — require atomic `(expected_hard_epoch, expected_turn_seq, expected_committed_seq)`
                                # anchored to the SELECTION snapshot's `committed_seq`!
                                if is_real_sched_c:
                                    if (
                                        eff_sel_cseq is None
                                        or _callable_accepts_kwarg(
                                            cag_hit_sched.update_conversation_context, "expected_hard_epoch"
                                        )
                                        is not True
                                        or _callable_accepts_kwarg(
                                            cag_hit_sched.update_conversation_context, "expected_turn_seq"
                                        )
                                        is not True
                                        or _callable_accepts_kwarg(
                                            cag_hit_sched.update_conversation_context, "expected_committed_seq"
                                        )
                                        is not True
                                    ):
                                        cag_stale_turn = True
                                        cag_d2_handled = False
                                        snap_committed_cag = None
                                    else:
                                        ucc_kw["expected_hard_epoch"] = int(eff_cand_he)
                                        ucc_kw["expected_turn_seq"] = int(cur_cag_ts)
                                        ucc_kw["expected_committed_seq"] = int(eff_sel_cseq)
                                        snap_committed_cag = cag_hit_sched.update_conversation_context(
                                            last_msgs_snap,
                                            last_tools_snap,
                                            **ucc_kw,
                                        )
                                else:
                                    snap_committed_cag = cag_hit_sched.update_conversation_context(
                                        last_msgs_snap,
                                        last_tools_snap,
                                        **ucc_kw,
                                    )
                                if is_real_sched_c and snap_committed_cag is None:
                                    cag_stale_turn = True
                                    cag_d2_handled = False
                                else:
                                    # CAG safety guard: Validate exact `type(v) is int` (no bool/str/float/None coercion) on `snap_committed_cag`!
                                    sc_he = (
                                        getattr(snap_committed_cag, "hard_epoch", None)
                                        if snap_committed_cag is not None
                                        else None
                                    )
                                    sc_ts = (
                                        getattr(snap_committed_cag, "turn_seq", None)
                                        if snap_committed_cag is not None
                                        else None
                                    )
                                    sc_cseq = (
                                        getattr(snap_committed_cag, "committed_seq", None)
                                        if snap_committed_cag is not None
                                        else None
                                    )
                                    if is_real_sched_c and (
                                        (not self._valid_ownership_int(sc_he))
                                        or (not self._valid_ownership_int(sc_ts))
                                        or (not self._valid_ownership_int(sc_cseq))
                                        or sc_he != eff_cand_he
                                        or sc_ts != next_turn_seq
                                    ):
                                        cag_d2_drop_reason = "parent_epoch_or_turn"
                                        raise GatewayError("CAG commit returned malformed scheduler metadata", "superseded")
                                    # CAG safety guard: Record verified ownership tuple ONLY after all returned metadata
                                    # & expected ownership checks pass so abort invalidation NEVER touches a rejected turn!
                                    if (
                                        self._valid_ownership_int(sc_he)
                                        and self._valid_ownership_int(sc_ts)
                                        and self._valid_ownership_int(sc_cseq)
                                        and (eff_cand_he is None or sc_he == eff_cand_he)
                                        and sc_ts == next_turn_seq
                                    ):
                                        verified_cag_owned = (sc_he, sc_ts, sc_cseq)
                                    self.cancel_early_live_s2("cag_hit")
                                    cag_nc_kw: Dict[str, Any] = {"turn_seq": next_turn_seq, "source": cag_source}
                                    if (
                                        type(eff_cand_he) is int
                                        and _callable_accepts_kwarg(
                                            cag_hit_eng.note_cell_committed, "expected_hard_epoch"
                                        )
                                        is True
                                    ):
                                        cag_nc_kw["expected_hard_epoch"] = eff_cand_he
                                    if (
                                        type(sc_cseq) is int
                                        and sc_cseq >= 0
                                        and _callable_accepts_kwarg(
                                            cag_hit_eng.note_cell_committed, "expected_committed_seq"
                                        )
                                        is True
                                    ):
                                        cag_nc_kw["expected_committed_seq"] = sc_cseq
                                    cell_idx = cag_hit_eng.note_cell_committed(**cag_nc_kw)
                                    # CAG safety guard: Stage CAG-hit timeline emission and revalidate scheduler
                                    # attachment after callbacks so mid-call detachment fails closed without AttributeError!
                                    cag_tl_t_now = time.monotonic()
                                    _cag_hit_attached = (
                                        self._cag_engine is cag_hit_eng
                                        and getattr(cag_hit_eng, "enabled", False)
                                        and self._get_cag_scheduler(cag_hit_eng) is cag_hit_sched
                                    )
                                    cag_tl_snap_m = (
                                        snap_committed_cag
                                        if snap_committed_cag is not None
                                        else (cag_hit_sched.latest_snapshot() if _cag_hit_attached else None)
                                    )
                                    _raw_tl_mseq = getattr(cag_tl_snap_m, "motion_seq", 0)
                                    cag_tl_mseq = _raw_tl_mseq if type(_raw_tl_mseq) is int else 0
                                    cag_tl_cell_idx = cell_idx
                                    # CAG safety guard: Re-verify scheduler attachment & epoch/turn/committed_seq
                                    # with exact `type(v) is int` checks AFTER post-commit callbacks!
                                    if is_real_sched_c:
                                        if not _cag_hit_attached:
                                            cag_d2_drop_reason = "parent_epoch_or_turn"
                                            raise GatewayError("CAG commit invalidated concurrently before return", "superseded")
                                        mid_snap_c = cag_hit_sched.latest_snapshot()
                                        mid_he_c = getattr(mid_snap_c, "hard_epoch", None) if mid_snap_c is not None else None
                                        mid_ts_c = getattr(mid_snap_c, "turn_seq", None) if mid_snap_c is not None else None
                                        mid_cseq_c = getattr(mid_snap_c, "committed_seq", None) if mid_snap_c is not None else None
                                        if (
                                            mid_snap_c is None
                                            or bool(getattr(cag_hit_sched, "_closed", False))
                                            or bool(getattr(cag_hit_sched, "_context_invalidated", False))
                                            or type(mid_he_c) is not int
                                            or type(mid_ts_c) is not int
                                            or type(mid_cseq_c) is not int
                                            or mid_he_c != eff_cand_he
                                            or mid_ts_c != next_turn_seq
                                            or mid_cseq_c != sc_cseq
                                        ):
                                            cag_d2_drop_reason = "parent_epoch_or_turn"
                                            raise GatewayError("CAG commit invalidated concurrently before return", "superseded")
                                    cag_d2_commit_ok = False
                                    if hasattr(self._cag_engine, "on_cag_turn_committed"):
                                        try:
                                            oc_kw: Dict[str, Any] = {
                                                "turn_seq": next_turn_seq,
                                                "wall_saved_s": chosen_cag_ws,
                                            }
                                            if (
                                                type(eff_cand_he) is int
                                                and _callable_accepts_kwarg(
                                                    self._cag_engine.on_cag_turn_committed, "expected_hard_epoch"
                                                )
                                                is True
                                            ):
                                                oc_kw["expected_hard_epoch"] = eff_cand_he
                                            if (
                                                type(sc_cseq) is int
                                                and sc_cseq >= 0
                                                and _callable_accepts_kwarg(
                                                    self._cag_engine.on_cag_turn_committed, "expected_committed_seq"
                                                )
                                                is True
                                            ):
                                                oc_kw["expected_committed_seq"] = sc_cseq
                                            self._cag_engine.on_cag_turn_committed(chosen_cag_cand, **oc_kw)
                                            cag_d2_handled = True
                                            cag_d2_commit_ok = True
                                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                            cag_d2_drop_reason = "parent_exception"
                                            raise
                                        except Exception as exc:
                                            self._warn_safe("on_cag_turn_committed failed (%s)", type(exc).__name__)
                                            cag_d2_drop_reason = "parent_exception"
                                            if hasattr(self._cag_engine, "drop_depth2"):
                                                try:
                                                    self._cag_engine.drop_depth2("parent_exception")
                                                    cag_d2_dropped_ok.append(True)
                                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                                    raise
                                                except Exception as exc_d2:
                                                    self._warn_safe("drop_depth2(commit_err) failed (%s)", type(exc_d2).__name__)
                                                    raise GatewayError(
                                                        "Depth-2 cleanup failed after CAG commit error", "superseded"
                                                    ) from exc_d2
                                            else:
                                                raise GatewayError(
                                                    "Depth-2 commit failed with no drop_depth2 fallback", "superseded"
                                                ) from exc
                                    elif hasattr(self._cag_engine, "drop_depth2"):
                                        # CAG safety guard: Engines implementing `drop_depth2` without
                                        # `on_cag_turn_committed` MUST confirm Depth-2 drop BEFORE `_turn_seq` advances!
                                        try:
                                            self._cag_engine.drop_depth2("parent_not_committed")
                                            cag_d2_handled = True
                                            cag_d2_dropped_ok.append(True)
                                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                            cag_d2_drop_reason = "parent_exception"
                                            raise
                                        except Exception as exc_d2:
                                            self._warn_safe("drop_depth2(no_commit_hook) failed (%s)", type(exc_d2).__name__)
                                            cag_d2_drop_reason = "parent_exception"
                                            raise GatewayError(
                                                "Depth-2 cleanup failed on CAG commit", "superseded"
                                            ) from exc_d2
                                    # CAG safety guard: Pre-convert metadata BEFORE atomic commit, then verify final
                                    # scheduler state AND commit gateway turn ATOMICALLY inside `_state_lock -> _conv_lock`
                                    # so `invalidate_hard` can NEVER race the final commit!
                                    exec_rid_c = (
                                        str(chosen_cag_cand.req_id)
                                        if (cag_d2_commit_ok and chosen_cag_cand is not None)
                                        else None
                                    )
                                    exec_he_c = (
                                        sc_he
                                        if (cag_d2_commit_ok and type(sc_he) is int and sc_he >= 0)
                                        else None
                                    )
                                    if is_real_sched_c:
                                        if (
                                            self._cag_engine is not cag_hit_eng
                                            or not getattr(cag_hit_eng, "enabled", False)
                                            or self._get_cag_scheduler(cag_hit_eng) is not cag_hit_sched
                                        ):
                                            cag_d2_drop_reason = "parent_epoch_or_turn"
                                            cag_d2_handled = False
                                            raise GatewayError("CAG commit invalidated concurrently before return", "superseded")
                                        with cag_hit_sched._state_lock:
                                            fin_snap_c = cag_hit_sched._live_snap
                                            fin_he_c = getattr(fin_snap_c, "hard_epoch", None) if fin_snap_c is not None else None
                                            fin_ts_c = getattr(fin_snap_c, "turn_seq", None) if fin_snap_c is not None else None
                                            fin_cseq_c = getattr(fin_snap_c, "committed_seq", None) if fin_snap_c is not None else None
                                            if (
                                                fin_snap_c is None
                                                or bool(getattr(cag_hit_sched, "_closed", False))
                                                or bool(getattr(cag_hit_sched, "_context_invalidated", False))
                                                or type(fin_he_c) is not int
                                                or type(fin_ts_c) is not int
                                                or type(fin_cseq_c) is not int
                                                or fin_he_c != eff_cand_he
                                                or fin_ts_c != next_turn_seq
                                                or fin_cseq_c != sc_cseq
                                            ):
                                                cag_d2_drop_reason = "parent_epoch_or_turn"
                                                cag_d2_handled = False
                                                raise GatewayError("CAG commit invalidated concurrently before return", "superseded")
                                            with self._conv_lock:
                                                self._turn_seq = next_turn_seq
                                                self._last_messages = last_msgs_snap
                                                self._last_tools = last_tools_snap
                                                self._last_executed_cag_req_id = exec_rid_c
                                                self._last_executed_cag_turn_seq = next_turn_seq
                                                self._last_executed_cag_hard_epoch = exec_he_c
                                                self._mark_turn_committed_locked(
                                                    next_turn_seq,
                                                    last_msgs_snap,
                                                    last_tools_snap,
                                                    task_txt=task_txt,
                                                    active_code=cag_code,
                                                )
                                    else:
                                        # Pure legacy default-OFF mock scheduler path (neither `_state_lock` nor `_live_snap`
                                        # nor CAG opt-in active): preserve exact `bf007c3` mock behavior.
                                        with self._conv_lock:
                                            self._turn_seq = next_turn_seq
                                            self._last_messages = last_msgs_snap
                                            self._last_tools = last_tools_snap
                                            self._last_executed_cag_req_id = exec_rid_c
                                            self._last_executed_cag_turn_seq = next_turn_seq
                                            self._last_executed_cag_hard_epoch = exec_he_c
                                            self._mark_turn_committed_locked(
                                                next_turn_seq,
                                                last_msgs_snap,
                                                last_tools_snap,
                                                task_txt=task_txt,
                                                active_code=cag_code,
                                            )
                                    cag_committed_ok = True
                            except BaseException:
                                if verified_cag_owned is not None:
                                    self._invalidate_scheduler_if_owned(
                                        cag_hit_sched,
                                        "cag_commit_aborted",
                                        expected_hard_epoch=verified_cag_owned[0],
                                        expected_turn_seq=verified_cag_owned[1],
                                        expected_committed_seq=verified_cag_owned[2],
                                    )
                                raise
                            if cag_committed_ok:
                                # CAG safety guard: Apply pure committed counters FIRST, then telemetry/logs and
                                # coexisting producer syncs (marking any unfinished producer unsynced on CancelledError)!
                                for acct_cb in cag_acct_cbs:
                                    acct_cb()
                                _cag_prep_done = False
                                _cag_st_done = False
                                try:
                                    try:
                                        self._cag_engine.timeline.log_s0(
                                            event="cell",
                                            cell_idx=cag_tl_cell_idx,
                                            turn_seq=next_turn_seq,
                                            motion_seq=cag_tl_mseq,
                                            op="cell",
                                            t_start=cag_tl_t_now,
                                            t_end=cag_tl_t_now,
                                            steps=0,
                                            source=cag_source,
                                        )
                                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                        raise
                                    except Exception as exc_tl:
                                        self._warn_safe("cag post-commit timeline failed (%s)", type(exc_tl).__name__)
                                    for lev in cag_log_evs:
                                        try:
                                            self.log(lev)
                                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                            raise
                                        except Exception as exc_log:
                                            self._warn_safe("cag post-commit log failed (%s)", type(exc_log).__name__)
                                    self._sync_preparer_context_isolated(
                                        last_msgs_snap,
                                        last_tools_snap,
                                        task_txt=task_txt,
                                        turn_seq=next_turn_seq,
                                        active_code=cag_code,
                                        invalidate_first=True,
                                    )
                                    _cag_prep_done = True
                                    self._sync_streamer_context_isolated(
                                        last_msgs_snap,
                                        last_tools_snap,
                                        task_txt=task_txt,
                                        turn_seq=next_turn_seq,
                                        active_code=cag_code,
                                        cancel_and_clear=True,
                                    )
                                    _cag_st_done = True
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    if (not _cag_prep_done) and self._contingency_preparer is not None:
                                        self._preparer_context_unsynced = True
                                    if (not _cag_st_done) and self._streamer is not None:
                                        self._streamer_context_unsynced = True
                                    # CAG safety guard: Reply was not delivered — independently clear
                                    # committed parent identity, drop Depth-2, AND invalidate scheduler & producers in
                                    # `finally:` so even `drop_depth2` raising `CancelledError` never skips cleanup!
                                    cag_owned_tuple: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = (
                                        verified_cag_owned
                                    )
                                    try:
                                        try:
                                            with self._conv_lock:
                                                if (
                                                    self._turn_seq == next_turn_seq
                                                    and self._last_executed_cag_turn_seq == next_turn_seq
                                                    and self._last_executed_cag_req_id == exec_rid_c
                                                ):
                                                    self._last_executed_cag_req_id = None
                                                    self._last_executed_cag_hard_epoch = None
                                                    self._committed_last_cag_req_id = None
                                                    self._committed_last_cag_hard_epoch = None
                                        except Exception:
                                            pass
                                        if hasattr(self._cag_engine, "drop_depth2"):
                                            try:
                                                self._cag_engine.drop_depth2("parent_exception")
                                            except Exception:
                                                pass
                                    finally:
                                        self._abort_post_commit_cancelled_locked(
                                            owned_cag=cag_owned_tuple,
                                            reason="cag_commit_aborted",
                                        )
                                    raise
                                else:
                                    with self._conv_lock:
                                        self._committed_context_delivered = True
                                finally:
                                    with self._conv_lock:
                                        self._post_commit_owner_active = False
                                return cag_reply
                    if cag_stale_turn:
                        # CAG safety guard: A newer concurrent turn already committed; NEVER fall through with stale
                        # messages to increment `_turn_seq` and drop the newer turn's Depth-2 chain!
                        raise GatewayError("stale concurrent CAG turn superseded by newer commit", "superseded")
                # CAG safety guard: Relinquish outer cleanup ownership ONLY if inner `drop_depth2` explicitly succeeded!
                if cag_d2_dropped_ok:
                    cag_d2_handled = True
        except BaseException:
            cag_d2_drop_reason = "parent_exception"
            raise
        finally:
            if (
                (not cag_d2_handled)
                and (not cag_d2_dropped_ok)
                and self._cag_engine is not None
                and hasattr(self._cag_engine, "drop_depth2")
            ):
                self._drop_depth2_if_turn_current(
                    cag_d2_drop_reason,
                    expected_turn_seq=ask_entry_turn_seq,
                    expected_turn_epoch=ask_entry_turn_epoch,
                )

        mc_head_start: List[_ClassifiedReply] = list(cag_head_start)
        if (
            self._contingency_preparer is not None
            and getattr(self._contingency_preparer, "enabled", False)
            and tools
            and tool_choice != "none"
            and not stop()
        ):
            # CAG safety guard: Pin enabled real CAG scheduler ownership CAS tuple (matching `ask_entry_turn_seq`)
            # BEFORE MC selection and propagate onto reusable MC head-start candidates!
            mc_need_cag_cas, mc_cag_cas = self._pin_enabled_cag_cas(expected_turn_seq=ask_entry_turn_seq)
            if not (mc_need_cag_cas and mc_cag_cas is None):
                mc_acct_cbs: List[Callable[[], None]] = []
                mc_log_evs: List[Dict[str, Any]] = []
                mc_reply, mc_code, cont_head_start = self._try_consume_contingency(
                    messages,
                    deadline,
                    stop=stop,
                    _accounting_out=mc_acct_cbs,
                    _log_out=mc_log_evs,
                    _expected_turn_seq=ask_entry_turn_seq,
                    _expected_turn_epoch=ask_entry_turn_epoch,
                )
                if cont_head_start:
                    if mc_cag_cas is not None:
                        for _hc_m in cont_head_start:
                            _hc_m.event["cag_hard_epoch"] = mc_cag_cas[0]
                            _hc_m.event["cag_turn_seq"] = mc_cag_cas[1]
                            _hc_m.event["cag_committed_seq"] = mc_cag_cas[2]
                    mc_head_start.extend(cont_head_start)
                if mc_reply is not None:
                    req_mc_he = mc_cag_cas[0] if mc_cag_cas is not None else None
                    req_mc_ts = mc_cag_cas[1] if mc_cag_cas is not None else None
                    req_mc_cseq = mc_cag_cas[2] if mc_cag_cas is not None else None
                    cls_mc = classify_reply(mc_reply, history_env=_extract_history_bindings(messages))
                    mc_claim_tok: Optional[Tuple[int, int]] = None
                    try:
                        with self._acquire_cag_commit_lock():
                            if stop():
                                raise GatewayError("stopped while waiting for the model", "stopped")
                            mc_turn_seq, mc_claim_ep = self._claim_next_turn_seq(
                                ask_entry_turn_seq,
                                expected_base_turn_epoch=ask_entry_turn_epoch,
                                drop_d2_reason="parent_not_committed",
                                last_msgs_snap=last_msgs_snap,
                                last_tools_snap=last_tools_snap,
                                provisional=True,
                                _commit_locked=True,
                            )
                            mc_claim_tok = (mc_turn_seq, mc_claim_ep)
                            self.cancel_early_live_s2("mc_hit")
                            # CAG safety guard: Enforce pinned CAG CAS ownership on MC-hit & commit atomically!
                            mc_owned_cag: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None
                            mc_cag_tel_cbs: List[Callable[[], None]] = []
                            if self._cag_engine is not None:
                                mc_owned_cag = self._sync_cag_after_live_turn(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    cls_reply=cls_mc,
                                    el_s=0.0,
                                    turn_seq=mc_turn_seq,
                                    expected_turn_epoch=mc_claim_ep,
                                    expected_hard_epoch=req_mc_he,
                                    expected_turn_seq=req_mc_ts,
                                    expected_committed_seq=req_mc_cseq,
                                    source="mc_hit",
                                    record_latency=False,
                                    _commit_locked=True,
                                    _post_commit_out=mc_cag_tel_cbs,
                                )
                            try:
                                self._finalize_live_turn_atomic(
                                    mc_turn_seq,
                                    last_msgs_snap,
                                    last_tools_snap,
                                    claim_epoch=mc_claim_ep,
                                    owned_cag=mc_owned_cag,
                                    req_cag_he=req_mc_he,
                                    task_txt=task_txt,
                                    active_code=mc_code,
                                )
                            except BaseException:
                                if self._cag_engine is not None and mc_owned_cag is not None:
                                    self._invalidate_scheduler_if_owned(
                                        self._get_cag_scheduler(),
                                        "live_commit_aborted",
                                        expected_hard_epoch=mc_owned_cag[0],
                                        expected_turn_seq=mc_owned_cag[1],
                                        expected_committed_seq=mc_owned_cag[2],
                                    )
                                raise
                            mc_claim_tok = None
                            # CAG safety guard: Apply pure committed counters BEFORE fallible telemetry/producer callbacks!
                            for acct_cb in mc_acct_cbs:
                                acct_cb()
                            _mc_prep_done = False
                            _mc_st_done = False
                            try:
                                for tel_cb in mc_cag_tel_cbs:
                                    tel_cb()
                                for lev_m in mc_log_evs:
                                    try:
                                        self.log(lev_m)
                                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                        raise
                                    except Exception as exc_lm:
                                        self._warn_safe("mc post-commit log failed (%s)", type(exc_lm).__name__)
                                # CAG safety guard: Isolate each post-commit producer callback independently so no ordinary
                                # exception can drop delivery of an already-committed reply!
                                self._sync_preparer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=mc_turn_seq,
                                    active_code=mc_code,
                                )
                                _mc_prep_done = True
                                if not self._preparer_context_unsynced:
                                    try:
                                        self._maybe_early_launch_mc(
                                            last_msgs_snap,
                                            last_tools_snap,
                                            task_txt,
                                            cls_mc,
                                            stop=stop,
                                        )
                                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                        raise
                                    except Exception as exc_elmc:
                                        self._warn_safe("post-commit early launch mc failed (%s)", type(exc_elmc).__name__)
                                self._sync_streamer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=mc_turn_seq,
                                    active_code=mc_code,
                                    cancel_and_clear=True,
                                )
                                _mc_st_done = True
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                if (not _mc_prep_done) and self._contingency_preparer is not None:
                                    self._preparer_context_unsynced = True
                                if (not _mc_st_done) and self._streamer is not None:
                                    self._streamer_context_unsynced = True
                                self._abort_post_commit_cancelled_locked(owned_cag=mc_owned_cag)
                                raise
                            else:
                                with self._conv_lock:
                                    self._committed_context_delivered = True
                            finally:
                                with self._conv_lock:
                                    self._post_commit_owner_active = False
                        return mc_reply
                    except BaseException:
                        if mc_claim_tok is not None:
                            self._rollback_turn_claim(mc_claim_tok)
                        raise

        head_start_actions: List[_ClassifiedReply] = list(mc_head_start)
        if (self._streamer is not None or self._prefetch_selector_fn is not None) and tools and tool_choice != "none" and not stop():
            # CAG safety guard: Pin enabled real CAG scheduler ownership CAS tuple (matching `ask_entry_turn_seq`)
            # BEFORE prefetch selection and propagate onto reusable prefetch head-start candidates!
            pf_need_cag_cas, pf_cag_cas = self._pin_enabled_cag_cas(expected_turn_seq=ask_entry_turn_seq)
            if not (pf_need_cag_cas and pf_cag_cas is None):
                pf_acct_cbs: List[Callable[[], None]] = []
                pf_log_evs: List[Dict[str, Any]] = []
                prefetched, pf_head_start = self._try_consume_prefetch(
                    messages,
                    deadline,
                    stop=stop,
                    _accounting_out=pf_acct_cbs,
                    _log_out=pf_log_evs,
                    _expected_turn_seq=ask_entry_turn_seq,
                    _expected_turn_epoch=ask_entry_turn_epoch,
                )
                if prefetched is not None:
                    req_pf_he = pf_cag_cas[0] if pf_cag_cas is not None else None
                    req_pf_ts = pf_cag_cas[1] if pf_cag_cas is not None else None
                    req_pf_cseq = pf_cag_cas[2] if pf_cag_cas is not None else None
                    cls_pf = classify_reply(prefetched, history_env=_extract_history_bindings(messages))
                    pf_code = cls_pf.code
                    pf_claim_tok: Optional[Tuple[int, int]] = None
                    try:
                        with self._acquire_cag_commit_lock():
                            if stop():
                                raise GatewayError("stopped while waiting for the model", "stopped")
                            pf_turn_seq, pf_claim_ep = self._claim_next_turn_seq(
                                ask_entry_turn_seq,
                                expected_base_turn_epoch=ask_entry_turn_epoch,
                                drop_d2_reason="parent_not_committed",
                                last_msgs_snap=last_msgs_snap,
                                last_tools_snap=last_tools_snap,
                                provisional=True,
                                _commit_locked=True,
                            )
                            pf_claim_tok = (pf_turn_seq, pf_claim_ep)
                            self.cancel_early_live_s2("prefetch_hit")
                            # CAG safety guard: Enforce pinned CAG CAS ownership on prefetch-hit & commit atomically!
                            pf_owned_cag: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None
                            pf_cag_tel_cbs: List[Callable[[], None]] = []
                            if self._cag_engine is not None:
                                pf_owned_cag = self._sync_cag_after_live_turn(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    cls_reply=cls_pf,
                                    el_s=0.0,
                                    turn_seq=pf_turn_seq,
                                    expected_turn_epoch=pf_claim_ep,
                                    expected_hard_epoch=req_pf_he,
                                    expected_turn_seq=req_pf_ts,
                                    expected_committed_seq=req_pf_cseq,
                                    source="prefetch_hit",
                                    record_latency=False,
                                    _commit_locked=True,
                                    _post_commit_out=pf_cag_tel_cbs,
                                )
                            try:
                                self._finalize_live_turn_atomic(
                                    pf_turn_seq,
                                    last_msgs_snap,
                                    last_tools_snap,
                                    claim_epoch=pf_claim_ep,
                                    owned_cag=pf_owned_cag,
                                    req_cag_he=req_pf_he,
                                    task_txt=task_txt,
                                    active_code=pf_code,
                                )
                            except BaseException:
                                if self._cag_engine is not None and pf_owned_cag is not None:
                                    self._invalidate_scheduler_if_owned(
                                        self._get_cag_scheduler(),
                                        "live_commit_aborted",
                                        expected_hard_epoch=pf_owned_cag[0],
                                        expected_turn_seq=pf_owned_cag[1],
                                        expected_committed_seq=pf_owned_cag[2],
                                    )
                                raise
                            pf_claim_tok = None
                            # CAG safety guard: Apply pure committed counters BEFORE fallible telemetry/producer callbacks!
                            for acct_cb in pf_acct_cbs:
                                acct_cb()
                            _pf_st_done = False
                            _pf_prep_done = False
                            try:
                                for tel_cb in pf_cag_tel_cbs:
                                    tel_cb()
                                for lev_pf in pf_log_evs:
                                    try:
                                        self.log(lev_pf)
                                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                        raise
                                    except Exception as exc_lpf:
                                        self._warn_safe("prefetch post-commit log failed (%s)", type(exc_lpf).__name__)
                                # CAG safety guard: Isolate each post-commit producer callback independently!
                                self._sync_streamer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=pf_turn_seq,
                                    active_code=pf_code,
                                    cancel_and_clear=False,
                                )
                                _pf_st_done = True
                                self._sync_preparer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=pf_turn_seq,
                                    active_code=pf_code,
                                )
                                _pf_prep_done = True
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                if (not _pf_st_done) and self._streamer is not None:
                                    self._streamer_context_unsynced = True
                                if (not _pf_prep_done) and self._contingency_preparer is not None:
                                    self._preparer_context_unsynced = True
                                self._abort_post_commit_cancelled_locked(owned_cag=pf_owned_cag)
                                raise
                            else:
                                with self._conv_lock:
                                    self._committed_context_delivered = True
                            finally:
                                with self._conv_lock:
                                    self._post_commit_owner_active = False
                        return prefetched
                    except BaseException:
                        if pf_claim_tok is not None:
                            self._rollback_turn_claim(pf_claim_tok)
                        raise
                if pf_head_start:
                    if pf_cag_cas is not None:
                        for _hc_p in pf_head_start:
                            _hc_p.event["cag_hard_epoch"] = pf_cag_cas[0]
                            _hc_p.event["cag_turn_seq"] = pf_cag_cas[1]
                            _hc_p.event["cag_committed_seq"] = pf_cag_cas[2]
                    head_start_actions.extend(pf_head_start)

        early_hs_ctx: Optional[_EarlyHeadStartContext] = None
        try:
            if self._early_live_s2_enabled and tools and tool_choice != "none" and not stop():
                eff_hs_k = self._k
                if self._admission is not None:
                    try:
                        eff_hs_k = max(1, min(self._k, int(self._admission.target_k())))
                    except Exception:
                        eff_hs_k = self._k
                can_early_hs = len(head_start_actions) < max(0, eff_hs_k - 2)
                early_acct_cbs: List[Callable[[], None]] = []
                early_log_evs: List[Dict[str, Any]] = []
                early_cag_cas: List[Tuple[int, int, int]] = []
                early_reply, early_head_start, early_hs_ctx = self._try_consume_early_live_s2(
                    messages,
                    deadline,
                    stop=stop,
                    allow_headstart=can_early_hs,
                    _accounting_out=early_acct_cbs,
                    _log_out=early_log_evs,
                    _cag_cas_out=early_cag_cas,
                    _expected_turn_seq=ask_entry_turn_seq,
                    _expected_turn_epoch=ask_entry_turn_epoch,
                )
                if early_reply is not None:
                    cls_early = classify_reply(early_reply, history_env=_extract_history_bindings(messages))
                    # CAG safety guard: Carry verified scheduler CAS ownership tuple
                    # through Early Live-S2 commit so concurrent `invalidate_hard` can NEVER commit stale actions!
                    _ehs_e, early_hs_ctx = early_hs_ctx, None
                    self._release_early_headstart_ctx(_ehs_e)
                    req_early_he = early_cag_cas[0][0] if early_cag_cas else None
                    req_early_ts = early_cag_cas[0][1] if early_cag_cas else None
                    req_early_cseq = early_cag_cas[0][2] if early_cag_cas else None
                    early_claim_tok: Optional[Tuple[int, int]] = None
                    try:
                        with self._acquire_cag_commit_lock():
                            if stop():
                                raise GatewayError("stopped while waiting for the model", "stopped")
                            early_turn_seq, early_claim_ep = self._claim_next_turn_seq(
                                ask_entry_turn_seq,
                                expected_base_turn_epoch=ask_entry_turn_epoch,
                                drop_d2_reason="live_s2_preempt",
                                last_msgs_snap=last_msgs_snap,
                                last_tools_snap=last_tools_snap,
                                provisional=True,
                                _commit_locked=True,
                            )
                            early_claim_tok = (early_turn_seq, early_claim_ep)
                            early_owned_cag: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None
                            early_cag_tel_cbs: List[Callable[[], None]] = []
                            if self._cag_engine is not None:
                                _early_sched_chk = getattr(self._cag_engine, "scheduler", None)
                                _early_cag_cfg = getattr(self._cag_engine, "config", None)
                                _early_w86_enabled = bool(
                                    getattr(self._cag_engine, "enabled", False)
                                    and (
                                        getattr(_early_cag_cfg, "depth2_chain_enabled", False)
                                        or getattr(_early_cag_cfg, "allow_planned_release_handoff", False)
                                    )
                                )
                                if getattr(self._cag_engine, "enabled", False) and req_early_he is None:
                                    if (
                                        _early_sched_chk is None
                                        or hasattr(_early_sched_chk, "_state_lock")
                                        or hasattr(_early_sched_chk, "_live_snap")
                                        or _early_w86_enabled
                                    ):
                                        raise GatewayError("early live S2 missing verified scheduler CAS tuple", "superseded")
                                early_owned_cag = self._sync_cag_after_live_turn(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    cls_reply=cls_early,
                                    el_s=0.0,
                                    turn_seq=early_turn_seq,
                                    expected_turn_epoch=early_claim_ep,
                                    expected_hard_epoch=req_early_he,
                                    expected_turn_seq=req_early_ts,
                                    expected_committed_seq=req_early_cseq,
                                    source="early_live_s2",
                                    record_latency=(not _early_w86_enabled),
                                    _commit_locked=True,
                                    _post_commit_out=early_cag_tel_cbs,
                                )
                            try:
                                self._finalize_live_turn_atomic(
                                    early_turn_seq,
                                    last_msgs_snap,
                                    last_tools_snap,
                                    claim_epoch=early_claim_ep,
                                    owned_cag=early_owned_cag,
                                    req_cag_he=req_early_he,
                                    task_txt=task_txt,
                                    active_code=cls_early.code,
                                )
                            except BaseException:
                                if self._cag_engine is not None and early_owned_cag is not None:
                                    self._invalidate_scheduler_if_owned(
                                        self._get_cag_scheduler(),
                                        "live_commit_aborted",
                                        expected_hard_epoch=early_owned_cag[0],
                                        expected_turn_seq=early_owned_cag[1],
                                        expected_committed_seq=early_owned_cag[2],
                                    )
                                raise
                            early_claim_tok = None
                            # CAG safety guard: Apply pure committed counters BEFORE fallible telemetry/producer callbacks!
                            for acct_cb in early_acct_cbs:
                                acct_cb()
                            _early_prep_done = False
                            _early_st_done = False
                            try:
                                for tel_cb in early_cag_tel_cbs:
                                    tel_cb()
                                for lev_e in early_log_evs:
                                    try:
                                        self.log(lev_e)
                                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                        raise
                                    except Exception as exc_le:
                                        self._warn_safe("early post-commit log failed (%s)", type(exc_le).__name__)
                                # CAG safety guard: Isolate each post-commit producer callback independently!
                                self._sync_preparer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=early_turn_seq,
                                    active_code=cls_early.code,
                                )
                                _early_prep_done = True
                                self._sync_streamer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=early_turn_seq,
                                    active_code=cls_early.code,
                                    cancel_and_clear=False,
                                )
                                _early_st_done = True
                            except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                if (not _early_prep_done) and self._contingency_preparer is not None:
                                    self._preparer_context_unsynced = True
                                if (not _early_st_done) and self._streamer is not None:
                                    self._streamer_context_unsynced = True
                                self._abort_post_commit_cancelled_locked(owned_cag=early_owned_cag)
                                raise
                            else:
                                with self._conv_lock:
                                    self._committed_context_delivered = True
                            finally:
                                with self._conv_lock:
                                    self._post_commit_owner_active = False
                        return early_reply
                    except BaseException:
                        if early_claim_tok is not None:
                            self._rollback_turn_claim(early_claim_tok)
                        raise
                if early_head_start:
                    head_start_actions.extend(early_head_start)
            else:
                self.cancel_early_live_s2(
                    "non_action_turn",
                    expected_turn_seq=ask_entry_turn_seq,
                    expected_turn_epoch=ask_entry_turn_epoch,
                )

            live_claim_tok: Optional[Tuple[int, int]] = None
            try:
                with self._acquire_cag_commit_lock():
                    live_turn_seq, live_claim_ep = self._claim_next_turn_seq(
                        ask_entry_turn_seq,
                        expected_base_turn_epoch=ask_entry_turn_epoch,
                        last_msgs_snap=last_msgs_snap,
                        last_tools_snap=last_tools_snap,
                        provisional=True,
                        _commit_locked=True,
                    )
                    live_claim_tok = (live_turn_seq, live_claim_ep)
                    _live_init_prep_done = False
                    _live_init_st_done = False
                    try:
                        self._sync_preparer_context_isolated(
                            last_msgs_snap,
                            last_tools_snap,
                            task_txt=task_txt,
                            turn_seq=live_turn_seq,
                            active_code="",
                        )
                        _live_init_prep_done = True
                        # BUG-V3.2-1: Immediately push conv_wire/tools + new turn_seq into streamer so bg thread fires!
                        self._sync_streamer_context_isolated(
                            last_msgs_snap,
                            last_tools_snap,
                            task_txt=task_txt,
                            turn_seq=live_turn_seq,
                            active_code="",
                            cancel_and_clear=True,
                        )
                        _live_init_st_done = True
                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                        if (not _live_init_prep_done) and self._contingency_preparer is not None:
                            self._preparer_context_unsynced = True
                        if (not _live_init_st_done) and self._streamer is not None:
                            self._streamer_context_unsynced = True
                        raise

                if self._k <= 1 or not tools or tool_choice == "none":
                    is_compaction = (not tools) or (tool_choice == "none")
                    t0 = time.monotonic()
                    prev_override = getattr(self._thread_local, "compaction_override", None)
                    prev_ctx_ov = getattr(self._thread_local, "ctx_max_tokens_override", None)
                    _cag_paused_single = False
                    if self._cag_engine is not None and getattr(self._cag_engine, "enabled", False):
                        # CAG safety guard: Verify turn ownership, fail closed on `drop_depth2`,
                        # refcount `_cag_live_pause_depth`, and resume immediately if `pause_for_live_s2` raises!
                        with self._acquire_cag_commit_lock():
                            with self._conv_lock:
                                if self._turn_seq != live_turn_seq or self._turn_epoch != live_claim_ep:
                                    raise GatewayError("stale single-live turn superseded by newer commit", "superseded")
                            if hasattr(self._cag_engine, "drop_depth2"):
                                try:
                                    self._cag_engine.drop_depth2("live_s2_preempt")
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc_ds:
                                    self._warn_safe("drop_depth2(live_s2_preempt) failed (%s)", type(exc_ds).__name__)
                                    raise GatewayError("Depth-2 cleanup failed before single-live fallback", "superseded") from exc_ds
                            _sched_single_p = self._get_cag_scheduler()
                            if self._cag_live_pause_depth == 0 and _sched_single_p is not None and hasattr(_sched_single_p, "pause_for_live_s2"):
                                try:
                                    _sched_single_p.pause_for_live_s2()
                                    self._cag_resume_pending = False
                                except BaseException:
                                    self._cag_resume_pending = True
                                    try:
                                        if hasattr(_sched_single_p, "resume_after_live_s2"):
                                            _sched_single_p.resume_after_live_s2()
                                        self._cag_resume_pending = False
                                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                        raise
                                    except Exception:
                                        pass
                                    raise
                            if _sched_single_p is not None and hasattr(_sched_single_p, "pause_for_live_s2"):
                                self._cag_live_pause_tokens.add((live_turn_seq, live_claim_ep))
                                self._cag_live_pause_depth = len(self._cag_live_pause_tokens)
                                _cag_paused_single = True
                    try:
                        if is_compaction:
                            # spec Compaction Guard: disable thinking tokens + cap <=2048 so compaction
                            # completes in ~2s with real summary text (never 2048/2048 empty reasoning truncation)!
                            self._compaction_guard_applied += 1
                            self._thread_local.compaction_override = {
                                "reasoning_effort": self._compaction_effort,
                                "max_tokens": self._compaction_max_tokens,
                                "enable_thinking": False,
                            }
                        try:
                            reply = super().ask(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
                        except GatewayError as exc:
                            try:
                                eff_base = int(self.max_tokens) if (self.max_tokens is not None and int(self.max_tokens) > 0) else 0
                            except (TypeError, ValueError):
                                eff_base = 0
                            if is_compaction:
                                cur_mt_val = min(eff_base, self._compaction_max_tokens) if eff_base > 0 else self._compaction_max_tokens
                            elif self._max_tokens_cap > 0 and self._k > 1 and eff_base > 0:
                                cur_mt_val = min(eff_base, self._max_tokens_cap)
                            else:
                                cur_mt_val = eff_base or 8192
                            shrunk = _parse_ctx_overflow_max_tokens(str(exc), cur_mt_val)
                            if shrunk is not None and not stop() and (deadline - time.monotonic()) > 1.5:
                                self._ctx_overflow_retries += 1
                                self._thread_local.ctx_max_tokens_override = shrunk
                                reply = super().ask(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
                            else:
                                raise
                    finally:
                        self._thread_local.compaction_override = prev_override
                        self._thread_local.ctx_max_tokens_override = prev_ctx_ov
                        if _cag_paused_single and self._cag_engine is not None:
                            with self._acquire_cag_commit_lock():
                                self._release_cag_live_pause_locked((live_turn_seq, live_claim_ep))
                    el_s = max(0.0, time.monotonic() - t0)
                    cls_single = classify_reply(reply, history_env=_extract_history_bindings(messages))
                    reply_code = cls_single.code
                    # CAG safety guard: Pre-parse tokens, commit scheduler context,
                    # invalidate scheduler if preparer/streamer fails, then mark committed & record counters!
                    try:
                        single_ptok = int((reply.usage or {}).get("prompt", 0) or 0)
                    except (TypeError, ValueError, OverflowError):
                        single_ptok = 0
                    try:
                        single_ctok = int((reply.usage or {}).get("completion", 0) or 0)
                    except (TypeError, ValueError, OverflowError):
                        single_ctok = 0
                    _ehs_s, early_hs_ctx = early_hs_ctx, None
                    self._release_early_headstart_ctx(_ehs_s)
                    with self._acquire_cag_commit_lock():
                        if stop():
                            raise GatewayError("stopped while waiting for the model", "stopped")
                        with self._conv_lock:
                            if self._turn_seq != live_turn_seq or self._turn_epoch != live_claim_ep:
                                raise GatewayError("stale single-live turn superseded by newer commit", "superseded")
                        single_owned_cag: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None
                        single_cag_tel_cbs: List[Callable[[], None]] = []
                        if self._cag_engine is not None and not is_compaction:
                            single_owned_cag = self._sync_cag_after_live_turn(
                                last_msgs_snap,
                                last_tools_snap,
                                task_txt=task_txt,
                                cls_reply=cls_single,
                                el_s=el_s,
                                turn_seq=live_turn_seq,
                                expected_turn_epoch=live_claim_ep,
                                _commit_locked=True,
                                _post_commit_out=single_cag_tel_cbs,
                            )
                        elif is_compaction and self._cag_engine is not None and getattr(self._cag_engine, "enabled", False):
                            # CAG safety guard: Explicitly invalidate obsolete pre-compaction CAG scheduler context!
                            _sched_comp = self._get_cag_scheduler()
                            if _sched_comp is not None:
                                try:
                                    _sched_comp.invalidate_hard("compaction")
                                    if getattr(self._cag_engine, "consumer", None) is not None:
                                        self._cag_engine.consumer.reset_consec()
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc_ci:
                                    self._warn_safe("compaction CAG invalidate_hard failed (%s)", type(exc_ci).__name__)
                        try:
                            self._finalize_live_turn_atomic(
                                live_turn_seq,
                                last_msgs_snap,
                                last_tools_snap,
                                claim_epoch=live_claim_ep,
                                owned_cag=single_owned_cag,
                                cag_synced=(not is_compaction),
                                task_txt=task_txt,
                                active_code=reply_code,
                            )
                        except BaseException:
                            if self._cag_engine is not None and (not is_compaction) and single_owned_cag is not None:
                                self._invalidate_scheduler_if_owned(
                                    self._get_cag_scheduler(),
                                    "live_commit_aborted",
                                    expected_hard_epoch=single_owned_cag[0],
                                    expected_turn_seq=single_owned_cag[1],
                                    expected_committed_seq=single_owned_cag[2],
                                )
                            raise
                        live_claim_tok = None
                        # CAG safety guard: Apply pure committed counters BEFORE telemetry (do NOT credit
                        # `pending_hs_acct_cbs` on single-live since `super.ask` never arbitrates head-start cands!).
                        self._llm_race_wall_s += el_s
                        self._native_rtc_turns += 1
                        self._total_prompt_tokens += single_ptok
                        self._total_completion_tokens += single_ctok
                        if not is_compaction:
                            # CAG safety guard: Gate single-live action/perception streak accounting on the exact same
                            # CAG activation predicate as `_apply_fb_counters` so default-OFF keeps `bf007c3` parity!
                            _single_cag_cfg = getattr(self._cag_engine, "config", None) if self._cag_engine is not None else None
                            _single_w86_active = bool(
                                self._bok_fast_if_high_s > 0.0
                                or self._turn1_require_high
                                or self._turn1_wait_s > 0.0
                                or self._fast_perc_escalate_wait
                                or (
                                    self._cag_engine is not None
                                    and getattr(self._cag_engine, "enabled", False)
                                    and (
                                        getattr(_single_cag_cfg, "depth2_chain_enabled", False)
                                        or getattr(_single_cag_cfg, "allow_planned_release_handoff", False)
                                    )
                                )
                            )
                            if _single_w86_active:
                                if cls_single.kind == "action":
                                    self._action_turns += 1
                                    self._consec_perception_turns = 0
                                elif cls_single.kind == "perception":
                                    self._perception_turns += 1
                                    self._consec_perception_turns += 1
                                    self._consec_perc_max = max(self._consec_perc_max, self._consec_perception_turns)
                            self._sync_cag_perc_streak_pause()
                        _single_prep_done = False
                        _single_st_done = bool(is_compaction)
                        try:
                            for tel_cb in single_cag_tel_cbs:
                                tel_cb()
                            # CAG safety guard: Isolate post-commit producer callbacks & MC early launch strictly after finalization!
                            self._sync_preparer_context_isolated(
                                last_msgs_snap,
                                last_tools_snap,
                                task_txt=task_txt,
                                turn_seq=live_turn_seq,
                                active_code=reply_code,
                                reset_consec=(not is_compaction),
                                s2_latency_s=el_s,
                            )
                            _single_prep_done = True
                            if (not is_compaction) and (not self._preparer_context_unsynced):
                                try:
                                    self._maybe_early_launch_mc(last_msgs_snap, last_tools_snap, task_txt, cls_single, stop=stop)
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc_elm1:
                                    self._warn_safe("post-commit single early launch mc failed (%s)", type(exc_elm1).__name__)
                            if not is_compaction:
                                self._sync_streamer_context_isolated(
                                    last_msgs_snap,
                                    last_tools_snap,
                                    task_txt=task_txt,
                                    turn_seq=live_turn_seq,
                                    active_code=reply_code,
                                    cancel_and_clear=False,
                                )
                                _single_st_done = True
                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                            if (not _single_prep_done) and self._contingency_preparer is not None:
                                self._preparer_context_unsynced = True
                            if (not _single_st_done) and self._streamer is not None:
                                self._streamer_context_unsynced = True
                            self._abort_post_commit_cancelled_locked(
                                owned_cag=(None if is_compaction else single_owned_cag)
                            )
                            raise
                        else:
                            with self._conv_lock:
                                self._committed_context_delivered = True
                        finally:
                            with self._conv_lock:
                                self._post_commit_owner_active = False
                    return reply

                t0 = time.monotonic()
                base_body = dict(self.body(messages, tools, tool_choice))
                try:
                    par_sel_cag_he: List[int] = []
                    par_sel_cag_cas: List[Tuple[int, int, int]] = []
                    par_sel_early_hs: List[bool] = []
                    # CAG safety guard: ALWAYS defer `_commit_counters_out` and `_commit_log_events_out` in
                    # parallel-live until AFTER `_mark_turn_committed_locked` so an exception in `resume_after_live_s2`
                    # or concurrent supersession can NEVER leave mutated counters on a rolled-back turn!
                    par_acct_cbs: List[Callable[[], None]] = []
                    par_log_evs: List[Dict[str, Any]] = []
                    _cag_paused_par = False
                    if self._cag_engine is not None and getattr(self._cag_engine, "enabled", False):
                        # CAG safety guard: Verify turn ownership, fail closed on `drop_depth2`,
                        # refcount `_cag_live_pause_depth`, ALWAYS call `pause_for_live_s2` defensively when depth==0,
                        # and resume immediately if `pause_for_live_s2` raises!
                        with self._acquire_cag_commit_lock():
                            with self._conv_lock:
                                if self._turn_seq != live_turn_seq or self._turn_epoch != live_claim_ep:
                                    raise GatewayError("stale parallel-live turn superseded by newer commit", "superseded")
                            if hasattr(self._cag_engine, "drop_depth2"):
                                try:
                                    self._cag_engine.drop_depth2("live_s2_preempt")
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc_dp:
                                    self._warn_safe("drop_depth2(live_s2_preempt) failed (%s)", type(exc_dp).__name__)
                                    raise GatewayError("Depth-2 cleanup failed before parallel-live fallback", "superseded") from exc_dp
                            _sched_par_p = self._get_cag_scheduler()
                            if self._cag_live_pause_depth == 0 and _sched_par_p is not None and hasattr(_sched_par_p, "pause_for_live_s2"):
                                try:
                                    _sched_par_p.pause_for_live_s2()
                                    self._cag_resume_pending = False
                                except BaseException:
                                    self._cag_resume_pending = True
                                    try:
                                        if hasattr(_sched_par_p, "resume_after_live_s2"):
                                            _sched_par_p.resume_after_live_s2()
                                        self._cag_resume_pending = False
                                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                        raise
                                    except Exception:
                                        pass
                                    raise
                            if _sched_par_p is not None and hasattr(_sched_par_p, "pause_for_live_s2"):
                                self._cag_live_pause_tokens.add((live_turn_seq, live_claim_ep))
                                self._cag_live_pause_depth = len(self._cag_live_pause_tokens)
                                _cag_paused_par = True
                    try:
                        reply = self._run_on_persistent_loop(
                            self._ask_parallel_async(
                                messages,
                                tools,
                                base_body,
                                deadline,
                                stop,
                                tool_choice,
                                head_start_actions=head_start_actions,
                                early_hs_ctx=early_hs_ctx,
                                _selected_cag_he_out=par_sel_cag_he,
                                _selected_cag_cas_out=par_sel_cag_cas,
                                _selected_early_hs_out=par_sel_early_hs,
                                _commit_counters_out=par_acct_cbs,
                                _commit_log_events_out=par_log_evs,
                            )
                        )
                    finally:
                        if _cag_paused_par and self._cag_engine is not None:
                            with self._acquire_cag_commit_lock():
                                self._release_cag_live_pause_locked((live_turn_seq, live_claim_ep))
                    el_s = max(0.0, time.monotonic() - t0)
                    cls_live = classify_reply(reply, history_env=_extract_history_bindings(messages))
                    reply_code = cls_live.code
                    _ehs_p, early_hs_ctx = early_hs_ctx, None
                    self._release_early_headstart_ctx(_ehs_p)
                    if par_sel_cag_he and not par_sel_cag_cas:
                        raise GatewayError("reused CAG candidate missing full CAS metadata", "superseded")
                    req_cag_he = par_sel_cag_cas[0][0] if par_sel_cag_cas else None
                    req_cag_ts = par_sel_cag_cas[0][1] if par_sel_cag_cas else None
                    req_cag_cseq = par_sel_cag_cas[0][2] if par_sel_cag_cas else None
                    par_owned_cag: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None
                    with self._acquire_cag_commit_lock():
                        if stop():
                            raise GatewayError("stopped while waiting for the model", "stopped")
                        with self._conv_lock:
                            if self._turn_seq != live_turn_seq or self._turn_epoch != live_claim_ep:
                                raise GatewayError("stale parallel-live turn superseded by newer commit", "superseded")
                        par_cag_tel_cbs: List[Callable[[], None]] = []
                        if self._cag_engine is not None:
                            # CAG safety guard: Parity with direct Early Live-S2 hit — whenever a parallel Early Live-S2
                            # head-start winner has no CAS tuple, recheck current enabled scheduler capabilities under
                            # commit lock and fail closed if the scheduler now requires atomicity!
                            if par_sel_early_hs and getattr(self._cag_engine, "enabled", False) and req_cag_he is None:
                                _par_sched_chk = self._get_cag_scheduler()
                                _par_cag_cfg = getattr(self._cag_engine, "config", None)
                                _par_w86_enabled = bool(
                                    getattr(_par_cag_cfg, "depth2_chain_enabled", False)
                                    or getattr(_par_cag_cfg, "allow_planned_release_handoff", False)
                                )
                                if (
                                    _par_sched_chk is None
                                    or hasattr(_par_sched_chk, "_state_lock")
                                    or hasattr(_par_sched_chk, "_live_snap")
                                    or _par_w86_enabled
                                ):
                                    raise GatewayError(
                                        "early live S2 head-start missing verified scheduler CAS tuple",
                                        "superseded",
                                    )
                            par_owned_cag = self._sync_cag_after_live_turn(
                                last_msgs_snap,
                                last_tools_snap,
                                task_txt=task_txt,
                                cls_reply=cls_live,
                                el_s=el_s,
                                turn_seq=live_turn_seq,
                                expected_turn_epoch=live_claim_ep,
                                expected_hard_epoch=req_cag_he,
                                expected_turn_seq=req_cag_ts,
                                expected_committed_seq=req_cag_cseq,
                                _commit_locked=True,
                                _post_commit_out=par_cag_tel_cbs,
                            )
                        elif req_cag_he is not None:
                            raise GatewayError("stale reused CAG candidate with missing engine", "superseded")
                        try:
                            self._finalize_live_turn_atomic(
                                live_turn_seq,
                                last_msgs_snap,
                                last_tools_snap,
                                claim_epoch=live_claim_ep,
                                owned_cag=par_owned_cag,
                                req_cag_he=req_cag_he,
                                task_txt=task_txt,
                                active_code=reply_code,
                            )
                        except BaseException:
                            if self._cag_engine is not None and par_owned_cag is not None:
                                self._invalidate_scheduler_if_owned(
                                    self._get_cag_scheduler(),
                                    "live_commit_aborted",
                                    expected_hard_epoch=par_owned_cag[0],
                                    expected_turn_seq=par_owned_cag[1],
                                    expected_committed_seq=par_owned_cag[2],
                                )
                            raise
                        # Turn is now committed; disarm rollback token and apply pure winner counters FIRST,
                        # then telemetry, isolated producer syncs, and `self.log(win_ev)`!
                        live_claim_tok = None
                        self._llm_race_wall_s += el_s
                        for cb_acct in par_acct_cbs:
                            cb_acct()
                        _par_prep_done = False
                        _par_st_done = False
                        try:
                            for tel_cb in par_cag_tel_cbs:
                                tel_cb()
                            # CAG safety guard: Isolate post-commit producer callbacks & MC early launch strictly after finalization!
                            self._sync_preparer_context_isolated(
                                last_msgs_snap,
                                last_tools_snap,
                                task_txt=task_txt,
                                turn_seq=live_turn_seq,
                                active_code=reply_code,
                                reset_consec=True,
                                s2_latency_s=el_s,
                            )
                            _par_prep_done = True
                            if not self._preparer_context_unsynced:
                                try:
                                    self._maybe_early_launch_mc(last_msgs_snap, last_tools_snap, task_txt, cls_live, stop=stop)
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc_elmp:
                                    self._warn_safe("post-commit parallel early launch mc failed (%s)", type(exc_elmp).__name__)
                            self._sync_streamer_context_isolated(
                                last_msgs_snap,
                                last_tools_snap,
                                task_txt=task_txt,
                                turn_seq=live_turn_seq,
                                active_code=reply_code,
                                cancel_and_clear=False,
                            )
                            _par_st_done = True
                            for lev_p in par_log_evs:
                                try:
                                    self.log(lev_p)
                                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                                    raise
                                except Exception as exc_log_p:
                                    self._warn_safe("parallel commit log failed (%s)", type(exc_log_p).__name__)
                        except (asyncio.CancelledError, concurrent.futures.CancelledError):
                            if (not _par_prep_done) and self._contingency_preparer is not None:
                                self._preparer_context_unsynced = True
                            if (not _par_st_done) and self._streamer is not None:
                                self._streamer_context_unsynced = True
                            self._abort_post_commit_cancelled_locked(owned_cag=par_owned_cag)
                            raise
                        else:
                            with self._conv_lock:
                                self._committed_context_delivered = True
                        finally:
                            with self._conv_lock:
                                self._post_commit_owner_active = False
                    return reply
                except BaseException:
                    raise
            except BaseException:
                if live_claim_tok is not None:
                    self._rollback_turn_claim(live_claim_tok)
                raise
        finally:
            self._release_early_headstart_ctx(early_hs_ctx)

    def _is_post_failure_turn(self) -> bool:
        """True if verified progress ledger indicates a recent failure/block/drop/unreached motion."""
        with self._conv_lock:
            pl = self._progress_ledger_snap
            lo = self._progress_ledger_last_outcome
        if lo in ("grasp_missed", "holding_dropped", "blocked", "unreached", "mid_preempt"):
            return True
        if isinstance(pl, Mapping):
            if pl.get("blocked") is True or pl.get("reached") is False:
                return True
        return False

    def _build_racer_payload_with_meta(
        self,
        base_body: Mapping[str, Any],
        racer_idx: int,
        live_k: int,
        *,
        low_enable_thinking_override: Optional[bool] = None,
        force_multi_effort: bool = False,
    ) -> Tuple[bytes, str, str, str]:
        """Build per-racer JSON payload with `(payload_bytes, wire_effort, effort_tier, strategy_label)`.

        - When `RTC_BOK_MULTI_EFFORT=1` and `live_k >= 2`: stratifies racers across `low` (NoThink or `low`),
          `medium` (`direct_nominal` / `clearance_align`), and `high` (native 27B `xhigh` `deep_geometry` / `deep_alternative`)
          with copy-on-write trailing strategy cues and strict `chat_template.jinja` validity.
        - When `RTC_BOK_MULTI_EFFORT=0` (default): 100% identical to legacy CAG behavior (incl. `hetero_race`).
        """
        body_i = dict(base_body)
        base_eff = str(body_i.get("reasoning_effort") or getattr(self, "reasoning_effort", None) or "").strip().lower()
        if (self._multi_effort_enabled or force_multi_effort) and live_k >= 2:
            eff_low_think = (
                bool(low_enable_thinking_override)
                if low_enable_thinking_override is not None
                else self._bok_low_enable_thinking
            )
            spec = _resolve_multi_effort_slot(
                racer_idx,
                live_k,
                low_enable_thinking=eff_low_think,
                low_max_tokens=self._bok_low_max_tokens,
                med_max_tokens=self._bok_med_max_tokens,
                high_max_tokens=self._bok_high_max_tokens,
                strategy_diversity=self._bok_strategy_diversity,
            )
            raw_ctk = body_i.get("chat_template_kwargs")
            ctk = dict(raw_ctk) if isinstance(raw_ctk, Mapping) else {}
            if not spec.enable_thinking:
                body_i.pop("reasoning_effort", None)
                ctk.pop("reasoning_effort", None)
                ctk["enable_thinking"] = False
            else:
                ctk["enable_thinking"] = True
                body_i["reasoning_effort"] = spec.wire_effort
                ctk["reasoning_effort"] = spec.wire_effort
            body_i["chat_template_kwargs"] = ctk
            # Never inflate max_tokens above caller's context-safe base_body["max_tokens"]
            cur_mt_raw = body_i.get("max_tokens")
            base_mt = 0
            if cur_mt_raw is not None and not isinstance(cur_mt_raw, bool):
                try:
                    base_mt = int(cur_mt_raw)
                except (TypeError, ValueError):
                    base_mt = 0
            if base_mt > 0:
                body_i["max_tokens"] = min(base_mt, spec.max_tokens)
            else:
                body_i["max_tokens"] = spec.max_tokens
            body_i["temperature"] = float(spec.temperature)
            if spec.strategy_hint:
                body_i["messages"] = _append_trailing_strategy_hint(body_i.get("messages"), spec.strategy_hint)
            return (
                json.dumps(body_i, ensure_ascii=False).encode("utf-8", "replace"),
                spec.wire_effort,
                spec.tier,
                spec.strategy_label,
            )

        racer_eff = base_eff
        if self._hetero_race_enabled and live_k >= 2 and racer_idx == 0 and base_eff != "low":
            racer_eff = "low"
            body_i["reasoning_effort"] = "low"
            raw_ctk = body_i.get("chat_template_kwargs")
            ctk = dict(raw_ctk) if isinstance(raw_ctk, Mapping) else {}
            ctk["reasoning_effort"] = "low"
            body_i["chat_template_kwargs"] = ctk
        if racer_eff == "low":
            cur_mt = body_i.get("max_tokens")
            if cur_mt is not None:
                try:
                    if int(cur_mt) > 0:
                        body_i["max_tokens"] = max(2048, int(cur_mt))
                except (TypeError, ValueError):
                    pass
        tier_fb = "low" if racer_eff == "low" else ("high" if racer_eff in ("high", "xhigh") else "medium")
        return json.dumps(body_i, ensure_ascii=False).encode("utf-8", "replace"), racer_eff, tier_fb, ""

    def _build_racer_payload(
        self,
        base_body: Mapping[str, Any],
        racer_idx: int,
        live_k: int,
    ) -> Tuple[bytes, str]:
        """Backward-compatible 2-tuple wrapper returning `(payload_bytes, wire_effort)`."""
        payload, wire_eff, _tier, _strat = self._build_racer_payload_with_meta(base_body, racer_idx, live_k)
        return payload, wire_eff

    async def _stream_one(
        self,
        client: httpx.AsyncClient,
        racer_idx: int,
        endpoint_url: str,
        payload: bytes,
        timeout_s: float,
        stop: Callable[[], bool],
        history_env: Mapping[str, Any],
        racer_effort: str = "",
        effort_tier: str = "",
        strategy_label: str = "",
        _allow_ctx_shrink_retry: bool = True,
    ) -> Tuple[int, Optional[_ClassifiedReply], Optional[str]]:
        t0 = time.monotonic()
        parts = self.pieces()
        done = False
        try:
            if not self.stream:
                resp = await client.post(endpoint_url, content=payload, timeout=timeout_s)
                status, data, problem = _whole(resp)
            else:
                async with client.stream("POST", endpoint_url, content=payload, timeout=timeout_s) as response:
                    if response.status_code != 200 or "event-stream" not in response.headers.get("content-type", ""):
                        await response.aread()
                        status, data, problem = _whole(response)
                    else:
                        buf = b""
                        async for chunk in response.aiter_bytes():
                            if stop():
                                return 0, None, "stopped"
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
                                    return failed[0], None, failed[2]
                                if time.monotonic() - t0 > timeout_s:
                                    return 0, None, f"timeout({timeout_s:.0f}s)"
                            if done:
                                break
                        status, data, problem = parts.answer()
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            if not done:
                return 0, None, f"{type(exc).__name__}: {exc}"
            status, data, problem = parts.answer()
        except Exception as exc:
            return 0, None, f"{type(exc).__name__}: {exc}"

        took = max(0.0, time.monotonic() - t0)
        # spec: Auto-shrink max_tokens ONCE on vLLM HTTP 400 context-length overflow!
        if status == 400 and _allow_ctx_shrink_retry and not stop() and (timeout_s - took) > 1.0:
            err_blob = f"{problem or ''} {json.dumps(data, ensure_ascii=False)[:400] if isinstance(data, dict) else str(data or '')[:400]}"
            try:
                body_obj = json.loads(payload.decode("utf-8", "replace"))
                cur_mt = int(body_obj.get("max_tokens") or 0)
            except Exception:
                body_obj = None
                cur_mt = 0
            shrunk = _parse_ctx_overflow_max_tokens(err_blob, cur_mt)
            if shrunk is not None and isinstance(body_obj, dict):
                body_obj["max_tokens"] = shrunk
                shrunk_payload = json.dumps(body_obj, ensure_ascii=False).encode("utf-8", "replace")
                self._ctx_overflow_retries += 1
                return await self._stream_one(
                    client,
                    racer_idx,
                    endpoint_url,
                    shrunk_payload,
                    max(1.0, timeout_s - took),
                    stop,
                    history_env,
                    racer_effort=racer_effort,
                    effort_tier=effort_tier,
                    strategy_label=strategy_label,
                    _allow_ctx_shrink_retry=False,
                )
        if status == 200 and isinstance(data, dict) and data.get("choices"):
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            usage = read_usage(data.get("usage"))
            reply = Reply(
                text=msg["content"] if isinstance(msg.get("content"), str) else "",
                calls=list(msg.get("tool_calls") or []),
                finish_reason=choice.get("finish_reason"),
                usage=usage,
                reasoning=msg.get("reasoning_content") or msg.get("reasoning"),
                attempts=1,
                seconds=took,
                raw_message=msg,
            )
            ev: Dict[str, Any] = {
                "kind": "request",
                "attempt": 1,
                "status": 200,
                "seconds": round(took, 2),
                "bytes": len(payload),
                "usage": usage,
                "finish_reason": choice.get("finish_reason"),
                "racer_idx": racer_idx,
                "reasoning_effort": racer_effort,
                "effort_tier": effort_tier,
                "strategy_label": strategy_label,
                "native_rtc": True,
            }
            if data.get("first_s") is not None:
                ev["first_s"] = data["first_s"]
            return 200, classify_reply(reply, racer_idx=racer_idx, endpoint_url=endpoint_url, history_env=history_env, arrived_at=time.monotonic(), event=ev), None
        return status, None, (problem or f"http_{status}")

    def _invoke_ik_check(
        self,
        target_xyz: Tuple[float, float, float],
        angles_deg: Optional[Tuple[float, float, float]],
        arm: Optional[str],
    ) -> Any:
        """CAG safety: Invoke inspectable `_ik_check_fn` strictly ONCE; for opaque callables where
        `inspect.signature` is unavailable (`None`), preserve CAG 2-arg compatibility ONLY on call-boundary
        keyword-rejection `TypeError` (`tb_next is None`), NEVER retrying internal `TypeError` or mutating cache."""
        fn = self._ik_check_fn
        if fn is None:
            return None
        if fn is not self._ik_check_sig_fn:
            self._ik_check_accepts_arm = _callable_accepts_kwarg(fn, "arm")
            self._ik_check_sig_fn = fn
        if self._ik_check_accepts_arm is False:
            return fn(target_xyz, angles_deg)
        if self._ik_check_accepts_arm is True:
            return fn(target_xyz, angles_deg, arm=arm)
        try:
            return fn(target_xyz, angles_deg, arm=arm)
        except TypeError as exc:
            tb = exc.__traceback__
            msg = str(exc).lower()
            if (
                tb is not None
                and tb.tb_next is None
                and (
                    "unexpected keyword argument" in msg
                    or "takes no keyword arguments" in msg
                    or "is an invalid keyword argument for" in msg
                )
            ):
                return fn(target_xyz, angles_deg)
            raise

    def _run_ik_prescreen(
        self,
        action_cands: List[_ClassifiedReply],
        *,
        strict_w86_ik: Optional[bool] = None,
    ) -> List[_ClassifiedReply]:
        if not action_cands or not self._ik_prescreen_enabled or self._ik_check_fn is None:
            return action_cands
        # CAG safety guard: Scope fast-high-specific `w86_ik_strict` strictly to eligible
        # multi-effort races (non-anchor for fast-high, or anchor for Turn-1 high wait), preserving legacy prescreen elsewhere!
        w86_ik_strict = (
            bool(strict_w86_ik)
            if strict_w86_ik is not None
            else bool(
                self._multi_effort_enabled
                and (self._bok_fast_if_high_s > 0.0 or self._turn1_require_high or self._turn1_wait_s > 0.0)
            )
        )
        if not w86_ik_strict:
            for c in action_cands:
                if not c.targets_xyz or c.ik_result is not None:
                    continue
                self._ik_check_calls += 1
                try:
                    try:
                        res = self._ik_check_fn(c.targets_xyz[0], c.angles_deg, arm=c.arm)
                    except TypeError:
                        res = self._ik_check_fn(c.targets_xyz[0], c.angles_deg)
                    if isinstance(res, Mapping):
                        c.ik_result = dict(res)
                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                    raise
                except Exception as exc:
                    self._ik_check_error = type(exc).__name__
        else:
            for c in action_cands:
                if not c.targets_xyz or c.ik_result is not None or c.ik_attempted:
                    continue
                c.ik_attempted = True
                self._ik_check_calls += 1
                try:
                    res = self._invoke_ik_check(c.targets_xyz[0], c.angles_deg, c.arm)
                    if isinstance(res, Mapping):
                        c.ik_result = dict(res)
                    else:
                        c.ik_result = {"ok": False, "reason": "ik_invalid_result"}
                except (asyncio.CancelledError, concurrent.futures.CancelledError):
                    raise
                except Exception as exc:
                    self._ik_check_error = type(exc).__name__
                    c.ik_result = {"ok": False, "reason": "ik_error", "error": type(exc).__name__}

        if w86_ik_strict:
            def _strict_ik_failed(c_s: _ClassifiedReply) -> bool:
                if isinstance(c_s.ik_result, Mapping):
                    if c_s.ik_result.get("ok") is False:
                        return True
                    if c_s.targets_xyz and c_s.ik_result.get("ok") is not True:
                        return True
                    return False
                return bool(c_s.targets_xyz or c_s.ik_attempted)

            unreachable = [c for c in action_cands if _strict_ik_failed(c)]
            if unreachable:
                reachable = [c for c in action_cands if isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is True]
                unchecked = [
                    c for c in action_cands
                    if (not _strict_ik_failed(c))
                    and not (isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is True)
                ]
                survivors = reachable + unchecked
                self._ik_rejected_unreachable += len(unreachable)
                if survivors and _strict_ik_failed(action_cands[0]) and reachable:
                    self._ik_promoted_reachable += 1
                return survivors
            return action_cands

        unreachable = [c for c in action_cands if isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is False]
        if unreachable:
            reachable = [c for c in action_cands if isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is True]
            unchecked = [c for c in action_cands if not isinstance(c.ik_result, Mapping)]
            survivors = reachable + unchecked
            if survivors:
                self._ik_rejected_unreachable += len(unreachable)
                c0_res = action_cands[0].ik_result
                if isinstance(c0_res, Mapping) and c0_res.get("ok") is False and reachable:
                    self._ik_promoted_reachable += 1
                return survivors
        return action_cands

    async def _select_action(
        self,
        messages: Sequence[Mapping[str, Any]],
        action_cands: List[_ClassifiedReply],
        *,
        deadline: Optional[float] = None,
        allow_reject_none: bool = False,
        min_conf_for_accept: Optional[float] = None,
        _strict_w86_ik: Optional[bool] = None,
    ) -> Optional[_ClassifiedReply]:
        action_cands = self._run_ik_prescreen(action_cands, strict_w86_ik=_strict_w86_ik)
        if not action_cands:
            if self._action_m >= 2:
                self._bok_skipped_insufficient_cands += 1
            return None
        if len(action_cands) <= 1:
            if self._action_m >= 2:
                self._bok_skipped_insufficient_cands += 1
            return None if allow_reject_none else action_cands[0]
        if self._decision2_client is None and self._bok_fallback_client is None:
            self._bok_skipped_no_client += 1
            return None if allow_reject_none else _select_fallback(action_cands, self._fallback_strategy)[1]

        try:
            hist_env = _extract_history_bindings(messages)
            overlay_meta: List[Dict[str, Any]] = []
            d2_cands: List[Dict[str, Any]] = []
            for idx, c in enumerate(action_cands):
                ik_tag = ""
                if isinstance(c.ik_result, Mapping):
                    if c.ik_result.get("ok") is True:
                        ik_tag = "[IK: ok]"
                    elif c.ik_result.get("ok") is False:
                        err_mm = c.ik_result.get("err_mm")
                        ik_tag = f"[IK: UNREACHABLE err={float(err_mm):.1f}mm]" if err_mm is not None else "[IK: UNREACHABLE]"
                ast_summary = (
                    _summarize_action_code_ast(c.code, history_env=hist_env, max_len=160)
                    or _summarize_action_ast_calls(c.code, max_len=160)
                    or "action()"
                )
                overlay_meta.append(
                    {"candidate_id": f"cand_{idx}", "index": idx, "code": c.code, "targets_xyz": [list(xyz) for xyz in c.targets_xyz], "arm": c.arm}
                )
                d2_cands.append(
                    {
                        "candidate_id": f"cand_{idx}",
                        "code": c.code,
                        "summary": ast_summary,
                        "targets_xyz": [list(xyz) for xyz in c.targets_xyz],
                        "ik_status": ik_tag,
                        "arm": c.arm,
                    }
                )

            overlay_rgb = None
            if self._render_overlay_fn is not None:
                try:
                    overlay_rgb = self._render_overlay_fn(overlay_meta)
                except Exception:
                    overlay_rgb = None
            if overlay_rgb is None:
                self._overlay_render_none_count += 1
                self._bok_skipped_no_overlay += 1
                return None if allow_reject_none else _select_fallback(action_cands, self._fallback_strategy)[1]

            self._overlay_render_ok_count += 1
            if isinstance(overlay_rgb, dict) and "_overlay_meta" in overlay_rgb:
                om = overlay_rgb.pop("_overlay_meta")
                if isinstance(om, Mapping):
                    if om.get("projected_primary"):
                        self._overlay_projected_primary_count += 1
                    if om.get("projected_wrist"):
                        self._overlay_projected_wrist_count += 1
                    if om.get("raw_only"):
                        self._overlay_raw_only_count += 1

            # CAG : Build verified proprioceptive state_telemetry + AST last_action_summary (zero sim GT, zero raw prose!)
            post_info = self._collect_post_state_info(messages)
            post_state_summary = str(post_info.get("summary") or "")[:200]
            state_telemetry: Dict[str, Any] = {}
            if isinstance(post_info.get("holding"), bool):
                state_telemetry["holding"] = bool(post_info["holding"])
            raw_ah = post_info.get("arms_holding")
            if isinstance(raw_ah, Mapping):
                clean_ah = {
                    str(ak).strip().lower(): bool(av)
                    for ak, av in raw_ah.items()
                    if str(ak).strip().lower() in ("left", "right") and isinstance(av, bool)
                }
                if clean_ah:
                    state_telemetry["arms_holding"] = clean_ah
            raw_tcp = post_info.get("tcp_xyz")
            if isinstance(raw_tcp, (list, tuple)) and len(raw_tcp) >= 3 and not any(type(v) is bool for v in raw_tcp[:3]):
                try:
                    tpt = (float(raw_tcp[0]), float(raw_tcp[1]), float(raw_tcp[2]))
                    if all(math.isfinite(v) for v in tpt):
                        state_telemetry["tcp_xyz"] = tpt
                except (TypeError, ValueError, OverflowError):
                    pass
            raw_atcp = post_info.get("arms_tcp")
            if isinstance(raw_atcp, Mapping):
                clean_atcp: Dict[str, Tuple[float, float, float]] = {}
                for ak, av in raw_atcp.items():
                    ak_s = str(ak).strip().lower()
                    if ak_s in ("left", "right") and isinstance(av, (list, tuple)) and len(av) >= 3 and not any(type(v) is bool for v in av[:3]):
                        try:
                            apt = (float(av[0]), float(av[1]), float(av[2]))
                            if all(math.isfinite(v) for v in apt):
                                clean_atcp[ak_s] = apt
                        except (TypeError, ValueError, OverflowError):
                            pass
                if clean_atcp:
                    state_telemetry["arms_tcp"] = clean_atcp
            if isinstance(post_info.get("reached"), bool):
                state_telemetry["reached"] = bool(post_info["reached"])
            if isinstance(post_info.get("blocked"), bool):
                state_telemetry["blocked"] = bool(post_info["blocked"])
            with self._conv_lock:
                pl_snap = self._progress_ledger_snap
                pl_outcome = self._progress_ledger_last_outcome
            if isinstance(pl_snap, Mapping) and pl_snap:
                state_telemetry["progress_ledger"] = pl_snap
                raw_op = pl_snap.get("last_op")
                if type(raw_op) is str and raw_op in ("goto", "gripper", "both", "home", "find", "measure", "look", "look_crop", "to_world", "to_pixel", "state"):
                    state_telemetry["last_op"] = raw_op
            if pl_outcome in _ALLOWED_LEDGER_OUTCOMES:
                state_telemetry["last_outcome"] = pl_outcome

            last_action_summary = ""
            for m_prev in reversed(messages):
                if not isinstance(m_prev, Mapping) or str(m_prev.get("role") or "").strip().lower() != "assistant":
                    continue
                tcs_prev = m_prev.get("tool_calls")
                if not isinstance(tcs_prev, list) or not tcs_prev:
                    continue
                prev_code_parts: List[str] = []
                for tc_p in tcs_prev:
                    if not isinstance(tc_p, Mapping):
                        continue
                    fn_p = tc_p.get("function")
                    if not isinstance(fn_p, Mapping):
                        continue
                    fn_nm = str(fn_p.get("name") or "").strip().lower()
                    if fn_nm not in ("python", "run_python", "exec_python"):
                        continue
                    raw_args_p = fn_p.get("arguments")
                    try:
                        parsed_p = json.loads(raw_args_p) if isinstance(raw_args_p, str) else raw_args_p
                    except Exception:
                        parsed_p = None
                    if isinstance(parsed_p, Mapping) and isinstance(parsed_p.get("code"), str) and parsed_p["code"].strip():
                        prev_code_parts.append(parsed_p["code"].strip())
                if prev_code_parts:
                    last_action_summary = _summarize_action_code_ast("\n".join(prev_code_parts), history_env=hist_env, max_len=160)
                break

            task_desc = _extract_task(messages)

            async def _invoke_bok_once(client: Any, req_timeout_s: float) -> Any:
                # guard: Inspect `select_best_idle` signature upfront and invoke EXACTLY ONCE (never mask internal TypeErrors via retry!)
                select_fn = client.select_best_idle
                select_kwargs: Dict[str, Any] = {
                    "overlay_rgb": overlay_rgb,
                    "timeout_s": req_timeout_s,
                }
                try:
                    sig = inspect.signature(select_fn)
                    params = sig.parameters
                    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                except (TypeError, ValueError):
                    params = {}
                    has_varkw = False
                if has_varkw or "include_none_replan" in params:
                    select_kwargs["include_none_replan"] = allow_reject_none
                if has_varkw or "post_state_summary" in params:
                    select_kwargs["post_state_summary"] = post_state_summary
                if has_varkw or "last_action_summary" in params:
                    select_kwargs["last_action_summary"] = last_action_summary
                if has_varkw or "state_telemetry" in params:
                    select_kwargs["state_telemetry"] = (state_telemetry or None)
                return await select_fn(task_desc, d2_cands, **select_kwargs)

            # GW-guard & GW-guard: Single shared deadline budget + centralized logical-call accounting invariant
            call_started = True
            self._action_bok_calls += 1
            bok_outcome = "error"
            bok_err_tok = "BackendError"
            t_d2 = time.monotonic()
            budget_end = t_d2 + self._bok_timeout_s
            if deadline is not None:
                budget_end = min(budget_end, deadline)
            verdict: Any = None
            primary_failed = False
            primary_err_reason = ""
            fallback_used = False

            async def _await_bok_bounded(coro: Any, timeout_s: float, attempt_deadline: float) -> Any:
                """GW-guard: Enforce hard deadline without hanging on uncooperative cancel and reject late verdicts."""
                task = asyncio.create_task(coro)

                def _consume_exc(t: asyncio.Task[Any]) -> None:
                    if not t.cancelled():
                        try:
                            t.exception()
                        except Exception:
                            pass

                try:
                    done, pending = await asyncio.wait({task}, timeout=max(0.0, float(timeout_s)))
                    if pending:
                        task.cancel()
                        task.add_done_callback(_consume_exc)
                        raise asyncio.TimeoutError()
                    res = task.result()
                    if time.monotonic() > attempt_deadline:
                        raise asyncio.TimeoutError()
                    return res
                except asyncio.CancelledError:
                    if not task.done():
                        task.cancel()
                        task.add_done_callback(_consume_exc)
                    raise

            min_attempt_rem = min(0.5, self._bok_timeout_s * 0.5)
            # CAG Track 7A guard (guard): Carve dedicated Local S1 fallback budget right before dispatch,
            # requiring distinct clients, usable reserve (>= max(min_attempt_rem, 0.5) + 0.05), and remaining >= reserve + 0.5s.
            now_pre = time.monotonic()
            remaining = max(0.0, budget_end - now_pre)
            fb_reserve = 0.0
            min_usable_reserve = max(min_attempt_rem, 0.5) + 0.05
            if (
                self._bok_fallback_client is not None
                and self._decision2_client is not None
                and self._bok_fallback_client is not self._decision2_client
                and self._bok_fallback_budget_s >= min_usable_reserve
                and remaining >= (self._bok_fallback_budget_s + 0.5)
            ):
                fb_reserve = self._bok_fallback_budget_s
            primary_deadline = budget_end - fb_reserve
            try:
                rem_primary = primary_deadline - now_pre
                if self._decision2_client is None:
                    primary_failed = True
                    primary_err_reason = "NoPrimaryClient"
                elif rem_primary < min_attempt_rem or rem_primary <= 0.0:
                    primary_failed = True
                    primary_err_reason = "TimeoutError"
                else:
                    try:
                        verdict = await _await_bok_bounded(
                            _invoke_bok_once(self._decision2_client, rem_primary),
                            rem_primary,
                            primary_deadline,
                        )
                        if verdict is None:
                            primary_failed = True
                            primary_err_reason = "EmptyVerdict"
                        elif bool(getattr(verdict, "timed_out", False)):
                            primary_failed = True
                            primary_err_reason = _sanitize_err_reason(
                                getattr(verdict, "reason", "") or "TimeoutError",
                                default="TimeoutError",
                            )
                    except asyncio.TimeoutError:
                        primary_failed = True
                        primary_err_reason = "TimeoutError"
                        verdict = None
                    except asyncio.CancelledError:
                        bok_err_tok = "CancelledError"
                        raise
                    except Exception as exc:
                        primary_failed = True
                        primary_err_reason = _sanitize_err_reason(type(exc).__name__, default="BackendError")
                        verdict = None

                if primary_failed:
                    self._action_bok_primary_failures += 1
                if primary_failed and self._bok_fallback_client is not None:
                    self._action_bok_last_fallback_reason = primary_err_reason
                    now_fb = time.monotonic()
                    rem_fb = budget_end - now_fb
                    if rem_fb >= min_attempt_rem and rem_fb > 0.0:
                        fb_to = min(max(3.0, self._bok_fallback_budget_s), rem_fb)
                        fb_deadline = min(budget_end, now_fb + fb_to)
                        self._action_bok_fallback_calls += 1
                        fallback_used = True
                        try:
                            fb_verdict = await _await_bok_bounded(
                                _invoke_bok_once(self._bok_fallback_client, fb_to),
                                fb_to,
                                fb_deadline,
                            )
                            verdict = fb_verdict
                            if fb_verdict is None:
                                primary_err_reason = "EmptyVerdict"
                            elif not bool(getattr(fb_verdict, "timed_out", False)):
                                self._action_bok_fallback_ok += 1
                                if fb_reserve > 0.0 and self._action_bok_last_fallback_reason in (
                                    "TimeoutError",
                                    "ReadTimeout",
                                    "ConnectTimeout",
                                    "WriteTimeout",
                                    "PoolTimeout",
                                ):
                                    self._action_bok_fallback_reserved_rescues += 1
                            else:
                                primary_err_reason = _sanitize_err_reason(
                                    getattr(fb_verdict, "reason", "") or "TimeoutError",
                                    default="TimeoutError",
                                )
                        except asyncio.TimeoutError:
                            verdict = None
                            primary_err_reason = "TimeoutError"
                        except asyncio.CancelledError:
                            bok_err_tok = "CancelledError"
                            raise
                        except Exception as fb_exc:
                            verdict = None
                            primary_err_reason = _sanitize_err_reason(type(fb_exc).__name__, default="BackendError")

                d2_ms = round(max(0.0, (time.monotonic() - t_d2) * 1000.0), 1)
                timed_out = (verdict is None) or bool(getattr(verdict, "timed_out", False))
                macro_tb_used = False
                if verdict is not None:
                    sel_opt, overruled = _select_action_unbiased(
                        verdict, len(action_cands), idle_margin=self._idle_margin, idle_min_prob=self._idle_min_prob
                    )
                    if sel_opt is None and not allow_reject_none:
                        _cag_cfg_s = getattr(self._cag_engine, "config", None) if self._cag_engine is not None else None
                        if _cag_cfg_s is not None:
                            _v2_on_s = bool(getattr(_cag_cfg_s, "safe_macro_chunk_v2", False))
                            try:
                                _tb_m_s = float(getattr(_cag_cfg_s, "safe_macro_chunk_tiebreak_margin", 0.0) or 0.0)
                            except (TypeError, ValueError, OverflowError):
                                _tb_m_s = 0.0
                        else:
                            _v2_on_s = _env_bool("RTC_SAFE_MACRO_CHUNK_V2", False)
                            _tb_m_s = min(
                                0.25,
                                _env_float("RTC_SAFE_MACRO_CHUNK_TIEBREAK_MARGIN", 0.08 if _v2_on_s else 0.0, minimum=0.0),
                            )
                        if _v2_on_s and _tb_m_s > 0.0:
                            tb_res = _select_action_safe_macro_tiebreak(
                                verdict,
                                action_cands,
                                sel_opt,
                                idle_min_prob=self._idle_min_prob,
                                tiebreak_margin=_tb_m_s,
                            )
                            if tb_res is not None:
                                sel_opt, overruled = tb_res
                                macro_tb_used = True
                    probs = getattr(verdict, "probs", None)
                    choice_str = (
                        f"cand_{sel_opt}"
                        if (macro_tb_used and sel_opt is not None)
                        else str(getattr(verdict, "choice", "cand_0") or "cand_0").strip().lower()
                    )
                    p_c0 = _as_finite_float(probs.get("cand_0")) if isinstance(probs, Mapping) else None
                    p_ch = _as_finite_float(probs.get(choice_str)) if isinstance(probs, Mapping) else None
                    p_none = _as_finite_float(probs.get("none_replan")) if isinstance(probs, Mapping) else None
                    margin_v = round(p_ch - p_c0, 4) if (p_ch is not None and p_c0 is not None) else None
                else:
                    sel_opt, overruled = None, False
                    choice_str = "cand_0"
                    p_c0 = p_ch = p_none = margin_v = None

                rejected_for_replan = False
                if timed_out:
                    bok_outcome = "error"
                    bok_err_tok = (
                        _sanitize_err_reason(
                            getattr(verdict, "reason", "") or primary_err_reason or "TimeoutError",
                            default="TimeoutError",
                        )
                        if verdict is not None
                        else _sanitize_err_reason(primary_err_reason or "TimeoutError", default="TimeoutError")
                    )
                    if allow_reject_none:
                        rejected_for_replan = True
                        sel_idx, chosen = -1, None
                    else:
                        sel_idx, chosen = _select_fallback(action_cands, self._fallback_strategy)
                elif allow_reject_none and (
                    choice_str == "none_replan"
                    or (p_none is not None and p_none >= 0.35)
                    or sel_opt is None
                    or (min_conf_for_accept is not None and (p_ch is None or p_ch < float(min_conf_for_accept)))
                ):
                    bok_outcome = "ok"
                    rejected_for_replan = True
                    sel_idx, chosen = -1, None
                elif sel_opt is not None:
                    bok_outcome = "ok"
                    sel_idx, chosen = sel_opt, action_cands[sel_opt]
                    if macro_tb_used:
                        self._bok_safe_macro_tiebreak_wins += 1
                    if overruled:
                        self._action_bok_overruled_fastest += 1
                    else:
                        self._action_bok_c0_chosen += 1
                else:
                    bok_outcome = "ok"
                    if choice_str == "cand_0" or not choice_str.startswith("cand_"):
                        self._action_bok_c0_chosen += 1
                    else:
                        self._action_bok_below_margin += 1
                    sel_idx, chosen = _select_fallback(action_cands, self._fallback_strategy)

                self._action_bok_samples.append(
                    {
                        "chosen_idx": sel_idx,
                        "chosen_effort_tier": str(chosen.event.get("effort_tier") or "") if chosen is not None else "",
                        "raw_choice": choice_str[:16],
                        "p_c0": round(p_c0, 4) if p_c0 is not None else None,
                        "p_choice": round(p_ch, 4) if p_ch is not None else None,
                        "margin": margin_v,
                        "overruled": bool(overruled),
                        "timed_out": timed_out,
                        "fallback_used": bool(fallback_used),
                        "latency_ms": d2_ms,
                    }
                )
                if len(self._action_bok_samples) > 10:
                    self._action_bok_samples = self._action_bok_samples[-10:]
                if rejected_for_replan:
                    return None
                return chosen
            except asyncio.CancelledError:
                bok_outcome = "error"
                bok_err_tok = "CancelledError"
                raise
            except Exception as exc:
                bok_outcome = "error"
                bok_err_tok = _sanitize_err_reason(type(exc).__name__, default="BackendError")
                return None if allow_reject_none else _select_fallback(action_cands, self._fallback_strategy)[1]
            finally:
                if call_started:
                    if bok_outcome == "ok":
                        self._action_bok_ok += 1
                    else:
                        self._action_bok_errors += 1
                        self._action_bok_last_error_type = bok_err_tok
        except asyncio.CancelledError:
            raise
        except Exception:
            # Pre-call preparation failure before logical call started: return fallback without skewing call/error invariant
            return None if allow_reject_none else _select_fallback(action_cands, self._fallback_strategy)[1]

    async def _cancel_losers(self, pending: set["asyncio.Task[Any]"], task_eps: Mapping["asyncio.Task[Any]", str]) -> None:
        if not pending:
            return
        cancelled_eps: List[str] = []
        for t in list(pending):
            if not t.done():
                t.cancel()
                self._cancels_sent += 1
                ep = task_eps.get(t)
                if ep:
                    cancelled_eps.append(ep)
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=1.0)
        except asyncio.TimeoutError:
            pass
        if self._admission is not None and cancelled_eps:
            for ep in set(cancelled_eps):
                self._admission.schedule_cancel_confirmation(ep, prev_running=self._admission.running(ep))

    async def _ask_parallel_async(
        self,
        messages: list[dict],
        tools: list[dict],
        base_body: Mapping[str, Any],
        deadline: float,
        stop: Callable[[], bool],
        tool_choice: str,
        *,
        head_start_actions: Optional[List[_ClassifiedReply]] = None,
        early_hs_ctx: Optional[_EarlyHeadStartContext] = None,
        _selected_cag_he_out: Optional[List[int]] = None,
        _selected_cag_cas_out: Optional[List[Tuple[int, int, int]]] = None,
        _selected_early_hs_out: Optional[List[bool]] = None,
        _commit_counters_out: Optional[List[Callable[[], None]]] = None,
        _commit_log_events_out: Optional[List[Dict[str, Any]]] = None,
    ) -> Reply:
        if stop():
            raise GatewayError("stopped while waiting for the model", "stopped")
        left = deadline - time.monotonic()
        if left <= 1.0:
            raise GatewayError("out of time before the model answered", "time")

        eff_k = self._k
        if self._admission is not None:
            try:
                await asyncio.wait_for(self._admission.poll_once(), timeout=0.35)
            except Exception:
                pass
            eff_k = max(1, min(self._k, int(self._admission.target_k())))

        action_priority_active = (
            self._action_priority_after_perc > 0
            and self._consec_perception_turns >= self._action_priority_after_perc
        )
        # spec Smart Unbiased K=1 + Turn-1 Deep-CoT Anchor:
        # When `RTC_V373_TURN1_DEEP_ANCHOR=1` (default), exempt genuine Turn 1 (`start` with `_native_rtc_turns == 0`)
        # from SMART_K1=1, cap Turn-1 racers to `min(max(eff_k, 1), 3)`, wait for all Turn-1 racers up to `perc_wait_s`,
        # and anchor the episode with the deepest-reasoned Turn-1 reply (keeping SMART_K1=1 on turn >= 2 `find_only`/`other_perc`).
        prev_kind = _classify_prev_turn_kind(messages)
        is_turn1_anchor = self._turn1_deep_anchor and self._native_rtc_turns == 0 and prev_kind == "start"
        if is_turn1_anchor:
            eff_k = min(max(eff_k, 1), 3)
            smart_k1_eligible = False
        elif self._fast_perc_enabled:
            # spec guard: NEVER drop `to_world`/`look_only` to K=1 (those precede actions -> must keep full K=5 BoK!);
            # gate SMART_K1 uniformly by `consec_perception_turns < 2` and accelerate perception AFTER classification.
            smart_k1_eligible = (
                self._consec_perception_turns < 2
                and (
                    ((not self._turn1_deep_anchor) and prev_kind == "start" and self._native_rtc_turns == 0)
                    or prev_kind in ("find_only", "other_perc")
                )
            )
        elif self._turn1_deep_anchor:
            smart_k1_eligible = prev_kind in ("find_only", "other_perc")
        else:
            smart_k1_eligible = (prev_kind == "start" and self._native_rtc_turns == 0) or prev_kind in ("find_only", "other_perc")
        if (
            self._smart_k1_enabled
            and eff_k > 1
            and not action_priority_active
            and not head_start_actions
            and smart_k1_eligible
        ):
            eff_k = 1
            self._smart_k1_turns += 1

        # spec guard: Cap combined head-start actions to max(0, eff_k - 2) so >= 2 fresh live racers ALWAYS run!
        hs_actions = list(head_start_actions or [])[: max(0, eff_k - 2)]
        live_k = max(1, eff_k - len(hs_actions))
        race_eps = self._pick_race_endpoints(live_k)
        timeout_s = min(self.request_timeout_s, max(1.0, left - 0.5))
        history_env = _extract_history_bindings(messages)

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

        perc_fast_track_eligible = bool(
            self._bok_perc_fast_track
            and not is_turn1_anchor
            and not hs_actions
            and not action_priority_active
            and prev_kind != "to_world"
            and self._consec_perception_turns >= self._bok_perc_fast_track_min_streak
            and eff_k >= 2
        )

        async with httpx.AsyncClient(**client_kwargs) as client:
            # CAG: Follow-Up Perception Fast-Track (`BOK_PERC_FAST_TRACK=1`, default OFF).
            # Turn-1 Anchor and ALL Action BoK turns remain 100% untouched. Dispatches lightweight K_perc=2
            # (1xLow + 1xMed); fast-returns on first AST-verified pure perception cell, or cancels & falls back
            # cleanly to standard full Action BoK (K=5) with ZERO counter double-counting if ANY action/syntax fail occurs!
            if perc_fast_track_eligible and not stop():
                ft_eps = self._pick_race_endpoints(2)
                ft_tasks: set[asyncio.Task[Tuple[int, Optional[_ClassifiedReply], Optional[str]]]] = set()
                ft_winner: Optional[_ClassifiedReply] = None
                ft_saw_action = False
                for ft_i, ft_ep in enumerate(ft_eps):
                    # live_k=3 maps racer_idx 0 -> low_spec, racer_idx 1 -> med_direct (strictly 1xLow + 1xMed!)
                    ft_payload, ft_eff, ft_tier, ft_strat = self._build_racer_payload_with_meta(
                        base_body, ft_i, 3, force_multi_effort=True
                    )
                    ft_t = asyncio.create_task(
                        self._stream_one(
                            client,
                            ft_i,
                            ft_ep,
                            ft_payload,
                            timeout_s,
                            stop,
                            history_env,
                            racer_effort=ft_eff,
                            effort_tier=ft_tier,
                            strategy_label=ft_strat,
                        )
                    )
                    ft_tasks.add(ft_t)
                try:
                    while ft_tasks and not stop():
                        ft_done, ft_pending = await asyncio.wait(ft_tasks, return_when=asyncio.FIRST_COMPLETED)
                        ft_tasks = set(ft_pending)
                        for dt in ft_done:
                            try:
                                _ft_st, ft_cand, _ft_err = dt.result()
                            except Exception:
                                ft_cand = None
                            if ft_cand is None:
                                continue
                            if _is_pure_perception_fast_track_candidate(ft_cand):
                                ft_winner = ft_cand
                                break
                            if ft_cand.kind in ("action", "finish", "wait"):
                                ft_saw_action = True
                                break
                        if ft_winner is not None or ft_saw_action:
                            break
                finally:
                    if ft_tasks:
                        for pt in ft_tasks:
                            pt.cancel()
                        self._cancels_sent += len(ft_tasks)
                        await asyncio.gather(*ft_tasks, return_exceptions=True)

                if ft_winner is not None and not stop():
                    ft_ev = dict(ft_winner.event or {})
                    ft_ev["bok_perc_fast_track"] = True
                    ft_ev["rtc_mode"] = "bok_perc_fast_track"

                    def _apply_pft_counters() -> None:
                        self._bok_perc_fast_track_hits += 1
                        self._native_rtc_turns += 1
                        self._perception_turns += 1
                        self._consec_perception_turns += 1
                        if self._consec_perception_turns > self._consec_perc_max:
                            self._consec_perc_max = self._consec_perception_turns
                        self._sync_cag_perc_streak_pause()

                    if _commit_counters_out is not None:
                        _commit_counters_out.append(_apply_pft_counters)
                    else:
                        _apply_pft_counters()
                    if _commit_log_events_out is not None:
                        _commit_log_events_out.append(ft_ev)
                    else:
                        self.log(ft_ev)
                    return ft_winner.reply

                if not stop():
                    self._bok_perc_fast_track_fallbacks += 1
                    rem_after_ft = deadline - time.monotonic()
                    if rem_after_ft <= 1.0:
                        raise GatewayError("out of time after perception fast-track fallback", "time")
                    timeout_s = min(self.request_timeout_s, max(1.0, rem_after_ft - 0.5))

            tasks: set[asyncio.Task[Tuple[int, Optional[_ClassifiedReply], Optional[str]]]] = set()
            task_eps: Dict[asyncio.Task[Any], str] = {}
            task_tiers: Dict[asyncio.Task[Any], str] = {}
            # CAG: Preserve `low/medium/high` tier diversity when merging verified head-start action(s)!
            slot_total = live_k
            slot_indices = list(range(live_k))
            if self._multi_effort_enabled and hs_actions and eff_k >= 3:
                covered_tiers = [str(c.event.get("effort_tier") or "").strip().lower() for c in hs_actions]
                all_specs = [
                    _resolve_multi_effort_slot(
                        si,
                        eff_k,
                        low_enable_thinking=self._bok_low_enable_thinking,
                        low_max_tokens=self._bok_low_max_tokens,
                        med_max_tokens=self._bok_med_max_tokens,
                        high_max_tokens=self._bok_high_max_tokens,
                        strategy_diversity=self._bok_strategy_diversity,
                    )
                    for si in range(eff_k)
                ]
                rem_cov = list(covered_tiers)
                chosen_slots: List[int] = []
                skipped_slots: List[int] = []
                for si, sp in enumerate(all_specs):
                    if sp.tier in rem_cov:
                        rem_cov.remove(sp.tier)
                        skipped_slots.append(si)
                    else:
                        chosen_slots.append(si)
                if len(chosen_slots) < live_k:
                    chosen_slots.extend(skipped_slots[: live_k - len(chosen_slots)])
                slot_indices = chosen_slots[:live_k]
                slot_total = eff_k
            for i, ep_url in enumerate(race_eps):
                racer_payload, racer_eff, racer_tier, racer_strat = self._build_racer_payload_with_meta(
                    base_body, slot_indices[i], slot_total
                )
                t = asyncio.create_task(
                    self._stream_one(
                        client,
                        i,
                        ep_url,
                        racer_payload,
                        timeout_s,
                        stop,
                        history_env,
                        racer_effort=racer_eff,
                        effort_tier=racer_tier,
                        strategy_label=racer_strat,
                    )
                )
                tasks.add(t)
                task_eps[t] = ep_url
                task_tiers[t] = racer_tier

            perception_cands: List[_ClassifiedReply] = []
            live_action_cands: List[_ClassifiedReply] = []
            wait_cands: List[_ClassifiedReply] = []
            finish_cands: List[_ClassifiedReply] = []
            fallback_no_tool: List[_ClassifiedReply] = []
            fallback_syntax: List[_ClassifiedReply] = []
            perc_first_ts: Optional[float] = None
            act_first_ts: Optional[float] = None
            first_valid_ts: Optional[float] = None
            fin_first_ts: Optional[float] = None
            winner: Optional[_ClassifiedReply] = None
            action_priority_counted = False
            solo_grace_counted = False
            deep_grace_start_ts: Optional[float] = None
            deep_grace_counted = False
            consensus_exit_recorded = False
            post_failure_turn = self._is_post_failure_turn()

            def _record_early_hs_stale(reason: str) -> None:
                if early_hs_ctx is None:
                    return
                with self._early_s2_lock:
                    if not early_hs_ctx.rejected_recorded:
                        early_hs_ctx.rejected_recorded = True
                        self._early_live_s2_rejected_stale += 1
                        self._record_early_s2_reject(reason, _locked=True)
                    if self._early_live_s2_consuming is early_hs_ctx.handle:
                        self._early_live_s2_consuming = None

            def _live_cag_state() -> Optional[Tuple[int, int, int]]:
                cag_rv = self._cag_engine
                if cag_rv is None:
                    return None
                sched_rv = getattr(cag_rv, "scheduler", None)
                if sched_rv is None or bool(getattr(sched_rv, "_closed", False)) or bool(getattr(sched_rv, "_context_invalidated", False)):
                    return None
                snap_rv = sched_rv.latest_snapshot()
                if snap_rv is None:
                    return None
                he_rv = getattr(snap_rv, "hard_epoch", None)
                ts_rv = getattr(snap_rv, "turn_seq", None)
                cs_rv = getattr(snap_rv, "committed_seq", None)
                if (
                    self._valid_ownership_int(he_rv)
                    and self._valid_ownership_int(ts_rv)
                    and self._valid_ownership_int(cs_rv)
                ):
                    return (he_rv, ts_rv, cs_rv)
                return None

            def _cand_cag_state_matches(c_chk: _ClassifiedReply, live_st: Optional[Tuple[int, int, int]]) -> bool:
                c_he = c_chk.event.get("cag_hard_epoch")
                if c_he is None:
                    return True
                if live_st is None or (not self._valid_ownership_int(c_he)) or c_he != live_st[0]:
                    return False
                c_ts = c_chk.event.get("cag_turn_seq")
                if (not self._valid_ownership_int(c_ts)) or c_ts != live_st[1]:
                    return False
                c_cs = c_chk.event.get("cag_committed_seq")
                if (not self._valid_ownership_int(c_cs)) or c_cs != live_st[2]:
                    return False
                return True

            def _revalidate_hs_actions_in_place(*, full: bool = False) -> List[_ClassifiedReply]:
                nonlocal hs_actions
                # CAG safety guard: Evict CAG-miss reusable head-start actions immediately if scheduler
                # `(hard_epoch, turn_seq, committed_seq)` advanced or context invalidated during the live race!
                if hs_actions and any(c.event.get("cag_hard_epoch") is not None for c in hs_actions):
                    live_st_rv = _live_cag_state()
                    hs_actions = [c for c in hs_actions if _cand_cag_state_matches(c, live_st_rv)]
                if early_hs_ctx is None or not any(c is early_hs_ctx.cand for c in hs_actions):
                    return hs_actions
                if self._early_s2_closed or early_hs_ctx.handle.stop_event.is_set():
                    hs_actions = [c for c in hs_actions if c is not early_hs_ctx.cand]
                    _record_early_hs_stale("consume_closed_or_stopped")
                    return hs_actions
                if full:
                    hs_err = early_hs_ctx.validate_fn()
                    if hs_err is not None:
                        hs_actions = [c for c in hs_actions if c is not early_hs_ctx.cand]
                        _record_early_hs_stale(hs_err)
                return hs_actions

            ik_active_race = bool(self._ik_prescreen_enabled and self._ik_check_fn is not None)

            def _ensure_ik_checked(c_ik: _ClassifiedReply) -> bool:
                # CAG: Share `c_ik.ik_attempted` across fast-exit, shallow-cancel guard, deep-grace guard,
                # `_run_ik_prescreen`, and `_select_action` so callbacks run AT MOST ONCE per candidate, record
                # `{"ok": False, "reason": ...}` on IK exception/invalid result, and allow target-less actions
                # (e.g. gripper-only turns with `targets_xyz=[]`) symmetrically with `_strict_ik_failed`!
                if ik_active_race and c_ik.targets_xyz and c_ik.ik_result is None and not c_ik.ik_attempted:
                    c_ik.ik_attempted = True
                    self._ik_check_calls += 1
                    try:
                        ik_res = self._invoke_ik_check(c_ik.targets_xyz[0], c_ik.angles_deg, c_ik.arm)
                        if isinstance(ik_res, Mapping):
                            c_ik.ik_result = dict(ik_res)
                        else:
                            c_ik.ik_result = {"ok": False, "reason": "ik_invalid_result"}
                    except (asyncio.CancelledError, concurrent.futures.CancelledError):
                        raise
                    except Exception as exc:
                        self._ik_check_error = type(exc).__name__
                        c_ik.ik_result = {"ok": False, "reason": "ik_error", "error": type(exc).__name__}
                if ik_active_race and c_ik.targets_xyz:
                    return isinstance(c_ik.ik_result, Mapping) and c_ik.ik_result.get("ok") is True
                return not (isinstance(c_ik.ik_result, Mapping) and c_ik.ik_result.get("ok") is False)

            def _should_wait_for_deep_grace(now_ts: float) -> Tuple[bool, float]:
                nonlocal deep_grace_start_ts, deep_grace_counted, consensus_exit_recorded
                if (not self._multi_effort_enabled) or self._bok_deep_grace_s <= 0.0 or not live_action_cands:
                    return False, 0.0
                combined_acts = _revalidate_hs_actions_in_place() + live_action_cands
                w86_dg_ik = bool(
                    is_turn1_anchor and (self._turn1_require_high or self._turn1_wait_s > 0.0)
                )
                if w86_dg_ik:
                    has_high_dg = any(c.event.get("effort_tier") == "high" and _ensure_ik_checked(c) for c in combined_acts)
                    if hs_actions:
                        hs_fresh_dg = _revalidate_hs_actions_in_place(full=True)
                        combined_acts = list(hs_fresh_dg) + live_action_cands
                        has_high_dg = any(
                            c.event.get("effort_tier") == "high" and _ensure_ik_checked(c) for c in combined_acts
                        )
                    now_ts = time.monotonic()
                else:
                    has_high_dg = any(c.event.get("effort_tier") == "high" for c in combined_acts)
                if has_high_dg:
                    return False, 0.0
                if not any(task_tiers.get(t) == "high" for t in tasks):
                    return False, 0.0
                if deep_grace_start_ts is None:
                    is_critical = bool(
                        is_turn1_anchor
                        or post_failure_turn
                        or any(_candidate_has_contact_transition(c) for c in combined_acts)
                    )
                    if (
                        (not is_critical)
                        and _has_tight_spatial_consensus(combined_acts, self._bok_consensus_m)
                    ):
                        consensus_exit_recorded = True
                        return False, 0.0
                    if (deadline - now_ts) <= 0.5:
                        return False, 0.0
                    deep_grace_start_ts = now_ts
                    deep_grace_counted = True
                    with self._tier_stats_lock:
                        self._bok_deep_grace_waits += 1
                deep_dl = min(deep_grace_start_ts + self._bok_deep_grace_s, deadline - 0.5)
                rem_d = deep_dl - now_ts
                if rem_d <= 0.0:
                    return False, 0.0
                return True, rem_d
            # Fast-perc speeds up read-only turns (find/measure), auto-disabling after 2 consec perc turns unless
            # opt-in `RTC_FAST_PERC_ALLOW_DEEP_STREAK=1` is set (keeping Turn-1 Deep-CoT Anchor & action_priority intact).
            fast_perc_streak_ok = self._fast_perc_allow_deep_streak or (self._consec_perception_turns < 2)
            fast_if_high_exit_recorded = False

            def _has_high_action_for_fast_exit() -> bool:
                if (
                    is_turn1_anchor
                    or (not self._multi_effort_enabled)
                    or self._bok_fast_if_high_s <= 0.0
                    or not live_action_cands
                ):
                    return False

                hs_cur_f = _revalidate_hs_actions_in_place()
                # CAG safety guard: Cheaply require >=1 high-tier candidate BEFORE invoking synchronous IK callbacks!
                if not any(c.event.get("effort_tier") == "high" for c in (hs_cur_f + live_action_cands)):
                    return False

                # CAG safety guard: Always revalidate head-start freshness AFTER synchronous IK callbacks
                # AND BEFORE computing the return Boolean (never in `finally:` after return evaluation!) so an
                # expired head-start `high` can NEVER return True or linger in `hs_actions`!
                live_reachable_f = [c for c in live_action_cands if _ensure_ik_checked(c)]
                if not live_reachable_f:
                    if hs_actions:
                        _revalidate_hs_actions_in_place(full=True)
                    return False
                hs_reachable_f = [c for c in hs_cur_f if _ensure_ik_checked(c)]
                if hs_actions:
                    hs_fresh_post = _revalidate_hs_actions_in_place(full=True)
                    hs_fresh_ids = {id(c) for c in hs_fresh_post}
                    hs_reachable_f = [c for c in hs_reachable_f if id(c) in hs_fresh_ids]
                else:
                    hs_reachable_f = []
                reachable_f = hs_reachable_f + live_reachable_f
                return any(c.event.get("effort_tier") == "high" for c in reachable_f)

            def _ordinary_action_exit_ready(now_ts: float, total_acts: int, *, is_ap: bool) -> bool:
                """CAG safety guard: True iff ordinary (non-fast-high) arbitration already mandates exiting now
                (including applicable solo-grace deadline so fast-high exits that cut solo grace short are accurately counted)."""
                solo_applies_ord = bool(
                    self._action_m >= 2
                    and self._action_harvest_s > 0.0
                    and self._bok_solo_grace_s > 0.0
                    and total_acts == 1
                    and bool(tasks)
                )
                ord_harv_dl = self._action_harvest_s + (self._bok_solo_grace_s if solo_applies_ord else 0.0)
                if is_ap:
                    if total_acts >= self._action_m:
                        return True
                    if self._action_harvest_s <= 0.0 and (len(perception_cands) + total_acts) >= self._action_m:
                        return True
                    if first_valid_ts is not None and (now_ts - first_valid_ts) >= ord_harv_dl:
                        return True
                    return False
                if self._action_harvest_s <= 0.0 or self._action_m <= 1 or total_acts >= self._action_m:
                    return True
                if (
                    (not self._no_shallow_cancel)
                    and total_acts >= 3
                    and self._action_m > 3
                    and act_first_ts is not None
                    and (now_ts - act_first_ts) >= 2.0
                ):
                    return True
                if act_first_ts is not None and (now_ts - act_first_ts) >= ord_harv_dl:
                    return True
                return False

            def _turn1_still_needs_high_perc() -> bool:
                if not (is_turn1_anchor and self._turn1_require_high and self._multi_effort_enabled):
                    return False
                if any(c.event.get("effort_tier") == "high" for c in perception_cands):
                    return False
                return any(task_tiers.get(t) == "high" for t in tasks)

            def _has_turn1_eligible_high(acts_list: Sequence[_ClassifiedReply]) -> bool:
                """CAG safety guard: When Turn-1 extended wait / require_high is enabled, require fresh
                IK-eligible `high` (revalidating head-start candidates both before and after synchronous IK!)."""
                if is_turn1_anchor and self._multi_effort_enabled and (self._turn1_require_high or self._turn1_wait_s > 0.0):
                    if hs_actions:
                        hs_t1 = _revalidate_hs_actions_in_place(full=True)
                        eff_t1 = list(hs_t1) + live_action_cands
                    else:
                        eff_t1 = list(acts_list)
                    has_t1 = any(c.event.get("effort_tier") == "high" and _ensure_ik_checked(c) for c in eff_t1)
                    if has_t1 and hs_actions:
                        hs_t1_post = _revalidate_hs_actions_in_place(full=True)
                        eff_t1 = list(hs_t1_post) + live_action_cands
                        has_t1 = any(c.event.get("effort_tier") == "high" and _ensure_ik_checked(c) for c in eff_t1)
                    return has_t1
                return any(c.event.get("effort_tier") == "high" for c in acts_list)

            def _turn1_still_needs_high_action(acts_list: Sequence[_ClassifiedReply], ref_ts: Optional[float], now_ts: float) -> bool:
                """CAG safety guard: Honor extended Turn-1 action wait (`RTC_TURN1_WAIT_S` / `RTC_TURN1_REQUIRE_HIGH`)
                consistently across batch, header, and timeout exits while a `high` racer is still in flight."""
                if not (
                    is_turn1_anchor
                    and self._multi_effort_enabled
                    and (self._turn1_require_high or self._turn1_wait_s > 0.0)
                ):
                    return False
                if _has_turn1_eligible_high(acts_list):
                    return False
                if not any(task_tiers.get(t) == "high" for t in tasks):
                    return False
                if (deadline - now_ts) <= 0.5:
                    return False
                t1_lim = max(self._action_harvest_s, self._turn1_wait_s)
                if ref_ts is None or (now_ts - ref_ts) < t1_lim:
                    return True
                return False

            if is_turn1_anchor:
                use_fast_perc = False
                eff_perc_order = live_k
                eff_perc_wait_s = self._turn1_wait_s if self._turn1_wait_s > 0.0 else self._perception_wait_s
            elif self._fast_perc_enabled and not action_priority_active and fast_perc_streak_ok:
                # spec guard: Accelerate perception replies AFTER classification using `_fast_perc_wait_s_v38` consistently!
                use_fast_perc = True
                eff_perc_order = min(live_k, self._fast_perc_order_v38)
                eff_perc_wait_s = min(self._perception_wait_s, self._fast_perc_wait_s_v38)
            else:
                use_fast_perc = (
                    self._perc_fast_order > 0
                    and not action_priority_active
                    and fast_perc_streak_ok
                )
                eff_perc_order = min(live_k, self._perc_fast_order) if use_fast_perc else min(live_k, self._perception_order)
                eff_perc_wait_s = self._perc_fast_wait_s if (use_fast_perc and eff_perc_order <= 1) else self._perception_wait_s
            # CAG safety guard: Gate `PERC_ORDER=1` escalated wait-floor strictly behind opt-in
            # `RTC_FAST_PERC_ESCALATE_WAIT=1` so all CAG default-OFF configs preserve 100% `bf007c3` parity!
            escalated_fast_perc = bool(
                self._fast_perc_escalate_wait
                and self._fast_perc_enabled
                and (not use_fast_perc)
                and (not is_turn1_anchor)
                and (not action_priority_active)
                and (not fast_perc_streak_ok)
            )

            try:
                while tasks and winner is None:
                    now = time.monotonic()
                    if stop():
                        raise GatewayError("stopped while waiting for the model", "stopped")
                    if deadline - now <= 0.5:
                        break
                    wait_to = max(0.0, deadline - now - 0.5)
                    # guard: Armed deep grace takes strict precedence over ordinary harvest/solo-grace timeouts (no floor > rem_d).
                    if deep_grace_start_ts is not None:
                        wait_d_armed, rem_d_armed = _should_wait_for_deep_grace(now)
                        if not wait_d_armed:
                            break
                        wait_to = min(wait_to, rem_d_armed)
                    elif action_priority_active and first_valid_ts is not None:
                        cur_acts_ap = _revalidate_hs_actions_in_place() + live_action_cands
                        cur_total_act = len(cur_acts_ap)
                        eff_harv = (
                            max(self._action_harvest_s, self._turn1_wait_s)
                            if (
                                is_turn1_anchor
                                and self._multi_effort_enabled
                                and self._turn1_wait_s > 0.0
                                and not _has_turn1_eligible_high(cur_acts_ap)
                                and any(task_tiers.get(t) == "high" for t in tasks)
                            )
                            else self._action_harvest_s
                        )
                        fast_high_ap = _has_high_action_for_fast_exit()
                        cur_total_act = len(hs_actions) + len(live_action_cands)
                        # CAG safety guard: Refresh monotonic clock & deadline budget after synchronous IK checks!
                        now = time.monotonic()
                        if deadline - now <= 0.5:
                            break
                        wait_to = max(0.0, deadline - now - 0.5)
                        if fast_high_ap:
                            eff_harv = min(eff_harv, self._bok_fast_if_high_s)
                        if (
                            self._action_m >= 2
                            and self._action_harvest_s > 0.0
                            and self._bok_solo_grace_s > 0.0
                            and cur_total_act == 1
                            and bool(tasks)
                            and (now - first_valid_ts) >= self._action_harvest_s
                        ):
                            solo_cap_ap = self._action_harvest_s + self._bok_solo_grace_s
                            if fast_high_ap:
                                solo_cap_ap = min(solo_cap_ap, self._bok_fast_if_high_s)
                            if solo_cap_ap > eff_harv and (now - first_valid_ts) < solo_cap_ap:
                                eff_harv = solo_cap_ap
                                if not solo_grace_counted:
                                    solo_grace_counted = True
                                    self._bok_solo_grace_waits += 1
                        rem = eff_harv - (now - first_valid_ts)
                        if rem <= 0.0:
                            if fast_high_ap and (now - first_valid_ts) >= self._bok_fast_if_high_s:
                                if (not fast_if_high_exit_recorded) and (not _ordinary_action_exit_ready(now, cur_total_act, is_ap=True)):
                                    fast_if_high_exit_recorded = True
                                break
                            wait_d, rem_d = _should_wait_for_deep_grace(now)
                            if wait_d:
                                wait_to = min(wait_to, rem_d)
                            else:
                                break
                        else:
                            wait_to = min(wait_to, max(0.01, rem))
                    elif act_first_ts is not None:
                        cur_acts_at = _revalidate_hs_actions_in_place() + live_action_cands
                        cur_total_act = len(cur_acts_at)
                        eff_harv = (
                            max(self._action_harvest_s, self._turn1_wait_s)
                            if (
                                is_turn1_anchor
                                and self._multi_effort_enabled
                                and self._turn1_wait_s > 0.0
                                and not _has_turn1_eligible_high(cur_acts_at)
                                and any(task_tiers.get(t) == "high" for t in tasks)
                            )
                            else self._action_harvest_s
                        )
                        fast_high_at = _has_high_action_for_fast_exit()
                        # CAG safety guard: Refresh BOTH `cur_acts_at` and `cur_total_act` AFTER post-IK head-start
                        # revalidation so stale expired head-start `high` can NEVER re-enable 2s shallow-cancel!
                        cur_acts_at = list(hs_actions) + live_action_cands
                        cur_total_act = len(cur_acts_at)
                        # CAG safety guard: Refresh monotonic clock & deadline budget after synchronous IK checks!
                        now = time.monotonic()
                        if deadline - now <= 0.5:
                            break
                        wait_to = max(0.0, deadline - now - 0.5)
                        if fast_high_at:
                            eff_harv = min(eff_harv, self._bok_fast_if_high_s)
                        if (
                            self._action_m >= 2
                            and self._action_harvest_s > 0.0
                            and self._bok_solo_grace_s > 0.0
                            and cur_total_act == 1
                            and bool(tasks)
                            and (now - act_first_ts) >= self._action_harvest_s
                        ):
                            solo_cap_at = self._action_harvest_s + self._bok_solo_grace_s
                            if fast_high_at:
                                solo_cap_at = min(solo_cap_at, self._bok_fast_if_high_s)
                            if solo_cap_at > eff_harv and (now - act_first_ts) < solo_cap_at:
                                eff_harv = solo_cap_at
                                if not solo_grace_counted:
                                    solo_grace_counted = True
                                    self._bok_solo_grace_waits += 1
                        rem = eff_harv - (now - act_first_ts)
                        if (
                            (not self._no_shallow_cancel)
                            and cur_total_act >= 3
                            and self._action_m > 3
                            and not _turn1_still_needs_high_action(cur_acts_at, act_first_ts, now)
                        ):
                            rem = min(rem, 2.0 - (now - act_first_ts))
                        if rem <= 0.0:
                            if fast_high_at and (now - act_first_ts) >= self._bok_fast_if_high_s:
                                if (not fast_if_high_exit_recorded) and (not _ordinary_action_exit_ready(now, cur_total_act, is_ap=False)):
                                    fast_if_high_exit_recorded = True
                                break
                            wait_d, rem_d = _should_wait_for_deep_grace(now)
                            if wait_d:
                                wait_to = min(wait_to, rem_d)
                            else:
                                break
                        else:
                            wait_to = min(wait_to, max(0.01, rem))
                    elif perc_first_ts is not None and not live_action_cands:
                        # guard: When `RTC_TURN1_REQUIRE_HIGH=1` and Turn-1 has 0 high perception yet while a high
                        # racer is still in-flight, extend perc wait by up to `_bok_deep_grace_s` (bounded by deadline)!
                        t1_perc_limit = eff_perc_wait_s + (
                            self._bok_deep_grace_s if _turn1_still_needs_high_perc() else 0.0
                        )
                        rem = t1_perc_limit - (now - perc_first_ts)
                        if rem <= 0.0:
                            break
                        wait_to = min(wait_to, max(0.01, rem))
                    elif fin_first_ts is not None:
                        rem = self._terminal_consensus_window_s - (now - fin_first_ts)
                        if rem <= 0.0:
                            break
                        wait_to = min(wait_to, max(0.01, rem))

                    done_set, tasks = await asyncio.wait(tasks, timeout=wait_to, return_when=asyncio.FIRST_COMPLETED)
                    if not done_set:
                        now_to = time.monotonic()
                        if deep_grace_start_ts is not None:
                            wait_d_to, _rem_d_to = _should_wait_for_deep_grace(now_to)
                            if wait_d_to:
                                continue
                            break
                        cur_acts_to = _revalidate_hs_actions_in_place(full=True) + live_action_cands
                        cur_total_act_to = len(cur_acts_to)
                        ref_ts_to = first_valid_ts if action_priority_active else act_first_ts
                        if ref_ts_to is not None:
                            full_harv_to = (
                                max(self._action_harvest_s, self._turn1_wait_s)
                                if (
                                    is_turn1_anchor
                                    and self._multi_effort_enabled
                                    and self._turn1_wait_s > 0.0
                                    and not _has_turn1_eligible_high(cur_acts_to)
                                    and any(task_tiers.get(t) == "high" for t in tasks)
                                )
                                else self._action_harvest_s
                            )
                            shallow_expired_to = (
                                (not action_priority_active)
                                and (not self._no_shallow_cancel)
                                and cur_total_act_to >= 3
                                and self._action_m > 3
                                and act_first_ts is not None
                                and (now_to - act_first_ts) >= 2.0
                                and not _turn1_still_needs_high_action(cur_acts_to, act_first_ts, now_to)
                            )
                            fast_high_to = _has_high_action_for_fast_exit()
                            # CAG safety guard: `_has_high_action_for_fast_exit` already ran full post-IK head-start
                            # revalidation right before returning; read `list(hs_actions)` directly so `fast_high_to`
                            # and `cur_acts_to` are 100% consistent!
                            cur_acts_to = list(hs_actions) + live_action_cands
                            cur_total_act_to = len(cur_acts_to)
                            # CAG safety guard: Refresh monotonic clock after synchronous IK checks!
                            now_to = time.monotonic()
                            if deadline - now_to <= 0.5:
                                break
                            shallow_expired_to = (
                                (not action_priority_active)
                                and (not self._no_shallow_cancel)
                                and cur_total_act_to >= 3
                                and self._action_m > 3
                                and act_first_ts is not None
                                and (now_to - act_first_ts) >= 2.0
                                and not _turn1_still_needs_high_action(cur_acts_to, act_first_ts, now_to)
                            )
                            # CAG safety guard: Scope post-revalidation harvest continuation strictly to CAG opt-in
                            # levers (`bok_fast_if_high_s > 0` or Turn-1 high wait) so default-OFF timeout handling
                            # preserves 100% `bf007c3` parity!
                            w86_to_cont_active = bool(
                                ((not is_turn1_anchor) and self._multi_effort_enabled and self._bok_fast_if_high_s > 0.0)
                                or (
                                    is_turn1_anchor
                                    and self._multi_effort_enabled
                                    and (self._turn1_wait_s > 0.0 or self._turn1_require_high)
                                )
                            )
                            if (
                                w86_to_cont_active
                                and (not fast_high_to)
                                and (not shallow_expired_to)
                                and (now_to - ref_ts_to) < full_harv_to
                            ):
                                if tasks and (deadline - now_to) > 0.5:
                                    continue
                                break
                            if fast_high_to:
                                if (now_to - ref_ts_to) >= self._bok_fast_if_high_s:
                                    if (not fast_if_high_exit_recorded) and (
                                        not _ordinary_action_exit_ready(now_to, cur_total_act_to, is_ap=action_priority_active)
                                    ):
                                        fast_if_high_exit_recorded = True
                                    break
                                if (
                                    (not shallow_expired_to)
                                    and (now_to - ref_ts_to) < full_harv_to
                                    and tasks
                                    and (deadline - now_to) > 0.5
                                ):
                                    continue
                            solo_cap_to = self._action_harvest_s + self._bok_solo_grace_s
                            if fast_high_to:
                                solo_cap_to = min(solo_cap_to, self._bok_fast_if_high_s)
                            if (
                                self._action_m >= 2
                                and self._action_harvest_s > 0.0
                                and self._bok_solo_grace_s > 0.0
                                and cur_total_act_to == 1
                                and bool(tasks)
                                and (deadline - now_to) > 0.5
                                and ((not w86_to_cont_active) or (now_to - ref_ts_to) >= self._action_harvest_s)
                                and (now_to - ref_ts_to) < solo_cap_to
                            ):
                                if not solo_grace_counted:
                                    solo_grace_counted = True
                                    self._bok_solo_grace_waits += 1
                                continue
                            wait_d_to, _rem_d_to = _should_wait_for_deep_grace(now_to)
                            if wait_d_to:
                                continue
                        elif (
                            perc_first_ts is not None
                            and not live_action_cands
                            and _turn1_still_needs_high_perc()
                            and (now_to - perc_first_ts) < (eff_perc_wait_s + self._bok_deep_grace_s)
                            and tasks
                            and (deadline - now_to) > 0.5
                        ):
                            continue
                        break

                    batch: List[_ClassifiedReply] = []
                    for dt in done_set:
                        try:
                            _st, cls, _err = dt.result()
                        except (asyncio.CancelledError, Exception):
                            continue
                        if cls is None:
                            continue
                        usage = cls.reply.usage or {}
                        self._total_prompt_tokens += int(usage.get("prompt", 0) or 0)
                        self._total_completion_tokens += int(usage.get("completion", 0) or 0)
                        batch.append(cls)

                    batch.sort(key=lambda c: (c.arrived_at, c.racer_idx))
                    had_valid_before = bool(perception_cands or live_action_cands)
                    had_fin = bool(finish_cands)
                    b_perc, b_act, b_fin = [], [], []
                    for c in batch:
                        if c.kind == "syntax_error":
                            self._syntax_rejected += 1
                            fallback_syntax.append(c)
                        elif c.kind == "no_tool":
                            self._no_tool_rejected += 1
                            fallback_no_tool.append(c)
                        elif c.kind == "perception":
                            b_perc.append(c)
                        elif c.kind == "action":
                            b_act.append(c)
                        elif c.kind == "wait":
                            wait_cands.append(c)
                        elif c.kind == "finish":
                            b_fin.append(c)

                    if b_perc:
                        perception_cands.extend(b_perc)
                        if perc_first_ts is None:
                            perc_first_ts = perception_cands[0].arrived_at
                    if b_act:
                        live_action_cands.extend(b_act)
                        with self._tier_stats_lock:
                            for c_act in b_act:
                                c_tier = str(c_act.event.get("effort_tier") or "")
                                if c_tier in self._bok_effort_tier_arrived:
                                    self._bok_effort_tier_arrived[c_tier] += 1
                                    c_sec = _as_finite_float(c_act.event.get("seconds"))
                                    if c_sec is not None and c_sec >= 0.0:
                                        self._bok_effort_tier_lat_samples[c_tier].append(c_sec)
                        if act_first_ts is None:
                            act_first_ts = live_action_cands[0].arrived_at
                    if first_valid_ts is None and (b_perc or b_act):
                        first_valid_ts = min(c.arrived_at for c in (b_perc[:1] + b_act[:1]))
                    if (b_perc or b_act) and ((had_fin and not had_valid_before) or b_fin):
                        self._finish_overruled += 1
                    elif b_fin and (perception_cands or live_action_cands):
                        self._finish_overruled += 1

                    if live_action_cands and len(live_action_cands) < self._action_m:
                        _revalidate_hs_actions_in_place(full=True)
                    else:
                        _revalidate_hs_actions_in_place(full=False)
                    total_actions = len(hs_actions) + len(live_action_cands)

                    # Unified Harvest Pool exit logic (v3.3: head-start actions never stall live perception turns!)
                    if action_priority_active and (perception_cands or live_action_cands):
                        ap_thresh = min(live_k, self._perc_fast_order) if self._perc_fast_order > 0 else eff_perc_order
                        if not action_priority_counted and len(perception_cands) >= ap_thresh and tasks:
                            self._action_priority_triggered += 1
                            action_priority_counted = True
                        # Never let fast perception cells prematurely cancel slower in-flight action cells!
                        if not tasks:
                            break
                        if deep_grace_start_ts is not None:
                            wait_d_ap_dg, _rem_d_ap_dg = _should_wait_for_deep_grace(time.monotonic())
                            if not wait_d_ap_dg:
                                break
                            continue
                        now_ap_b = time.monotonic()
                        total_actions = len(hs_actions) + len(live_action_cands)
                        if total_actions >= self._action_m:
                            if _turn1_still_needs_high_action(hs_actions + live_action_cands, first_valid_ts, now_ap_b):
                                continue
                            wait_d_ap, _rem_d_ap = _should_wait_for_deep_grace(now_ap_b)
                            if wait_d_ap:
                                continue
                            break
                        if self._action_harvest_s <= 0.0 and (len(perception_cands) + total_actions) >= self._action_m:
                            if _turn1_still_needs_high_action(hs_actions + live_action_cands, first_valid_ts, now_ap_b):
                                continue
                            wait_d_ap0, _rem_d_ap0 = _should_wait_for_deep_grace(now_ap_b)
                            if wait_d_ap0:
                                continue
                            break
                        # CAG safety guard: Evaluate fast-high eligibility THEN refresh clock, deadline budget, and
                        # candidate count after synchronous IK before deciding fast-exit!
                        fast_high_ap_b = _has_high_action_for_fast_exit()
                        now_ap_b = time.monotonic()
                        total_actions = len(hs_actions) + len(live_action_cands)
                        if deadline - now_ap_b <= 0.5:
                            break
                        if (
                            fast_high_ap_b
                            and first_valid_ts is not None
                            and (now_ap_b - first_valid_ts) >= self._bok_fast_if_high_s
                        ):
                            if (not fast_if_high_exit_recorded) and (not _ordinary_action_exit_ready(now_ap_b, total_actions, is_ap=True)):
                                fast_if_high_exit_recorded = True
                            break
                        continue

                    if live_action_cands and (b_act or act_first_ts is not None):
                        if not tasks:
                            break
                        if deep_grace_start_ts is not None:
                            # Deep grace already armed: exit immediately once a high-tier action lands or grace expires
                            wait_d_dg, _rem_d_dg = _should_wait_for_deep_grace(time.monotonic())
                            if not wait_d_dg:
                                break
                            continue
                        now_act_b = time.monotonic()
                        total_actions = len(hs_actions) + len(live_action_cands)
                        if (
                            (self._action_harvest_s <= 0.0 or self._action_m <= 1 or total_actions >= self._action_m)
                            or (
                                (not self._no_shallow_cancel)
                                and total_actions >= 3
                                and self._action_m > 3
                                and act_first_ts is not None
                                and (now_act_b - act_first_ts) >= 2.0
                            )
                        ):
                            if _turn1_still_needs_high_action(hs_actions + live_action_cands, act_first_ts, now_act_b):
                                continue
                            wait_d_act, _rem_d_act = _should_wait_for_deep_grace(now_act_b)
                            if wait_d_act:
                                continue
                            break
                        # CAG safety guard: Evaluate fast-high eligibility THEN refresh clock, deadline budget, and
                        # candidate count after synchronous IK before deciding fast-exit!
                        fast_high_act_b = _has_high_action_for_fast_exit()
                        now_act_b = time.monotonic()
                        total_actions = len(hs_actions) + len(live_action_cands)
                        if deadline - now_act_b <= 0.5:
                            break
                        if (
                            fast_high_act_b
                            and act_first_ts is not None
                            and (now_act_b - act_first_ts) >= self._bok_fast_if_high_s
                        ):
                            if (not fast_if_high_exit_recorded) and (not _ordinary_action_exit_ready(now_act_b, total_actions, is_ap=False)):
                                fast_if_high_exit_recorded = True
                            break
                        continue

                    # CAG safety guard: Turn-1 `RTC_TURN1_REQUIRE_HIGH` immediate exit once a `high` perception anchor
                    # arrives, independent of `wait_cands` (while preserving `live_action_cands` precedence above)!
                    if (
                        is_turn1_anchor
                        and self._turn1_require_high
                        and self._multi_effort_enabled
                        and perception_cands
                        and (not live_action_cands)
                        and any(c.event.get("effort_tier") == "high" for c in perception_cands)
                    ):
                        break

                    if perception_cands and not live_action_cands and not wait_cands:
                        if _turn1_still_needs_high_perc() and (eff_perc_wait_s + self._bok_deep_grace_s) > 0.0:
                            if not tasks:
                                break
                            continue
                        if use_fast_perc and eff_perc_order <= 1 and eff_perc_wait_s > 0.0:
                            if not tasks:
                                break
                            continue
                        if escalated_fast_perc and eff_perc_order <= 1 and eff_perc_wait_s > 0.0:
                            if not tasks:
                                break
                            continue
                        if eff_perc_order <= 1 or eff_perc_wait_s <= 0.0 or len(perception_cands) >= eff_perc_order or not tasks:
                            break
                        continue

                    if b_fin:
                        finish_cands.extend(b_fin)
                        if len(finish_cands) >= 2:
                            winner = finish_cands[0]
                            break
                        if fin_first_ts is None:
                            if tasks and self._terminal_consensus_window_s > 0.0:
                                fin_first_ts = finish_cands[0].arrived_at
                                self._finish_deferred += 1
                            else:
                                winner = finish_cands[0]
                                break
            finally:
                await self._cancel_losers(tasks, task_eps)

            if solo_grace_counted and (len(hs_actions) + len(live_action_cands)) >= 2:
                self._bok_solo_grace_rescued += 1
            if deep_grace_counted and any(c.event.get("effort_tier") == "high" for c in live_action_cands):
                with self._tier_stats_lock:
                    self._bok_deep_grace_rescued += 1

            # Unified Mixed-Pool Arbitration (v3.3/v3.5/v3.6/spec guard/spec):
            # 1) Pre-screen IK on `live_action_cands`: ONLY merge `hs_actions` if >=1 fresh live action survives IK
            #    (so if all live actions fail IK, speculative `hs_actions` can NEVER execute alone with 0 BoK!).
            # 2) spec v3.6 Deepest-Reasoning Anchor: when fallback_strategy=='deepest_reas', sort `live_surv` by
            #    (IK-ok, reasoning_tokens, reasoning_chars, completion_tokens) descending BEFORE BoK so `cand_0` is ALWAYS
            #    the deepest-reasoned anchor (>= Baseline depth), and Decision2 only overrules it on high visual conviction!
            race_w86_ik_strict = bool(
                self._multi_effort_enabled
                and (
                    ((not is_turn1_anchor) and self._bok_fast_if_high_s > 0.0)
                    or (is_turn1_anchor and (self._turn1_require_high or self._turn1_wait_s > 0.0))
                )
            )
            live_surv = (
                self._run_ik_prescreen(list(live_action_cands), strict_w86_ik=race_w86_ik_strict)
                if live_action_cands
                else []
            )
            fastest_live_tier = ""
            if live_surv:
                fastest_cand = min(live_surv, key=lambda c: (c.arrived_at, c.racer_idx))
                fastest_live_tier = str(fastest_cand.event.get("effort_tier") or "")
            if (self._fallback_strategy == "deepest_reas" or is_turn1_anchor) and len(live_surv) > 1:
                live_surv.sort(
                    key=lambda c: (
                        1 if (isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is True) else 0,
                        _reasoning_depth_key(c),
                    ),
                    reverse=True,
                )
            if race_w86_ik_strict and ik_active_race:
                live_has_reachable = any(
                    (isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is True)
                    or (
                        (not c.targets_xyz)
                        and (not c.ik_attempted)
                        and not (isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is False)
                    )
                    for c in live_surv
                )
            else:
                live_has_reachable = any(
                    not (isinstance(c.ik_result, Mapping) and c.ik_result.get("ok") is False)
                    for c in live_surv
                )
            # CAG guard: Full pre-merge freshness & cancellation revalidation BEFORE building merged pool!
            _revalidate_hs_actions_in_place(full=True)
            if race_w86_ik_strict and hs_actions and live_surv and live_has_reachable:
                hs_surv = self._run_ik_prescreen(list(hs_actions), strict_w86_ik=True)
                if hs_actions:
                    hs_fresh_ids = {id(c) for c in _revalidate_hs_actions_in_place(full=True)}
                    hs_surv = [c for c in hs_surv if id(c) in hs_fresh_ids]
                else:
                    hs_surv = []
            else:
                hs_surv = list(hs_actions)
            merged_actions = (list(live_surv) + hs_surv) if (live_surv and live_has_reachable) else list(live_surv)

            async def _select_action_verified(cands_for_s1: List[_ClassifiedReply]) -> Optional[_ClassifiedReply]:
                if any(bool(c.event.get("mc_bok_reused")) for c in cands_for_s1):
                    if _commit_counters_out is not None:
                        def _inc_mc_bok_reuse() -> None:
                            self._mc_bok_reuse_merges += 1
                        _commit_counters_out.append(_inc_mc_bok_reuse)
                    else:
                        self._mc_bok_reuse_merges += 1
                if any(bool(c.event.get("prefetch_headstart")) for c in cands_for_s1):
                    if _commit_counters_out is not None:
                        def _inc_pf_hs_merge() -> None:
                            self._prefetch_headstart_merges += 1
                        _commit_counters_out.append(_inc_pf_hs_merge)
                    else:
                        self._prefetch_headstart_merges += 1
                sel = await self._select_action(
                    messages, cands_for_s1, deadline=deadline, _strict_w86_ik=race_w86_ik_strict
                )
                # CAG safety guard: Re-verify full CAG-miss reused head-start `(hard_epoch, turn_seq, committed_seq)` after Visual S1 await!
                if sel is not None and sel.event.get("cag_hard_epoch") is not None:
                    live_st_post = _live_cag_state()
                    if not _cand_cag_state_matches(sel, live_st_post):
                        if len(live_surv) >= 2:
                            return await self._select_action(
                                messages, list(live_surv), deadline=deadline, _strict_w86_ik=race_w86_ik_strict
                            )
                        return live_surv[0] if live_surv else None
                has_early_hs = early_hs_ctx is not None and any(c is early_hs_ctx.cand for c in cands_for_s1)
                if has_early_hs and early_hs_ctx is not None and len(cands_for_s1) >= 2:
                    if sel is early_hs_ctx.cand:
                        hs_commit_err = early_hs_ctx.validate_fn()
                        if hs_commit_err is None:
                            with self._early_s2_lock:
                                locked_ep_mseq = self._read_cag_epoch_and_motion_seq()
                                if (
                                    self._early_s2_closed
                                    or self._early_live_s2_consuming is not early_hs_ctx.handle
                                    or early_hs_ctx.handle.stop_event.is_set()
                                ):
                                    hs_commit_err = "consume_closed_or_stopped"
                                elif (
                                    int(getattr(self, "_turn_seq", -1)) != early_hs_ctx.expected_turn_seq
                                    or locked_ep_mseq is None
                                    or locked_ep_mseq[0] != early_hs_ctx.handle.hard_epoch
                                    or locked_ep_mseq[1] != early_hs_ctx.handle.motion_seq
                                ):
                                    hs_commit_err = "consume_epoch_or_turn_mismatch"
                                else:
                                    self._early_live_s2_consuming = None
                                    early_hs_ctx.released = True
                                    _hs_sv_sel = early_hs_ctx.saved_s

                                    def _apply_hs_merge_sel(_sv: float = _hs_sv_sel) -> None:
                                        with self._early_s2_lock:
                                            self._early_live_s2_headstart_merges += 1
                                            self._early_live_s2_wall_saved_s += _sv

                                    if _commit_counters_out is not None:
                                        _commit_counters_out.append(_apply_hs_merge_sel)
                                    else:
                                        self._early_live_s2_headstart_merges += 1
                                        self._early_live_s2_wall_saved_s += _hs_sv_sel
                        if hs_commit_err is not None:
                            _record_early_hs_stale(hs_commit_err)
                            # Atomic discard -> fall back cleanly to fresh-only live candidates!
                            if len(live_surv) >= 2:
                                return await self._select_action(
                                    messages, list(live_surv), deadline=deadline, _strict_w86_ik=race_w86_ik_strict
                                )
                            return live_surv[0] if live_surv else None
                    else:
                        # Fresh live candidate won Visual S1 BoK; credit head-start merge only if still valid
                        if early_hs_ctx.validate_fn() is None:
                            with self._early_s2_lock:
                                locked_ep_mseq = self._read_cag_epoch_and_motion_seq()
                                if (
                                    not self._early_s2_closed
                                    and self._early_live_s2_consuming is early_hs_ctx.handle
                                    and not early_hs_ctx.handle.stop_event.is_set()
                                    and int(getattr(self, "_turn_seq", -1)) == early_hs_ctx.expected_turn_seq
                                    and locked_ep_mseq is not None
                                    and locked_ep_mseq[0] == early_hs_ctx.handle.hard_epoch
                                    and locked_ep_mseq[1] == early_hs_ctx.handle.motion_seq
                                ):
                                    self._early_live_s2_consuming = None
                                    early_hs_ctx.released = True
                                    _hs_sv_alt = early_hs_ctx.saved_s

                                    def _apply_hs_merge_alt(_sv: float = _hs_sv_alt) -> None:
                                        with self._early_s2_lock:
                                            self._early_live_s2_headstart_merges += 1
                                            self._early_live_s2_wall_saved_s += _sv

                                    if _commit_counters_out is not None:
                                        _commit_counters_out.append(_apply_hs_merge_alt)
                                    else:
                                        self._early_live_s2_headstart_merges += 1
                                        self._early_live_s2_wall_saved_s += _hs_sv_alt
                return sel

            perc_fast_ret_recorded = False
            perc_fast_order_ret_recorded = False
            if winner is None:
                if merged_actions and (len(merged_actions) >= 2 or action_priority_active or not perception_cands):
                    winner = await _select_action_verified(merged_actions)
                elif perception_cands:
                    perc_fast_ret_recorded = True
                    if use_fast_perc:
                        perc_fast_order_ret_recorded = True
                    perc_fb_strat = "deepest_reas" if is_turn1_anchor else self._fallback_strategy
                    winner = _select_fallback(perception_cands, perc_fb_strat)[1]
                elif merged_actions:
                    winner = await _select_action_verified(merged_actions)
                elif wait_cands:
                    winner = wait_cands[0]
                elif finish_cands:
                    winner = finish_cands[0]
                elif fallback_no_tool:
                    winner = fallback_no_tool[0]
                elif fallback_syntax:
                    winner = fallback_syntax[0]

            win_tier_sel = ""
            win_high_overruled = False
            if winner is not None and winner.kind == "action":
                win_tier_sel = str(winner.event.get("effort_tier") or "")
                win_high_overruled = bool(
                    self._multi_effort_enabled
                    and win_tier_sel == "high"
                    and fastest_live_tier == "low"
                    and len(merged_actions) >= 2
                )

        if winner is None:
            reply = super().ask(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
            fb_cls = classify_reply(reply, history_env=history_env)
            fb_kind = fb_cls.kind
            _fb_strict_ik = bool(
                self._multi_effort_enabled
                and self._ik_prescreen_enabled
                and self._ik_check_fn is not None
                and (
                    ((not is_turn1_anchor) and self._bok_fast_if_high_s > 0.0)
                    or (is_turn1_anchor and (self._turn1_require_high or self._turn1_wait_s > 0.0))
                )
            )
            if _fb_strict_ik and fb_kind == "action" and fb_cls.targets_xyz:
                if not self._run_ik_prescreen([fb_cls], strict_w86_ik=True):
                    reply = Reply(
                        text="[strict_ik_rejected] Fallback action failed IK check.",
                        calls=[],
                        finish_reason="stop",
                        usage=reply.usage,
                        reasoning=reply.reasoning,
                        seconds=float(getattr(reply, "seconds", 0.0) or 0.0),
                    )
                    fb_kind = "no_tool"
            # CAG safety guard: Pre-parse all integer token counts BEFORE deferred post-commit accounting!
            try:
                fb_ptok = int((reply.usage or {}).get("prompt", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                fb_ptok = 0
            try:
                fb_ctok = int((reply.usage or {}).get("completion", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                fb_ctok = 0
            fb_t1_tok = 0
            if is_turn1_anchor:
                _ru = reply.usage or {}
                try:
                    _rt = int(_ru.get("reasoning", 0) or 0)
                except (TypeError, ValueError, OverflowError):
                    _rt = 0
                fb_t1_tok = _rt if _rt > 0 else (len(str(reply.reasoning or "").strip()) // 4)

            _fb_cag_cfg = getattr(self._cag_engine, "config", None) if self._cag_engine is not None else None
            _fb_w86_active = bool(
                self._bok_fast_if_high_s > 0.0
                or self._turn1_require_high
                or self._turn1_wait_s > 0.0
                or self._fast_perc_escalate_wait
                or (
                    self._cag_engine is not None
                    and getattr(self._cag_engine, "enabled", False)
                    and (
                        getattr(_fb_cag_cfg, "depth2_chain_enabled", False)
                        or getattr(_fb_cag_cfg, "allow_planned_release_handoff", False)
                    )
                )
            )

            def _apply_fb_counters() -> None:
                if consensus_exit_recorded:
                    with self._tier_stats_lock:
                        self._bok_consensus_early_exit += 1
                if fast_if_high_exit_recorded:
                    self._bok_fast_if_high_exits += 1
                self._native_rtc_turns += 1
                self._total_prompt_tokens += fb_ptok
                self._total_completion_tokens += fb_ctok
                if _fb_w86_active:
                    if fb_kind == "action":
                        self._action_turns += 1
                        self._consec_perception_turns = 0
                    elif fb_kind == "perception":
                        self._perception_turns += 1
                        self._consec_perception_turns += 1
                        self._consec_perc_max = max(self._consec_perc_max, self._consec_perception_turns)
                self._sync_cag_perc_streak_pause()
                if is_turn1_anchor:
                    self._turn1_deep_anchor_reas_tok = fb_t1_tok

            if _commit_counters_out is not None:
                _commit_counters_out.append(_apply_fb_counters)
            else:
                _apply_fb_counters()
            return reply

        # CAG safety guard: Preserve Early Live-S2 head-start winner provenance independently of whether a CAS tuple exists!
        if early_hs_ctx is not None and winner is early_hs_ctx.cand:
            if _selected_early_hs_out is not None:
                _selected_early_hs_out.append(True)
        if winner.event.get("cag_hard_epoch") is not None:
            _w_che = winner.event.get("cag_hard_epoch")
            _w_cts = winner.event.get("cag_turn_seq")
            _w_ccs = winner.event.get("cag_committed_seq")
            if _selected_cag_he_out is not None and type(_w_che) is int:
                _selected_cag_he_out.append(_w_che)
            if (
                _selected_cag_cas_out is not None
                and type(_w_che) is int
                and type(_w_cts) is int
                and type(_w_ccs) is int
            ):
                _selected_cag_cas_out.append((_w_che, _w_cts, _w_ccs))
        elif early_hs_ctx is not None and winner is early_hs_ctx.cand and early_hs_ctx.cag_cas is not None:
            _e_che, _e_cts, _e_ccs = early_hs_ctx.cag_cas
            if _selected_cag_he_out is not None:
                _selected_cag_he_out.append(_e_che)
            if _selected_cag_cas_out is not None:
                _selected_cag_cas_out.append((_e_che, _e_cts, _e_ccs))

        win_t1_tok = 0
        if is_turn1_anchor:
            _rt, _rc, _ct, _ = _reasoning_depth_key(winner)
            win_t1_tok = _rt if _rt > 0 else (_rc // 4)
        win_kind = winner.kind
        win_ev = dict(winner.event) if winner.event else None

        def _apply_win_counters() -> None:
            if perc_fast_ret_recorded:
                self._perception_fast_returns += 1
            if perc_fast_order_ret_recorded:
                self._perc_fast_returns += 1
            if consensus_exit_recorded:
                with self._tier_stats_lock:
                    self._bok_consensus_early_exit += 1
            if fast_if_high_exit_recorded:
                self._bok_fast_if_high_exits += 1
            if is_turn1_anchor:
                self._turn1_deep_anchor_reas_tok = win_t1_tok
            self._native_rtc_turns += 1
            if win_kind == "action":
                self._action_turns += 1
                self._consec_perception_turns = 0
                with self._tier_stats_lock:
                    if win_tier_sel in self._bok_effort_tier_selected:
                        self._bok_effort_tier_selected[win_tier_sel] += 1
                    if win_high_overruled:
                        self._bok_high_overruled_low += 1
            elif win_kind == "perception":
                self._perception_turns += 1
                self._consec_perception_turns += 1
                if self._consec_perception_turns > self._consec_perc_max:
                    self._consec_perc_max = self._consec_perception_turns
            self._sync_cag_perc_streak_pause()

        if _commit_counters_out is not None:
            _commit_counters_out.append(_apply_win_counters)
        else:
            _apply_win_counters()

        if _commit_log_events_out is not None:
            if win_ev:
                _commit_log_events_out.append(win_ev)
        elif winner.event:
            self.log(winner.event)
        return winner.reply


__all__ = ["AgenticRtcGateway", "classify_reply"]
