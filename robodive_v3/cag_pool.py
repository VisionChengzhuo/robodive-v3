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
    # AND enforce _MAX_TOOL_CALL_ARGS_BYTES BEFORE `.strip()`, `.split()`, or AST parsing!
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
    # v3.9.2 (#716/#717/#721): Under enable_thinking=False, 27B frequently emits clean unfenced Python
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
      NEVER `[][0]`, NEVER `robot.look()[0]`, NEVER `print(...)[0]`, NEVER arbitrary container subscript)
    - Nested grounded perception calls inside `print(...)` and inside grounded perception call args
      (`print(...)` itself is permitted ONLY as a top-level `Expr` with optional `sep`/`end` str/None kwargs)
    - Closed read-only robot/session inspection attributes (`task`/`things`/`state`) ONLY inside `print(...)`
      (never sufficient on their own without an actual grounded perception call)
    - ZERO BinOp, ZERO setattr/delattr, ZERO non-numeric UnaryOp, ZERO NamedExpr, ZERO control flow/defs/imports/
      raise/return, ZERO attribute mutation, ZERO finish() anywhere in AST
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

    # 1. Unconditionally reject `finish()` or `NamedExpr` anywhere in the AST.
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
    """guard: Classify executable cell kind; reject `finish()` anywhere in AST and use an explicit recursive
    reachability walker (NEVER `ast.walk()`!) that skips Def/Class/Lambda/comprehensions/generators, respects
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

    # 1. Unconditionally classify `finish()` anywhere in the AST as `'finish'` (never allowed in CAG!).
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
# Opt-in planned-release handoff (`CAG_ALLOW_PLANNED_RELEASE_HANDOFF=1`) ONLY on nominal/fresh branches.
_PLANNED_RELEASE_ELIGIBLE_BRANCHES: FrozenSet[str] = frozenset(
    {"contingency_nominal", "live_fresh_fast"}
)
_AST_MAX_CODE_BYTES = 32768
_AST_MAX_NODES = 512
_AST_MAX_DEPTH = 32
_AST_ALLOWED_ROBOT_METHODS: FrozenSet[str] = frozenset({"goto", "gripper", "home", "look", "sleep", "wait"})
_AST_ALLOWED_BARE_CALLS: FrozenSet[str] = _AST_ALLOWED_ROBOT_METHODS | frozenset({"print"})
_AST_GOTO_ALLOWED_KWARGS: FrozenSet[str] = frozenset(
    {"arm", "xyz", "by", "pitch", "yaw", "roll", "grip", "grip_cmd", "open", "path", "dry_run", "contact", "gentle", "speed"}
)
_AST_RESERVED_IDENTIFIERS: FrozenSet[str] = (
    _AST_ALLOWED_BARE_CALLS | frozenset({"robot", "both", "eval", "exec", "getattr", "setattr", "delattr", "__import__", "open"})
)


def _extract_planned_release_arms_from_ast(code: str) -> Optional[FrozenSet[str]]:
    """strict positive-grammar AST analyzer for unconditional explicit `gripper(arm, 'open')` releases.

    Fail-closed invariants (guard / guard / guard / guard):
    - Exact `type(code) is str`, char & UTF-8 byte bounds `<= 32768` checked BEFORE `strip()`/`parse()`,
      iterative node count `<= 512` & depth `<= 32`, and `compile(tree, '<cag_ast>', 'exec')` verification.
    - Exact case-sensitive whitelisted callables (`robot.<fn>` or bare `<fn>`), NO `.lower()` on identifiers,
      NO dunder assignment targets (`__...`), NO `ast.BinOp` (prevents `1/0` or `1+"x"` raising before release).
    - Unconditional `goto(...)` arity, arm-conflict, and closed-kwarg validation.
    - Returns `frozenset` of explicitly released arms (`left`/`right`) ONLY if every explicitly opened arm is NOT
      subsequently closed and no `close -> open` or mixed grasp+release occurs.
    """
    if type(code) is not str:
        return None
    try:
        if len(code) > _AST_MAX_CODE_BYTES or len(code.encode("utf-8")) > _AST_MAX_CODE_BYTES:
            return None
        if not code.strip():
            return None
        tree = ast.parse(code)
        if not isinstance(tree, ast.Module) or not tree.body:
            return None

        # Iterative size & depth bound (100% immune to RecursionError / AST DoS)
        node_count = 0
        stack: List[Tuple[ast.AST, int]] = [(tree, 0)]
        while stack:
            cur, depth = stack.pop()
            node_count += 1
            if node_count > _AST_MAX_NODES or depth > _AST_MAX_DEPTH:
                return None
            for ch in ast.iter_child_nodes(cur):
                stack.append((ch, depth + 1))

        # guard: Verify AST actually compiles cleanly (rejects `__debug__ = False` and compile-invalid constructs)
        compile(tree, "<cag_ast>", "exec")

        bound_names: Set[str] = set()

        def _is_pure_passive_expr(root: ast.AST) -> bool:
            expr_stack: List[ast.AST] = [root]
            while expr_stack:
                nd = expr_stack.pop()
                if isinstance(nd, ast.Constant):
                    continue
                if isinstance(nd, ast.Name):
                    if (
                        type(nd.id) is not str
                        or nd.id.startswith("__")
                        or nd.id in _AST_RESERVED_IDENTIFIERS
                        or nd.id not in bound_names
                    ):
                        return False
                    continue
                if isinstance(nd, (ast.Tuple, ast.List)):
                    expr_stack.extend(nd.elts)
                    continue
                if isinstance(nd, ast.UnaryOp):
                    if isinstance(nd.op, (ast.UAdd, ast.USub)):
                        if isinstance(nd.operand, ast.Constant) and type(nd.operand.value) in (int, float):
                            continue
                        return False
                    if isinstance(nd.op, ast.Not):
                        expr_stack.append(nd.operand)
                        continue
                    return False
                return False
            return True

        def _const_str(nd: Optional[ast.AST]) -> Optional[str]:
            if isinstance(nd, ast.Constant) and type(nd.value) is str:
                return nd.value.strip().lower()
            return None

        def _const_bool(nd: Optional[ast.AST]) -> Optional[bool]:
            if isinstance(nd, ast.Constant) and type(nd.value) is bool:
                return nd.value
            return None

        arm_state: Dict[str, bool] = {}
        explicit_open_arms: Set[str] = set()

        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                if not stmt.targets:
                    return None
                for tgt in stmt.targets:
                    if not isinstance(tgt, ast.Name) or type(tgt.id) is not str:
                        return None
                    if tgt.id.startswith("__") or tgt.id in _AST_RESERVED_IDENTIFIERS:
                        return None
                if not _is_pure_passive_expr(stmt.value):
                    return None
                for tgt in stmt.targets:
                    bound_names.add(tgt.id)
                continue

            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
                return None

            call = stmt.value
            fn_name = ""
            if isinstance(call.func, ast.Attribute):
                # guard: Exact case-sensitive receiver `"robot"` & method name!
                if not (isinstance(call.func.value, ast.Name) and call.func.value.id == "robot"):
                    return None
                if type(call.func.attr) is not str or call.func.attr not in _AST_ALLOWED_ROBOT_METHODS:
                    return None
                fn_name = call.func.attr
            elif isinstance(call.func, ast.Name):
                if type(call.func.id) is not str or call.func.id not in _AST_ALLOWED_BARE_CALLS:
                    return None
                fn_name = call.func.id
            else:
                return None

            # Zero *args, zero **kwargs, zero duplicate kwargs, strictly passive argument expressions
            if any(isinstance(a, ast.Starred) for a in call.args):
                return None
            kw_map: Dict[str, ast.AST] = {}
            for kw in call.keywords:
                if kw.arg is None or kw.arg in kw_map:
                    return None
                kw_map[kw.arg] = kw.value
            for arg_nd in call.args:
                if not _is_pure_passive_expr(arg_nd):
                    return None
            for val_nd in kw_map.values():
                if not _is_pure_passive_expr(val_nd):
                    return None

            if fn_name == "print":
                # guard: Disallow kwargs on `print(...)` (prevents `print(end=1)` TypeError before release!)
                if kw_map:
                    return None
            elif fn_name == "gripper":
                cmd_keys_present = [ck for ck in ("cmd", "action", "goal", "state") if ck in kw_map]
                if len(cmd_keys_present) > 1 or not set(kw_map.keys()).issubset({"arm", "cmd", "action", "goal", "state"}):
                    return None
                raw_arm: Optional[str] = None
                raw_cmd: Optional[str] = None
                if len(call.args) == 2:
                    if kw_map:
                        return None
                    raw_arm = _const_str(call.args[0])
                    raw_cmd = _const_str(call.args[1])
                elif len(call.args) == 1:
                    if set(kw_map.keys()) != {"arm"}:
                        return None
                    raw_arm = _const_str(kw_map["arm"])
                    raw_cmd = _const_str(call.args[0])
                elif len(call.args) == 0:
                    if "arm" not in kw_map or len(cmd_keys_present) != 1 or len(kw_map) != 2:
                        return None
                    raw_arm = _const_str(kw_map["arm"])
                    raw_cmd = _const_str(kw_map[cmd_keys_present[0]])
                else:
                    return None
                if raw_arm not in ("left", "right", "both") or raw_cmd not in ("open", "close"):
                    return None
                targets = ("left", "right") if raw_arm == "both" else (raw_arm,)
                for t_arm in targets:
                    if raw_cmd == "open":
                        if arm_state.get(t_arm) is True:
                            return None
                        arm_state[t_arm] = False
                        explicit_open_arms.add(t_arm)
                    else:
                        arm_state[t_arm] = True
                        explicit_open_arms.discard(t_arm)
            elif fn_name == "goto":
                # guard: Unconditionally validate goto arity, closed kwargs & arm/xyz conflicts!
                if len(call.args) > 2 or not set(kw_map.keys()).issubset(_AST_GOTO_ALLOWED_KWARGS):
                    return None
                if "xyz" in kw_map:
                    if len(call.args) >= 2:
                        return None
                    if len(call.args) >= 1 and "arm" in kw_map:
                        return None
                    if len(call.args) == 1 and _const_str(call.args[0]) not in ("left", "right"):
                        return None
                if "arm" in kw_map:
                    if len(call.args) >= 2:
                        return None
                    if len(call.args) == 1 and not isinstance(call.args[0], (ast.Tuple, ast.List)):
                        return None
                    if _const_str(kw_map["arm"]) not in ("left", "right", "both"):
                        return None
                elif len(call.args) == 2:
                    if _const_str(call.args[0]) not in ("left", "right", "both"):
                        return None
                grip_keys = [gk for gk in ("grip", "grip_cmd", "open") if gk in kw_map]
                if len(grip_keys) > 1:
                    return None
                if len(grip_keys) == 1:
                    raw_arm = _const_str(kw_map["arm"]) if "arm" in kw_map else (_const_str(call.args[0]) if call.args else None)
                    if raw_arm not in ("left", "right", "both"):
                        return None
                    gk = grip_keys[0]
                    if gk == "open":
                        ob = _const_bool(kw_map[gk])
                        gcmd = ("open" if ob else "close") if ob is not None else None
                    else:
                        gcmd = _const_str(kw_map[gk])
                    if gcmd not in ("open", "close"):
                        return None
                    targets = ("left", "right") if raw_arm == "both" else (raw_arm,)
                    for t_arm in targets:
                        if gcmd == "open":
                            if arm_state.get(t_arm) is True:
                                return None
                            arm_state[t_arm] = False
                        else:
                            arm_state[t_arm] = True
                            explicit_open_arms.discard(t_arm)

        if not explicit_open_arms or not arm_state or not all(v is False for v in arm_state.values()):
            return None
        if not explicit_open_arms.issuperset(arm_state.keys()):
            return None
        return frozenset(explicit_open_arms)
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError, UnicodeError):
        return None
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
) -> Tuple[Optional[bool], Optional[Dict[str, bool]]]:
    """Derive expected post-cell holding state STRICTLY for monotonic planned grasps (`open* -> close+`).

    Safety invariants (guard / guard / v3.9.2.1):
    - ONLY enabled for `contingency_nominal` and `live_fresh_*` (NEVER `contingency_recovery`/`misalign`).
    - Allows leading approach `open` (`goto(..., grip='open')` / `gripper('open')`) ONLY when:
      (1) followed monotonically by `close` (`open* -> close+`, NEVER `close -> open` and NEVER ending in `open`), AND
      (2) target arm(s) (or global holding when unqualified) had `holding_at_spawn is False` (NEVER already `True`,
          so an unexpected drop during `open` or failed re-grasp while holding can NEVER pass!).
    - Fail-closed on ANY unresolved gripper command, unknown arm name, mixed explicit/unqualified arm addressing,
      any `close -> open` transition, any touched arm ending in `open`, or non-False spawn holding on leading `open`.
    """
    if branch_type in _GRASP_FAIL_BRANCH_TYPES:
        # CAG/CAG (guard) deterministic grasp-fail expectation: expect `False` strictly on target grasp-close arm(s)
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

    if branch_type is not None and branch_type not in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES:
        return None, None

    arm_state: Dict[str, bool] = {}
    arm_saw_open: Set[str] = set()
    arm_explicit_gripper_open: Set[str] = set()
    has_explicit_arm = False
    has_unqualified_arm = False
    has_opaque_both = False
    unqual_state: Optional[bool] = None
    unqual_saw_open = False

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
                unqual_state = False
            else:
                unqual_state = True

    if arm_state:
        if all(v is True for v in arm_state.values()):
            if arm_saw_open:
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

        # Opt-in fail-closed planned release (`CAG_ALLOW_PLANNED_RELEASE_HANDOFF=1`, default False).
        eff_allow_rel = (
            bool(allow_planned_release)
            if allow_planned_release is not None
            else _env_bool("CAG_ALLOW_PLANNED_RELEASE_HANDOFF", False)
        )
        if (
            eff_allow_rel
            and not has_opaque_both
            and branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES
            and all(v is False for v in arm_state.values())
            and arm_explicit_gripper_open.issuperset(arm_state.keys())
        ):
            # guard / guard: Pass raw exact-str directly into bounded AST parser (no caller-side `.strip()`!)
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
        if unqual_saw_open:
            if holding_at_spawn is not False:
                return None, None
            if arms_holding_at_spawn is not None and (
                any(arms_holding_at_spawn.get(a) is not False for a in ("left", "right"))
                or any(v is not False for v in arms_holding_at_spawn.values())
            ):
                return None, None
        return True, None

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
    # CAG / CAG modular knobs (dead CAG_PRE_SELECT & CAG_FAST_REPLAN removed!)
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
    # CAG (#1128, all default-OFF for strict backward compatibility):
    macro_chunk_libero: bool = False
    bg_effort_mix_enabled: bool = False
    bg_effort_low_max_tokens: int = 256
    bg_effort_med_max_tokens: int = 768
    mid_motion_dispatch_s: float = 0.0
    mid_motion_dispatch_frac: float = 0.45
    # CAG (#1185, all default-OFF for strict backward compatibility):
    unified_inmotion_bridge: bool = False
    phase_diverse_slots: bool = False
    # Opt-in fail-closed planned release handoff (default OFF -> 100% bit-identical to CAG)
    allow_planned_release_handoff: bool = False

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
        # CAG strict validation (reject bool/NaN/inf, clamp safe domains)
        object.__setattr__(self, "macro_chunk_libero", bool(self.macro_chunk_libero))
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
            bg_effort_mix_enabled=_env_bool("CAG_BG_EFFORT_MIX", False),
            bg_effort_low_max_tokens=_env_int("CAG_BG_EFFORT_LOW_MAX_TOKENS", 256, 64, 512),
            bg_effort_med_max_tokens=_env_int("CAG_BG_EFFORT_MED_MAX_TOKENS", 768, 128, 2048),
            mid_motion_dispatch_s=_env_float("CAG_MID_MOTION_DISPATCH_S", 0.0, 0.0, 10.0),
            mid_motion_dispatch_frac=_env_float("CAG_MID_MOTION_DISPATCH_FRAC", 0.45, 0.15, 0.85),
            unified_inmotion_bridge=_env_bool("CAG_UNIFIED_INMOTION_BRIDGE", False),
            phase_diverse_slots=_env_bool("CAG_PHASE_DIVERSE_SLOTS", False),
            allow_planned_release_handoff=_env_bool("CAG_ALLOW_PLANNED_RELEASE_HANDOFF", False),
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
    # CAG BUG-1: Authoritative post-motion outcome fields synchronized atomically by `record_motion_outcome()`
    # and strictly cleared on new motion start / committed turn / hard or soft invalidation.
    last_motion_reached: Optional[bool] = None
    last_motion_blocked: Optional[bool] = None
    last_motion_outcome_seq: int = 0

    def __post_init__(self) -> None:
        # guard: Always sanitize & freeze `progress_ledger` on direct LiveObsSnapshot construction!
        object.__setattr__(self, "progress_ledger", _sanitize_progress_ledger(self.progress_ledger))
        object.__setattr__(
            self,
            "last_motion_reached",
            self.last_motion_reached if type(self.last_motion_reached) is bool else None,
        )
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
    """Thread-safe multi-lane timeline recorder emitting exact `#653` §4 `cag_timeline.jsonl` schema."""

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
    BEFORE lock in `CandidatePool.admit()` — ZERO mutable `CAGCandidate` or `Reply` retained in pool!"""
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
        # CAGA: Immutable `(count, max_hard_epoch)` mirror updated under `self._lock` on every `_entries` mutation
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
        """CAGA: Caller MUST hold `self._lock`. Publishes an immutable `(count, max_hard_epoch)` tuple for O(1) lock-free reads."""
        n = len(self._entries)
        if n <= 0:
            self._fast_ready_meta = (0, -1)
        else:
            self._fast_ready_meta = (n, max(e.hard_epoch for e in self._entries.values()))

    def has_ready_candidate_fast(self, expected_hard_epoch: Optional[int] = None) -> bool:
        """CAGA: O(1) lock-free fast-path pre-check (NEVER acquires `self._lock`!).

        Returns True iff at least one pool entry is present (and, when `expected_hard_epoch` is provided as a strict
        int, at least one entry has `hard_epoch >= expected_hard_epoch`). Authoritative TTL/epoch/IK/holding/TCP
        filtering still runs off the motion thread inside `select_eligible()`.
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

    def admit(
        self, cand: CAGCandidate, *, allowed_tool_names: Optional[Set[str]] = None
    ) -> Tuple[bool, str]:
        """guard: Read `cand.reply` & `cand.code` EXACTLY ONCE at entry into an immutable
        `_FrozenReplyTemplate`, validate strictly against that single snapshot, derive canonical `actions` strictly
        from validated `code`, reject future timestamps, and store ONLY immutable `_PoolEntry` primitives!"""
        # guard: Single-read snapshot of `cand.reply`, `cand.code`, and `cand.branch_type` BEFORE any check (eliminates TOCTOU!)
        try:
            reply_tpl = _freeze_reply_once(cand.reply)
            snap_reply = _thaw_reply(reply_tpl)
            raw_code = _plain_str(cand.code or "").strip()
            branch_s = _plain_str(cand.branch_type)
        except Exception:
            with self._lock:
                self._api_rejected += 1
            return False, "invalid_tool_call"

        branch_allows_relocalize = branch_s in _PERCEPTION_RELOCALIZE_BRANCHES

        codes, calls_valid = _extract_all_codes_from_reply(snap_reply, allowed_tool_names=allowed_tool_names)
        if not calls_valid:
            with self._lock:
                self._api_rejected += 1
            return False, "invalid_tool_call"
        if codes:
            reply_code = "\n".join(_plain_str(c).strip() for c in codes if _plain_str(c).strip()).strip()
            # guard: Reject mismatch between `cand.code` and `cand.reply` executable code!
            if raw_code and raw_code != reply_code:
                with self._lock:
                    self._api_rejected += 1
                return False, "code_reply_mismatch"
            canon_code = reply_code
        else:
            if not raw_code:
                with self._lock:
                    self._non_action_rejected += 1
                return False, "empty_code"
            # guard: Reject as `code_reply_mismatch` if reply has non-empty text/calls yet yielded zero extracted code!
            if bool(snap_reply.calls) or bool(_plain_str(snap_reply.text or "").strip()):
                with self._lock:
                    self._api_rejected += 1
                return False, "code_reply_mismatch"
            codes = [raw_code]
            canon_code = raw_code

        has_any_action = False
        has_any_grounded_perc = False
        for c_part in codes:
            k_part = _classify_code_kind(c_part)
            if k_part == "syntax_error":
                with self._lock:
                    self._syntax_rejected += 1
                return False, "syntax_error"
            if k_part == "finish":
                with self._lock:
                    self._non_action_rejected += 1
                return False, "non_action_finish"
            if k_part == "no_tool":
                with self._lock:
                    self._non_action_rejected += 1
                return False, "non_action_no_tool"
            if _has_invalid_robot_api_usage(c_part):
                with self._lock:
                    self._api_rejected += 1
                return False, "invalid_robot_api"
            # guard: Require BOTH reachable top-level physical primitive AND non-empty canonical extracted actions!
            if k_part == "action" and bool(_canonical_actions_from_code(c_part)):
                has_any_action = True
            elif branch_allows_relocalize and _has_grounded_robot_perception_call(c_part):
                has_any_grounded_perc = True
            else:
                with self._lock:
                    self._non_action_rejected += 1
                return False, ("non_action_noop" if branch_allows_relocalize else f"non_action_{k_part}")
        if not has_any_action and not (branch_allows_relocalize and has_any_grounded_perc):
            with self._lock:
                self._non_action_rejected += 1
            return False, "non_action_noop"
        canon_kind = "action" if has_any_action else "perception"

        # guard, guard, guard, guard: Strictly validate & detach ALL primitives + reject future timestamps BEFORE `_lock`!
        try:
            req_id_s = _plain_str(cand.req_id)
            if not req_id_s:
                return False, "invalid_req_id"
            obs_ep_i = _strict_int(cand.obs_epoch)
            hard_ep_i = _strict_int(cand.hard_epoch)
            turn_i = _strict_int(cand.turn_seq)
            motion_i = _strict_int(cand.motion_seq)
            slot_i = _strict_int(cand.slot_id)
            if obs_ep_i is None or hard_ep_i is None or turn_i is None or motion_i is None or slot_i is None:
                return False, "invalid_candidate_metadata"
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
                return False, "invalid_candidate_metadata"
            scen_s = _plain_str(cand.scenario_label)
            model_s = _plain_str(cand.model)
            ep_s = _plain_str(cand.endpoint)
            trig_s = _plain_str(cand.trigger)
            is_fr_b = branch_s in _LIVE_FRESH_BRANCH_TYPES
            syn_b = _plain_bool(cand.used_synthetic_no_rgb)
            if syn_b is None:
                return False, "invalid_candidate_metadata"
            # guard: Non-synthetic candidates MUST carry strictly positive (> 0.0) obs_ts and rgb_ts!
            if (not syn_b) and (obs_f <= 0.0 or rgb_f <= 0.0):
                return False, "invalid_candidate_metadata"
            p_tok = _strict_int(cand.prompt_tokens)
            c_tok = _strict_int(cand.completion_tokens)
            r_tok = _strict_int(cand.reasoning_tokens)
            if p_tok is None or c_tok is None or r_tok is None:
                return False, "invalid_candidate_metadata"
            # guard: Authoritative canonical actions & rel-arms derived STRICTLY from validated `canon_code` & `snap_reply`!
            canon_acts = _canonical_actions_from_code(canon_code)
            rel_arms_t = _derive_canonical_relative_goto_arms(
                canon_code, snap_reply, allowed_tool_names=allowed_tool_names
            )
            h_sp = None if cand.holding_at_spawn is None else _plain_bool(cand.holding_at_spawn)
            if cand.holding_at_spawn is not None and h_sp is None:
                return False, "invalid_candidate_metadata"
            ah_sp, bad_ah = _detach_arms_holding_opt(cand.arms_holding_at_spawn)
            exp_h = None if cand.expected_holding is None else _plain_bool(cand.expected_holding)
            if cand.expected_holding is not None and exp_h is None:
                return False, "invalid_candidate_metadata"
            exp_ah: Optional[Dict[str, bool]] = None
            if cand.expected_arms_holding is not None:
                if not isinstance(cand.expected_arms_holding, Mapping):
                    return False, "invalid_candidate_metadata"
                exp_ah = {}
                for ak, av in cand.expected_arms_holding.items():
                    bv = _plain_bool(av)
                    if bv is None:
                        return False, "invalid_candidate_metadata"
                    exp_ah[_plain_str(ak)] = bv
            tcp_sp, bad_tcp = _detach_opt_xyz(cand.tcp_at_spawn)
            atcp_sp, bad_atcp = _detach_arms_tcp(cand.arms_tcp_at_spawn)
            act_tgt, bad_tgt = _detach_opt_xyz(cand.active_target_tcp)
            act_arms_tgt, bad_atgt = _detach_arms_tcp(getattr(cand, "active_arms_target_tcp", None))
            exp_tcp, _bad_etcp = _detach_opt_xyz(cand.expected_tcp)
            if bad_ah:
                return False, "invalid_candidate_metadata"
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
            }
        except Exception:
            return False, "invalid_candidate_metadata"

        evicted: List[_PoolEntry] = []
        with self._lock:
            # guard: Reject ANY req_id reuse across the entire episode pool lifetime (zero ABA!)
            if req_id_s in self._entries or req_id_s in self._seen_req_ids:
                return False, "duplicate_req_id"
            self._admission_seq += 1
            entry = _PoolEntry(admission_seq=self._admission_seq, **base_entry_kwargs)
            self._entries[req_id_s] = entry
            self._seen_req_ids.add(req_id_s)
            self._admitted_total += 1
            while len(self._entries) > self._cfg.max_pool_size:
                oldest = min(self._entries.values(), key=lambda e: (e.obs_epoch, e.done_ts, e.admission_seq))
                self._entries.pop(oldest.req_id, None)
                evicted.append(oldest)
            self._sync_fast_ready_meta_locked()
        for ev in evicted:
            self._record_evict(ev, "pool_cap")
        return True, "admitted"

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
    def _holding_flipped(
        cand: CAGCandidate,
        live_holding: Optional[bool],
        live_arms_holding: Optional[Mapping[str, Optional[bool]]],
        *,
        planned_release_arms: Optional[FrozenSet[str]] = None,
    ) -> bool:
        """Arm-aware, fail-closed holding consistency guard (guard / guard / ):
        - Rejects ANY unexpected drop (`True -> False`) FIRST, BEFORE expected-holding overrides,
          EXCEPT when opt-in `planned_release_arms` (strictly AST-verified unconditional
          `gripper(arm, 'open')` on `contingency_nominal`/`live_fresh_fast`) explicitly authorizes
          `arm_k -> False` AND `exp_arms[arm_k] is False` AND `cur_v is False`.
        - Allows planned grasp transitions (`expected_holding=True` / `expected_arms_holding={arm: True}`),
          while strictly failing closed on missing arm/global observations, failed grasps/releases, and untouched-arm flips."""
        exp_arms = cand.expected_arms_holding or {}
        spawn_arms = cand.arms_holding_at_spawn or {}
        # guard: Independently verify exact dual-arm `{"left", "right"}` boolean telemetry, transition invariants,
        # and global `any(...)` consistency across ALL THREE (`spawn_arms`, `exp_arms`, `live_arms_holding`)
        # BEFORE granting ANY per-arm OR global planned-release exception!
        rel_arms: Optional[FrozenSet[str]] = None
        if (
            planned_release_arms
            and set(planned_release_arms).issubset({"left", "right"})
            and getattr(cand, "branch_type", "") in _PLANNED_RELEASE_ELIGIBLE_BRANCHES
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
        # guard: Global unexpected True -> False drop ALWAYS fails closed unless complete dual-arm planned release passed!
        global_rel_ok = bool(
            rel_arms
            and {"left", "right"}.issubset(required_arms)
            and cand.expected_holding is False
            and live_holding is False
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
                    # v3.9.1 (#700 §4): During a normal >12cm goto, live_tcp moves toward active_target_tcp!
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

    def select_eligible(
        self,
        live_snap: LiveObsSnapshot,
        *,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        allow_fresh: bool = True,
        allow_stale_contingency: bool = True,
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
        now = time.monotonic()
        with self._lock:
            raw_entries = list(self._entries.values())
            pool_size_raw = len(raw_entries)

        survivors: List[CAGCandidate] = []
        evicted_pairs: List[Tuple[_PoolEntry, str]] = []

        # NEW-02 & guard & guard: Authoritative live_snap for holding & TCP; ignore stale older obs_epoch
        # post_state_info, and NEVER let unversioned post_state_info mask holding flips OR TCP drift in live_snap!
        live_holding = live_snap.holding
        live_arms_holding = live_snap.arms_holding
        live_tcp = live_snap.tcp_xyz
        live_arms_tcp = live_snap.arms_tcp
        post_holding_extra: Optional[bool] = None
        post_arms_holding_extra: Optional[Dict[str, Optional[bool]]] = None
        post_tcp_extra: Optional[Tuple[float, float, float]] = None
        post_arms_tcp_extra: Optional[Dict[str, Tuple[float, float, float]]] = None
        if post_state_info:
            pe = post_state_info.get("obs_epoch")
            post_is_older = isinstance(pe, int) and not isinstance(pe, bool) and pe < live_snap.obs_epoch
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

        planned_rel_arms_sel: Optional[FrozenSet[str]] = None
        if self._cfg.allow_planned_release_handoff and type(active_code) is str:
            if active_code != "":
                planned_rel_arms_sel = _extract_planned_release_arms_from_ast(active_code)
            else:
                raw_snap_ac = getattr(live_snap, "active_code", None)
                if type(raw_snap_ac) is str:
                    planned_rel_arms_sel = _extract_planned_release_arms_from_ast(raw_snap_ac)

        for ent in raw_entries:
            # 1. Hard epoch & TTL & RGB/obs future/age -> permanently evict from pool (evaluated on immutable `_PoolEntry`!)
            if ent.hard_epoch != live_snap.hard_epoch:
                evicted_pairs.append((ent, "hard_epoch_mismatch"))
                continue
            is_deep_dual = (
                self._cfg.dual_speed_enabled
                and ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            )
            # POOL-guard: Unconditionally fail closed on missing/zero/negative/future/over-age turn_seq for deep_subgoal_next!
            if is_deep_dual:
                cur_live_ts = _strict_int(live_snap.turn_seq)
                if (
                    cur_live_ts is None
                    or cur_live_ts <= 0
                    or ent.turn_seq <= 0
                    or ent.turn_seq > cur_live_ts
                    or (cur_live_ts - ent.turn_seq) > self._cfg.deep_max_turn_age
                ):
                    evicted_pairs.append((ent, "superseded_turn"))
                    continue
            if (not math.isfinite(ent.done_ts)) or ent.done_ts <= 0.0 or ent.done_ts > now or (now - ent.done_ts) > self._cfg.ttl_s:
                evicted_pairs.append((ent, "ttl_expired"))
                continue
            # guard: ALWAYS reject future/negative/non-finite timestamps even for synthetic contingencies!
            if (not math.isfinite(ent.rgb_ts)) or ent.rgb_ts < 0.0 or ent.rgb_ts > now:
                evicted_pairs.append((ent, "obs_too_old"))
                continue
            if (not math.isfinite(ent.obs_ts)) or ent.obs_ts < 0.0 or ent.obs_ts > now:
                evicted_pairs.append((ent, "obs_too_old"))
                continue
            # v3.9.1 (guard): Restrict obs_too_old AGE exemption STRICTLY to synthetic no-RGB active-turn contingency slots!
            active_turn_contingency = (
                (ent.used_synthetic_no_rgb is True)
                and (not ent.is_fresh)
                and ent.turn_seq > 0
                and (ent.turn_seq == live_snap.turn_seq)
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
                if ent.rgb_ts > 0.0 and (now - ent.rgb_ts) > eff_entry_obs_age:
                    evicted_pairs.append((ent, "obs_too_old"))
                    continue
                if ent.obs_ts > 0.0 and (now - ent.obs_ts) > eff_entry_obs_age:
                    evicted_pairs.append((ent, "obs_too_old"))
                    continue

            # 2. Holding flip & CAG/3 deterministic physical outcome gates (single & dual-arm; checks BOTH live_snap & non-older post_state_info!)
            if ent.is_fresh or ent.branch_type in _FAST_NOMINAL_BRANCH_TYPES or ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES:
                ent_rel_arms = (
                    planned_rel_arms_sel
                    if (
                        planned_rel_arms_sel
                        and ent.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES
                        and ent.hard_epoch == live_snap.hard_epoch
                        and ent.turn_seq > 0
                        and ent.turn_seq == live_snap.turn_seq
                    )
                    else None
                )
                flipped_live = self._holding_flipped(
                    ent, live_holding, live_arms_holding, planned_release_arms=ent_rel_arms  # type: ignore[arg-type]
                )
                flipped_post = (
                    (post_holding_extra is not None or post_arms_holding_extra is not None)
                    and self._holding_flipped(
                        ent,  # type: ignore[arg-type]
                        post_holding_extra if post_holding_extra is not None else live_holding,
                        post_arms_holding_extra if post_arms_holding_extra is not None else live_arms_holding,
                        planned_release_arms=ent_rel_arms,
                    )
                )
                if flipped_live or flipped_post:
                    evicted_pairs.append((ent, "holding_flipped"))
                    continue

            if ent.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                # guard, guard & guard: Deterministic hard gate requires exact positive `(hard_epoch, motion_seq)` match,
                # terminal grasp completion (`not live_snap.is_in_motion` OR authenticated terminal motion_outcome),
                # confirmed empty spawn state, confirmed False post-motion holding, and ZERO holding flips!
                m_blk_gf, m_rch_gf, orig_he_gf, orig_ms_gf = _unpack_authenticated_motion_outcome(motion_outcome)
                gf_terminal = (not live_snap.is_in_motion) or (
                    orig_he_gf is not None
                    and orig_he_gf == live_snap.hard_epoch
                    and orig_ms_gf is not None
                    and orig_ms_gf == live_snap.motion_seq
                    and (m_blk_gf is not None or m_rch_gf is not None)
                )
                same_gf_motion = (
                    live_snap.motion_seq > 0
                    and ent.motion_seq == live_snap.motion_seq
                    and ent.hard_epoch == live_snap.hard_epoch
                    and gf_terminal
                )
                gf_live_ok = (
                    same_gf_motion
                    and _grasp_fail_outcome_matched(ent, live_holding, live_arms_holding)
                    and (not self._holding_flipped(ent, live_holding, live_arms_holding))  # type: ignore[arg-type]
                )
                gf_post_ok = True
                if post_holding_extra is not None or post_arms_holding_extra is not None:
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
                # guard: Deterministic hard gate requires authenticated `(blocked, reached, origin_hard_epoch, origin_motion_seq)`
                # matching the EXACT `(hard_epoch, motion_seq)` of both `live_snap` and `ent`!
                m_blk, m_rch, orig_he, orig_ms = _unpack_authenticated_motion_outcome(motion_outcome)
                same_motion = (
                    live_snap.motion_seq > 0
                    and ent.motion_seq == live_snap.motion_seq
                    and orig_he is not None
                    and orig_he == live_snap.hard_epoch
                    and orig_he == ent.hard_epoch
                    and orig_ms is not None
                    and orig_ms == live_snap.motion_seq
                )
                if not (same_motion and _blocked_retract_outcome_matched(m_blk, m_rch)):
                    if same_motion and (m_blk is False and m_rch is True):
                        evicted_pairs.append((ent, "outcome_mismatch"))
                    continue

            # 3. Single-arm & dual-arm TCP drift guard on live_fresh_*, relative goto, or cross-turn deep_subgoal_next physical actions!
            deep_action_cross_turn = (
                is_deep_dual
                and ent.kind != "perception"
                and ent.turn_seq < live_snap.turn_seq
            )
            if ent.is_fresh or ent.has_relative_goto or deep_action_cross_turn:
                eff_drift_lim = (
                    float(self._cfg.deep_max_tcp_drift_m)
                    if (deep_action_cross_turn and not ent.is_fresh and not ent.has_relative_goto)
                    else float(self._cfg.max_tcp_drift_m)
                )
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

            if _violates_holding_safety(
                opt_c,
                holding=live_holding,
                post_tcp_xyz=live_tcp,
                arms_holding=arms_holding_bool,
                arms_tcp=live_arms_tcp,
            ):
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
            if (not ent.is_fresh) and not allow_stale_contingency:
                continue

            # 5. Main-thread-only fail-closed dry_run IK verification using authoritative `ent.canonical_actions` (guard)!
            c.ik_verified = False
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
        """CAG (guard / guard / guard) Mid-Preempt v2: Strict non-destructive check using the exact same
        deterministic outcome, exact `(hard_epoch, motion_seq)`, `_holding_flipped()`, freshness (`> 0.0` for
        non-synthetic), and relative-TCP-drift gates enforced by `select_eligible()` and `consume()`."""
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
                (ent.used_synthetic_no_rgb is True)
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
        now = (
            float(now_mono)
            if (
                now_mono is not None
                and isinstance(now_mono, (int, float))
                and not isinstance(now_mono, bool)
                and math.isfinite(float(now_mono))
            )
            else time.monotonic()
        )
        with self._lock:
            entries = list(self._entries.values())
        m_blk, m_rch, orig_he, orig_ms = _unpack_authenticated_motion_outcome(motion_outcome)
        live_tcp = live_snap.tcp_xyz
        live_arms_tcp = live_snap.arms_tcp
        deep_age = self._cfg.deep_max_turn_age if self._cfg.dual_speed_enabled else 0
        ready_total = 0
        ready_fresh = 0
        ready_nominal = 0
        ready_recovery = 0
        branches: Set[str] = set()
        planned_rel_arms_chr: Optional[FrozenSet[str]] = None
        if self._cfg.allow_planned_release_handoff:
            raw_chr_ac = getattr(live_snap, "active_code", None)
            if type(raw_chr_ac) is str:
                planned_rel_arms_chr = _extract_planned_release_arms_from_ast(raw_chr_ac)
        for ent in entries:
            if ent.hard_epoch != live_snap.hard_epoch:
                continue
            is_deep_ent = ent.branch_type in _DEEP_SUBGOAL_BRANCH_TYPES
            is_deep_dual = is_deep_ent and deep_age > 0
            if is_deep_dual:
                if live_snap.turn_seq > 0 and (ent.turn_seq <= 0 or ent.turn_seq > live_snap.turn_seq or (live_snap.turn_seq - ent.turn_seq) > deep_age):
                    continue
                eff_ttl = max(float(self._cfg.ttl_s), float(self._cfg.deep_max_obs_age_s))
                eff_obs_age = max(float(self._cfg.max_obs_age_s), float(self._cfg.deep_max_obs_age_s))
            else:
                if live_snap.turn_seq > 0 and ent.turn_seq != live_snap.turn_seq:
                    continue
                eff_ttl = float(self._cfg.ttl_s)
                eff_obs_age = float(self._cfg.max_obs_age_s)
            if (not math.isfinite(ent.done_ts)) or ent.done_ts <= 0.0 or ent.done_ts > now or (now - ent.done_ts) > eff_ttl:
                continue
            if (not math.isfinite(ent.rgb_ts)) or ent.rgb_ts < 0.0 or ent.rgb_ts > now:
                continue
            if (not math.isfinite(ent.obs_ts)) or ent.obs_ts < 0.0 or ent.obs_ts > now:
                continue
            active_turn_cont = (
                (ent.used_synthetic_no_rgb is True)
                and (not ent.is_fresh)
                and ent.turn_seq > 0
                and ent.turn_seq == live_snap.turn_seq
            )
            if not active_turn_cont:
                if (not ent.used_synthetic_no_rgb) and (ent.rgb_ts <= 0.0 or ent.obs_ts <= 0.0):
                    continue
                if ent.rgb_ts > 0.0 and (now - ent.rgb_ts) > eff_obs_age:
                    continue
                if ent.obs_ts > 0.0 and (now - ent.obs_ts) > eff_obs_age:
                    continue
            if is_deep_ent and (live_snap.holding is None and live_snap.arms_holding is None):
                continue
            ent_rel_arms_chr = (
                planned_rel_arms_chr
                if (
                    planned_rel_arms_chr
                    and ent.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES
                    and ent.hard_epoch == live_snap.hard_epoch
                    and ent.turn_seq > 0
                    and ent.turn_seq == live_snap.turn_seq
                )
                else None
            )
            if self._holding_flipped(
                ent, live_snap.holding, live_snap.arms_holding, planned_release_arms=ent_rel_arms_chr  # type: ignore[arg-type]
            ):
                continue
            deep_cross_turn = (
                is_deep_dual
                and ent.kind != "perception"
                and live_snap.turn_seq > 0
                and ent.turn_seq < live_snap.turn_seq
            )
            eff_drift = (
                float(self._cfg.deep_max_tcp_drift_m)
                if (deep_cross_turn and not ent.is_fresh and not ent.has_relative_goto)
                else float(self._cfg.max_tcp_drift_m)
            )
            if ent.has_relative_goto or ent.is_fresh or deep_cross_turn:
                if ent.tcp_invalid:
                    continue
                if deep_cross_turn and not (
                    (_is_finite_xyz(live_tcp) and _is_finite_xyz(ent.tcp_at_spawn))
                    or (bool(live_arms_tcp) and bool(ent.arms_tcp_at_spawn))
                ):
                    continue
                if self._tcp_drifted(
                    ent,
                    live_tcp,
                    live_arms_tcp,
                    eff_drift,
                    has_relative_goto=ent.has_relative_goto,
                    relative_goto_arms=ent.relative_goto_arms,
                ):
                    continue
            if ent.branch_type in _GRASP_FAIL_BRANCH_TYPES:
                gf_term = (not live_snap.is_in_motion) or (
                    orig_he is not None
                    and orig_he == live_snap.hard_epoch
                    and orig_ms is not None
                    and orig_ms == live_snap.motion_seq
                    and (m_blk is not None or m_rch is not None)
                )
                if not (
                    live_snap.motion_seq > 0
                    and ent.motion_seq == live_snap.motion_seq
                    and gf_term
                    and _grasp_fail_outcome_matched(ent, live_snap.holding, live_snap.arms_holding)
                ):
                    continue
            elif ent.branch_type in _BLOCKED_RETRACT_BRANCH_TYPES:
                if not (
                    live_snap.motion_seq > 0
                    and ent.motion_seq == live_snap.motion_seq
                    and orig_he is not None
                    and orig_he == live_snap.hard_epoch
                    and orig_ms is not None
                    and orig_ms == live_snap.motion_seq
                    and _blocked_retract_outcome_matched(m_blk, m_rch)
                ):
                    continue
            ready_total += 1
            branches.add(ent.branch_type)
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

        # guard / guard: Detach & validate ALL caller telemetry BEFORE acquiring `self._lock` (exact `type(...) is str`, fail closed!)
        caller_rel_arms_pf: Optional[FrozenSet[str]] = None
        owner_rel_arms_pf: Optional[FrozenSet[str]] = None
        owner_rel_he_pf: Optional[int] = None
        owner_rel_ts_pf: Optional[int] = None
        if active_code is not None and type(active_code) is not str:
            return None
        if self._cfg.allow_planned_release_handoff:
            if active_code is not None:
                caller_rel_arms_pf = _extract_planned_release_arms_from_ast(active_code)
            else:
                owner_rel = self._authoritative_outcome_owner
                if owner_rel is not None and hasattr(owner_rel, "latest_snapshot"):
                    try:
                        osnap = owner_rel.latest_snapshot()
                        if osnap is not None:
                            o_he = _strict_int(getattr(osnap, "hard_epoch", None))
                            o_ts = _strict_int(getattr(osnap, "turn_seq", None))
                            o_ac = getattr(osnap, "active_code", None)
                            if o_he is not None and o_ts is not None and o_ts > 0 and type(o_ac) is str:
                                owner_rel_arms_pf = _extract_planned_release_arms_from_ast(o_ac)
                                owner_rel_he_pf = o_he
                                owner_rel_ts_pf = o_ts
                    except Exception:
                        owner_rel_arms_pf = None
        det_hold: Optional[bool] = None
        if live_holding is not None:
            det_hold = _plain_bool(live_holding)
            if det_hold is None:
                return None
        det_arms_hold, bad_lah = _detach_arms_holding_opt(live_arms_holding)
        if bad_lah:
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

        evicted_reason: Optional[str] = None
        entry: Optional[_PoolEntry] = None
        with self._lock:
            ts = time.monotonic() if now_f is None else now_f
            if dl_f is not None and ts >= dl_f - 0.1:
                return None
            entry = self._entries.pop(req_id_s, None)
            if entry is None:
                return None
            self._sync_fast_ready_meta_locked()
            active_turn_cont = (
                (entry.used_synthetic_no_rgb is True)
                and (not entry.is_fresh)
                and entry.turn_seq > 0
                and (cur_ts_i is not None)
                and (entry.turn_seq == cur_ts_i)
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
            # POOL-guard: Use `deep_max_obs_age_s` directly for `deep_subgoal_next`, tightened by any explicit caller ceiling!
            if is_deep_dual:
                eff_entry_obs_age = (
                    float(self._cfg.deep_max_obs_age_s)
                    if max_obs_age_s is None
                    else min(eff_obs_age, float(self._cfg.deep_max_obs_age_s))
                )
            else:
                eff_entry_obs_age = eff_obs_age
            # POOL-guard: Unconditionally enforce `expected_hard_epoch` match for `deep_subgoal_next` (reject `None`!)
            if (is_deep_entry and (exp_he_i is None or entry.hard_epoch != exp_he_i)) or (
                exp_he_i is not None and entry.hard_epoch != exp_he_i
            ):
                evicted_reason = "hard_epoch_mismatch"
            # POOL-guard: Unconditionally fail closed on missing/zero/negative/future/over-age `current_turn_seq` for `deep_subgoal_next`!
            elif is_deep_dual and (
                cur_ts_i is None
                or cur_ts_i <= 0
                or entry.turn_seq <= 0
                or entry.turn_seq > cur_ts_i
                or (cur_ts_i - entry.turn_seq) > self._cfg.deep_max_turn_age
            ):
                evicted_reason = "superseded_turn"
            elif (not math.isfinite(entry.done_ts)) or entry.done_ts <= 0.0 or entry.done_ts > ts or (ts - entry.done_ts) > eff_ttl:
                evicted_reason = "ttl_expired"
            # guard & guard: ALWAYS reject future/negative/non-finite timestamps, and require > 0.0 for non-synthetic!
            elif (not math.isfinite(entry.rgb_ts)) or entry.rgb_ts < 0.0 or entry.rgb_ts > ts:
                evicted_reason = "obs_too_old"
            elif (not math.isfinite(entry.obs_ts)) or entry.obs_ts < 0.0 or entry.obs_ts > ts:
                evicted_reason = "obs_too_old"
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
                # guard: Fail closed on unknown `live_in_motion=None` unless an authoritative terminal outcome exists!
                gf_term_c = (live_in_motion is False) or (
                    exp_he_i is not None
                    and cur_ms_i is not None
                    and m_he_gf == exp_he_i
                    and m_ms_gf == cur_ms_i
                    and (m_blk_gf is not None or m_rch_gf is not None)
                )
                if not (
                    gf_term_c
                    and exp_he_i is not None
                    and entry.hard_epoch == exp_he_i
                    and cur_ms_i is not None
                    and cur_ms_i > 0
                    and entry.motion_seq == cur_ms_i
                    and _grasp_fail_outcome_matched(entry, det_hold, det_arms_hold)
                ):
                    evicted_reason = "outcome_mismatch"
            elif entry.branch_type in _BLOCKED_RETRACT_BRANCH_TYPES:
                # guard: Zero caller-supplied outcome params — read verified owning scheduler's immutable outcome tuple directly!
                owner = self._authoritative_outcome_owner
                auth_raw = owner._prev_motion_outcome_tuple if owner is not None else None
                m_blk_c, m_rch_c, m_orig_he, m_orig_ms = _unpack_authenticated_motion_outcome(auth_raw)
                if not (
                    exp_he_i is not None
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
                deep_action_cross_turn_c = (
                    is_deep_dual
                    and entry.kind != "perception"
                    and cur_ts_i is not None
                    and cur_ts_i > 0
                    and entry.turn_seq < cur_ts_i
                )
                eff_drift_c = (
                    float(self._cfg.deep_max_tcp_drift_m)
                    if (deep_action_cross_turn_c and not entry.is_fresh and not entry.has_relative_goto)
                    else eff_tcp_drift
                )
                missing_cross_turn_anchor_c = deep_action_cross_turn_c and not (
                    (_is_finite_xyz(det_tcp) and _is_finite_xyz(entry.tcp_at_spawn))
                    or (bool(det_arms_tcp) and bool(entry.arms_tcp_at_spawn))
                )
                # POOL-guard: Unconditionally require live holding telemetry & enforce holding check on `deep_subgoal_next` (ignoring `check_holding=False`)!
                missing_deep_holding = is_deep_entry and (det_hold is None and det_arms_hold is None)
                # guard: Require affirmative matching `expected_hard_epoch == entry.hard_epoch` AND `current_turn_seq == entry.turn_seq`!
                entry_rel_arms_pf: Optional[FrozenSet[str]] = None
                if (
                    self._cfg.allow_planned_release_handoff
                    and entry.branch_type in _PLANNED_RELEASE_ELIGIBLE_BRANCHES
                    and entry.turn_seq > 0
                    and exp_he_i is not None
                    and exp_he_i == entry.hard_epoch
                    and cur_ts_i is not None
                    and cur_ts_i == entry.turn_seq
                ):
                    if caller_rel_arms_pf is not None:
                        entry_rel_arms_pf = caller_rel_arms_pf
                    elif (
                        active_code is None
                        and owner_rel_arms_pf is not None
                        and owner_rel_he_pf == entry.hard_epoch
                        and owner_rel_ts_pf == entry.turn_seq
                    ):
                        entry_rel_arms_pf = owner_rel_arms_pf
                if (do_holding_check or is_deep_entry) and (
                    missing_deep_holding
                    or self._holding_flipped(
                        entry, det_hold, det_arms_hold, planned_release_arms=entry_rel_arms_pf  # type: ignore[arg-type]
                    )
                ):
                    evicted_reason = "holding_flipped"
                elif (entry.has_relative_goto or (do_tcp_check and entry.is_fresh) or deep_action_cross_turn_c) and (
                    missing_cross_turn_anchor_c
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
                ):
                    evicted_reason = "tcp_drift"
        if evicted_reason is not None:
            if defer_evict_log is not None:
                defer_evict_log.append((entry, evicted_reason))
            else:
                self._record_evict(entry, evicted_reason)
            return None
        # guard: Reconstruct a fresh detached `CAGCandidate` + fresh `Reply` strictly from `_PoolEntry`'s immutable template!
        return _materialize_candidate(entry)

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
                "cag_deep_survived_cross_turn": self._deep_survived_cross_turn,
                "cag_deep_survived_perception_op": self._deep_survived_perception_op,
                "cag_pool_eviction_hist": dict(self._eviction_hist),
            }

