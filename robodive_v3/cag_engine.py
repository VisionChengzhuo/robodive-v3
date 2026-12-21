"""Continuous Asynchronous Generation (CAG) — True 3-Clock Decoupled Engine for Agentic RTC.

Decouples the three clocks of closed-loop robotic execution:
  - Clock 1 (`ContinuousS2Scheduler`): Persistent background asyncio daemon maintaining
    `C = 4..5` staggered concurrent S2 requests on a fixed stagger interval (`CAG_STAGGER_S`)
    plus observation-epoch refreshes, continuously refilling a rolling `CandidatePool`
    without waiting for S1 selection or S0 motion completion.
  - Clock 2 (`ContinuousS1Consumer`): Zero-wait / sub-second visual discriminator pulling
    fresh eligible candidates from `CandidatePool` (or joining the earliest healthy
    in-flight staggered S2 request on transient empty pool instead of cold-starting `K=5`).
  - Clock 3 (`S0` execution hooks in `PreemptibleSessionProxy`): Main-thread-only
    `LiveObsSnapshot` publishing + optional generic reversible macro-chunk guidance so
    effective supply interval `dt_supply = L_S2 / C < T_action_cover`.

Strict Invariants:
  - Zero `hexashell/` edits, zero `robodive_v2` imports, Pure RGB (`depth=False`),
    zero simulator ground truth, zero task/object-name rules, zero secrets in logs.
  - Background S2 threads NEVER touch `session` or call `ik_check_fn` directly;
    `LiveObsSnapshot` publishing and `dry_run=True` IK screening run strictly on main thread.
  - Dedicated fast-nominal endpoints NEVER inherit the main provider's API key unless
    every dedicated origin is a subset of the main provider origins, and redirects are disabled.
"""
from __future__ import annotations

import ast
import asyncio
import base64
import copy
from dataclasses import dataclass, field
import errno
import inspect
import io
import json
import math
import os
from pathlib import Path
import secrets
import ssl
import stat
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import httpx
import numpy as np
from PIL import Image

from hexashell.runtime.llm import Reply, read_usage  # type: ignore[import]

from .contingency import (
    ContingencyOption,
    ContingencyScenario,
    _build_synthetic_tool_outcome,
    _dedupe_spatially_overlapping_options,
    _extract_code_summary,
    _extract_visual_trigger,
    _has_invalid_robot_api_usage,
    _is_holding_retry_suppressed,
    _is_stale_replay_option,
    _violates_holding_safety,
    extract_structured_actions,
)


MACRO_CHUNK_GUIDANCE = (
    "Prefer safe, reversible 2-3 primitive macro-blocks (for example, approach + descend + gripper, "
    "or lift + transit + align) when targets are already localized, avoiding isolated tiny micro-moves."
)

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
    "rejected_non_action_finish",
    "rejected_non_action_no_tool",
    "rejected_invalid_robot_api",
    "rejected_invalid_tool_call",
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
    # P1-04: Text fallback (fenced or unfenced) MUST require an authorized Python-code tool name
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


def _classify_code_kind(code: str) -> str:
    src = str(code or "").strip()
    if not src:
        return "no_tool"
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "syntax_error"
    has_action = False
    has_finish = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in ("goto", "gripper", "move_to", "open_gripper", "close_gripper", "both", "home"):
                has_action = True
            elif name == "finish":
                has_finish = True
    if has_finish:
        return "finish"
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
_EXPECTED_HOLDING_ELIGIBLE_BRANCHES: FrozenSet[str] = frozenset(
    {"contingency_nominal", "live_fresh_fast", "live_fresh_deep"}
)


def _derive_expected_holding(
    active_actions: Sequence[Mapping[str, Any]],
    arms_holding_at_spawn: Optional[Mapping[str, Optional[bool]]] = None,
    *,
    holding_at_spawn: Optional[bool] = None,
    branch_type: Optional[str] = None,
) -> Tuple[Optional[bool], Optional[Dict[str, bool]]]:
    """Derive expected post-cell holding state STRICTLY for monotonic planned grasps (`open* -> close+`).

    Safety invariants (P0-01 / P1-02 / v3.9.2.1):
    - ONLY enabled for `contingency_nominal` and `live_fresh_*` (NEVER `contingency_recovery`/`misalign`).
    - Allows leading approach `open` (`goto(..., grip='open')` / `gripper('open')`) ONLY when:
      (1) followed monotonically by `close` (`open* -> close+`, NEVER `close -> open` and NEVER ending in `open`), AND
      (2) target arm(s) (or global holding when unqualified) had `holding_at_spawn is False` (NEVER already `True`,
          so an unexpected drop during `open` or failed re-grasp while holding can NEVER pass!).
    - Fail-closed on ANY unresolved gripper command, unknown arm name, mixed explicit/unqualified arm addressing,
      any `close -> open` transition, any touched arm ending in `open`, or non-False spawn holding on leading `open`.
    """
    if branch_type is not None and branch_type not in _EXPECTED_HOLDING_ELIGIBLE_BRANCHES:
        return None, None

    arm_state: Dict[str, bool] = {}
    arm_saw_open: Set[str] = set()
    has_explicit_arm = False
    has_unqualified_arm = False
    unqual_state: Optional[bool] = None
    unqual_saw_open = False

    for act in active_actions or ():
        if not isinstance(act, Mapping):
            continue
        fn = str(act.get("fn") or "").strip().lower()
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
                    arm_state[t_arm] = False
                else:
                    arm_state[t_arm] = True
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
        if not all(v is True for v in arm_state.values()):
            return None, None
        if arm_saw_open:
            # P1-01: Require complete known boolean dual-arm telemetry so an untracked arm cannot mask a drop!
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
    """Format a bounded, canonical summary of physical steps in Turn-(t-1) (P1-03: canonical arms, max 8 steps / 512B)."""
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

    @classmethod
    def from_env(cls) -> "CAGConfig":
        raw_bases = os.environ.get("CAG_FAST_NOMINAL_BASES", "").strip()
        fn_bases = tuple(u.strip() for u in raw_bases.split(",") if u.strip())
        raw_tc = os.environ.get("CAG_TOOL_CHOICE", "auto").strip().lower()
        tc_mode = raw_tc if raw_tc in ("auto", "required", "function") else "auto"
        return cls(
            enabled=_env_bool("RTC_CAG_ENABLED", False),
            concurrency=_env_int("CAG_CONCURRENCY", 4, 1, 8),
            stagger_s=_env_float("CAG_STAGGER_S", 0.35, 0.05, 10.0),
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
            live_fresh_min_prob=_env_float("CAG_LIVE_FRESH_MIN_PROB", 0.78, 0.0, 1.0),
            live_fresh_min_margin=_env_float("CAG_LIVE_FRESH_MIN_MARGIN", 0.35, 0.0, 1.0),
            non_nominal_min_prob=_env_float("CAG_NON_NOMINAL_MIN_PROB", 0.92, 0.0, 1.0),
            non_nominal_min_margin=_env_float("CAG_NON_NOMINAL_MIN_MARGIN", 0.75, 0.0, 1.0),
            tool_choice_mode=tc_mode,
            fast_nominal_model=os.environ.get("CAG_FAST_NOMINAL_MODEL", "").strip(),
            fast_nominal_bases=fn_bases,
            fast_nominal_api_key=os.environ.get("CAG_FAST_NOMINAL_API_KEY", "").strip(),
            s1_timeout_s=_env_float("CAG_S1_TIMEOUT_S", 5.0, 0.2, 30.0),
            request_timeout_s=_env_float("CAG_REQUEST_TIMEOUT_S", 20.0, 1.0, 120.0),
            max_pool_size=_env_int("CAG_MAX_POOL_SIZE", 12, 2, 64),
        )


@dataclass(frozen=True)
class SlotSpec:
    slot_id: int
    branch_type: str  # live_fresh_fast | live_fresh_deep | contingency_nominal | contingency_misalign | contingency_recovery
    enable_thinking: bool
    reasoning_effort: Optional[str]
    max_tokens: int
    allow_fast_nominal_override: bool = False
    scenario_label: str = ""
    scenario_prompt: str = ""


_API_HYGIENE_CONTRACT = (
    "Start your Python code with line-1 `# TRIGGER: <concise observable post-motion RGB condition>`. "
    "You MUST call `robot.goto(...)` or `robot.gripper('close'|'open')` (trailing `robot.look('all')`/`robot.state()` "
    "is allowed ONLY after a physical motion/grip call; NEVER emit a perception-only `look`/`find`/`measure`/`state` cell, "
    "NEVER repeat the currently executing move/grasp, and NEVER call `finish()`). "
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
            "Assume the currently executing motion block succeeds cleanly. Prefer direct goto/gripper continuation "
            "from already-localized coordinates (avoid perception-only turns). Emit ONLY the next-stage executable "
            "Python action `python` tool call (1-3 lines). " + _API_HYGIENE_CONTRACT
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
            "Based on the latest live camera images and robot state, the active cell above is ALREADY EXECUTING/COMPLETING. "
            "Emit ONLY the NEXT distinct executable physical action `python` tool call (1-3 lines). " + _API_HYGIENE_CONTRACT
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
            "Reason carefully about 3D geometry, gripper alignment, and collisions from the latest live images; the active "
            "cell above is ALREADY EXECUTING/COMPLETING. Emit ONLY the NEXT distinct executable physical action `python` "
            "tool call. " + _API_HYGIENE_CONTRACT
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
    expected_holding: Optional[bool] = None
    expected_arms_holding: Optional[Dict[str, bool]] = None
    ik_verified: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def is_fresh(self) -> bool:
        return self.branch_type in _LIVE_FRESH_BRANCH_TYPES

    @property
    def is_non_nominal_contingency(self) -> bool:
        return self.branch_type in ("contingency_misalign", "contingency_recovery")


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

    @property
    def ep_t0(self) -> float:
        return self._ep_t0

    def rel_t(self, mono_ts: Optional[float] = None) -> float:
        ts = time.monotonic() if mono_ts is None else float(mono_ts)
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
            gap = (
                round(max(0.0, t_start - self._last_motion_end_ts), 4)
                if (event == "motion" and self._last_motion_end_ts is not None)
                else None
            )
            if event == "motion":
                self._last_motion_end_ts = float(t_end)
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
                    "dur_s": round(max(0.0, t_end - t_start), 4),
                    "gap_from_prev_s": gap,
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


class CandidatePool:
    """Thread-safe rolling candidate pool with pre-pool admission, staleness eviction, IK & 3D dedup."""

    def __init__(self, cfg: CAGConfig, timeline: CAGTimelineLogger) -> None:
        self._cfg = cfg
        self._timeline = timeline
        self._lock = threading.RLock()
        self._items: List[CAGCandidate] = []
        self._eviction_hist: Dict[str, int] = {}
        self._admitted_total = 0
        self._api_rejected = 0
        self._syntax_rejected = 0
        self._non_action_rejected = 0
        self._ik_rejected = 0
        self._spatial_dedup_dropped = 0
        self._replay_rejected = 0
        self._holding_vetoed = 0

    def _record_evict(self, cand: CAGCandidate, reason: str) -> None:
        safe_reason = _sanitize_status_reason(reason)
        with self._lock:
            self._eviction_hist[safe_reason] = self._eviction_hist.get(safe_reason, 0) + 1
        self._timeline.log_s2(
            event="evict",
            req_id=cand.req_id,
            slot_id=cand.slot_id,
            model=cand.model,
            endpoint=cand.endpoint,
            branch_type=cand.branch_type,
            obs_epoch=cand.obs_epoch,
            hard_epoch=cand.hard_epoch,
            motion_seq=cand.motion_seq,
            t_spawn=cand.spawn_ts,
            t_first_tok=cand.first_tok_ts,
            t_done=cand.done_ts,
            status=safe_reason,
            prompt_tok=cand.prompt_tokens,
            comp_tok=cand.completion_tokens,
            reas_tok=cand.reasoning_tokens,
            has_trigger=bool(cand.trigger),
        )

    def admit(
        self, cand: CAGCandidate, *, allowed_tool_names: Optional[Set[str]] = None
    ) -> Tuple[bool, str]:
        """Pre-pool static admission screening EVERY tool call in `cand.reply` (syntax, action, AST robot API guard)."""
        codes, calls_valid = _extract_all_codes_from_reply(cand.reply, allowed_tool_names=allowed_tool_names)
        if not calls_valid:
            with self._lock:
                self._api_rejected += 1
            return False, "invalid_tool_call"
        if not codes:
            raw_code = str(cand.code or "").strip()
            if not raw_code:
                with self._lock:
                    self._non_action_rejected += 1
                return False, "empty_code"
            codes = [raw_code]

        for c_part in codes:
            k_part = _classify_code_kind(c_part)
            if k_part == "syntax_error":
                with self._lock:
                    self._syntax_rejected += 1
                return False, "syntax_error"
            if k_part != "action":
                with self._lock:
                    self._non_action_rejected += 1
                return False, f"non_action_{k_part}"
            if _has_invalid_robot_api_usage(c_part):
                with self._lock:
                    self._api_rejected += 1
                return False, "invalid_robot_api"

        cand.kind = "action"

        evicted: List[CAGCandidate] = []
        with self._lock:
            self._items.append(cand)
            self._admitted_total += 1
            while len(self._items) > self._cfg.max_pool_size:
                self._items.sort(key=lambda c: (c.obs_epoch, c.done_ts))
                evicted.append(self._items.pop(0))
        for ev in evicted:
            self._record_evict(ev, "pool_cap")
        return True, "admitted"

    def drain_below_hard_epoch(self, new_hard_epoch: int) -> List[CAGCandidate]:
        """Atomically remove all candidates with `hard_epoch < new_hard_epoch` (caller logs evictions outside locks)."""
        with self._lock:
            keep: List[CAGCandidate] = []
            removed: List[CAGCandidate] = []
            for c in self._items:
                if c.hard_epoch < new_hard_epoch:
                    removed.append(c)
                else:
                    keep.append(c)
            self._items = keep
            return removed

    def drain_below_turn_seq(self, new_turn_seq: int) -> List[CAGCandidate]:
        """Atomically remove stale pre-action candidates from earlier turns (`turn_seq < new_turn_seq`)."""
        with self._lock:
            keep: List[CAGCandidate] = []
            removed: List[CAGCandidate] = []
            for c in self._items:
                if c.turn_seq < new_turn_seq:
                    removed.append(c)
                else:
                    keep.append(c)
            self._items = keep
            return removed

    def flush_all(self, reason: str) -> int:
        safe_reason = _sanitize_status_reason(reason)
        with self._lock:
            old = list(self._items)
            self._items.clear()
        for c in old:
            self._record_evict(c, safe_reason)
        return len(old)

    def size(self) -> int:
        with self._lock:
            return len(self._items)

    @staticmethod
    def _holding_flipped(
        cand: CAGCandidate,
        live_holding: Optional[bool],
        live_arms_holding: Optional[Mapping[str, Optional[bool]]],
    ) -> bool:
        """Arm-aware, fail-closed holding consistency guard (P0-01 / P1-01):
        Allows planned grasp transitions (`expected_holding=True` / `expected_arms_holding={arm: True}`),
        while strictly failing closed on missing arm/global observations, failed grasps, untouched-arm flips,
        and ANY unexpected drop (`True -> False`)!"""
        exp_arms = cand.expected_arms_holding or {}
        spawn_arms = cand.arms_holding_at_spawn or {}
        required_arms = set(exp_arms.keys()) | {k for k, v in spawn_arms.items() if v is not None}
        if required_arms:
            if not live_arms_holding:
                return True
            for arm_k in required_arms:
                cur_v = live_arms_holding.get(arm_k)
                if cur_v is None:
                    return True
                if arm_k in exp_arms:
                    if cur_v != exp_arms[arm_k]:
                        return True
                else:
                    prev_v = spawn_arms.get(arm_k)
                    if prev_v is not None and cur_v != prev_v:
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
        cand: CAGCandidate,
        live_tcp: Optional[Tuple[float, float, float]],
        live_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]],
        max_drift_m: float,
    ) -> bool:
        if not (isinstance(max_drift_m, (int, float)) and math.isfinite(float(max_drift_m))):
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
                    if cand.active_target_tcp is not None:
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
                    if eff_d > max_drift_m:
                        return True
                except Exception:
                    return True
        # P1-09: Independently validate EVERY arm coord first (fail closed on NaN/Inf or missing spawn arm!)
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
                    d = math.dist(
                        (float(cur_pt[0]), float(cur_pt[1]), float(cur_pt[2])),
                        (float(prev_pt[0]), float(prev_pt[1]), float(prev_pt[2])),
                    )
                    if (not math.isfinite(d)) or d > max_drift_m:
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
    ) -> Tuple[List[CAGCandidate], int]:
        """Main-thread candidate filtering: TTL, rgb_ts age, epochs, holding flip/safety, dual-arm TCP drift, replay, fail-closed IK, 3D dedup."""
        now = time.monotonic()
        with self._lock:
            raw_items = list(self._items)
            pool_size_raw = len(raw_items)

        survivors: List[CAGCandidate] = []
        evicted_pairs: List[Tuple[CAGCandidate, str]] = []

        # NEW-02 & P1-79C-02 & P1-4CF-02: Authoritative live_snap for holding & TCP; ignore stale older obs_epoch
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

        for c in raw_items:
            # 1. Hard epoch & TTL & RGB/obs age -> permanently evict from pool
            if c.hard_epoch != live_snap.hard_epoch:
                evicted_pairs.append((c, "hard_epoch_mismatch"))
                continue
            if (now - c.done_ts) > self._cfg.ttl_s:
                evicted_pairs.append((c, "ttl_expired"))
                continue
            # v3.9.1 (P1-03): Restrict obs_too_old exemption STRICTLY to synthetic no-RGB active-turn contingency slots!
            active_turn_contingency = (
                (c.used_synthetic_no_rgb is True)
                and (not c.is_fresh)
                and c.turn_seq > 0
                and (c.turn_seq == live_snap.turn_seq)
            )
            if not active_turn_contingency:
                if c.rgb_ts > 0.0 and (now - c.rgb_ts) > self._cfg.max_obs_age_s:
                    evicted_pairs.append((c, "obs_too_old"))
                    continue
                if c.obs_ts > 0.0 and (now - c.obs_ts) > self._cfg.max_obs_age_s:
                    evicted_pairs.append((c, "obs_too_old"))
                    continue

            # 2. Holding flip guard on live_fresh_* (single & dual-arm; checks BOTH live_snap and non-older post_state_info!)
            if c.is_fresh:
                flipped_live = self._holding_flipped(c, live_holding, live_arms_holding)
                flipped_post = (
                    (post_holding_extra is not None or post_arms_holding_extra is not None)
                    and self._holding_flipped(
                        c,
                        post_holding_extra if post_holding_extra is not None else live_holding,
                        post_arms_holding_extra if post_arms_holding_extra is not None else live_arms_holding,
                    )
                )
                if flipped_live or flipped_post:
                    evicted_pairs.append((c, "holding_flipped"))
                    continue

            # 3. Single-arm & dual-arm TCP drift guard on live_fresh_* (checks BOTH authoritative live_snap & non-older post_state_info!)
            if c.is_fresh:
                drifted_live = self._tcp_drifted(c, live_tcp, live_arms_tcp, self._cfg.max_tcp_drift_m)
                drifted_post = (
                    (post_tcp_extra is not None or post_arms_tcp_extra is not None)
                    and self._tcp_drifted(
                        c,
                        post_tcp_extra if post_tcp_extra is not None else live_tcp,
                        post_arms_tcp_extra if post_arms_tcp_extra is not None else live_arms_tcp,
                        self._cfg.max_tcp_drift_m,
                    )
                )
                if drifted_live or drifted_post:
                    evicted_pairs.append((c, "tcp_drift"))
                    continue

            # 4. Replay & holding-safety guards (reuse contingency.py battle-tested filters)
            opt_c = self._to_contingency_option(c, c.req_id)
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
                evicted_pairs.append((c, "stale_replay"))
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
                evicted_pairs.append((c, "holding_safety_veto"))
                continue

            if (not c.is_fresh) and _is_holding_retry_suppressed(
                opt_c,
                holding=live_holding,
                arms_holding=arms_holding_bool,
            ):
                with self._lock:
                    self._holding_vetoed += 1
                evicted_pairs.append((c, "holding_retry_suppressed"))
                continue

            if c.obs_epoch < min_obs_epoch:
                continue
            if c.is_fresh and not allow_fresh:
                continue
            if (not c.is_fresh) and not allow_stale_contingency:
                continue

            # 5. Main-thread-only fail-closed dry_run IK verification (P1-10 + v3.9.1 #702: real vision_ik signature + relative by=!)
            c.ik_verified = False
            total_gotos = _count_goto_calls(c.code)
            goto_acts = [act for act in c.actions if act.get("fn") == "goto"]
            if total_gotos < 0 or len(goto_acts) != total_gotos:
                with self._lock:
                    self._ik_rejected += 1
                evicted_pairs.append((c, "ik_unreachable"))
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
                    # P1-01: When a_arm is explicitly specified, NEVER fall back to "_default" — fail closed if missing!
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
                # P1-02: Fail closed if ANY explicitly provided orientation component is non-numeric or non-finite!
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
                evicted_pairs.append((c, "ik_unreachable"))
                continue

            if resolved_targets:
                if ik_check_fn is None:
                    with self._lock:
                        self._ik_rejected += 1
                    evicted_pairs.append((c, "ik_unreachable"))
                    continue
                ik_ok = True
                for eff_xyz, angles_arg, a_arm in resolved_targets:
                    try:
                        # Exact `vision_ik.build_session_ik_checker` signature: `(target_xyz, angles=None, arm=None)`
                        res = ik_check_fn(eff_xyz, angles_arg, arm=a_arm)
                    except Exception:
                        ik_ok = False
                        break
                    if not isinstance(res, Mapping) or (res.get("ok") is not True and res.get("reachable") is not True):
                        ik_ok = False
                        break
                if not ik_ok:
                    with self._lock:
                        self._ik_rejected += 1
                    evicted_pairs.append((c, "ik_unreachable"))
                    continue
                c.ik_verified = True
            else:
                c.ik_verified = ik_check_fn is not None

            survivors.append(c)

        evicted_ids = {c.req_id for c, _ in evicted_pairs}
        if evicted_ids:
            with self._lock:
                self._items = [c for c in self._items if c.req_id not in evicted_ids]
            for c, reason in evicted_pairs:
                self._record_evict(c, reason)

        if not survivors:
            return [], pool_size_raw

        survivors.sort(
            key=lambda c: (
                int(c.obs_epoch),
                1 if c.is_fresh else 0,
                int(c.reasoning_tokens),
                float(c.done_ts),
            ),
            reverse=True,
        )

        # 6. 3D spatial deduplication (<1.5cm, <10 deg) so S1 sees genuinely distinct trajectories
        deduped = self._dedupe_candidates(survivors, live_tcp=live_tcp, live_arms_tcp=live_arms_tcp)
        return deduped[: max(1, int(max_candidates))], pool_size_raw

    def _dedupe_candidates(
        self,
        cands: List[CAGCandidate],
        *,
        live_tcp: Optional[Tuple[float, float, float]] = None,
        live_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
    ) -> List[CAGCandidate]:
        if len(cands) <= 1:
            return cands
        wrapped: List[ContingencyOption] = []
        by_id: Dict[str, CAGCandidate] = {}
        for i, c in enumerate(cands):
            oid = f"cag_{i}"
            by_id[oid] = c
            wrapped.append(self._to_contingency_option(c, oid))
        kept_opts, dropped = _dedupe_spatially_overlapping_options(
            wrapped, post_tcp=live_tcp, post_arms_tcp=live_arms_tcp
        )
        if dropped > 0:
            with self._lock:
                self._spatial_dedup_dropped += int(dropped)
        return [by_id[o.option_id] for o in kept_opts if o.option_id in by_id]

    def consume(
        self,
        req_id: str,
        *,
        expected_hard_epoch: Optional[int] = None,
        current_turn_seq: Optional[int] = None,
        deadline: Optional[float] = None,
        now: Optional[float] = None,
        live_holding: Optional[bool] = None,
        live_arms_holding: Optional[Mapping[str, Optional[bool]]] = None,
        check_holding: bool = False,
        live_tcp: Optional[Tuple[float, float, float]] = None,
        live_arms_tcp: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        post_tcp_extra: Optional[Tuple[float, float, float]] = None,
        post_arms_tcp_extra: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        check_tcp: bool = False,
    ) -> Optional[CAGCandidate]:
        """Atomically re-verify deadline, presence, hard_epoch, TTL, RGB age, holding, and TCP drift INSIDE `_lock` (zero external callbacks)."""
        evicted_reason: Optional[str] = None
        found: Optional[CAGCandidate] = None
        with self._lock:
            ts = time.monotonic() if now is None else float(now)
            if deadline is not None and ts >= float(deadline) - 0.1:
                return None
            for idx, c in enumerate(self._items):
                if c.req_id == req_id:
                    found = self._items.pop(idx)
                    break
            if found is None:
                return None
            active_turn_cont = (
                (found.used_synthetic_no_rgb is True)
                and (not found.is_fresh)
                and found.turn_seq > 0
                and (current_turn_seq is not None)
                and (found.turn_seq == int(current_turn_seq))
            )
            do_holding_check = check_holding or (live_holding is not None) or (live_arms_holding is not None)
            do_tcp_check = (
                check_tcp
                or (live_tcp is not None)
                or (live_arms_tcp is not None)
                or (post_tcp_extra is not None)
                or (post_arms_tcp_extra is not None)
            )
            if expected_hard_epoch is not None and found.hard_epoch != expected_hard_epoch:
                evicted_reason = "hard_epoch_mismatch"
            elif (ts - found.done_ts) > self._cfg.ttl_s:
                evicted_reason = "ttl_expired"
            elif (not active_turn_cont) and found.rgb_ts > 0.0 and (ts - found.rgb_ts) > self._cfg.max_obs_age_s:
                evicted_reason = "obs_too_old"
            elif (not active_turn_cont) and found.obs_ts > 0.0 and (ts - found.obs_ts) > self._cfg.max_obs_age_s:
                evicted_reason = "obs_too_old"
            elif do_holding_check and self._holding_flipped(found, live_holding, live_arms_holding):
                evicted_reason = "holding_flipped"
            elif do_tcp_check and found.is_fresh and (
                self._tcp_drifted(found, live_tcp, live_arms_tcp, self._cfg.max_tcp_drift_m)
                or (
                    (post_tcp_extra is not None or post_arms_tcp_extra is not None)
                    and self._tcp_drifted(
                        found,
                        post_tcp_extra if post_tcp_extra is not None else live_tcp,
                        post_arms_tcp_extra if post_arms_tcp_extra is not None else live_arms_tcp,
                        self._cfg.max_tcp_drift_m,
                    )
                )
            ):
                evicted_reason = "tcp_drift"
        if evicted_reason is not None:
            self._record_evict(found, evicted_reason)
            return None
        return found

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "cag_pool_size": len(self._items),
                "cag_admitted_total": self._admitted_total,
                "cag_api_rejected": self._api_rejected,
                "cag_syntax_rejected": self._syntax_rejected,
                "cag_non_action_rejected": self._non_action_rejected,
                "cag_ik_rejected": self._ik_rejected,
                "cag_spatial_dedup_dropped": self._spatial_dedup_dropped,
                "cag_replay_rejected": self._replay_rejected,
                "cag_holding_vetoed": self._holding_vetoed,
                "cag_pool_eviction_hist": dict(self._eviction_hist),
            }


@dataclass
class _InFlightRecord:
    req_id: str
    slot_id: int
    branch_type: str
    obs_epoch: int
    hard_epoch: int
    spawn_ts: float
    turn_seq: int = 0
    task: Optional[asyncio.Task[Any]] = None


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

        self._slots = DEFAULT_SLOT_MATRIX[: max(1, min(len(DEFAULT_SLOT_MATRIX), cfg.concurrency))]
        self._state_lock = threading.RLock()
        self._pool_cond = threading.Condition(self._state_lock)
        self._live_snap = LiveObsSnapshot()
        self._armed = False  # Armed after Turn 1 completes (preserves Turn-1 Deep-CoT Anchor!)
        self._context_invalidated = False  # Pauses spawning after hard_invalidate until fresh conv arrives!
        self._live_s2_active = False  # v3.9.1 (#698/#701): Suppresses background spawns while live S2 K=5 is thinking!
        self._closed = False
        self._disabled_due_to_error = False
        self._init_error = ""
        self._req_seq = 0
        self._rr_slot_cursor = 0
        self._rr_ep_cursor = 0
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

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._wake_event: Optional[asyncio.Event] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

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
        """v3.9.1 (#698/#701): Suppress background spawns on frozen obs_epoch while live S2 K=5 fallback is thinking."""
        with self._state_lock:
            self._live_s2_active = True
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

    def atomic_consume_candidate(
        self,
        req_id: str,
        *,
        expected_hard_epoch: int,
        expected_obs_epoch: int,
        post_state_info: Optional[Mapping[str, Any]] = None,
        deadline: Optional[float] = None,
        stop: Callable[[], bool] = lambda: False,
    ) -> Tuple[Optional[CAGCandidate], LiveObsSnapshot]:
        """Atomically normalize caller inputs BEFORE locks, run final stop() FIRST under `_state_lock -> _pool._lock`,
        then read snap and validate hard_epoch, authoritative holding & TCP drift, TTL, and pop with ZERO post-read callbacks!"""
        # P1-CB5-01 & P1-80C-01: Extract all caller inputs into exact built-in primitives BEFORE acquiring any lock!
        req_id_s = _plain_str(req_id)
        exp_hard = _plain_int(expected_hard_epoch)
        dl_f: Optional[float] = _plain_float(deadline) if deadline is not None else None
        post_ep: Optional[int] = None
        post_hold: Optional[bool] = None
        post_arms_hold: Optional[Dict[str, bool]] = None
        post_tcp: Optional[Tuple[float, float, float]] = None
        post_tcp_invalid = False
        post_arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None
        post_arms_tcp_invalid = False
        if post_state_info is not None:
            raw_ep = post_state_info.get("obs_epoch")
            if type(raw_ep) is int:
                post_ep = raw_ep
            raw_hold = post_state_info.get("holding")
            if type(raw_hold) is bool:
                post_hold = raw_hold
            raw_arms_h = post_state_info.get("arms_holding")
            if isinstance(raw_arms_h, Mapping):
                parsed_ah: Dict[str, bool] = {}
                for ak, av in raw_arms_h.items():
                    if type(av) is bool:
                        parsed_ah[_plain_str(ak)] = av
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

        if stop():
            return None, self.latest_snapshot()
        with self._state_lock:
            with self._pool._lock:
                # P1-4CF-01: Execute FINAL stop() BEFORE reading self._live_snap;
                # ZERO external callbacks or caller-object methods run after this line!
                if stop():
                    return None, self._live_snap
                snap = self._live_snap
                if (
                    self._closed
                    or self._stop_event.is_set()
                    or self._context_invalidated
                    or snap.hard_epoch != exp_hard
                ):
                    return None, snap
                eff_hold = snap.holding
                eff_arms_hold = snap.arms_holding
                eff_tcp = snap.tcp_xyz
                eff_arms_tcp = snap.arms_tcp
                post_tcp_extra: Optional[Tuple[float, float, float]] = None
                post_arms_tcp_extra: Optional[Dict[str, Tuple[float, float, float]]] = None
                # P1-79C-02 & P1-4CF-02: Treat snap holding & TCP under _state_lock as authoritative!
                if post_ep is not None and post_ep == snap.obs_epoch:
                    if post_tcp_invalid or post_arms_tcp_invalid:
                        return None, snap
                    if post_hold is not None:
                        if eff_hold is not None and eff_hold != post_hold:
                            return None, snap
                        if eff_hold is None:
                            eff_hold = post_hold
                    if post_arms_hold is not None:
                        merged_arms: Dict[str, Optional[bool]] = dict(eff_arms_hold) if eff_arms_hold else {}
                        for ak, pv in post_arms_hold.items():
                            sv = merged_arms.get(ak)
                            if type(sv) is bool and sv != pv:
                                return None, snap
                            if sv is None:
                                merged_arms[ak] = pv
                        if merged_arms:
                            eff_arms_hold = merged_arms
                    if post_arms_tcp is not None:
                        if eff_arms_tcp is None:
                            eff_arms_tcp = post_arms_tcp
                        else:
                            post_arms_tcp_extra = post_arms_tcp
                    if post_tcp is not None:
                        if eff_tcp is None:
                            eff_tcp = post_tcp
                        else:
                            post_tcp_extra = post_tcp
                consumed = self._pool.consume(
                    req_id_s,
                    expected_hard_epoch=snap.hard_epoch,
                    current_turn_seq=snap.turn_seq,
                    deadline=dl_f,
                    live_holding=eff_hold,
                    live_arms_holding=eff_arms_hold,
                    check_holding=True,
                    live_tcp=eff_tcp,
                    live_arms_tcp=eff_arms_tcp,
                    post_tcp_extra=post_tcp_extra,
                    post_arms_tcp_extra=post_arms_tcp_extra,
                    check_tcp=True,
                )
                return consumed, snap

    def arrival_seq(self) -> int:
        with self._state_lock:
            return self._arrival_seq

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
    ) -> LiveObsSnapshot:
        """Update conversation wire & active action; on committed action cells, clear obsolete earlier-turn slots so all C=4 fire fresh!"""
        raw_act = str(active_code or "").strip()
        is_non_action_cell = bool(raw_act and _classify_code_kind(raw_act) != "action")
        is_committed_action = bool(committed and raw_act and not is_non_action_cell)
        stale_tasks: List[asyncio.Task[Any]] = []
        removed_cands: List[CAGCandidate] = []
        loop: Optional[asyncio.AbstractEventLoop] = None
        with self._state_lock:
            prev = self._live_snap
            new_committed = prev.committed_seq + (1 if committed else 0)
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
            )
            self._live_snap = snap
            # Pause speculative spawns during pure perception/finish cells (guaranteed to hard-invalidate 4ms later!)
            self._context_invalidated = is_non_action_cell
            if is_committed_action:
                # v3.9.1 (#698/#701): Cancel obsolete in-flight slots from earlier turns & flush earlier-turn stale pool
                # so Slot 0 (fastest contingency_nominal ~1.2s) launches at t+0.00s on the new live action!
                stale_tasks = [
                    rec.task for rec in self._inflight.values() if rec.turn_seq < int(turn_seq) and rec.task is not None
                ]
                removed_cands = self._pool.drain_below_turn_seq(int(turn_seq))
                self._rr_slot_cursor = 0
                self._last_spawn_ts = 0.0
                loop = self._loop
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
        c_primary = _copy_rgb(primary_rgb) if primary_rgb is not None else None
        c_wrist = _copy_rgb(wrist_rgb) if wrist_rgb is not None else None
        c_left_wrist = _copy_rgb(left_wrist_rgb) if left_wrist_rgb is not None else None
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
            snap = LiveObsSnapshot(
                obs_epoch=prev.obs_epoch + 1,
                hard_epoch=prev.hard_epoch,
                turn_seq=prev.turn_seq,
                motion_seq=int(motion_seq) if motion_seq is not None else prev.motion_seq,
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
                holding=holding if holding is not None else prev.holding,
                arms_holding=c_arms_hold if c_arms_hold is not None else prev.arms_holding,
                active_summary=str(active_summary) if active_summary is not None else prev.active_summary,
                active_code=prev.active_code,
                active_actions=prev.active_actions,
                conv_wire=prev.conv_wire,
                tools=prev.tools,
                task_description=prev.task_description,
                is_in_motion=bool(is_in_motion) if is_in_motion is not None else prev.is_in_motion,
            )
            self._live_snap = snap
        self._notify_loop()
        return snap

    def invalidate_hard(self, reason: str) -> int:
        """Hard invalidation: bump hard_epoch, pause spawns until fresh conv arrives, drain pool atomically, cancel stale."""
        safe_reason = _sanitize_status_reason(reason)
        with self._state_lock:
            prev = self._live_snap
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
            )
            self._context_invalidated = True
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

    def wait_for_inflight_join(
        self,
        hard_epoch: int,
        timeout_s: float,
        *,
        after_seq: Optional[int] = None,
        min_obs_epoch: int = 0,
        allowed_branch_prefixes: Optional[Tuple[str, ...]] = None,
        stop: Callable[[], bool] = lambda: False,
    ) -> Tuple[bool, int, float]:
        """Block up to `timeout_s` waiting for the next healthy in-flight staggered S2 request (NEVER calls `stop()` under lock)."""
        t0 = time.monotonic()
        start_seq = self.arrival_seq() if after_seq is None else int(after_seq)
        if timeout_s <= 0.0:
            return False, start_seq, 0.0
        deadline = t0 + float(timeout_s)
        while True:
            if stop():
                return False, self.arrival_seq(), max(0.0, time.monotonic() - t0)
            with self._pool_cond:
                if self._closed or self._disabled_due_to_error:
                    return False, self._arrival_seq, max(0.0, time.monotonic() - t0)
                if self._arrival_seq > start_seq:
                    return True, self._arrival_seq, max(0.0, time.monotonic() - t0)
                if self._live_snap.hard_epoch != hard_epoch:
                    return False, self._arrival_seq, max(0.0, time.monotonic() - t0)
                any_matching = any(
                    rec.hard_epoch == hard_epoch
                    and rec.obs_epoch >= min_obs_epoch
                    and (
                        not allowed_branch_prefixes
                        or any(rec.branch_type.startswith(p) for p in allowed_branch_prefixes)
                    )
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
        """Return `(endpoint_url, model_name, api_key)` respecting admission load and credential isolation."""
        if slot.allow_fast_nominal_override and self._fast_nom_endpoints and self._fast_nom_model:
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
        if self._admission is not None:
            try:
                ranked = sorted(
                    eps,
                    key=lambda u: (
                        float(self._admission.waiting(u) or 0.0),
                        float(self._admission.running(u) or 0.0),
                    ),
                )
                return ranked[0], model, key
            except Exception:
                pass
        with self._state_lock:
            idx = self._rr_ep_cursor % len(eps)
            self._rr_ep_cursor += 1
        return eps[idx], model, key

    def _pick_next_slot(self) -> Optional[SlotSpec]:
        with self._state_lock:
            n = len(self._slots)
            for offset in range(n):
                idx = (self._rr_slot_cursor + offset) % n
                sl = self._slots[idx]
                if sl.slot_id not in self._inflight_slots:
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
                or self._live_s2_active
            ):
                return
            snap = self._live_snap
            if not snap.conv_wire or not snap.tools or not _extract_allowed_tool_names(snap.tools):
                return
            # P1-12: Never append user context directly after an unresolved assistant tool call
            if _ends_with_unresolved_tool_call(snap.conv_wire):
                return
            if len(self._inflight) >= self._cfg.concurrency:
                return
            elapsed = now - self._last_spawn_ts
            min_gap = self._cfg.stagger_s * 0.5 if snap.obs_epoch > self._last_spawn_obs_epoch else self._cfg.stagger_s
            if self._last_spawn_ts > 0.0 and elapsed < min_gap:
                return

        slot = self._pick_next_slot()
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
                or self._live_s2_active
                or len(self._inflight) >= self._cfg.concurrency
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
            self._req_seq += 1
            req_id = f"cag-{self._req_seq:04d}-s{slot.slot_id}"
            self._last_spawn_ts = now
            self._last_spawn_obs_epoch = snap.obs_epoch
            self._spawned_total += 1
            rec = _InFlightRecord(
                req_id=req_id,
                slot_id=slot.slot_id,
                branch_type=slot.branch_type,
                obs_epoch=snap.obs_epoch,
                hard_epoch=snap.hard_epoch,
                spawn_ts=now,
                turn_seq=snap.turn_seq,
            )
            self._inflight[req_id] = rec
            self._inflight_slots.add(slot.slot_id)
            self._inflight_samples.append(len(self._inflight))
            # P1-03: Assign rec.task BEFORE releasing _state_lock so invalidate_hard() can NEVER miss cancelling it!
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
        self, snap: LiveObsSnapshot, slot: SlotSpec
    ) -> Tuple[List[Dict[str, Any]], float, bool]:
        """Build S2 prompt messages excluding expired cameras, returning `(msgs, min_included_cam_ts, used_synthetic_no_rgb)`."""
        msgs: List[Dict[str, Any]] = [copy.deepcopy(dict(m)) for m in snap.conv_wire]
        tool_name = _extract_primary_tool_name(snap.tools)

        # Synthetic Turn-(t-1) anti-replay guard (#85/#93 + v3.9.1 #700 §2):
        # Reuse `_build_synthetic_tool_outcome` on contingency_* slots so S2 sees the executed cell's projected outcome
        # and emits ONLY the next-stage physical action instead of replaying Turn t-1!
        raw_code = str(snap.active_code or "").strip()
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
                    # v3.9.2 (#722 / P1-03): Hypothetical completion phrasing strictly on nominal_success!
                    if slot.scenario_label == "nominal_success" and n_phys_steps > 0 and steps_summary:
                        status_txt += (
                            f"\nHypothetical nominal completion of ALL {n_phys_steps} step(s) in this cell: {steps_summary}. "
                            f"Do NOT repeat ANY step above (including intermediate gripper or lift calls); "
                            f"emit ONLY the NEXT stage after step {n_phys_steps}."
                        )
                else:
                    # P1-03: On live_fresh_*, label steps strictly as planned in-flight (never claim conditional steps already ran)!
                    if n_phys_steps > 0 and steps_summary:
                        status_txt = (
                            f"IN-FLIGHT (currently executing cell, planned steps: {steps_summary}). "
                            f"Verify the actual physical state from the latest live RGB frames below and emit ONLY the NEXT distinct physical action."
                        )
                    else:
                        status_txt = (
                            f"IN-FLIGHT (currently executing cell: {snap.active_summary or _extract_code_summary(raw_code)}). "
                            f"Verify the actual physical state from the latest live RGB frames below and emit ONLY the NEXT distinct physical action."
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
        state_lines.append(slot.scenario_prompt)
        if self._cfg.macro_chunk:
            state_lines.append(MACRO_CHUNK_GUIDANCE)

        parts: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(state_lines)}]
        now_img = time.monotonic()
        included_cam_ts: List[float] = []
        # #119/#120: On contingency_* slots with synthetic Turn-(t-1) completion, do NOT re-attach pre-motion RGB
        # after the simulated post-motion tool outcome (avoids contradicting the outcome and causing stale_replay!).
        attach_live_rgb = slot.branch_type.startswith("live_fresh") or (not injected_synthetic)
        if attach_live_rgb:
            for label, rgb, cam_ts in (
                ("primary", snap.primary_rgb, snap.primary_rgb_ts),
                ("wrist", snap.wrist_rgb, snap.wrist_rgb_ts),
                ("left_wrist", snap.left_wrist_rgb, snap.left_wrist_rgb_ts),
            ):
                if rgb is None:
                    continue
                # P1-NEW-04: Exclude individually expired cameras so 1 stale wrist camera never stalls S2 supply!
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
        used_synthetic_no_rgb = bool(injected_synthetic and (not attach_live_rgb) and (not included_cam_ts))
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
    ) -> Tuple[Optional[float], List[str], List[str], Dict[int, Dict[str, str]], Optional[str], Dict[str, Any], bool, float, bool]:
        msgs, used_rgb_ts, used_synthetic_no_rgb = self._build_slot_messages_with_rgb_ts(snap, slot)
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

        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": msgs,
            "tools": list(snap.tools),
            "tool_choice": eff_tool_choice,
            "max_tokens": int(slot.max_tokens),
            "temperature": 0.4 if slot.branch_type.startswith("live_fresh") else 0.2,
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

        async with client.stream(
            "POST",
            url,
            json=payload,
            headers=headers,
            timeout=self._cfg.request_timeout_s,
        ) as resp:
            resp.raise_for_status()
            ce = str(resp.headers.get("content-encoding") or "").strip().lower()
            if ce and ce != "identity":
                raise ValueError("unsupported_content_encoding")

            async def _iter_raw_chunks() -> Any:
                if getattr(resp, "is_stream_consumed", False):
                    raw_b = resp.content
                    if len(raw_b) > _MAX_RESPONSE_BYTES:
                        raise RuntimeError("response_too_large")
                    for off in range(0, len(raw_b), 65536):
                        yield raw_b[off : off + 65536]
                    return
                async for ch in resp.aiter_raw():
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
            # P1-03: Immediate guard against hard_invalidation occurring right at task startup
            with self._state_lock:
                if self._closed or self._context_invalidated or self._live_snap.hard_epoch != rec.hard_epoch:
                    raise asyncio.CancelledError()

            # P1-05: Overall per-request wall deadline (prevents SSE keepalives from pinning slots indefinitely!)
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

            # P1-07: Strict completion check — require saw_done AND finish_reason in ("stop", "tool_calls")!
            if not saw_done or finish_reason not in ("stop", "tool_calls"):
                raise RuntimeError("incomplete_or_truncated_stream")

            done_ts = time.monotonic()
            parsed_calls: List[Dict[str, Any]] = []
            for ti in sorted(tc_acc):
                ent = tc_acc[ti]
                raw_args = ent["arguments"]
                nm = str(ent["name"] or "").strip()
                # P1-08: Require explicit allowed tool name & valid JSON object arguments (empty allowlist rejects ALL)!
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
            )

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
                holding_at_spawn=snap.holding,
                arms_holding_at_spawn=(dict(snap.arms_holding) if snap.arms_holding else None),
                expected_holding=exp_holding,
                expected_arms_holding=exp_arms_holding,
                trigger=trigger,
                code=code,
                reply=reply,
                kind="action",
                actions=actions,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                reasoning_tokens=reas_tok,
            )

            # P1-03 + v3.9.1: Atomic hard_epoch + turn_seq check + pool admission under single critical section
            with self._state_lock:
                still_valid_epoch = (
                    (not self._closed)
                    and (not self._context_invalidated)
                    and (self._live_snap.hard_epoch == rec.hard_epoch)
                    and (self._live_snap.turn_seq == rec.turn_seq)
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
            return {
                "cag_spawned": self._spawned_total,
                "cag_completed": self._completed_total,
                "cag_cancelled": self._cancelled_total,
                "cag_failed": self._failed_total,
                "cag_avg_s2_inflight": avg_inf,
                "cag_supply_interval_p50_s": supply_p50,
                "cag_prompt_tokens": self._prompt_tokens_total,
                "cag_completion_tokens": self._completion_tokens_total,
                "cag_init_error": self._init_error,
            }


class ContinuousS1Consumer:
    """Clock 2: Zero-wait / sub-second visual candidate discriminator with in-flight join & fast replan."""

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
        self._zero_progress_consec = 0
        self._last_commit_tcp: Optional[Tuple[float, float, float]] = None
        self._last_holding: Optional[bool] = None

        # Telemetry
        self._rounds = 0
        self._hits_fresh = 0
        self._hits_contingency = 0
        self._hits_joined = 0
        self._replans = 0
        self._low_conf = 0
        self._empty_misses = 0
        self._consec_cap_resets = 0
        self._s1_calls = 0
        self._s1_errors = 0
        self._s1_latencies_ms: List[float] = []
        self._wall_saved_s = 0.0

    def reset_consec(self) -> None:
        with self._lock:
            self._fresh_consec = 0
            self._stale_consec = 0
            self._zero_progress_consec = 0
            self._last_commit_tcp = None
            self._last_holding = None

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
    ) -> CAGSelectionResult:
        """Consume best ready candidate from pool or join earliest healthy in-flight staggered S2."""
        # v3.9.2 (#716/#717): Do not log misleading S1 "empty" events when CAG was intentionally paused on a perception turn!
        if self._scheduler.is_context_invalidated and self._pool.size() == 0:
            return CAGSelectionResult(hit=False, decision="paused_perception")

        self._rounds += 1
        snap = self._scheduler.latest_snapshot()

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
                self._zero_progress_consec = 0
            if cur_tcp_tuple is not None and self._last_commit_tcp is not None:
                try:
                    d_m = math.dist(cur_tcp_tuple, self._last_commit_tcp)
                    zero_progress_now = d_m < 0.015
                except Exception:
                    zero_progress_now = False
            if zero_progress_now and (self._zero_progress_consec + 1) >= 2:
                self._zero_progress_consec = 0
                self._fresh_consec = 0
                self._stale_consec = 0
                self._last_commit_tcp = None
                self._consec_cap_resets += 1
                return CAGSelectionResult(hit=False, decision="consec_cap")

            allow_fresh = self._fresh_consec < self._cfg.max_fresh_consec
            allow_stale = self._stale_consec < self._cfg.max_stale_consec

        if not allow_fresh and not allow_stale:
            with self._lock:
                self._consec_cap_resets += 1
            return CAGSelectionResult(hit=False, decision="consec_cap")

        # P1-14: Capture arrival_seq BEFORE pool scan to eliminate lost-arrival races!
        seq_before = self._scheduler.arrival_seq()
        cands, raw_sz = self._pool.select_eligible(
            snap,
            ik_check_fn=self._ik_check_fn,
            allow_fresh=allow_fresh,
            allow_stale_contingency=allow_stale,
            active_code=active_code,
            active_actions=active_actions,
            post_state_info=post_state_info,
            history_env=history_env,
        )

        joined_inflight = False
        wait_join_s = 0.0

        # P1-15 & P1-16: Empty-pool in-flight join matching all allowed branch prefixes and clamped to caller deadline!
        if not cands and self._cfg.join_wait_s > 0.0 and not stop():
            allowed_pref = tuple(
                p
                for p, ok in (
                    ("live_fresh", allow_fresh),
                    ("contingency_", allow_stale),
                )
                if ok
            )
            join_t0 = time.monotonic()
            join_deadline = join_t0 + self._cfg.join_wait_s
            if deadline is not None:
                join_deadline = min(join_deadline, float(deadline) - 0.8)
            cur_seq = seq_before
            while allowed_pref and not cands and not stop():
                rem = join_deadline - time.monotonic()
                if rem <= 0.0:
                    break
                # Re-check pool immediately if an arrival already landed since cur_seq
                latest_seq = self._scheduler.arrival_seq()
                if latest_seq > cur_seq:
                    cur_seq = latest_seq
                    snap = self._scheduler.latest_snapshot()
                    cands, raw_sz = self._pool.select_eligible(
                        snap,
                        ik_check_fn=self._ik_check_fn,
                        allow_fresh=allow_fresh,
                        allow_stale_contingency=allow_stale,
                        active_code=active_code,
                        active_actions=active_actions,
                        post_state_info=post_state_info,
                        history_env=history_env,
                    )
                    if cands:
                        joined_inflight = True
                        break
                    continue
                if not self._scheduler.has_healthy_inflight(snap.hard_epoch, allowed_branch_prefixes=allowed_pref):
                    # Lost-arrival guard: check once more if an arrival finished right as inflight cleared
                    if self._scheduler.arrival_seq() > cur_seq:
                        continue
                    break
                got_new, cur_seq, _dt = self._scheduler.wait_for_inflight_join(
                    snap.hard_epoch,
                    rem,
                    after_seq=cur_seq,
                    allowed_branch_prefixes=allowed_pref,
                    stop=stop,
                )
                wait_join_s = max(0.0, time.monotonic() - join_t0)
                if not got_new:
                    break
                snap = self._scheduler.latest_snapshot()
                cands, raw_sz = self._pool.select_eligible(
                    snap,
                    ik_check_fn=self._ik_check_fn,
                    allow_fresh=allow_fresh,
                    allow_stale_contingency=allow_stale,
                    active_code=active_code,
                    active_actions=active_actions,
                    post_state_info=post_state_info,
                    history_env=history_env,
                )
                if cands:
                    joined_inflight = True
                    break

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
                reusable_candidates=cands,
            )

        if stop():
            return CAGSelectionResult(hit=False, decision="empty", wait_join_s=wait_join_s)

        t_s1_start = time.monotonic()
        letters = ["A", "B", "C", "D"]
        colors = ["GREEN", "BLUE", "ORANGE", "CYAN"]
        shown = cands[: len(letters)]
        opt_by_key: Dict[str, CAGCandidate] = {}
        overlay_metas: List[Dict[str, Any]] = []
        d2_options: List[Dict[str, Any]] = []
        for idx, c in enumerate(shown):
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
        if self._render_overlay_fn is not None:
            try:
                overlay_rgb = self._render_overlay_fn(overlay_metas)
            except Exception:
                overlay_rgb = None
        if isinstance(overlay_rgb, dict) and "_overlay_meta" in overlay_rgb:
            overlay_rgb = {k: v for k, v in overlay_rgb.items() if k != "_overlay_meta"}
        if not _has_valid_rgb_image(overlay_rgb):
            # P1-NEW-03: Require finite fresh per-camera timestamp for each fallback RGB frame!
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

        # P1-13 / F08 Hard RGB Gate: require >= 1 real non-empty RGB image array/bytes!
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
                reusable_candidates=shown,
            )

        # NEW-01: Compute remaining S1 timeout AFTER overlay render (abort if deadline already expired!)
        eff_s1_timeout = self._cfg.s1_timeout_s
        if deadline is not None:
            rem_budget = float(deadline) - time.monotonic() - 0.5
            if rem_budget <= 0.15:
                return CAGSelectionResult(
                    hit=False,
                    decision="deadline_expired",
                    wait_join_s=wait_join_s,
                    reusable_candidates=shown,
                )
            eff_s1_timeout = min(eff_s1_timeout, rem_budget)

        post_state_summary = str((post_state_info or {}).get("summary") or "")
        self._s1_calls += 1
        backend_name = str(getattr(getattr(self._d2, "config", None), "backend", "local_vllm") or "local_vllm")
        try:
            d2_kwargs: Dict[str, Any] = {
                "overlay_rgb": overlay_rgb,
                "timeout_s": eff_s1_timeout,
            }
            try:
                sig = inspect.signature(self._d2.select_contingency)
                if "post_state_summary" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    d2_kwargs["post_state_summary"] = post_state_summary
            except (TypeError, ValueError):
                d2_kwargs["post_state_summary"] = post_state_summary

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

            # P1-19: Guarded S1 probability & margin parsing (reject NaN / inf / out-of-range!)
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
                reusable_candidates=shown,
            )

        t_s1_end = time.monotonic()
        s1_ms = max(0.0, (t_s1_end - t_s1_start) * 1000.0)
        self._s1_latencies_ms.append(s1_ms)

        # 4. Evaluate S1 verdict
        if choice in opt_by_key:
            chosen = opt_by_key[choice]
            if chosen.branch_type == "contingency_nominal":
                req_prob = self._cfg.min_prob
                req_margin = self._cfg.min_margin
            elif chosen.is_fresh:
                req_prob = self._cfg.live_fresh_min_prob
                req_margin = self._cfg.live_fresh_min_margin
            else:
                # Fail-closed: non-nominal contingencies AND any unknown branch_type use strictest NomGate!
                req_prob = self._cfg.non_nominal_min_prob
                req_margin = self._cfg.non_nominal_min_margin
            if conf >= req_prob and margin >= req_margin:
                # P1-11 & NEW-01 & P1-05 & P1-NEW-03: Atomically re-verify hard_epoch, obs_epoch-ordered holding,
                # TTL, and pop candidate under a single `_state_lock -> _pool._lock` critical section!
                consumed, live_after = self._scheduler.atomic_consume_candidate(
                    chosen.req_id,
                    expected_hard_epoch=snap.hard_epoch,
                    expected_obs_epoch=snap.obs_epoch,
                    post_state_info=post_state_info,
                    deadline=deadline,
                    stop=stop,
                )
                if consumed is None:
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

                # P1-18: Update _last_commit_tcp, _last_holding, and zero_progress_consec ONLY on committed hits!
                with self._lock:
                    if consumed.is_fresh:
                        self._fresh_consec += 1
                        self._stale_consec = 0
                    else:
                        self._stale_consec += 1
                        self._fresh_consec = 0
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
                reusable_candidates=shown,
            )

        # 5. S1 chose `none_replan`: join any NEWER live_fresh_* in-flight slot (respecting allow_fresh & deadline!)
        self._replans += 1
        max_shown_obs = max((c.obs_epoch for c in shown), default=0)
        replan_reusable: List[CAGCandidate] = []
        if allow_fresh and self._cfg.replan_join_wait_s > 0.0 and not stop():
            rep_deadline = time.monotonic() + self._cfg.replan_join_wait_s
            if deadline is not None:
                rep_deadline = min(rep_deadline, float(deadline) - 0.8)
            # P1-14: Capture arrival_seq BEFORE pool scan
            cur_seq = self._scheduler.arrival_seq()
            newer_snap = self._scheduler.latest_snapshot()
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
                latest_seq = self._scheduler.arrival_seq()
                if latest_seq > cur_seq:
                    cur_seq = latest_seq
                    newer_snap = self._scheduler.latest_snapshot()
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
                    snap.hard_epoch,
                    min_obs_epoch=max_shown_obs + 1,
                    allowed_branch_prefixes=("live_fresh",),
                ):
                    if self._scheduler.arrival_seq() > cur_seq:
                        continue
                    break
                got_newer, cur_seq, _w = self._scheduler.wait_for_inflight_join(
                    snap.hard_epoch,
                    rem,
                    after_seq=cur_seq,
                    min_obs_epoch=max_shown_obs + 1,
                    allowed_branch_prefixes=("live_fresh",),
                    stop=stop,
                )
                if not got_newer:
                    break
                newer_snap = self._scheduler.latest_snapshot()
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
            reusable_candidates=replan_reusable,
        )

    def stats(self) -> Dict[str, Any]:
        tot_hits = self._hits_fresh + self._hits_contingency + self._hits_joined
        p50_ms = (
            round(sorted(self._s1_latencies_ms)[len(self._s1_latencies_ms) // 2], 1)
            if self._s1_latencies_ms
            else 0.0
        )
        return {
            "cag_rounds": self._rounds,
            "cag_hits": tot_hits,
            "cag_hits_fresh": self._hits_fresh,
            "cag_hits_contingency": self._hits_contingency,
            "cag_hits_joined": self._hits_joined,
            "cag_hit_rate": round(tot_hits / max(1, self._rounds), 4),
            "cag_replans": self._replans,
            "cag_low_conf": self._low_conf,
            "cag_empty_misses": self._empty_misses,
            "cag_consec_cap_resets": self._consec_cap_resets,
            "cag_s1_calls": self._s1_calls,
            "cag_s1_errors": self._s1_errors,
            "cag_s1_latency_ms": p50_ms,
            "cag_wall_saved_s": round(self._wall_saved_s, 3),
        }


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
        self._cell_idx = 0
        self._motion_seq = 0
        self._meta_lock = threading.Lock()
        if cfg.enabled:
            self.scheduler.start()

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled and not self.scheduler.disabled_due_to_error)

    @property
    def _current_turn_seq(self) -> int:
        return int(self.scheduler.latest_snapshot().turn_seq)

    def note_cell_committed(self, *, turn_seq: int, source: str) -> int:
        with self._meta_lock:
            self._cell_idx += 1
            self._last_turn_seq = int(turn_seq)
            self._last_cell_source = str(source)
            return self._cell_idx

    def next_motion_seq(self) -> Tuple[int, int, int, str]:
        with self._meta_lock:
            self._motion_seq += 1
            return self._motion_seq, self._cell_idx, self._last_turn_seq, self._last_cell_source

    def on_non_motion_op(self, op: str) -> None:
        norm = str(op or "").strip().lower()
        if norm in _HARD_INVALID_PERC_OPS:
            self.scheduler.invalidate_hard(f"perception_op:{norm}")
            self.consumer.reset_consec()

    def on_motion_exception(self, reason: str = "motion_exception") -> None:
        self.scheduler.invalidate_hard(_sanitize_status_reason(reason))
        self.consumer.reset_consec()

    def on_partial_move(self) -> None:
        """Recoverable partial move (short_of_target / blocked): keep pool so fresh/misalign/recovery can assist."""
        return

    def write_timeline(self, ep_dir: Path) -> Path:
        return self.timeline.write_jsonl(ep_dir)

    def close(self) -> None:
        self.scheduler.close()

    def telemetry(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "cag_enabled": bool(self.enabled),
            "cag_concurrency": int(self.config.concurrency),
            "cag_stagger_s": float(self.config.stagger_s),
            "cag_macro_chunk": bool(self.config.macro_chunk),
        }
        out.update(self.scheduler.stats())
        out.update(self.pool.stats())
        out.update(self.consumer.stats())
        return out
