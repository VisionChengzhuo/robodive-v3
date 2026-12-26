"""Unified clean `robodive_v3` episode runner (`--mode baseline | v3`, 0-line `hexashell/` diff).

Executes upstream `hexashell.runtime.episode.Episode(session, settings, result_dir).run` directly
with ZERO legacy `robodive_v2/duplex` or `StreamingGateway` interception:
- `--mode baseline`: verbatim upstream HexaShell `Episode` + `local_vllm_parity_context`.
- `--mode v3`: injects `robodive_v3.gateway.AgenticRtcGateway` via scoped `patch_episode_gateway`,
  preserving byte-identical prompt/tools/session/REPL parity while enabling K-way racing, order-stat
  perception trimming, pure-RGB `TCP -> target` visual BoK, and read-only `dry_run=True` IK pre-screen.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import contextvars
import inspect
import itertools
import json
import logging
import math
import numbers
import os
import re
import sys
import threading
import time
import types
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from .admission import LoadAdmissionController
from .decision2 import Decision2Client, Decision2Config
from .gateway import AgenticRtcGateway
from .vision_ik import (
    _is_dual_arm_session,
    _is_session_over,
    build_session_contingency_overlay_renderer,
    build_session_ik_checker,
    build_session_in_motion_overlay_renderer,
    build_session_rgb_overlay_renderer,
    capture_session_camera_projectors,
)

OFFICIAL_ROBORSI_MAX_TOKENS: int = 8192
OFFICIAL_ROBORSI_TEMPERATURE: float = 1.0
OFFICIAL_ROBORSI_TOP_P: float = 0.95
OFFICIAL_ROBORSI_TOP_K: int = 20

_LOCAL_MODEL_MARKERS = ("sensenova", "roborosi", "qwen", "hexamodel")
_CLOUD_MODEL_PREFIXES = ("gpt-", "o1", "o3", "o4", "claude-", "gemini-")

# 100% task-agnostic HexaShell Python API quick reference applied identically to baseline and v3 on local vLLM.
HEXASHELL_API_CHEATSHEET: str = (
    "\n## HexaShell Python API Quick Reference (Exact Signatures & Return Types)\n"
    "- `robot.find(query, cam=...)` returns a `ThingList` (list-like, NOT a dict): index with `things[0]`, "
    "iterate, or check `len(things)`; NEVER call `.get()` on it.\n"
    "- `Mask` / `Thing` objects expose attributes (`.center`, `.size`, `.bbox`, `.score`, `.label`, `.id`, `.cam`).\n"
    "- `robot.measure(target)` takes **1 positional argument** (`Mask`, `Thing`, or `(cam, (u, v))` pixel tuple).\n"
    "- `robot.to_world(cam, (u, v))` and `robot.to_pixel(cam, (x, y, z))` take the camera name string + 2D/3D tuple.\n"
    "- `Move` (from `robot.goto(...)`) has `.reached`, `.blocked`, `.dropped`, `.at` `(x,y,z)`, `.steps`.\n"
    "- `Grip` (from `robot.gripper(...)`) has `.holding` (`bool`), `.width_m` (`float`, metres), `.opening`.\n"
    "- `Status` (from `robot.state()`): single-arm exposes `.at`, `.angles`, `.gripper`, `.holding`; "
    "dual-arm exposes `.arms['right']` / `.arms['left']`.\n"
)


def is_local_vllm_model(model: str = "", api_base: str = "") -> bool:
    m = str(model or "").strip().lower()
    if any(m.startswith(pref) for pref in _CLOUD_MODEL_PREFIXES):
        return False
    if any(tok in m for tok in _LOCAL_MODEL_MARKERS):
        return True
    base = str(api_base or "").strip()
    if not base:
        return False
    try:
        host = (urlparse(base).hostname or "").strip().lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "0.0.0.0") or host.startswith(("10.", "192.168.", "172."))


def _repair_tool_call_arguments(raw_args: Any) -> str:
    if isinstance(raw_args, Mapping):
        return json.dumps(dict(raw_args), ensure_ascii=False)
    if not isinstance(raw_args, str):
        return json.dumps({"_raw": str(raw_args)}, ensure_ascii=False)
    text = raw_args.strip()
    if not text:
        return "{}"
    try:
        json.loads(text)
        return raw_args
    except Exception:
        pass
    cleaned = re.sub(r"</(?:parameter|function|tool_call)>.*$", "", text, flags=re.DOTALL).strip()
    if cleaned and cleaned != text:
        for cand in (cleaned, cleaned + '"}', cleaned + "}"):
            try:
                json.loads(cand)
                return cand
            except Exception:
                continue
    return json.dumps({"_malformed_arguments": raw_args[:2000]}, ensure_ascii=False)


def _sanitize_messages_tool_calls(messages: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            out.append(msg)  # type: ignore[arg-type]
            continue
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            copied = dict(msg)
            new_tcs: List[Any] = []
            for tc in tcs:
                if isinstance(tc, Mapping) and isinstance(tc.get("function"), Mapping):
                    tc_c = dict(tc)
                    fn_c = dict(tc["function"])
                    fn_c["arguments"] = _repair_tool_call_arguments(fn_c.get("arguments"))
                    tc_c["function"] = fn_c
                    new_tcs.append(tc_c)
                else:
                    new_tcs.append(tc)
            copied["tool_calls"] = new_tcs
            out.append(copied)
        else:
            out.append(dict(msg))
    return out


_PARITY_PATCH_LOCK = threading.Lock()
_PARITY_PATCH_REFCOUNT = 0
_PARITY_ORIG_BODY: Any = None
_PARITY_ORIG_SYS_PROMPT: Any = None
_PARITY_SCOPE_SEQ = itertools.count(1)
_MACRO_CHUNK_SCOPES_VAR: contextvars.ContextVar[Tuple[Tuple[int, str], ...]] = contextvars.ContextVar(
    "robodive_v3_macro_chunk_scopes", default=()
)


@contextlib.contextmanager
def local_vllm_parity_context(
    settings: Any, *, macro_chunk_prompt: bool = False, safe_macro_v2_prompt: bool = False
) -> Iterator[None]:
    """Ensure identical official SenseNova-RoboRSI-27B sampling & API cheatsheet for both baseline and v3.
    RUN-guard: Uses identity-tagged `ContextVar` scope stack (even on non-local early return!) + lock-protected
    refcounted global patch install/restore so nested, concurrent, and out-of-order exits never leak or corrupt."""
    global _PARITY_PATCH_REFCOUNT, _PARITY_ORIG_BODY, _PARITY_ORIG_SYS_PROMPT
    model = str(getattr(settings, "model", "") or "")
    api_base = str(getattr(settings, "api_base", "") or "")
    is_local = is_local_vllm_model(model=model, api_base=api_base)

    scope_id = next(_PARITY_SCOPE_SEQ)
    macro_guidance = ""
    if is_local and safe_macro_v2_prompt:
        from .cag_pool import SAFE_MACRO_CHUNK_V2_GUIDANCE

        macro_guidance = SAFE_MACRO_CHUNK_V2_GUIDANCE
    elif is_local and macro_chunk_prompt:
        from .cag_pool import MACRO_CHUNK_LIBERO_GUIDANCE

        macro_guidance = MACRO_CHUNK_LIBERO_GUIDANCE

    _MACRO_CHUNK_SCOPES_VAR.set(_MACRO_CHUNK_SCOPES_VAR.get() + ((scope_id, macro_guidance),))
    if not is_local:
        try:
            yield
        finally:
            _MACRO_CHUNK_SCOPES_VAR.set(tuple(item for item in _MACRO_CHUNK_SCOPES_VAR.get() if item[0] != scope_id))
        return

    import hexashell.runtime.episode as _ep_mod  # type: ignore[import]
    _cards = _ep_mod.cards
    import hexashell.runtime.llm as _llm  # type: ignore[import]

    with _PARITY_PATCH_LOCK:
        if _PARITY_PATCH_REFCOUNT == 0:
            orig_body = _llm.Gateway.body
            orig_sys_prompt = _cards.system_prompt
            _PARITY_ORIG_BODY = orig_body
            _PARITY_ORIG_SYS_PROMPT = orig_sys_prompt

            def _wrapped_body(gw_self: Any, messages: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                clean_msgs = _sanitize_messages_tool_calls(messages) if isinstance(messages, list) else messages
                body = orig_body(gw_self, clean_msgs, *args, **kwargs)
                body.setdefault("temperature", OFFICIAL_ROBORSI_TEMPERATURE)
                body.setdefault("top_p", OFFICIAL_ROBORSI_TOP_P)
                body.setdefault("top_k", OFFICIAL_ROBORSI_TOP_K)
                if not body.get("max_tokens"):
                    body["max_tokens"] = OFFICIAL_ROBORSI_MAX_TOKENS
                eff = str(
                    getattr(gw_self, "reasoning_effort", None) or body.get("reasoning_effort") or "medium"
                ).strip().lower()
                if eff == "high":
                    eff = "medium"
                if eff in ("low", "medium", "xhigh"):
                    body["reasoning_effort"] = eff
                    ctk = dict(body.get("chat_template_kwargs") or {})
                    ctk.setdefault("reasoning_effort", eff)
                    body["chat_template_kwargs"] = ctk
                return body

            def _wrapped_sys_prompt(*a: Any, **kw: Any) -> str:
                base = orig_sys_prompt(*a, **kw)
                out_p = base
                if HEXASHELL_API_CHEATSHEET.strip() not in out_p:
                    out_p = out_p.rstrip() + "\n" + HEXASHELL_API_CHEATSHEET
                scopes = _MACRO_CHUNK_SCOPES_VAR.get()
                ctx_macro = scopes[-1][1] if scopes else ""
                if ctx_macro and ctx_macro.strip() not in out_p:
                    out_p = out_p.rstrip() + "\n" + ctx_macro
                return out_p

            _llm.Gateway.body = _wrapped_body  # type: ignore[method-assign]
            _cards.system_prompt = _wrapped_sys_prompt  # type: ignore[assignment]
        _PARITY_PATCH_REFCOUNT += 1
    try:
        yield
    finally:
        _MACRO_CHUNK_SCOPES_VAR.set(tuple(item for item in _MACRO_CHUNK_SCOPES_VAR.get() if item[0] != scope_id))
        with _PARITY_PATCH_LOCK:
            _PARITY_PATCH_REFCOUNT = max(0, _PARITY_PATCH_REFCOUNT - 1)
            if _PARITY_PATCH_REFCOUNT == 0:
                if _PARITY_ORIG_BODY is not None:
                    _llm.Gateway.body = _PARITY_ORIG_BODY  # type: ignore[method-assign]
                if _PARITY_ORIG_SYS_PROMPT is not None:
                    _cards.system_prompt = _PARITY_ORIG_SYS_PROMPT  # type: ignore[assignment]
                _PARITY_ORIG_BODY = None
                _PARITY_ORIG_SYS_PROMPT = None


@contextlib.contextmanager
def patch_episode_gateway(gateway_factory: Callable[..., Any]) -> Iterator[None]:
    """Temporarily bind `hexashell.runtime.episode.Gateway` to `gateway_factory` (0-line `hexashell/` diff)."""
    import hexashell.runtime.episode as _ep_mod  # type: ignore[import]

    orig_gateway = _ep_mod.Gateway
    _ep_mod.Gateway = gateway_factory
    try:
        yield
    finally:
        _ep_mod.Gateway = orig_gateway


def resolve_endpoints(
    *,
    endpoints_file: str = "",
    api_bases: str = "",
    fallback_url: str = "",
) -> List[str]:
    """Resolve S2 vLLM endpoint base URLs from JSON file, comma-separated env/CLI, or fallback URL."""
    urls: List[str] = []
    ep_file = str(endpoints_file or os.environ.get("V3_ENDPOINTS_FILE") or os.environ.get("ROBODIVE_RTC_S2_ENDPOINTS_FILE") or "").strip()
    if ep_file and Path(ep_file).is_file():
        try:
            raw = json.loads(Path(ep_file).read_text(encoding="utf-8"))
            items = raw.get("endpoints", raw) if isinstance(raw, Mapping) else raw
            if isinstance(items, list):
                for item in items:
                    u = ""
                    if isinstance(item, str):
                        u = item.strip()
                    elif isinstance(item, Mapping):
                        # spec fleet-wide fix: accept BOTH "url" and "base_url" (used by A800/5000P/Yinhe configs!)
                        u = str(item.get("url") or item.get("base_url") or "").strip()
                    if u and u not in urls:
                        urls.append(u)
        except Exception:
            pass
    if not urls:
        bases_str = str(api_bases or os.environ.get("V3_API_BASES") or os.environ.get("ROBODIVE_RTC_API_BASES") or "").strip()
        if bases_str:
            urls = [u.strip() for u in bases_str.split(",") if u.strip()]
    if not urls and fallback_url:
        urls = [str(fallback_url).strip()]
    return urls



def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


_PARTIAL_MOVE_HARD_FAIL_TOKENS = (
    "refused",
    "dropped",
    "not executed",
    "notexecuted",
    "not reachable",
    "not closed",
    "out of reach",
    "unreachable",
    "error",
    "exception",
    "traceback",
    "invalid",
    "timeout",
)
_PARTIAL_MOVE_IK_WORD_RE = re.compile(r"(?<![a-z0-9])ik(?![a-z0-9])")


def _text_has_hard_fail_marker(text: str) -> bool:
    low = str(text or "").strip().lower()
    if not low:
        return False
    if any(tok in low for tok in _PARTIAL_MOVE_HARD_FAIL_TOKENS):
        return True
    return bool(_PARTIAL_MOVE_IK_WORD_RE.search(low))


def _is_recoverable_partial_move(
    res: Any,
    *,
    early_stopped: bool = False,
    exc_raised: bool = False,
) -> bool:
    """Return True ONLY for a non-exception, non-early-stopped partial physical move (`reached=False` or `blocked=True`)
    where the robot actually moved and did not drop, refuse, or report hard-failure markers in `why`/`notes` (v3.8.1 `spec`/`spec`)."""
    if exc_raised or early_stopped or res is None:
        return False
    if bool(getattr(res, "early_stopped", False)):
        return False
    if bool(getattr(res, "refused", False)) or bool(getattr(res, "dropped", False)):
        return False
    if getattr(res, "error", None):
        return False
    if getattr(res, "moved", None) is False:
        return False
    reached = getattr(res, "reached", None)
    blocked = bool(getattr(res, "blocked", False))
    if not (reached is False or blocked):
        return False
    if _text_has_hard_fail_marker(str(getattr(res, "why", "") or "")):
        return False
    notes = getattr(res, "notes", None)
    if isinstance(notes, str):
        if _text_has_hard_fail_marker(notes):
            return False
    elif isinstance(notes, (list, tuple)):
        if any(_text_has_hard_fail_marker(str(n or "")) for n in notes):
            return False
    return True


_MOTION_OPS = frozenset({"goto", "gripper", "both", "home", "arc", "push_arc"})
# spec Gate-2 guardrail: passive read-only status/geometry queries do NOT discover new objects or mutate sim,
# so they preserve warm in-flight S2/contingency waves during a motion cell (`goto; print(robot.state)`).
_PASSIVE_READONLY_OPS = frozenset({"state", "image", "task", "camera"})
_PERCEPTION_OPS = frozenset({"find", "measure", "look_crop", "to_world", "to_pixel", "things", "look"})
_EARLY_S2_AST_MOTION_OPS = frozenset({"goto", "gripper", "both", "home", "arc", "push_arc", "hand"})
_EARLY_S2_AST_ROBOT_RECEIVERS = frozenset({"robot", "session", "env"})
_EARLY_S2_AST_MATH_UNARY = frozenset({"sqrt", "sin", "cos", "tan", "radians", "degrees", "fabs", "floor", "ceil"})
_EARLY_S2_AST_MATH_BINARY = frozenset({"hypot", "atan2"})
_EARLY_S2_AST_MATH_CONSTS = frozenset({"pi", "e"})
_EARLY_S2_AST_PURE_BUILTINS = frozenset({
    "len", "round", "abs", "min", "max", "str", "int", "float", "bool", "list", "tuple", "dict", "set", "repr", "sum",
})
_EARLY_S2_AST_RESERVED_ASSIGN_NAMES = (
    _EARLY_S2_AST_ROBOT_RECEIVERS
    | _EARLY_S2_AST_PURE_BUILTINS
    | _EARLY_S2_AST_MOTION_OPS
    | frozenset({"math", "print", "look", "find", "measure", "to_world", "to_pixel", "look_crop", "things", "wait", "finish"})
)
_EARLY_S2_AST_RESULT_ATTRS = frozenset(
    {
        "ok",
        "reached",
        "blocked",
        "dropped",
        "holding",
        "at",
        "angles",
        "gripper",
        "left",
        "right",
        "steps",
        "steps_left",
        "width",
        "width_m",
        "open",
    }
)
_EARLY_S2_AST_STATE_ATTRS = frozenset(
    {
        "left",
        "right",
        "at",
        "angles",
        "gripper",
        "holding",
        "steps",
        "steps_left",
        "width",
        "width_m",
        "open",
    }
)
_EARLY_S2_AST_SAFE_CMP_OPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
)
_EARLY_S2_AST_MAX_NODES = 256
_EARLY_S2_AST_MAX_DEPTH = 16
_EARLY_S2_AST_MAX_IF_DEPTH = 3
_EARLY_S2_AST_MAX_PATHS = 8
_EARLY_S2_AST_MAX_IF_DEPTH_HARD_CAP = 5
_EARLY_S2_AST_MAX_PATHS_HARD_CAP = 16
_EARLY_S2_AST_PRIOR_PERCEP_OPS = frozenset({"find", "measure", "to_world", "to_pixel"})
_LEDGER_ALLOWED_OPS = frozenset(
    {"goto", "gripper", "both", "home", "arc", "push_arc", "look", "find", "measure", "look_crop", "to_world", "to_pixel", "things", "wait", "none"}
)
_LEDGER_ALLOWED_SOURCES = frozenset(
    {
        "live_s2",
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
        "joined_inflight",
        "none",
    }
)
_LEDGER_ALLOWED_OUTCOMES = frozenset(
    {"ok", "grasp_acquired", "released", "grasp_missed", "holding_dropped", "blocked", "unreached", "perception_reloc", "mid_preempt"}
)
_LEDGER_MAX_MILESTONES = 6


class RoboticProgressLedger:
    """General-purpose, thread-safe structured robotic progress ledger (ZERO task/object-name rules).

    Tracks turn/step progress, holding transitions, motion outcomes, CAG source attribution,
    recent perception re-localization count, and bounded physical milestones for CAG Dual-Speed
    `deep_subgoal_next` planning and Subgoal-Aware Delta-S1 discrimination.
    """

    def __init__(self, *, step_limit: int = 0) -> None:
        self._lock = threading.Lock()
        self._turn: int = 0
        self._step: int = 0
        self._step_limit: int = (
            min(1_000_000, max(0, int(step_limit)))
            if (isinstance(step_limit, int) and not isinstance(step_limit, bool))
            else 0
        )
        self._last_op: str = "none"
        self._holding_state: Optional[bool] = None
        self._arms_holding: Optional[Dict[str, bool]] = None
        self._reached: Optional[bool] = None
        self._blocked: Optional[bool] = None
        self._cag_source: str = "none"
        self._recent_perception_count: int = 0
        self._milestones: Deque[Dict[str, Any]] = deque(maxlen=_LEDGER_MAX_MILESTONES)

    @staticmethod
    def _norm_nonneg_int(val: Any) -> Optional[int]:
        if isinstance(val, bool) or not isinstance(val, int):
            return None
        return val if 0 <= val <= 1_000_000 else None

    @staticmethod
    def _norm_arms_holding(raw: Optional[Mapping[str, Any]]) -> Optional[Dict[str, bool]]:
        if not isinstance(raw, Mapping) or not raw:
            return None
        out: Dict[str, bool] = {}
        for k, v in raw.items():
            if type(k) is str and k.strip().lower() in ("left", "right") and isinstance(v, bool):
                out[k.strip().lower()] = v
        return out or None

    def _derive_motion_outcome(
        self,
        *,
        op: str,
        exec_status: str,
        pre_holding: Optional[bool],
        post_holding: Optional[bool],
        pre_arms: Optional[Dict[str, bool]],
        post_arms: Optional[Dict[str, bool]],
        released_arms: Set[str],
        reached: Optional[bool],
        blocked: Optional[bool],
    ) -> str:
        if exec_status == "mid_preempt":
            return "mid_preempt"
        if pre_arms and post_arms:
            # R-guard: Check explicit unintended drops FIRST so partial missing_held can NEVER mask a drop on another arm!
            unintended_drop = any(
                (pre_arms.get(a) is True) and (post_arms.get(a) is False) and (a not in released_arms)
                for a in ("left", "right")
            )
            if unintended_drop:
                return "holding_dropped"
            held_pre = {a for a, v in pre_arms.items() if v is True}
            missing_held = {a for a in held_pre if a not in post_arms}
            if post_holding is False and held_pre:
                # Every previously held arm must be explicitly authorized for release when aggregate holding dropped to False!
                return "released" if (held_pre <= released_arms) else "holding_dropped"
            if missing_held and not (missing_held <= released_arms) and post_holding is False:
                return "holding_dropped"
            acquired = any((pre_arms.get(a) is False) and (post_arms.get(a) is True) for a in ("left", "right"))
            intended_rel = any(
                (pre_arms.get(a) is True) and (post_arms.get(a) is False) and (a in released_arms)
                for a in ("left", "right")
            )
            if acquired:
                return "grasp_acquired"
            if intended_rel:
                return "released"
            # R-guard: Conservative fallback when pre_arms omitted the held arm (held_pre empty) while pre_holding True -> post_holding False!
            if pre_holding is True and post_holding is False:
                return "released" if "_global" in released_arms else "holding_dropped"
        elif isinstance(pre_holding, bool) and isinstance(post_holding, bool):
            if pre_holding is False and post_holding is True:
                return "grasp_acquired"
            if pre_holding is True and post_holding is False:
                # guard: When pre_arms identifies holding arm(s), require EVERY held arm to be explicitly released!
                if pre_arms:
                    held_pre = {a for a, v in pre_arms.items() if v is True}
                    if held_pre and held_pre <= released_arms:
                        return "released"
                    return "holding_dropped"
                return "released" if "_global" in released_arms else "holding_dropped"
        if op == "gripper" and post_holding is False and pre_holding is False and not released_arms:
            return "grasp_missed"
        if blocked is True and reached is not True:
            return "blocked"
        if reached is False:
            return "unreached"
        return "ok"

    def record_motion(
        self,
        *,
        turn: int,
        steps_delta: int = 0,
        steps_left: Optional[int] = None,
        op: str = "goto",
        holding_after: Optional[bool] = None,
        arms_holding: Optional[Mapping[str, Any]] = None,
        pre_holding: Optional[bool] = None,
        pre_arms_holding: Optional[Mapping[str, Any]] = None,
        released_arms: Optional[Set[str]] = None,
        reached: Optional[bool] = None,
        blocked: Optional[bool] = None,
        cag_source: str = "",
        exec_status: str = "ok",
    ) -> Dict[str, Any]:
        norm_op = str(op or "none").strip().lower()
        if norm_op not in _LEDGER_ALLOWED_OPS:
            norm_op = "none"
        norm_src = str(cag_source or "").strip().lower()
        if norm_src not in _LEDGER_ALLOWED_SOURCES:
            norm_src = "live_s2" if norm_src else "none"
        norm_arms = self._norm_arms_holding(arms_holding)
        norm_pre_arms = self._norm_arms_holding(pre_arms_holding)
        eff_rel = {str(a).strip().lower() for a in (released_arms or ()) if isinstance(a, str)}
        r_val = reached if isinstance(reached, bool) else None
        b_val = blocked if isinstance(blocked, bool) else None
        if b_val is True and r_val is True:
            r_val = False
        # guard: Detect partial post-arm map omitting a previously-held arm when aggregate holding_after is supplied.
        partial_missing_held = (
            norm_arms is not None
            and norm_pre_arms is not None
            and any(v is True and a not in norm_arms for a, v in norm_pre_arms.items())
        )
        if isinstance(holding_after, bool) and (norm_arms is None or partial_missing_held):
            h_val: Optional[bool] = holding_after
        elif norm_arms is not None:
            h_val = any(norm_arms.values())
        else:
            h_val = None
        t_iv = self._norm_nonneg_int(turn)
        sd_iv = self._norm_nonneg_int(steps_delta) or 0
        sl_iv = self._norm_nonneg_int(steps_left)

        with self._lock:
            if t_iv is not None and t_iv >= self._turn:
                self._turn = t_iv
            self._step = min(1_000_000, self._step + sd_iv)
            if sl_iv is not None:
                inferred_limit = min(1_000_000, self._step + sl_iv)
                if self._step_limit == 0 or inferred_limit > self._step_limit:
                    self._step_limit = inferred_limit
            self._last_op = norm_op
            if norm_arms is not None and not partial_missing_held:
                self._arms_holding = dict(norm_arms)
                self._holding_state = any(norm_arms.values())
            elif h_val is not None:
                # guard & guard: Invalidate stale/incomplete per-arm map when aggregate holding evidence supersedes it.
                self._arms_holding = None
                self._holding_state = h_val
            self._reached = r_val
            self._blocked = b_val
            self._cag_source = norm_src
            outcome = self._derive_motion_outcome(
                op=norm_op,
                exec_status=str(exec_status or "ok"),
                pre_holding=pre_holding if isinstance(pre_holding, bool) else None,
                post_holding=h_val,
                pre_arms=norm_pre_arms,
                post_arms=norm_arms,
                released_arms=eff_rel,
                reached=r_val,
                blocked=b_val,
            )
            if outcome in _LEDGER_ALLOWED_OUTCOMES:
                self._milestones.append({"turn": self._turn, "op": norm_op, "outcome": outcome})
            return self._snapshot_unlocked()

    def record_perception(self, *, turn: int, op: str) -> Dict[str, Any]:
        norm_op = str(op or "look").strip().lower()
        if norm_op not in _LEDGER_ALLOWED_OPS:
            norm_op = "look"
        t_iv = self._norm_nonneg_int(turn)
        with self._lock:
            if t_iv is not None and t_iv >= self._turn:
                self._turn = t_iv
            self._last_op = norm_op
            self._recent_perception_count = min(1_000_000, self._recent_perception_count + 1)
            self._milestones.append({"turn": self._turn, "op": norm_op, "outcome": "perception_reloc"})
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> Dict[str, Any]:
        return {
            "turn": self._turn,
            "step": self._step,
            "step_limit": self._step_limit,
            "last_op": self._last_op,
            "holding_state": self._holding_state,
            "arms_holding": (dict(self._arms_holding) if self._arms_holding is not None else None),
            "reached": self._reached,
            "blocked": self._blocked,
            "cag_source": self._cag_source,
            "recent_perception_count": self._recent_perception_count,
            "milestones": [dict(m) for m in self._milestones],
        }

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()


class _InFlightPreempt(Exception):
    """Internal control-flow signal raised cleanly after `Driver.transmit` when in-flight S1 or Mid-Preempt v2 aborts a move."""

    def __init__(
        self,
        decision: Any,
        *,
        steps_taken: int = 0,
        is_cag_mid_preempt: bool = False,
        mid_preempt_reason: str = "",
    ) -> None:
        super().__init__(str(getattr(decision, "action", "preempt")))
        self.decision = decision
        self.steps_taken = int(steps_taken)
        self.is_cag_mid_preempt = bool(is_cag_mid_preempt)
        self.mid_preempt_reason = str(mid_preempt_reason or "")


def resolve_single_arm_topology(two_hands: bool, env_val: Optional[str] = None) -> bool:
    """CAG: Auto-default `single_arm_topology = not two_hands` ONLY when
    `CAG_SINGLE_ARM_TOPOLOGY` env var is unset or blank; explicit '0'/'1' always overrides."""
    raw = os.environ.get("CAG_SINGLE_ARM_TOPOLOGY") if env_val is None else env_val
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    return not bool(two_hands)


class PreemptibleSessionProxy:
    """Zero-intrusion main-thread proxy wrapping upstream HexaShell `session` for Wave-v3.3 in-flight visual preemption.

    - Strictly main-thread only: background `AsyncTrajectoryStreamer` NEVER touches `session` directly.
    - Flushes stale background candidates on ANY non-motion op (outside `_MOTION_OPS`) so perception/query stdout is never bypassed.
    - Preserves zero settle-step tax (`chunk_m=0.20m`, `max_chunks=2`) while enabling:
      1. True mid-motion live RGB sampling + O(1) preemption at step granularity on `RoboDojoSession` (`Driver.transmit` hook).
      2. Fixed-frequency background visual discrimination + zero-tax between-call switching/early-stopping on LIBERO-Pro 2.0 & RoboDojo.
      3. Full dual-arm (`left`/`right`) fidelity for `goto` & `gripper`, returning genuine `Move`/`Grip`-compatible results on early stop.
    """

    def __init__(
        self,
        session: Any,
        streamer_getter: Callable[[], Any],
        *,
        contingency_getter: Optional[Callable[[], Any]] = None,
        cag_getter: Optional[Callable[[], Any]] = None,
        gateway_getter: Optional[Callable[[], Any]] = None,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        in_motion_overlay_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        chunk_m: Optional[float] = None,
        max_chunks: Optional[int] = None,
        max_switches_per_goto: int = 3,
        inflight_sample_period_s: Optional[float] = None,
        keep_mc_on_partial_move: Optional[bool] = None,
        step_limit: int = 0,
    ) -> None:
        self._session = session
        self._streamer_getter = streamer_getter
        self._contingency_getter = contingency_getter
        self._cag_getter = cag_getter
        self._gateway_getter = gateway_getter
        self._ik_check_fn = ik_check_fn
        self._in_motion_overlay_fn = in_motion_overlay_fn
        raw_cm = float(chunk_m) if chunk_m is not None else _env_float("RTC_V32_CHUNK_M", 0.0)
        self._chunk_m = 0.0 if raw_cm <= 0.0 else max(0.02, raw_cm)
        _env_mc = os.environ.get("RTC_V32_MAX_CHUNKS", "").strip()
        _fallback_mc = 2 if self._chunk_m > 0.0 else 1
        try:
            _default_mc = int(_env_mc) if _env_mc else _fallback_mc
        except ValueError:
            _default_mc = _fallback_mc
        self._max_chunks = max(1, int(max_chunks if max_chunks is not None else _default_mc))
        self._max_switches = max(0, int(max_switches_per_goto))
        self._inflight_sample_period_s = max(
            0.05,
            float(
                inflight_sample_period_s
                if inflight_sample_period_s is not None
                else _env_float("RTC_V33_INFLIGHT_SAMPLE_PERIOD_S", 0.4)
            ),
        )
        self._is_dual = _is_dual_arm_session(session)
        self._cell_motion_idx = 0
        self._cell_turn_seq = -1
        self._keep_mc_on_partial_move: bool = (
            bool(keep_mc_on_partial_move)
            if keep_mc_on_partial_move is not None
            else _env_bool("RTC_MC_KEEP_ON_PARTIAL_MOVE", False)
        )
        self._partial_move_turn_seq: int = -1
        self._cag_cell_aborted_turn_seq: int = -1
        self._cag_cell_abort_reason: str = ""
        self._cag_motion_start_ts: float = 0.0
        self._cag_active_motion_seq: int = 0
        self._mid_preempt_drop_min_s: float = max(0.0, _env_float("CAG_MID_PREEMPT_MIN_S", 0.3))
        # guard: Independent immutable >= 1.5s minimum for continuous zero-progress stall detection!
        self._mid_preempt_stall_min_s: float = max(1.5, _env_float("CAG_MID_PREEMPT_STALL_MIN_S", 1.5))
        self._progress_ledger = RoboticProgressLedger(step_limit=step_limit)
        self._early_live_s2_enabled: bool = _env_bool("RTC_CAG_EARLY_LIVE_S2", False)
        self._early_s2_lock = threading.Lock()
        self._early_s2_gen: int = 0
        self._early_s2_triggered_key: Tuple[int, int, int] = (-1, -1, -1)
        # CAG Track 8B: Opt-in True In-Motion Visual S1 Discrimination (default OFF for 100% backward parity)
        self._inmotion_pre_s1_enabled: bool = _env_bool("RTC_CAG_INMOTION_PRE_S1", False)
        self._inmotion_pre_s1_lead_s: float = max(0.1, min(2.0, _env_float("RTC_CAG_INMOTION_PRE_S1_LEAD_S", 0.6)))
        self._inmotion_visual_preempt_enabled: bool = _env_bool("RTC_CAG_INMOTION_VISUAL_PREEMPT", False)
        _raw_vp_s = _env_float("RTC_CAG_INMOTION_VISUAL_PERIOD_S", 0.45)
        self._inmotion_visual_period_s: float = max(0.45, _raw_vp_s) if math.isfinite(_raw_vp_s) else 0.45
        self._pre_s1_launch_lock = threading.Lock()
        self._pre_s1_lock = threading.Lock()
        self._pre_s1_gen: int = 0
        self._pre_s1_triggered_key: Tuple[int, int, int] = (-1, -1, -1)
        self._visual_check_last_mseq: int = 0
        self._visual_check_last_ts: float = 0.0

    def _is_at_terminal_target(
        self,
        res_obj: Any,
        arm: Optional[str],
        target_xyz: Optional[Tuple[float, float, float]],
    ) -> bool:
        """R-guard: Verify validated terminal TCP proximity (< 0.02m) before granting planned release attribution."""
        if target_xyz is None or not all(math.isfinite(v) for v in target_xyz):
            return False
        term_tcp: Optional[Tuple[float, float, float]] = None
        raw_at = getattr(res_obj, "at", None) if res_obj is not None else None
        if isinstance(raw_at, (list, tuple)) and len(raw_at) >= 3:
            try:
                cand = (float(raw_at[0]), float(raw_at[1]), float(raw_at[2]))
                if all(math.isfinite(v) for v in cand):
                    term_tcp = cand
            except (TypeError, ValueError):
                term_tcp = None
        if term_tcp is None:
            cand = self._read_tcp_xyz(arm=arm)
            if cand is not None and all(math.isfinite(v) for v in cand):
                term_tcp = cand
        if term_tcp is None:
            return False
        return math.dist(term_tcp, target_xyz) < 0.02

    def _push_progress_ledger(self, cag: Any, snap: Dict[str, Any]) -> None:
        """Forward independent copy-on-read progress ledger snapshots to gateway & CAG engine (main-thread, fail-safe)."""
        def _clone(d: Dict[str, Any]) -> Dict[str, Any]:
            return {
                **d,
                "arms_holding": (dict(d["arms_holding"]) if isinstance(d.get("arms_holding"), Mapping) else None),
                "milestones": [dict(m) for m in (d.get("milestones") or ())],
            }

        if self._gateway_getter is not None:
            try:
                gw = self._gateway_getter()
                set_fn = getattr(gw, "set_progress_ledger", None)
                if callable(set_fn):
                    set_fn(_clone(snap))
            except Exception:
                pass
        if cag is not None:
            try:
                upd_fn = getattr(cag, "update_progress_ledger", None)
                if callable(upd_fn):
                    upd_fn(_clone(snap))
            except Exception:
                pass

    def _is_early_live_s2_enabled(self) -> bool:
        """RUN-guard: Strict default-OFF parity check for speculative Early Live-S2."""
        if self._gateway_getter is None:
            return False
        try:
            gw = self._gateway_getter()
            if gw is None:
                return False
            gw_flag = getattr(gw, "_early_live_s2_enabled", None)
            if type(gw_flag) is bool:
                return gw_flag
            return bool(self._early_live_s2_enabled)
        except Exception:
            return False

    def _is_inmotion_pre_s1_enabled(self, cag: Any = None) -> bool:
        try:
            c = cag if cag is not None else self._get_cag()
            if c is None:
                return False
            c_flag = getattr(c, "inmotion_pre_s1_enabled", None)
            if type(c_flag) is bool:
                return c_flag
            return bool(self._inmotion_pre_s1_enabled)
        except Exception:
            return False

    def _get_inmotion_pre_s1_lead_s(self, cag: Any = None) -> float:
        try:
            c = cag if cag is not None else self._get_cag()
            if c is not None:
                raw = getattr(c, "inmotion_pre_s1_lead_s", None)
                if (not isinstance(raw, bool)) and isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                    return max(0.1, min(2.0, float(raw)))
            return float(self._inmotion_pre_s1_lead_s)
        except Exception:
            return float(self._inmotion_pre_s1_lead_s)

    def _get_inmotion_pre_s1_max_rem_d(self, cag: Any = None, *, lead_s: Optional[float] = None) -> float:
        """CAG: Scale Pre-Arrival S1 launch distance gate cleanly with `pre_s1_lead` (clamped `[0.055, 0.14]`m)."""
        eff_lead = self._get_inmotion_pre_s1_lead_s(cag) if lead_s is None else float(lead_s)
        if not math.isfinite(eff_lead):
            return 0.055
        return max(0.055, min(0.14, 0.10 * max(0.1, min(2.0, float(eff_lead)))))

    def _is_inmotion_visual_preempt_enabled(self, cag: Any = None) -> bool:
        try:
            c = cag if cag is not None else self._get_cag()
            if c is None:
                return False
            c_flag = getattr(c, "inmotion_visual_preempt_enabled", None)
            if type(c_flag) is bool:
                return c_flag
            return bool(self._inmotion_visual_preempt_enabled)
        except Exception:
            return False

    def _validate_unified_cag_switch(
        self,
        sw: Any,
        *,
        arm: Optional[str],
        switches_done: int,
        pre_holding: Optional[bool],
        pre_arms_holding: Optional[Mapping[str, Optional[bool]]],
        cur_angles: Optional[Tuple[float, float, float]],
    ) -> Optional[Tuple[Tuple[float, float, float], Optional[Tuple[float, float, float]], float]]:
        """RUN-guard: Strict unified CAG switch validator enforcing budget, arm parity, valid angles (reject malformed!),
        fresh holding continuity, and fail-closed IK `ok == True` before committing replacement target."""
        if switches_done >= self._max_switches:
            return None
        if not isinstance(sw, Mapping) or str(sw.get("action") or "") != "switch":
            return None
        # RUN-guard(a): Strict arm parity check (when eff_arm is set, REQUIRE explicit matching `"arm"` in `sw`!)
        eff_arm: Optional[str] = None
        if arm is not None:
            if not isinstance(arm, str):
                return None
            norm_a = arm.strip().lower()
            if norm_a not in ("left", "right"):
                return None
            eff_arm = norm_a
        if eff_arm is not None:
            if "arm" not in sw or not isinstance(sw["arm"], str) or sw["arm"].strip().lower() != eff_arm:
                return None
        else:
            if sw.get("arm") is not None:
                return None
        # Target validation (exact 3 finite non-bool floats!)
        raw_pt = sw.get("target_xyz")
        if not (
            isinstance(raw_pt, (list, tuple))
            and len(raw_pt) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in raw_pt)
        ):
            return None
        new_pt = (float(raw_pt[0]), float(raw_pt[1]), float(raw_pt[2]))
        # RUN-guard(c): Angles validation — require EXACT length 3 (reject 4-element / partial / non-finite!)
        new_ang: Optional[Tuple[float, float, float]] = None
        if "angles" in sw and sw["angles"] is not None:
            raw_ang = sw["angles"]
            if not (
                isinstance(raw_ang, (list, tuple))
                and len(raw_ang) == 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in raw_ang)
            ):
                return None
            new_ang = (float(raw_ang[0]), float(raw_ang[1]), float(raw_ang[2]))
        if cur_angles is not None and not (
            isinstance(cur_angles, (list, tuple))
            and len(cur_angles) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in cur_angles)
        ):
            return None
        # RUN-guard(b): Fail-closed fresh holding continuity check (reject unavailable/indeterminate holding!)
        cur_h, cur_ah, _ = self._read_holding_and_arms(arm=eff_arm)
        if self._has_unexpected_holding_drop(pre_holding, cur_h, pre_arms_holding, cur_ah, set()):
            return None
        if eff_arm is None:
            if not (isinstance(pre_holding, bool) and isinstance(cur_h, bool) and pre_holding == cur_h):
                return None
        else:
            if not (isinstance(pre_arms_holding, Mapping) and isinstance(cur_ah, Mapping)):
                return None
            prev_ah_v = pre_arms_holding.get(eff_arm)
            cur_ah_v = cur_ah.get(eff_arm)
            if not (isinstance(prev_ah_v, bool) and isinstance(cur_ah_v, bool) and prev_ah_v == cur_ah_v):
                return None
        # RUN-guard(d): Fail-closed IK check — NEVER silently drop `arm=eff_arm` on TypeError when eff_arm is set!
        if self._ik_check_fn is None:
            return None
        exec_ang = new_ang if new_ang is not None else cur_angles
        try:
            if eff_arm is not None:
                ik_res = self._ik_check_fn(new_pt, exec_ang, arm=eff_arm)
            else:
                try:
                    ik_res = self._ik_check_fn(new_pt, exec_ang, arm=None)
                except TypeError:
                    ik_res = self._ik_check_fn(new_pt, exec_ang)
            if not (isinstance(ik_res, Mapping) and ik_res.get("ok") is True):
                return None
        except Exception:
            return None
        raw_ts = sw.get("obs_ts")
        obs_ts = (
            float(raw_ts)
            if (isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(float(raw_ts)) and float(raw_ts) > 0.0)
            else time.monotonic()
        )
        return new_pt, new_ang, obs_ts

    @staticmethod
    def _is_final_early_s2_motion_in_cell(
        active_code: Any,
        call_idx: int,
        *,
        allow_prior_perception: bool = False,
        max_if_depth: int = _EARLY_S2_AST_MAX_IF_DEPTH,
        max_paths: int = _EARLY_S2_AST_MAX_PATHS,
    ) -> bool:
        """CAG + CAG (Strict Bounded Terminal-Branch Allowlist — Fail-Closed):
        Returns True ONLY when `active_code` consists strictly of allowlisted `ast.Expr` / `ast.Assign` / `ast.Pass`
        and bounded perception-free `ast.If` statements (<=256 AST nodes, expr depth <=16, default if-depth <=3 &
        paths <=8; capped <=5 / <=16 for Pre-Arrival S1 linear `if m.ok:` chains) with zero loops/try/defs,
        zero callable/receiver rebinding, allowlisted result/state data attrs + zero-arg `robot.state` attrs only
        (never arbitrary `@property` like `robot.things`), exact-arity scalar `math.*`, at most 1 non-`look`
        robot call inside `print(...)`, trailing-only plain `look` (`tile=<bool>`, `grid=False` only — `grid=True`
        remains fail-closed!), ZERO `ast.If` branching after `call_idx`, and EVERY path reaching `call_idx` terminates
        its motion sequence at `call_idx` with `'goto'`.
        When `allow_prior_perception=True` (Pre-Arrival S1 ONLY — never Early Live-S2), strictly top-level
        (`if_depth == 0`) leading perception setup (`look`/`find`/`measure`/`to_world`/`to_pixel`) BEFORE the first
        physical motion op (`len(motion_ops) == 0`) is permitted while all post-motion/post-`call_idx` perception
        remains strictly fail-closed."""
        if not isinstance(active_code, str) or not active_code.strip():
            return False
        if type(call_idx) is not int or call_idx < 0:
            return False
        if type(allow_prior_perception) is not bool:
            return False
        if type(max_if_depth) is not int or max_if_depth < 1 or max_if_depth > _EARLY_S2_AST_MAX_IF_DEPTH_HARD_CAP:
            return False
        if type(max_paths) is not int or max_paths < 1 or max_paths > _EARLY_S2_AST_MAX_PATHS_HARD_CAP:
            return False
        try:
            tree = ast.parse(active_code)
        except Exception:
            return False
        if not tree.body:
            return False
        # N-02: Bound total AST size to prevent pathological/DoS inputs
        node_count = 0
        for _ in ast.walk(tree):
            node_count += 1
            if node_count > _EARLY_S2_AST_MAX_NODES:
                return False

        def _is_zero_arg_state_call(node: ast.AST, assigned_names: Set[str]) -> bool:
            if not isinstance(node, ast.Call) or node.args or node.keywords:
                return False
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in _EARLY_S2_AST_ROBOT_RECEIVERS
                and node.func.attr == "state"
            ):
                return True
            if isinstance(node.func, ast.Name) and node.func.id == "state" and "state" not in assigned_names:
                return True
            return False

        def _is_pure_value_expr(
            expr: ast.AST,
            depth: int,
            safe_result_vars: Set[str],
            assigned_names: Optional[Set[str]] = None,
        ) -> bool:
            if depth > _EARLY_S2_AST_MAX_DEPTH:
                return False
            nd = depth + 1
            anames = assigned_names if assigned_names is not None else set()
            if isinstance(expr, ast.Constant):
                return True
            if isinstance(expr, ast.Name):
                return expr.id not in _EARLY_S2_AST_ROBOT_RECEIVERS
            if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
                return all(_is_pure_value_expr(e, nd, safe_result_vars, anames) for e in expr.elts)
            if isinstance(expr, ast.Dict):
                return all(
                    (
                        k is not None
                        and _is_pure_value_expr(k, nd, safe_result_vars, anames)
                        and _is_pure_value_expr(v, nd, safe_result_vars, anames)
                    )
                    for k, v in zip(expr.keys, expr.values)
                )
            if isinstance(expr, ast.UnaryOp):
                return _is_pure_value_expr(expr.operand, nd, safe_result_vars, anames)
            if isinstance(expr, ast.BinOp):
                return _is_pure_value_expr(expr.left, nd, safe_result_vars, anames) and _is_pure_value_expr(
                    expr.right, nd, safe_result_vars, anames
                )
            if isinstance(expr, ast.BoolOp):
                return all(_is_pure_value_expr(v, nd, safe_result_vars, anames) for v in expr.values)
            if isinstance(expr, ast.Compare):
                return (
                    bool(expr.ops)
                    and all(isinstance(op, _EARLY_S2_AST_SAFE_CMP_OPS) for op in expr.ops)
                    and _is_pure_value_expr(expr.left, nd, safe_result_vars, anames)
                    and all(_is_pure_value_expr(c, nd, safe_result_vars, anames) for c in expr.comparators)
                )
            if isinstance(expr, ast.Subscript):
                return _is_pure_value_expr(expr.value, nd, safe_result_vars, anames) and _is_pure_value_expr(
                    expr.slice, nd, safe_result_vars, anames
                )
            if isinstance(expr, ast.Slice):
                return (
                    (expr.lower is None or _is_pure_value_expr(expr.lower, nd, safe_result_vars, anames))
                    and (expr.upper is None or _is_pure_value_expr(expr.upper, nd, safe_result_vars, anames))
                    and (expr.step is None or _is_pure_value_expr(expr.step, nd, safe_result_vars, anames))
                )
            if isinstance(expr, ast.Attribute):
                # B-02 + CAG + CAG: Forbid arbitrary `@property` side-effects (`robot.things`, unknown objs);
                # allow ONLY `math.pi`/`math.e`, allowlisted pure data fields on locally-assigned robot result vars,
                # OR zero-arg read-only `robot.state.<attr>` / `robot.state.<left|right>.<attr>`!
                if isinstance(expr.value, ast.Name):
                    if expr.value.id == "math" and expr.attr in _EARLY_S2_AST_MATH_CONSTS:
                        return True
                    if (
                        expr.value.id in safe_result_vars
                        and expr.value.id not in _EARLY_S2_AST_ROBOT_RECEIVERS
                        and expr.attr in _EARLY_S2_AST_RESULT_ATTRS
                    ):
                        return True
                    return False
                if (
                    isinstance(expr.value, ast.Attribute)
                    and isinstance(expr.value.value, ast.Name)
                    and expr.value.value.id in safe_result_vars
                    and expr.value.value.id not in _EARLY_S2_AST_ROBOT_RECEIVERS
                    and expr.value.attr in ("left", "right")
                    and expr.attr in _EARLY_S2_AST_RESULT_ATTRS
                ):
                    return True
                if expr.attr in _EARLY_S2_AST_STATE_ATTRS:
                    if _is_zero_arg_state_call(expr.value, anames):
                        return True
                    if (
                        isinstance(expr.value, ast.Attribute)
                        and expr.value.attr in ("left", "right")
                        and _is_zero_arg_state_call(expr.value.value, anames)
                    ):
                        return True
                return False
            if isinstance(expr, ast.JoinedStr):
                for val in expr.values:
                    if isinstance(val, ast.Constant):
                        continue
                    if isinstance(val, ast.FormattedValue):
                        if not _is_pure_value_expr(val.value, nd, safe_result_vars, anames):
                            return False
                        if val.format_spec is not None and not _is_pure_value_expr(
                            val.format_spec, nd, safe_result_vars, anames
                        ):
                            return False
                    else:
                        return False
                return True
            if isinstance(expr, ast.Call):
                # N-01: Pure side-effect-free builtins or exact-arity scalar `math.*` ONLY (zero kwargs, zero *args, zero np ufuncs!)
                if expr.keywords:
                    return False
                if not all(_is_pure_value_expr(a, nd, safe_result_vars, anames) for a in expr.args):
                    return False
                if isinstance(expr.func, ast.Name):
                    return expr.func.id in _EARLY_S2_AST_PURE_BUILTINS
                if isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name) and expr.func.value.id == "math":
                    if expr.func.attr in _EARLY_S2_AST_MATH_UNARY:
                        return len(expr.args) == 1
                    if expr.func.attr in _EARLY_S2_AST_MATH_BINARY:
                        return len(expr.args) == 2
                return False
            return False

        def _is_prior_percep_expr(
            expr: ast.AST,
            depth: int,
            assigned_names: Set[str],
            safe_result_vars: Set[str],
        ) -> bool:
            """CAG: Strictly allowlisted top-level pre-motion perception expression
            (`look`/`find`/`measure`/`to_world`/`to_pixel`, plus pure values / subscripting / nested `measure(find(...)[0])`).
            NEVER allows motion ops, unknown calls, `*args`/`**kwargs`, or arbitrary `@property`."""
            if depth > _EARLY_S2_AST_MAX_DEPTH:
                return False
            if _is_pure_value_expr(expr, depth, safe_result_vars, assigned_names):
                return True
            nd = depth + 1
            if isinstance(expr, ast.Subscript):
                return _is_prior_percep_expr(expr.value, nd, assigned_names, safe_result_vars) and _is_pure_value_expr(
                    expr.slice, nd, safe_result_vars, assigned_names
                )
            if isinstance(expr, ast.Call):
                cname_p: Optional[str] = None
                if (
                    isinstance(expr.func, ast.Attribute)
                    and isinstance(expr.func.value, ast.Name)
                    and expr.func.value.id in _EARLY_S2_AST_ROBOT_RECEIVERS
                ):
                    cname_p = expr.func.attr
                elif isinstance(expr.func, ast.Name) and expr.func.id not in assigned_names:
                    cname_p = expr.func.id
                if cname_p not in _EARLY_S2_AST_PRIOR_PERCEP_OPS:
                    return False
                for a in expr.args:
                    if isinstance(a, ast.Starred) or not _is_prior_percep_expr(a, nd, assigned_names, safe_result_vars):
                        return False
                for kw in expr.keywords:
                    if kw.arg is None or not _is_prior_percep_expr(kw.value, nd, assigned_names, safe_result_vars):
                        return False
                return True
            return False

        def _parse_robot_call(
            call: ast.AST,
            assigned_names: Set[str],
            safe_result_vars: Set[str],
        ) -> Optional[Tuple[str, bool]]:
            if not isinstance(call, ast.Call):
                return None
            cname: Optional[str] = None
            if (
                isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in _EARLY_S2_AST_ROBOT_RECEIVERS
            ):
                cname = call.func.attr
            elif isinstance(call.func, ast.Name):
                # N-03: Reject bare calls to any locally assigned/shadowed variable name!
                if call.func.id in assigned_names:
                    return None
                cname = call.func.id
            else:
                return None
            if cname == "look":
                # B-04 + CAG + CAG: Allow 0–1 str literal positional arg and optional literal bool `tile=<bool>`
                # or explicit default `grid=False` ONLY (`grid=True`, `crop`, `zoom`, `marks`, `masks`, `note` REJECTED)!
                if len(call.args) > 1:
                    return None
                if len(call.args) == 1:
                    a0 = call.args[0]
                    if not (isinstance(a0, ast.Constant) and isinstance(a0.value, str)):
                        return None
                seen_kw: Set[str] = set()
                for kw in call.keywords:
                    if kw.arg is None or kw.arg in seen_kw:
                        return None
                    if kw.arg == "tile":
                        if not (isinstance(kw.value, ast.Constant) and type(kw.value.value) is bool):
                            return None
                    elif kw.arg == "grid":
                        if not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                            return None
                    else:
                        return None
                    seen_kw.add(kw.arg)
                return ("look", False)
            if cname not in _EARLY_S2_AST_MOTION_OPS and cname not in _PASSIVE_READONLY_OPS:
                return None
            if not all(_is_pure_value_expr(a, 0, safe_result_vars, assigned_names) for a in call.args):
                return None
            is_dry = False
            for kw in call.keywords:
                if kw.arg is None or not _is_pure_value_expr(kw.value, 0, safe_result_vars, assigned_names):
                    return None
                if cname in _EARLY_S2_AST_MOTION_OPS and kw.arg == "dry_run":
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

        def _parse_robot_call_or_state_attr(
            node: ast.AST,
            assigned_names: Set[str],
            safe_result_vars: Set[str],
        ) -> Optional[Tuple[str, bool]]:
            rc = _parse_robot_call(node, assigned_names, safe_result_vars)
            if rc is not None:
                return rc
            # CAG: Allow pure read-only `robot.state.left` / `robot.state.holding` / `robot.state.left.holding`
            if isinstance(node, ast.Attribute) and node.attr in _EARLY_S2_AST_STATE_ATTRS:
                inner = node.value
                rc_in = _parse_robot_call(inner, assigned_names, safe_result_vars)
                if rc_in is not None and rc_in[0] == "state":
                    return ("state", False)
                if isinstance(inner, ast.Attribute) and inner.attr in ("left", "right"):
                    rc_in2 = _parse_robot_call(inner.value, assigned_names, safe_result_vars)
                    if rc_in2 is not None and rc_in2[0] == "state":
                        return ("state", False)
            return None

        def _extract_assign_names(tgt: ast.AST, out: List[str]) -> bool:
            if isinstance(tgt, ast.Name):
                if tgt.id in _EARLY_S2_AST_RESERVED_ASSIGN_NAMES:
                    return False
                out.append(tgt.id)
                return True
            if isinstance(tgt, (ast.Tuple, ast.List)):
                return bool(tgt.elts) and all(_extract_assign_names(e, out) for e in tgt.elts)
            return False

        # Per-path state: [assigned_names, safe_result_vars, motion_ops, seen_look]
        def _record_robot_call(rc: Tuple[str, bool], st: List[Any]) -> bool:
            cname, is_dry = rc
            motion_ops: List[str] = st[2]
            seen_look: bool = st[3]
            if cname == "look":
                # B-04: Plain `look` allowed ONLY AFTER >=1 real motion primitive!
                if len(motion_ops) < 1:
                    return False
                st[3] = True
                return True
            if cname in _EARLY_S2_AST_MOTION_OPS and not is_dry:
                # B-04: Reject ANY motion primitive after a `look`!
                if seen_look:
                    return False
                motion_ops.append(cname)
            return True

        def _step_simple_stmt(stmt: ast.stmt, st: List[Any], if_depth: int) -> bool:
            assigned_names: Set[str] = st[0]
            safe_result_vars: Set[str] = st[1]
            prior_percep_ok = bool(allow_prior_perception and if_depth == 0 and len(st[2]) == 0)
            if isinstance(stmt, ast.Assign):
                lhs_names: List[str] = []
                if not stmt.targets or not all(_extract_assign_names(t, lhs_names) for t in stmt.targets):
                    return False
                rc = _parse_robot_call_or_state_attr(stmt.value, assigned_names, safe_result_vars)
                if rc is not None:
                    if rc[0] == "look" and prior_percep_ok:
                        # Leading `look(...)` before any motion op (does not set trailing `seen_look`).
                        safe_result_vars.difference_update(lhs_names)
                    else:
                        if not _record_robot_call(rc, st):
                            return False
                        # Only simple `x = robot.op(...)` bindings produce a typed robot result var
                        if all(isinstance(t, ast.Name) for t in stmt.targets) and rc[0] != "look":
                            safe_result_vars.update(lhs_names)
                        else:
                            safe_result_vars.difference_update(lhs_names)
                elif _is_pure_value_expr(stmt.value, 0, safe_result_vars, assigned_names):
                    safe_result_vars.difference_update(lhs_names)
                elif prior_percep_ok and _is_prior_percep_expr(stmt.value, 0, assigned_names, safe_result_vars):
                    # Untrusted perception result object: never added to `safe_result_vars`.
                    safe_result_vars.difference_update(lhs_names)
                else:
                    return False
                assigned_names.update(lhs_names)
                return True
            if isinstance(stmt, ast.Expr):
                val = stmt.value
                if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "print":
                    for kw in val.keywords:
                        if kw.arg not in ("sep", "end", "flush") or not isinstance(kw.value, ast.Constant):
                            return False
                    # B-01 + CAG + CAG + CAG: Inside `print(...)`, allow AT MOST ONE top-level robot call
                    # (motion or passive, NEVER trailing `look`) when all other `print` args are pure value exprs
                    # (or prior perception exprs strictly before the first motion when `prior_percep_ok`).
                    robot_calls_in_print = 0
                    for arg in val.args:
                        rc_a = _parse_robot_call_or_state_attr(arg, assigned_names, safe_result_vars)
                        if rc_a is not None:
                            if rc_a[0] == "look":
                                if prior_percep_ok:
                                    continue
                                return False
                            robot_calls_in_print += 1
                            if robot_calls_in_print > 1:
                                return False
                            if not _record_robot_call(rc_a, st):
                                return False
                            # Once a motion op is recorded inside `print`, disallow prior perception for subsequent args!
                            prior_percep_ok = bool(allow_prior_perception and if_depth == 0 and len(st[2]) == 0)
                        elif _is_pure_value_expr(arg, 0, safe_result_vars, assigned_names):
                            continue
                        elif prior_percep_ok and _is_prior_percep_expr(arg, 0, assigned_names, safe_result_vars):
                            continue
                        else:
                            return False
                    return True
                rc = _parse_robot_call_or_state_attr(val, assigned_names, safe_result_vars)
                if rc is not None:
                    if rc[0] == "look" and prior_percep_ok:
                        return True
                    return _record_robot_call(rc, st)
                if _is_pure_value_expr(val, 0, safe_result_vars, assigned_names):
                    return True
                if prior_percep_ok and _is_prior_percep_expr(val, 0, assigned_names, safe_result_vars):
                    return True
                return False
            if isinstance(stmt, ast.Pass):
                return True
            return False

        def _clone_state(st: List[Any]) -> List[Any]:
            return [set(st[0]), set(st[1]), list(st[2]), bool(st[3])]

        def _exec_stmts(stmts: List[ast.stmt], states: List[List[Any]], if_depth: int) -> Optional[List[List[Any]]]:
            cur = states
            for stmt in stmts:
                nxt: List[List[Any]] = []
                for st in cur:
                    if isinstance(stmt, ast.If):
                        # Never allow conditional branching AFTER `call_idx` has already executed, nor unbounded nesting!
                        if len(st[2]) > call_idx or if_depth >= max_if_depth:
                            return None
                        if not _is_pure_value_expr(stmt.test, 0, st[1], st[0]):
                            return None
                        then_states = _exec_stmts(stmt.body, [_clone_state(st)], if_depth + 1)
                        if then_states is None:
                            return None
                        if stmt.orelse:
                            else_states = _exec_stmts(stmt.orelse, [_clone_state(st)], if_depth + 1)
                            if else_states is None:
                                return None
                        else:
                            else_states = [_clone_state(st)]
                        nxt.extend(then_states)
                        nxt.extend(else_states)
                        if len(nxt) > max_paths:
                            return None
                    else:
                        if not _step_simple_stmt(stmt, st, if_depth):
                            return None
                        nxt.append(st)
                cur = nxt
            return cur

        final_states = _exec_stmts(tree.body, [[set(), set(), [], False]], 0)
        if not final_states:
            return False
        reaching = [st[2] for st in final_states if len(st[2]) > call_idx]
        if not reaching:
            return False
        return all(len(ops) == (call_idx + 1) and ops[call_idx] == "goto" for ops in reaching)

    def _maybe_prelaunch_early_s2(
        self,
        cag_live: Any,
        *,
        eta_rem_s: float,
        obs_now: float,
        arm: Optional[str],
        tcp: Optional[Tuple[float, float, float]],
        call_idx: Optional[int] = None,
    ) -> bool:
        """CAG guard <-> guard + CAG Track 7.3B hook: When `RTC_CAG_EARLY_LIVE_S2=1`, `0.0 <= eta_rem_s <= 0.8s`,
        this is the final static `goto` in a clean perception-free cell, and CAG predicts a likely miss,
        notify Track 7A gateway to speculatively pre-launch Live-S2 once per `(hard_epoch, turn_seq, motion_seq)`."""
        if cag_live is None or not self._is_early_live_s2_enabled():
            return False
        # RUN-guard: Reject bool, non-finite, or negative ETA sentinels before clamping!
        if (
            isinstance(eta_rem_s, bool)
            or not isinstance(eta_rem_s, (int, float))
            or not math.isfinite(float(eta_rem_s))
        ):
            return False
        eff_eta = float(eta_rem_s)
        if eff_eta < 0.0 or eff_eta > 0.8:
            return False
        reserved = False
        tkey: Tuple[int, int, int] = (-1, -1, -1)
        prev_tkey: Tuple[int, int, int] = (-1, -1, -1)
        gen = -1
        try:
            gw = self._gateway_getter() if self._gateway_getter is not None else None
            prelaunch_fn = getattr(gw, "maybe_prelaunch_early_live_s2", None)
            if not callable(prelaunch_fn):
                return False
            pred_fn = getattr(cag_live, "predict_likely_miss", None)
            if not callable(pred_fn):
                return False
            snap = cag_live.scheduler.latest_snapshot()
            eff_call_idx = call_idx if type(call_idx) is int else max(0, int(self._cell_motion_idx) - 1)
            if not self._is_final_early_s2_motion_in_cell(getattr(snap, "active_code", ""), eff_call_idx):
                return False
            tkey = (int(snap.hard_epoch), int(snap.turn_seq), int(snap.motion_seq))
            # N-05: Atomically check + reserve `tkey` and capture cancellation generation token under lock
            with self._early_s2_lock:
                if tkey == self._early_s2_triggered_key:
                    return False
                prev_tkey = self._early_s2_triggered_key
                self._early_s2_triggered_key = tkey
                gen = self._early_s2_gen
                reserved = True
            if not bool(pred_fn(eta_rem_s=eff_eta)):
                with self._early_s2_lock:
                    if self._early_s2_triggered_key == tkey and self._early_s2_gen == gen:
                        self._early_s2_triggered_key = prev_tkey
                return False
            obs_rgb: Dict[str, Any] = {
                "primary_rgb": snap.primary_rgb,
                "wrist_rgb": snap.wrist_rgb,
                "left_wrist_rgb": snap.left_wrist_rgb,
                "obs_ts": float(snap.obs_ts or obs_now),
            }
            obs_state: Dict[str, Any] = {
                "tcp_xyz": (tuple(tcp) if tcp is not None else snap.tcp_xyz),
                "arms_tcp": (dict(snap.arms_tcp) if snap.arms_tcp else None),
                "holding": snap.holding,
                "arms_holding": (dict(snap.arms_holding) if snap.arms_holding else None),
                "hard_epoch": int(snap.hard_epoch),
                "obs_epoch": int(snap.obs_epoch),
                "turn_seq": int(snap.turn_seq),
                "motion_seq": int(snap.motion_seq),
                "arm": arm,
                "obs_ts": float(obs_now),
            }
            launched = bool(prelaunch_fn(eff_eta, obs_rgb=obs_rgb, obs_state=obs_state))
            if not launched:
                with self._early_s2_lock:
                    if self._early_s2_triggered_key == tkey and self._early_s2_gen == gen:
                        self._early_s2_triggered_key = prev_tkey
                return False
            with self._early_s2_lock:
                cancelled_mid_launch = self._early_s2_gen != gen
            if cancelled_mid_launch:
                self._cancel_early_s2(reason="concurrent_cancel_race")
                return False
            return True
        except Exception:
            if reserved:
                with self._early_s2_lock:
                    if self._early_s2_triggered_key == tkey and self._early_s2_gen == gen:
                        self._early_s2_triggered_key = prev_tkey
            self._cancel_early_s2(reason="early_s2_error")
            return False

    def _cancel_early_s2(self, reason: str = "") -> None:
        with self._early_s2_lock:
            self._early_s2_gen += 1
            self._early_s2_triggered_key = (-1, -1, -1)
        if self._gateway_getter is None:
            return
        try:
            gw = self._gateway_getter()
            cancel_fn = getattr(gw, "cancel_early_live_s2", None)
            if callable(cancel_fn):
                cancel_fn(reason=str(reason or ""))
        except Exception as exc:
            _RUNNER_LOG.warning("cancel_early_live_s2(%s) failed (%s)", str(reason or ""), type(exc).__name__)

    def _maybe_launch_pre_arrival_s1(
        self,
        cag_live: Any,
        *,
        expected_target_xyz: Optional[Tuple[float, float, float]],
        eta_rem_s: float,
        obs_now: float,
        arm: Optional[str],
        call_idx: Optional[int] = None,
    ) -> bool:
        """CAG Track 8B (A1): Speculatively launch Local-S1 pre-arrival selection once per
        `(hard_epoch, turn_seq, motion_seq)` when `RTC_CAG_INMOTION_PRE_S1=1`, `0.0 <= eta_rem_s <= lead_s`,
        `expected_target_xyz` is finite, and `_is_final_early_s2_motion_in_cell` confirms final `goto`."""
        if cag_live is None or not self._is_inmotion_pre_s1_enabled(cag_live):
            return False
        if (
            isinstance(eta_rem_s, bool)
            or not isinstance(eta_rem_s, (int, float))
            or not math.isfinite(float(eta_rem_s))
        ):
            return False
        lead_s = self._get_inmotion_pre_s1_lead_s(cag_live)
        eff_eta = float(eta_rem_s)
        if eff_eta < 0.0 or eff_eta > lead_s:
            return False
        if (
            expected_target_xyz is None
            or len(expected_target_xyz) < 3
            or not all(
                (not isinstance(v, bool)) and isinstance(v, (int, float)) and math.isfinite(float(v))
                for v in expected_target_xyz[:3]
            )
        ):
            return False
        tgt_3 = (float(expected_target_xyz[0]), float(expected_target_xyz[1]), float(expected_target_xyz[2]))
        # guard: Capture cancellation generation BEFORE reading snapshot (outside `_pre_s1_launch_lock` so
        # `latest_snapshot` never nests under `_pre_s1_launch_lock`, and any concurrent cancel aborts reservation).
        with self._pre_s1_lock:
            gen = self._pre_s1_gen
        try:
            launch_fn = getattr(cag_live, "launch_pre_arrival_s1", None)
            if not callable(launch_fn):
                return False
            active_mseq = int(self._cag_active_motion_seq or 0)
            if active_mseq <= 0:
                return False
            snap = cag_live.scheduler.latest_snapshot()
            if snap is None:
                return False
            # guard: Authoritative `active_mseq` must match `snap.motion_seq` exactly (reject lagged snapshots)!
            snap_mseq = int(getattr(snap, "motion_seq", 0) or 0)
            if snap_mseq != active_mseq:
                return False
            active_code = str(getattr(snap, "active_code", "") or "")
            eff_call_idx = call_idx if type(call_idx) is int else max(0, int(self._cell_motion_idx) - 1)
            if not self._is_final_early_s2_motion_in_cell(
                active_code,
                eff_call_idx,
                allow_prior_perception=True,
                max_if_depth=_EARLY_S2_AST_MAX_IF_DEPTH_HARD_CAP,
                max_paths=_EARLY_S2_AST_MAX_PATHS_HARD_CAP,
            ):
                return False
            tkey = (int(snap.hard_epoch), int(snap.turn_seq), active_mseq)
        except Exception:
            return False

        # guard (strict 1-way lock DAG `_pre_s1_launch_lock -> _pre_s1_lock`): serialize ALL O(1)
        # `launch_pre_arrival_s1` and `cancel_pre_arrival_s1` state transitions + engine calls so a cancel
        # can NEVER overtake a newer launch (or vice versa).
        with self._pre_s1_launch_lock:
            reserved = False
            prev_tkey: Tuple[int, int, int] = (-1, -1, -1)
            try:
                with self._pre_s1_lock:
                    if self._pre_s1_gen != gen:
                        return False
                    if tkey == self._pre_s1_triggered_key:
                        return False
                    prev_tkey = self._pre_s1_triggered_key
                    self._pre_s1_triggered_key = tkey
                    reserved = True
                launched = bool(
                    launch_fn(
                        obs_snap=snap,
                        expected_target_xyz=tgt_3,
                        motion_seq=active_mseq,
                        holding_at_launch=getattr(snap, "holding", None),
                        turn_seq=int(snap.turn_seq),
                        arm=arm,
                        arms_holding=(dict(snap.arms_holding) if getattr(snap, "arms_holding", None) else None),
                        eta_rem_s=eff_eta,
                        active_code=active_code,
                    )
                )
                if not launched:
                    with self._pre_s1_lock:
                        if self._pre_s1_triggered_key == tkey and self._pre_s1_gen == gen:
                            self._pre_s1_triggered_key = prev_tkey
                    return False
                return True
            except Exception:
                if reserved:
                    with self._pre_s1_lock:
                        if self._pre_s1_triggered_key == tkey and self._pre_s1_gen == gen:
                            self._pre_s1_triggered_key = prev_tkey
                    try:
                        cancel_fn = getattr(cag_live, "cancel_pre_arrival_s1", None)
                        if callable(cancel_fn):
                            cancel_fn(reason="pre_s1_error")
                    except Exception as exc:
                        _RUNNER_LOG.warning("cancel_pre_arrival_s1(pre_s1_error) failed (%s)", type(exc).__name__)
                return False

    def _cancel_pre_arrival_s1(self, cag_live: Any = None, *, reason: str = "") -> None:
        # guard: Hold `_pre_s1_launch_lock` across BOTH gen/key invalidation AND `cancel_fn(...)`
        # so Cancel A's `cancel_fn` ALWAYS completes before any newer Launch B can execute!
        with self._pre_s1_launch_lock:
            with self._pre_s1_lock:
                self._pre_s1_gen += 1
                self._pre_s1_triggered_key = (-1, -1, -1)
            c = cag_live if cag_live is not None else self._get_cag()
            if c is None:
                return
            try:
                cancel_fn = getattr(c, "cancel_pre_arrival_s1", None)
                if callable(cancel_fn):
                    cancel_fn(reason=str(reason or ""))
            except Exception as exc:
                _RUNNER_LOG.warning("cancel_pre_arrival_s1(%s) failed (%s)", str(reason or ""), type(exc).__name__)

    def _cancel_speculative_handles(self, reason: str = "", *, cag_live: Any = None) -> None:
        """Cancel BOTH Early Live-S2 and Pre-Arrival In-Motion S1 on shared motion/cell lifecycle invalidations."""
        self._cancel_early_s2(reason=reason)
        self._cancel_pre_arrival_s1(cag_live, reason=reason)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    def _read_state_obj(self) -> Any:
        if _is_session_over(self._session):
            return None
        try:
            return self._session.dispatch("state", (), {})
        except Exception:
            return None

    def _read_tcp_xyz(self, arm: Optional[str] = None) -> Optional[Tuple[float, float, float]]:
        st = self._read_state_obj()
        if st is None:
            return None
        at = None
        arms = getattr(st, "arms", None) if not isinstance(st, Mapping) else st.get("arms")
        if isinstance(arms, Mapping) and arms:
            arm_key = str(arm or "").strip().lower()
            arm_st = (arms.get(arm_key) if arm_key in arms else None) or arms.get("right") or next(iter(arms.values()), None)
            if arm_st is not None:
                at = getattr(arm_st, "at", None) if not isinstance(arm_st, Mapping) else arm_st.get("at")
        if at is None:
            at = getattr(st, "at", None) if not isinstance(st, Mapping) else st.get("at")
        if isinstance(at, (list, tuple)) and len(at) >= 3:
            try:
                return (float(at[0]), float(at[1]), float(at[2]))
            except (TypeError, ValueError):
                return None
        return None

    def _get_cag(self) -> Any:
        if self._cag_getter is None:
            return None
        try:
            cag = self._cag_getter()
            return cag if (cag is not None and getattr(cag, "enabled", False)) else None
        except Exception:
            return None

    def _read_holding_and_arms(
        self, arm: Optional[str] = None
    ) -> Tuple[Optional[bool], Optional[Dict[str, Optional[bool]]], Optional[Dict[str, Tuple[float, float, float]]]]:
        st = self._read_state_obj()
        if st is None:
            return None, None, None
        holding: Optional[bool] = None
        arms_holding: Dict[str, Optional[bool]] = {}
        arms_tcp: Dict[str, Tuple[float, float, float]] = {}
        arms = getattr(st, "arms", None) if not isinstance(st, Mapping) else st.get("arms")
        if isinstance(arms, Mapping) and arms:
            for ak, av in arms.items():
                if av is None:
                    continue
                h_val = getattr(av, "holding", None) if not isinstance(av, Mapping) else av.get("holding")
                if isinstance(h_val, bool):
                    arms_holding[str(ak)] = h_val
                at = getattr(av, "at", None) if not isinstance(av, Mapping) else av.get("at")
                if isinstance(at, (list, tuple)) and len(at) >= 3:
                    try:
                        arms_tcp[str(ak)] = (float(at[0]), float(at[1]), float(at[2]))
                    except (TypeError, ValueError):
                        pass
            arm_key = str(arm or "").strip().lower()
            if arm_key in arms_holding:
                holding = arms_holding[arm_key]
            elif "right" in arms_holding:
                holding = arms_holding["right"]
            elif arms_holding:
                holding = next(iter(arms_holding.values()))
        else:
            h_val = getattr(st, "holding", None) if not isinstance(st, Mapping) else st.get("holding")
            if isinstance(h_val, bool):
                holding = h_val
        return holding, (arms_holding or None), (arms_tcp or None)

    def _publish_cag_obs(
        self,
        cag: Any,
        *,
        ts: float,
        p_rgb: Any,
        w_rgb: Any,
        lw_rgb: Any,
        tcp: Optional[Tuple[float, float, float]],
        projectors: Optional[Dict[str, Any]],
        arm: Optional[str] = None,
        motion_seq: Optional[int] = None,
        active_summary: Optional[str] = None,
        is_in_motion: Optional[bool] = None,
    ) -> None:
        if cag is None:
            return
        try:
            holding, arms_holding, arms_tcp = self._read_holding_and_arms(arm=arm)
            cag.scheduler.publish_live_obs(
                primary_rgb=p_rgb,
                wrist_rgb=w_rgb,
                left_wrist_rgb=lw_rgb,
                projectors=projectors if projectors else None,
                tcp_xyz=tcp,
                arms_tcp=arms_tcp,
                holding=holding,
                arms_holding=arms_holding,
                motion_seq=motion_seq,
                active_summary=active_summary,
                is_in_motion=is_in_motion,
                obs_ts=ts,
            )
        except Exception:
            pass

    @staticmethod
    def _is_not_executed_result(res: Any) -> bool:
        if res is None:
            return False
        if type(res).__name__ == "NotExecuted":
            return True
        if getattr(res, "executed", True) is False:
            return True
        if getattr(res, "ok", True) is False:
            why = str(getattr(res, "why", "") or "").lower().replace("_", "").replace(" ", "")
            if "notexecuted" in why:
                return True
        return False

    @staticmethod
    def _grip_will_change_holding(
        grip_val: Any,
        *,
        pre_holding: Optional[bool] = None,
        arm: Optional[str] = None,
        pre_arms_holding: Optional[Mapping[str, Optional[bool]]] = None,
        is_dual: bool = False,
    ) -> bool:
        """CAG Track 7.2B (Fail-Closed): Return True if `grip_val` may change holding state,
        False ONLY when `grip_val is None` OR provably a no-op hold-state command on the exact moving arm!
        HexaShell polarity (`hexashell/motion/driver.py:parse_opening`):
          - Open: 'open'/'opened' or numeric 1 / 1.0 -> no-op ONLY when effective holding is strictly False.
          - Close: 'close'/'closed'/'shut' or numeric 0 / 0.0 -> no-op ONLY when effective holding is strictly True.
          - Any partial opening (0 < v < 1), bool, unknown string/type, NaN/Inf, unmeasured holding,
            or dual-arm without explicit single arm ('left'/'right') + per-arm holding fails CLOSED (returns True)."""
        if grip_val is None:
            return False
        eff_h: Optional[bool] = None
        if is_dual:
            arm_k = str(arm or "").strip().lower()
            if arm_k not in ("left", "right"):
                return True
            if isinstance(pre_arms_holding, Mapping):
                raw_ah = pre_arms_holding.get(arm_k)
                if type(raw_ah) is bool:
                    eff_h = raw_ah
        else:
            if type(pre_holding) is bool:
                eff_h = pre_holding
        if type(eff_h) is not bool:
            return True

        target_open: Optional[bool] = None
        if isinstance(grip_val, str):
            w = grip_val.strip().lower()
            if w in ("open", "opened"):
                target_open = True
            elif w in ("close", "closed", "shut"):
                target_open = False
            else:
                return True
        elif type(grip_val) in (int, float):
            if grip_val == 1:
                target_open = True
            elif grip_val == 0:
                target_open = False
            else:
                return True
        else:
            return True

        if target_open is True:
            return eff_h is not False
        return eff_h is not True

    def _released_arms_for_op(self, op: str, args: tuple, kwargs: Mapping[str, Any], arm: Optional[str]) -> Set[str]:
        """guard: Return ONLY the specific arm(s) explicitly commanded to open (never exempt untouched arm on dual-arm!)."""
        norm_op = str(op or "").strip().lower()
        is_open = False
        g_kw = str(kwargs.get("grip") or "").strip().lower()
        if g_kw == "open":
            is_open = True
        elif norm_op == "gripper":
            for a in args[:2]:
                if isinstance(a, str) and a.strip().lower() == "open":
                    is_open = True
                    break
            if str(kwargs.get("state") or kwargs.get("action") or kwargs.get("opening") or "").strip().lower() == "open":
                is_open = True
        if not is_open:
            return set()
        if not self._is_dual:
            return {"_global"}
        if arm in ("left", "right"):
            return {arm}
        if args and isinstance(args[0], str) and args[0].strip().lower() == "both":
            return {"left", "right"}
        return set()

    @staticmethod
    def _has_unexpected_holding_drop(
        pre_holding: Optional[bool],
        post_holding: Optional[bool],
        pre_arms_holding: Optional[Mapping[str, Optional[bool]]],
        post_arms_holding: Optional[Mapping[str, Optional[bool]]],
        released_arms: Set[str],
    ) -> bool:
        """guard: Check arm-specific unexpected holding drop (opening `left` MUST still abort if `right` drops!)."""
        if pre_arms_holding and post_arms_holding:
            for ak, pv in pre_arms_holding.items():
                if pv is True and post_arms_holding.get(ak) is False and str(ak) not in released_arms:
                    return True
            return False
        if "_global" in released_arms:
            return False
        return (pre_holding is True) and (post_holding is False)

    def _finalize_cag_motion(
        self,
        cag: Any,
        *,
        op: str,
        arm: Optional[str],
        m_seq: int,
        m_cell_idx: int,
        m_turn_seq: int,
        m_source: str,
        t_start: float,
        res: Any,
        early_stopped: bool,
        exc_raised: bool,
        pre_holding: Optional[bool] = None,
        pre_arms_holding: Optional[Mapping[str, Optional[bool]]] = None,
        released_arms: Optional[Set[str]] = None,
        origin_hard_epoch: Optional[int] = None,
        forced_abort_reason: str = "",
    ) -> None:
        if cag is None:
            return
        t_end = time.monotonic()
        if not exc_raised and not _is_session_over(self._session):
            self._sample_live_slot(None, arm=arm, motion_seq=m_seq, is_in_motion=False)
        exec_status = "ok"
        if exc_raised or early_stopped:
            self._cag_cell_aborted_turn_seq = -1
            self._cag_cell_abort_reason = ""
            exec_status = "early_stop" if early_stopped else ("episode_end" if _is_session_over(self._session) else "motion_exception")
            try:
                cag.on_motion_exception(exec_status)
            except Exception:
                pass
            self._cancel_speculative_handles(reason=exec_status, cag_live=cag)
        elif forced_abort_reason:
            self._cancel_speculative_handles(reason=forced_abort_reason, cag_live=cag)
        elif (not forced_abort_reason) and _is_recoverable_partial_move(res, early_stopped=early_stopped, exc_raised=exc_raised):
            exec_status = "partial_move"
            self._cancel_speculative_handles(reason="partial_move", cag_live=cag)
            try:
                cag.on_partial_move()
            except Exception:
                pass
        try:
            steps = int(getattr(res, "steps", 0) or 0) if res is not None else 0
            reached = getattr(res, "reached", None) if res is not None else None
            blocked = getattr(res, "blocked", None) if res is not None else None
            holding_after = getattr(res, "holding", None) if res is not None else None
            post_arms_holding: Optional[Dict[str, Optional[bool]]] = None
            if not exc_raised and not _is_session_over(self._session):
                rh, rah, _rat = self._read_holding_and_arms(arm=arm)
                if holding_after is None:
                    holding_after = rh
                post_arms_holding = rah
                if self._has_unexpected_holding_drop(
                    pre_holding,
                    holding_after,
                    pre_arms_holding,
                    post_arms_holding,
                    set(released_arms or ()),
                ):
                    self._cancel_speculative_handles(reason="unexpected_holding_drop", cag_live=cag)

            # Hyper-Fluid Mid-Motion Fail-Fast Abort (`CAG_MID_PREEMPT=1` or CAG `visual_anomaly:*`, 0-line hexashell diff!):
            # If a step in a multi-call cell hits NotExecuted, holding drop, or Visual Watchdog preempt, abort tail calls!
            _mid_preempt_on = bool(getattr(getattr(cag, "config", None), "mid_preempt_enabled", False))
            _is_visual_abort = str(forced_abort_reason or "").strip().startswith("visual_anomaly:")
            if (
                (_mid_preempt_on or _is_visual_abort)
                and (not exc_raised)
                and (not early_stopped)
                and (not _is_session_over(self._session))
            ):
                eff_rel = set(released_arms or ())
                # guard: Honor chunk-loop forced_abort_reason so contradictory final res.holding can NEVER erase the latch!
                abort_reason = str(forced_abort_reason or "").strip()
                if not abort_reason and _mid_preempt_on:
                    if self._is_not_executed_result(res):
                        abort_reason = "not_executed"
                    elif self._has_unexpected_holding_drop(
                        pre_holding,
                        holding_after,
                        pre_arms_holding,
                        post_arms_holding,
                        eff_rel,
                    ):
                        abort_reason = "unexpected_holding_drop"
                if abort_reason:
                    eff_abort_tseq = int(getattr(cag, "_current_turn_seq", m_turn_seq))
                    if eff_abort_tseq <= 0:
                        eff_abort_tseq = int(m_turn_seq)
                    self._cag_cell_aborted_turn_seq = eff_abort_tseq
                    self._cag_cell_abort_reason = abort_reason
                    self._cancel_speculative_handles(reason=abort_reason, cag_live=cag)
                    exec_status = "mid_preempt"
                    if hasattr(cag, "record_mid_preempt"):
                        cag.record_mid_preempt(reason=abort_reason, turn_seq=eff_abort_tseq)

            if hasattr(cag.scheduler, "record_motion_outcome"):
                _rmo_kw: Dict[str, Any] = dict(
                    motion_seq=m_seq,
                    duration_s=max(0.0, t_end - t_start),
                    exec_status=exec_status,
                    reached=(reached if isinstance(reached, bool) else None),
                    blocked=(blocked if isinstance(blocked, bool) else None),
                    origin_hard_epoch=origin_hard_epoch,
                )
                try:
                    import inspect as _insp_rmo

                    _rmo_sig = _insp_rmo.signature(cag.scheduler.record_motion_outcome)
                    _rmo_has_vk = any(
                        p.kind == _insp_rmo.Parameter.VAR_KEYWORD for p in _rmo_sig.parameters.values()
                    )
                    if _rmo_has_vk or "post_holding" in _rmo_sig.parameters:
                        _rmo_kw["post_holding"] = holding_after if isinstance(holding_after, bool) else None
                    if _rmo_has_vk or "post_arms_holding" in _rmo_sig.parameters:
                        _rmo_kw["post_arms_holding"] = post_arms_holding
                    if _rmo_has_vk or "post_arms_tcp" in _rmo_sig.parameters:
                        _rmo_kw["post_arms_tcp"] = _rat if (not exc_raised and not _is_session_over(self._session)) else None
                    if _rmo_has_vk or "arm" in _rmo_sig.parameters:
                        _rmo_kw["arm"] = arm
                except Exception:
                    pass
                cag.scheduler.record_motion_outcome(**_rmo_kw)
            steps_left_val = getattr(res, "steps_left", None) if res is not None else None
            snap_ledger = self._progress_ledger.record_motion(
                turn=int(m_turn_seq or getattr(cag, "_current_turn_seq", 0) or 0),
                steps_delta=steps,
                steps_left=(int(steps_left_val) if isinstance(steps_left_val, int) and not isinstance(steps_left_val, bool) else None),
                op=op,
                holding_after=(holding_after if isinstance(holding_after, bool) else None),
                arms_holding=post_arms_holding,
                pre_holding=pre_holding,
                pre_arms_holding=pre_arms_holding,
                released_arms=set(released_arms or ()),
                reached=(reached if isinstance(reached, bool) else None),
                blocked=(blocked if isinstance(blocked, bool) else None),
                cag_source=m_source,
                exec_status=exec_status,
            )
            self._push_progress_ledger(cag, snap_ledger)
            cag.timeline.log_s0(
                event="motion",
                cell_idx=m_cell_idx,
                turn_seq=m_turn_seq,
                motion_seq=m_seq,
                op=op,
                t_start=t_start,
                t_end=t_end,
                steps=steps,
                source=m_source,
                reached=reached if isinstance(reached, bool) else None,
                blocked=blocked if isinstance(blocked, bool) else None,
                holding_after=holding_after if isinstance(holding_after, bool) else None,
            )
        except Exception:
            pass

    def _sample_live_slot(
        self,
        streamer: Any,
        arm: Optional[str] = None,
        *,
        motion_seq: Optional[int] = None,
        active_summary: Optional[str] = None,
        is_in_motion: Optional[bool] = None,
    ) -> Tuple[float, Any]:
        """Sample live pure-RGB frames + TCP + stateless pinhole projectors on main thread and return `(ts, slot)`."""
        ts = time.monotonic()
        from .async_rtc import LatestObsSlot

        if _is_session_over(self._session):
            return ts, LatestObsSlot(obs_ts=ts)
        p_cam = "head" if self._is_dual else "agentview"
        w_cam = "right_wrist" if self._is_dual else "wrist"
        p_rgb = w_rgb = lw_rgb = None
        try:
            p_rgb = self._session.dispatch("image", (p_cam,), {})
        except Exception:
            pass
        try:
            w_rgb = self._session.dispatch("image", (w_cam,), {})
        except Exception:
            pass
        if self._is_dual:
            try:
                lw_rgb = self._session.dispatch("image", ("left_wrist",), {})
            except Exception:
                pass
        tcp = self._read_tcp_xyz(arm=arm)
        projectors = capture_session_camera_projectors(self._session)
        prev = None
        if streamer is not None:
            prev = streamer.latest_obs() if hasattr(streamer, "latest_obs") and callable(streamer.latest_obs) else getattr(streamer, "_latest_obs", None)
        slot = LatestObsSlot(
            obs_ts=ts,
            primary_rgb=p_rgb,
            wrist_rgb=w_rgb,
            left_wrist_rgb=lw_rgb,
            tcp_xyz=tcp,
            task_description=str(getattr(prev, "task_description", "") or ""),
            conv_wire=tuple(getattr(prev, "conv_wire", ()) or ()),
            tools=tuple(getattr(prev, "tools", ()) or ()),
            projectors=projectors if projectors else None,
        )
        if streamer is not None:
            try:
                streamer.publish_obs(slot)
            except Exception:
                pass
        cag = self._get_cag()
        if cag is not None:
            self._publish_cag_obs(
                cag,
                ts=ts,
                p_rgb=p_rgb,
                w_rgb=w_rgb,
                lw_rgb=lw_rgb,
                tcp=tcp,
                projectors=projectors if projectors else None,
                arm=arm,
                motion_seq=motion_seq,
                active_summary=active_summary,
                is_in_motion=is_in_motion,
            )
        return ts, slot

    def _publish_live_obs(self, streamer: Any, arm: Optional[str] = None) -> float:
        """Sample live pure-RGB frames + TCP + stateless pinhole projectors on main thread and publish `LatestObsSlot`."""
        ts, _slot = self._sample_live_slot(streamer, arm=arm)
        return ts

    def _get_contingency(self) -> Any:
        if self._contingency_getter is None:
            return None
        try:
            prep = self._contingency_getter()
            return prep if (prep is not None and getattr(prep, "enabled", False)) else None
        except Exception:
            return None

    def _start_contingency_wave(
        self,
        prep: Any,
        slot: Any,
        *,
        op_name: str,
        move_dist_m: float = 0.0,
        delta_z_m: float = 0.0,
        has_grip_arg: bool = False,
        cell_motion_count: int = 1,
        action_summary: str = "",
        force_restart: bool = False,
    ) -> None:
        if prep is None:
            return
        # v3.8.1 : If an earlier sub-motion in THIS SAME cell ended in a partial move where
        # wave invalidation was deferred, strictly invalidate that stale wave now before sub-motion 2 starts fresh!
        cur_tseq = int(getattr(prep, "_current_turn_seq", 0))
        if self._partial_move_turn_seq == cur_tseq and cur_tseq >= 0:
            self._partial_move_turn_seq = -1
            force_restart = True
            try:
                prep.invalidate_wave()
            except Exception:
                pass
        # Cell-level wave lifecycle  & v3.8 Early-Launch MC handoff (spec guard):
        # Single atomic check-and-confirm keeps warm/early wave alive across sub-motions without race windows;
        # falls through to `start_wave` if no live/ready wave exists for the current turn!
        if not force_restart:
            conf_fn = getattr(prep, "confirm_motion_started", None)
            if callable(conf_fn):
                try:
                    if bool(conf_fn()):
                        return
                except Exception:
                    pass
            else:
                has_fn = getattr(prep, "has_active_wave", None)
                if callable(has_fn):
                    try:
                        if bool(has_fn()):
                            return
                    except Exception:
                        pass
        try:
            ctx = prep.build_complexity_context(
                op_name=op_name,
                move_dist_m=move_dist_m,
                delta_z_m=delta_z_m,
                has_grip_arg=has_grip_arg,
                cell_motion_count=cell_motion_count,
                is_dual_arm=self._is_dual,
                primary_rgb=getattr(slot, "primary_rgb", None),
            )
            prep.start_wave(slot, ctx, action_summary=action_summary or op_name)
        except Exception:
            self._partial_move_turn_seq = -1
            try:
                prep.invalidate_wave()
            except Exception:
                pass

    def _record_contingency_result(self, prep: Any, res: Any, *, early_stopped: bool = False, exc_raised: bool = False) -> bool:
        """Record motion outcome and return True if execution failed/raised/early-stopped (F02)."""
        failed = (
            exc_raised
            or early_stopped
            or (res is None)
            or (getattr(res, "ok", None) is False)
            or bool(getattr(res, "early_stopped", False))
            or bool(getattr(res, "blocked", False))
            or bool(getattr(res, "dropped", False))
            or bool(getattr(res, "refused", False))
            or (getattr(res, "reached", None) is False)
        )
        if prep is not None:
            try:
                prep.record_motion_outcome(success=(not failed), early_stopped=early_stopped)
            except Exception:
                pass
        return failed

    def _finalize_contingency_motion(
        self,
        prep: Any,
        res: Any,
        *,
        early_stopped: bool = False,
        exc_raised: bool = False,
    ) -> None:
        """Finalize contingency wave after physical motion: optionally keep wave on recoverable partial move (v3.8.1)."""
        if prep is None:
            return
        failed = self._record_contingency_result(prep, res, early_stopped=early_stopped, exc_raised=exc_raised)
        keep_partial = (
            failed
            and self._keep_mc_on_partial_move
            and _is_recoverable_partial_move(res, early_stopped=early_stopped, exc_raised=exc_raised)
        )
        try:
            if keep_partial:
                cur_tseq = int(getattr(prep, "_current_turn_seq", 0))
                mark_fn = getattr(prep, "mark_partial_move", None)
                marked = bool(mark_fn()) if callable(mark_fn) else True
                self._partial_move_turn_seq = cur_tseq if marked else -1
                prep.stop_wave(keep_ready=True, drain_inflight=True)
            elif failed:
                self._partial_move_turn_seq = -1
                prep.invalidate_wave()
            else:
                self._partial_move_turn_seq = -1
                prep.stop_wave(keep_ready=True, drain_inflight=True)
        except Exception:
            pass

    def _publish_in_step_robodojo_obs(self, streamer: Any, host: Any, driver: Any, arm: Optional[str]) -> float:
        """Zero-step-tax live RGB + FK + Camera snapshot directly from RoboDojo `host.snap` during `Driver.transmit`."""
        ts = time.monotonic()
        try:
            from .async_rtc import LatestObsSlot

            snap = getattr(host, "snap", None)
            imgs = getattr(snap, "images", None) if snap is not None else None
            p_rgb = imgs.get("head") if isinstance(imgs, Mapping) else None
            w_rgb = imgs.get("right_wrist") if isinstance(imgs, Mapping) else None
            lw_rgb = imgs.get("left_wrist") if isinstance(imgs, Mapping) else None
            tcp: Optional[Tuple[float, float, float]] = None
            eff_arm = arm if arm in ("left", "right") else "right"
            try:
                pose = driver.grasp_pose(eff_arm)
                tcp = (float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3]))
            except Exception:
                tcp = None
            projectors = capture_session_camera_projectors(self._session)
            prev = streamer.latest_obs() if hasattr(streamer, "latest_obs") and callable(streamer.latest_obs) else None
            slot = LatestObsSlot(
                obs_ts=ts,
                primary_rgb=p_rgb.copy() if hasattr(p_rgb, "copy") else p_rgb,
                wrist_rgb=w_rgb.copy() if hasattr(w_rgb, "copy") else w_rgb,
                left_wrist_rgb=lw_rgb.copy() if hasattr(lw_rgb, "copy") else lw_rgb,
                tcp_xyz=tcp,
                task_description=str(getattr(prev, "task_description", "") or ""),
                conv_wire=tuple(getattr(prev, "conv_wire", ()) or ()),
                tools=tuple(getattr(prev, "tools", ()) or ()),
                projectors=projectors if projectors else None,
            )
            if streamer is not None:
                streamer.publish_obs(slot)
            cag = self._get_cag()
            if cag is not None:
                self._publish_cag_obs(
                    cag,
                    ts=ts,
                    p_rgb=slot.primary_rgb,
                    w_rgb=slot.wrist_rgb,
                    lw_rgb=slot.left_wrist_rgb,
                    tcp=tcp,
                    projectors=projectors if projectors else None,
                    arm=arm,
                    is_in_motion=True,
                )
        except Exception:
            pass
        return ts

    @contextlib.contextmanager
    def _mid_motion_step_hook(
        self,
        streamer: Any,
        arm: Optional[str],
        *,
        can_switch_fn: Optional[Callable[[], bool]] = None,
        cag: Any = None,
        pre_holding: Optional[bool] = None,
        pre_arms_holding: Optional[Mapping[str, Optional[bool]]] = None,
        released_arms: Optional[Set[str]] = None,
        planned_release_arms: Optional[Set[str]] = None,
        start_tcp: Optional[Tuple[float, float, float]] = None,
        target_xyz: Optional[Tuple[float, float, float]] = None,
        motion_start_ts: Optional[float] = None,
        motion_turn_seq: int = 0,
        drop_latch_out: Optional[List[bool]] = None,
        active_angles: Optional[Tuple[float, float, float]] = None,
        has_grip_arg: bool = False,
        call_idx: Optional[int] = None,
    ) -> Iterator[None]:
        """Hook `RoboDojoSession.host.driver.transmit` (0-line `hexashell/` diff) for mid-motion RGB sampling, S1 preemption & Mid-Preempt v2."""
        host = getattr(self._session, "host", None)
        driver = getattr(host, "driver", None) if host is not None else None
        orig_transmit = getattr(driver, "transmit", None) if driver is not None else None
        if not callable(orig_transmit) or getattr(driver, "pair", None) is not None:
            yield
            return

        last_sample_ts = time.monotonic()
        hook_t0 = last_sample_ts
        m_t0 = float(motion_start_ts) if motion_start_ts is not None else hook_t0
        steps_taken = 0
        steps_since_progress = 0
        last_progress_ts = hook_t0
        progress_ref_tcp: Optional[Tuple[float, float, float]] = (
            start_tcp if (start_tcp is not None and all(math.isfinite(v) for v in start_tcp)) else None
        )
        best_dist_to_target: Optional[float] = (
            math.dist(progress_ref_tcp, target_xyz)
            if (progress_ref_tcp is not None and target_xyz is not None and all(math.isfinite(v) for v in target_xyz))
            else None
        )
        eff_arm = arm if arm in ("left", "right") else None
        eff_rel = set(released_arms or ())
        planned_rel = set(planned_release_arms or ())
        rolling_h: Optional[bool] = pre_holding
        rolling_ah: Optional[Dict[str, Optional[bool]]] = dict(pre_arms_holding) if pre_arms_holding else None
        pending_unexpected_drop: bool = False

        def _lock_driver_pose() -> None:
            try:
                if eff_arm is not None and eff_arm in driver.now.arms:
                    driver.command[eff_arm] = driver.now.arms[eff_arm].joints.copy()
                else:
                    for ak in driver.rig.arms:
                        if ak in driver.now.arms:
                            driver.command[ak] = driver.now.arms[ak].joints.copy()
            except Exception:
                pass

        def _wrapped_transmit(joints: Any = None) -> Any:
            nonlocal last_sample_ts, steps_taken, steps_since_progress, last_progress_ts, progress_ref_tcp, best_dist_to_target, rolling_h, rolling_ah, pending_unexpected_drop
            snap = orig_transmit(joints)
            steps_taken += 1
            steps_since_progress += 1
            # CAG Track 8B (A2): Strict O(1) non-blocking poll of Mid-Motion Visual Watchdog EVERY physics step!
            cag_poll = cag if cag is not None else self._get_cag()
            if (
                cag_poll is not None
                and self._is_inmotion_visual_preempt_enabled(cag_poll)
                and not _is_session_over(self._session)
            ):
                poll_mseq = int(self._cag_active_motion_seq or 0)
                if poll_mseq > 0:
                    poll_v_fn = getattr(cag_poll, "poll_inmotion_visual_preempt", None)
                    if callable(poll_v_fn):
                        try:
                            v_res = poll_v_fn(poll_mseq, consume=True)
                        except Exception:
                            v_res = None
                        if isinstance(v_res, tuple) and len(v_res) >= 2 and v_res[0] is True:
                            v_reason_raw = str(v_res[1] or "anomaly").strip() or "anomaly"
                            full_v_reason = (
                                v_reason_raw
                                if v_reason_raw.startswith("visual_anomaly:")
                                else f"visual_anomaly:{v_reason_raw}"
                            )
                            self._cancel_speculative_handles(reason=full_v_reason, cag_live=cag_poll)
                            _lock_driver_pose()
                            raise _InFlightPreempt(
                                types.SimpleNamespace(action="early_stop", reason=full_v_reason),
                                steps_taken=steps_taken,
                                is_cag_mid_preempt=True,
                                mid_preempt_reason=full_v_reason,
                            )
            now = time.monotonic()
            if (now - last_sample_ts) >= self._inflight_sample_period_s:
                last_sample_ts = self._publish_in_step_robodojo_obs(streamer, host, driver, eff_arm)
                # Mid-Preempt v2 (CAG): Deterministic mid-carry holding drop OR continuous >= 1.5s zero-progress stall,
                # preserving any ready `deep_recovery_branch` in the pool for immediate `prefer_recovery=True` handoff!
                cag_live = cag if cag is not None else self._get_cag()
                if (
                    cag_live is not None
                    and getattr(getattr(cag_live, "config", None), "mid_preempt_enabled", False)
                    and not _is_session_over(self._session)
                ):
                    mp_reason = ""
                    cur_h, cur_ah, _cur_at = self._read_holding_and_arms(arm=eff_arm)
                    cur_tcp_live = self._read_tcp_xyz(arm=eff_arm)
                    # guard: Capture fresh monotonic timestamp AFTER obs publish + state/TCP reads!
                    obs_now = time.monotonic()
                    elapsed = max(0.0, obs_now - m_t0)
                    has_valid_tcp = cur_tcp_live is not None and all(math.isfinite(v) for v in cur_tcp_live)
                    has_valid_target = target_xyz is not None and all(math.isfinite(v) for v in target_xyz)
                    # guard: Exempt planned terminal grip='open' ONLY once TCP has reached the destination (< 2cm)!
                    at_terminal_target = bool(
                        has_valid_tcp and has_valid_target and math.dist(cur_tcp_live, target_xyz) < 0.02  # type: ignore[arg-type]
                    )
                    active_rel = (eff_rel | planned_rel) if at_terminal_target else eff_rel
                    # R-guard: Latch early/mid-transport drops; ONLY genuine re-acquisition clears the latch
                    # (never retroactively clear on arriving <2cm at target with grip='open' while empty!).
                    drop_now = (
                        self._has_unexpected_holding_drop(rolling_h, cur_h, rolling_ah, cur_ah, active_rel)
                        or self._has_unexpected_holding_drop(pre_holding, cur_h, pre_arms_holding, cur_ah, active_rel)
                    )
                    if drop_now:
                        pending_unexpected_drop = True
                    elif cur_h is True:
                        pending_unexpected_drop = False
                    if cur_h is not None:
                        rolling_h = cur_h
                    if cur_ah:
                        rolling_ah = dict(cur_ah)
                    if elapsed >= self._mid_preempt_drop_min_s and pending_unexpected_drop:
                        mp_reason = "unexpected_holding_drop"
                    if not mp_reason and has_valid_target:
                        if not has_valid_tcp:
                            # guard: Missing/invalid TCP breaks continuous zero-progress evidence -> invalidate ref & reset counters!
                            progress_ref_tcp = None
                            best_dist_to_target = None
                            last_progress_ts = obs_now
                            steps_since_progress = 0
                        else:
                            cur_dist_to_target = math.dist(cur_tcp_live, target_xyz)  # type: ignore[arg-type]
                            if progress_ref_tcp is None:
                                progress_ref_tcp = cur_tcp_live
                                best_dist_to_target = cur_dist_to_target
                                last_progress_ts = obs_now
                                steps_since_progress = 0
                            elif (
                                math.dist(progress_ref_tcp, cur_tcp_live) >= 0.003  # type: ignore[arg-type]
                                or (best_dist_to_target is not None and (best_dist_to_target - cur_dist_to_target) >= 0.0005)
                            ):
                                # R-guard: Rebase BOTH progress_ref_tcp AND best_dist_to_target on >= 3mm displacement or >= 0.5mm approach!
                                progress_ref_tcp = cur_tcp_live
                                best_dist_to_target = cur_dist_to_target
                                last_progress_ts = obs_now
                                steps_since_progress = 0
                            elif (
                                (obs_now - last_progress_ts) >= self._mid_preempt_stall_min_s
                                and steps_since_progress >= 15
                                and cur_dist_to_target >= 0.02
                            ):
                                mp_reason = "motion_stall"
                    if mp_reason:
                        has_rec_fn = getattr(cag_live, "has_ready_recovery", None)
                        has_rec = bool(callable(has_rec_fn) and has_rec_fn())
                        full_reason = f"{mp_reason}_recovery_ready" if has_rec else mp_reason
                        self._cancel_speculative_handles(reason=full_reason, cag_live=cag_live)
                        _lock_driver_pose()
                        raise _InFlightPreempt(
                            types.SimpleNamespace(action="early_stop", reason=full_reason),
                            steps_taken=steps_taken,
                            is_cag_mid_preempt=True,
                            mid_preempt_reason=full_reason,
                        )
                # CAG guard (Early Live-S2) + CAG Track 8B (Pre-Arrival In-Motion S1 + Visual Watchdog)
                # + Unified CAG -> In-Motion Switch Bridge (gated on CAG_UNIFIED_INMOTION_BRIDGE!)
                if cag_live is not None and not _is_session_over(self._session):
                    early_s2_on = (not has_grip_arg) and (not pending_unexpected_drop) and self._is_early_live_s2_enabled()
                    pre_s1_on = (not has_grip_arg) and (not pending_unexpected_drop) and self._is_inmotion_pre_s1_enabled(cag_live)
                    visual_preempt_on = self._is_inmotion_visual_preempt_enabled(cag_live)
                    bridge_on = bool(
                        getattr(getattr(cag_live, "config", None), "unified_inmotion_bridge", False)
                        and (can_switch_fn is None or can_switch_fn())
                    )
                    if early_s2_on or pre_s1_on or visual_preempt_on or bridge_on:
                        has_v_tgt = False
                        cur_tcp_w7 = None
                        has_v_tcp = False
                        try:
                            has_v_tgt = target_xyz is not None and all(math.isfinite(v) for v in target_xyz)
                            cur_tcp_w7 = self._read_tcp_xyz(arm=eff_arm) if has_v_tgt else None
                            has_v_tcp = cur_tcp_w7 is not None and all(math.isfinite(v) for v in cur_tcp_w7)
                        except Exception:
                            has_v_tgt = False
                            cur_tcp_w7 = None
                            has_v_tcp = False
                        if (early_s2_on or pre_s1_on or visual_preempt_on) and has_v_tgt and has_v_tcp:
                            obs_now_w7 = 0.0
                            elapsed_w7 = 0.0
                            rem_d_w7 = math.inf
                            moved_w7 = 0.0
                            eta_w7: Optional[float] = None
                            try:
                                obs_now_w7 = time.monotonic()
                                elapsed_w7 = max(0.0, obs_now_w7 - m_t0)
                                rem_d_w7 = math.dist(cur_tcp_w7, target_xyz)  # type: ignore[arg-type]
                                moved_w7 = (
                                    math.dist(start_tcp, cur_tcp_w7)  # type: ignore[arg-type]
                                    if (start_tcp is not None and all(math.isfinite(v) for v in start_tcp))
                                    else 0.0
                                )
                                est_fn = getattr(cag_live, "estimate_motion_eta_rem_s", None)
                                if callable(est_fn):
                                    raw_eta_w7 = est_fn(rem_d_w7, elapsed_w7, moved_w7)
                                    if (
                                        not isinstance(raw_eta_w7, bool)
                                        and isinstance(raw_eta_w7, (int, float))
                                        and math.isfinite(float(raw_eta_w7))
                                    ):
                                        eta_w7 = float(raw_eta_w7)
                            except Exception:
                                eta_w7 = None
                            if early_s2_on and eta_w7 is not None and rem_d_w7 <= 0.055 and (elapsed_w7 >= 0.30 or moved_w7 >= 0.01):
                                if 0.0 <= eta_w7 <= 0.8:
                                    try:
                                        self._maybe_prelaunch_early_s2(
                                            cag_live,
                                            eta_rem_s=eta_w7,
                                            obs_now=obs_now_w7,
                                            arm=eff_arm,
                                            tcp=cur_tcp_w7,
                                            call_idx=call_idx,
                                        )
                                    except Exception:
                                        self._cancel_early_s2(reason="early_s2_error")
                            if pre_s1_on and eta_w7 is not None and (elapsed_w7 >= 0.30 or moved_w7 >= 0.01):
                                pre_s1_lead = self._get_inmotion_pre_s1_lead_s(cag_live)
                                pre_s1_max_rem_d = self._get_inmotion_pre_s1_max_rem_d(cag_live, lead_s=pre_s1_lead)
                                if rem_d_w7 <= pre_s1_max_rem_d and 0.0 <= eta_w7 <= pre_s1_lead:
                                    try:
                                        self._maybe_launch_pre_arrival_s1(
                                            cag_live,
                                            expected_target_xyz=target_xyz,
                                            eta_rem_s=eta_w7,
                                            obs_now=obs_now_w7,
                                            arm=eff_arm,
                                            call_idx=call_idx,
                                        )
                                    except Exception:
                                        self._cancel_pre_arrival_s1(cag_live, reason="pre_s1_error")
                            # CAG Track 8B (A2): Throttled Mid-Motion Visual Watchdog submission for long motions ONLY!
                            # guard: Persist `(motion_seq, last_ts)` on `self` across macro-chunks of the same logical motion!
                            # guard: Strictly require authoritative `active_mseq == snap.motion_seq`!
                            if (
                                visual_preempt_on
                                and eta_w7 is not None
                                and elapsed_w7 >= 0.5
                                and eta_w7 >= 0.6
                                and (elapsed_w7 + eta_w7) >= 1.5
                            ):
                                active_mseq_v = int(self._cag_active_motion_seq or 0)
                                prev_v_ts = (
                                    self._visual_check_last_ts
                                    if (active_mseq_v > 0 and self._visual_check_last_mseq == active_mseq_v)
                                    else 0.0
                                )
                                if active_mseq_v > 0 and (obs_now_w7 - prev_v_ts) >= self._inmotion_visual_period_s:
                                    sub_v_fn = getattr(cag_live, "submit_inmotion_visual_check", None)
                                    if callable(sub_v_fn):
                                        try:
                                            snap_v = cag_live.scheduler.latest_snapshot()
                                            prim_v = getattr(snap_v, "primary_rgb", None) if snap_v is not None else None
                                            snap_mseq_v = int(getattr(snap_v, "motion_seq", 0) or 0) if snap_v is not None else 0
                                            if prim_v is not None and snap_mseq_v == active_mseq_v:
                                                self._visual_check_last_mseq = active_mseq_v
                                                self._visual_check_last_ts = obs_now_w7
                                                wrist_v = (
                                                    getattr(snap_v, "left_wrist_rgb", None)
                                                    if eff_arm == "left"
                                                    else getattr(snap_v, "wrist_rgb", None)
                                                )
                                                if wrist_v is None:
                                                    wrist_v = getattr(snap_v, "wrist_rgb", None)
                                                task_hint_v = str(
                                                    getattr(snap_v, "active_summary", "")
                                                    or getattr(snap_v, "task_description", "")
                                                    or ""
                                                )
                                                mid_mp_active = bool(
                                                    getattr(getattr(cag_live, "config", None), "mid_preempt_enabled", False)
                                                )
                                                proprio_v = bool(
                                                    mid_mp_active
                                                    and (
                                                        pending_unexpected_drop
                                                        or (
                                                            steps_since_progress >= 15
                                                            and (obs_now_w7 - last_progress_ts) >= self._mid_preempt_stall_min_s
                                                            and rem_d_w7 >= 0.02
                                                        )
                                                    )
                                                )
                                                arm_st_v = {
                                                    "arm": eff_arm,
                                                    "tcp_xyz": cur_tcp_w7,
                                                    "target_xyz": target_xyz,
                                                    "rem_dist_m": round(rem_d_w7, 4),
                                                    "elapsed_s": round(elapsed_w7, 3),
                                                    "holding": getattr(snap_v, "holding", None),
                                                    "arms_holding": (
                                                        dict(snap_v.arms_holding)
                                                        if getattr(snap_v, "arms_holding", None)
                                                        else None
                                                    ),
                                                }
                                                sub_v_fn(
                                                    prim_v,
                                                    task_hint=task_hint_v,
                                                    arm_state=arm_st_v,
                                                    motion_seq=active_mseq_v,
                                                    wrist_rgb_b64=wrist_v,
                                                    proprio_confirm=proprio_v,
                                                )
                                        except Exception:
                                            pass
                        if bridge_on and has_v_tgt:
                            sw_validated = None
                            try:
                                insp_fn = getattr(cag_live, "inspect_in_motion_switch", None)
                                if callable(insp_fn):
                                    sw = insp_fn(
                                        active_target=target_xyz,
                                        active_angles=active_angles,
                                        arm=eff_arm,
                                        current_tcp=cur_tcp_w7,
                                        between_call=False,
                                        ik_check_fn=self._ik_check_fn,
                                    )
                                    sw_validated = self._validate_unified_cag_switch(
                                        sw,
                                        arm=eff_arm,
                                        switches_done=(0 if (can_switch_fn is None or can_switch_fn()) else self._max_switches),
                                        pre_holding=pre_holding,
                                        pre_arms_holding=pre_arms_holding,
                                        cur_angles=active_angles,
                                    )
                            except Exception:
                                sw_validated = None
                            if sw_validated is not None:
                                v_pt, v_ang, v_ts = sw_validated
                                self._cancel_speculative_handles(reason="in_motion_switch", cag_live=cag_live)
                                _lock_driver_pose()
                                raise _InFlightPreempt(
                                    types.SimpleNamespace(
                                        action="switch",
                                        arm=eff_arm,
                                        target_xyz=v_pt,
                                        angles=v_ang,
                                        obs_ts=v_ts,
                                    ),
                                    steps_taken=steps_taken,
                                )
            if streamer is not None and hasattr(streamer, "poll_preemption"):
                preempt = streamer.poll_preemption(clear=True)
                p_act = str(getattr(preempt, "action", "continue_active")) if preempt is not None else "continue_active"
                if preempt is not None and p_act in ("early_stop", "slow_thinking", "switch"):
                    # P1 #3: Never interrupt a valid move for a rejected switch (budget exhausted or IK unreachable)!
                    if p_act == "switch":
                        if can_switch_fn is not None and not can_switch_fn():
                            return snap
                        new_pt, new_ang, _new_ts = self._extract_switch_pose(preempt)
                        if new_pt is None or not self._validate_switch_ik(new_pt, new_ang, eff_arm):
                            return snap
                    _lock_driver_pose()
                    raise _InFlightPreempt(preempt, steps_taken=steps_taken)
            return snap

        driver.transmit = _wrapped_transmit
        try:
            yield
        finally:
            driver.transmit = orig_transmit
            if drop_latch_out is not None and pending_unexpected_drop:
                drop_latch_out[0] = True

    def _extract_op_arm(self, op: str, args: tuple, kwargs: Mapping[str, Any]) -> Optional[str]:
        if not self._is_dual:
            return None
        kw_arm = kwargs.get("arm")
        if isinstance(kw_arm, str) and kw_arm.strip().lower() in ("left", "right"):
            return kw_arm.strip().lower()
        if args and isinstance(args[0], str) and args[0].strip().lower() in ("left", "right"):
            return args[0].strip().lower()
        return None

    def _build_op_summary(
        self,
        op: str,
        args: tuple,
        kwargs: Mapping[str, Any],
        arm: Optional[str],
        target_xyz: Optional[Tuple[float, float, float]] = None,
    ) -> str:
        if op == "goto" and target_xyz is not None:
            tx, ty, tz = target_xyz
            parts = ([str(arm)] if arm else []) + [f"[{tx:.3f}, {ty:.3f}, {tz:.3f}]"]
            if all(kwargs.get(k) is not None for k in ("pitch", "yaw", "roll")):
                try:
                    parts.append(
                        f"pyr=({float(kwargs['pitch']):.0f},{float(kwargs['yaw']):.0f},{float(kwargs['roll']):.0f})"
                    )
                except (TypeError, ValueError):
                    pass
            if kwargs.get("grip") is not None:
                parts.append(f"grip={kwargs['grip']!r}")
            return f"goto({', '.join(parts)})"
        if op == "gripper":
            opening = kwargs.get("opening", kwargs.get("open"))
            if opening is None:
                if self._is_dual and len(args) >= 2:
                    opening = args[1]
                elif not self._is_dual and len(args) >= 1:
                    opening = args[0]
            return f"gripper({arm}, {opening!r})" if arm else f"gripper({opening!r})"
        return f"{op}({arm})" if arm else f"{op}()"

    def _make_early_stop_grip(self, arm: Optional[str], args: tuple, kwargs: Mapping[str, Any]) -> Any:
        """Build a genuine `Grip`-compatible result on early stop so REPL code never hits `AttributeError`."""
        st = self._read_state_obj()
        opening = 1.0
        width_m = 0.08
        holding: Optional[bool] = False
        goal = 1.0
        steps_left = None
        if st is not None:
            steps_left = getattr(st, "steps_left", None)
            arms = getattr(st, "arms", None) if not isinstance(st, Mapping) else st.get("arms")
            if isinstance(arms, Mapping) and arms:
                arm_key = str(arm or "right").strip().lower()
                ast_obj = arms.get(arm_key)
                if ast_obj is not None:
                    opening = float(getattr(ast_obj, "gripper", 1.0) or 0.0)
                    goal = float(getattr(ast_obj, "goal", opening) or 0.0)
                    holding = getattr(ast_obj, "holding", False)
                    raw_w = getattr(ast_obj, "width_m", None)
                    width_m = float(raw_w) if raw_w is not None else round(max(0.0, min(1.0, opening)) * 0.08, 4)
            else:
                opening = float(getattr(st, "gripper", 1.0) or 0.0)
                width_m = float(getattr(st, "width_m", 0.08) or 0.0)
                goal = float(getattr(st, "goal", opening) or 0.0)
                holding = getattr(st, "holding", False)
        if self._is_dual:
            try:
                from hexashell.robot.results import Grip as DualGrip  # type: ignore[import]

                return DualGrip(
                    arm=str(arm or "right"),
                    opening=opening,
                    width_m=width_m,
                    holding=holding,
                    steps=0,
                    goal=goal,
                    steps_left=steps_left,
                    notes=["early_stopped by in-flight visual arbitration"],
                    halt="Blocked",
                    refused=True,
                )
            except Exception:
                pass
        else:
            try:
                from hexashell.benches.results import Grip as SingleGrip  # type: ignore[import]

                return SingleGrip(
                    opening=opening,
                    width_m=width_m,
                    holding=holding,
                    goal=goal,
                    steps=0,
                    steps_left=steps_left,
                    notes=["early_stopped by in-flight visual arbitration"],
                )
            except Exception:
                pass
        return types.SimpleNamespace(
            arm=str(arm or "right"),
            opening=opening,
            width_m=width_m,
            holding=holding,
            goal=goal,
            steps=0,
            steps_left=steps_left,
            notes=["early_stopped by in-flight visual arbitration"],
            halt="Blocked",
            refused=True,
            ok=False,
            reached=False,
            blocked=True,
            early_stopped=True,
        )

    def _make_early_stop_move(
        self,
        arm: Optional[str],
        tcp: Tuple[float, float, float],
        cur_angles: Optional[Tuple[float, float, float]],
        target_xyz: Tuple[float, float, float],
        *,
        steps: int = 0,
        allow_dry_run: bool = False,
    ) -> Any:
        """Build a genuine upstream `Move` with `reached=False, blocked=True, ok=False` so caller REPL
        code never mistakes an early-stopped move for a completed motion."""
        ang = cur_angles if cur_angles is not None else (0.0, 0.0, 0.0)
        err_mm = round(math.dist(tcp, target_xyz) * 1000.0, 1)
        if self._is_dual:
            try:
                from hexashell.robot.results import Move as DualMove  # type: ignore[import]

                return DualMove(
                    arm=str(arm or "right"),
                    reached=False,
                    at=tcp,
                    angles=ang,
                    target=target_xyz,
                    target_angles=ang,
                    err_mm=err_mm,
                    err_deg=0.0,
                    steps=int(steps),
                    path="direct",
                    moved=(steps > 0),
                    blocked=True,
                    dropped=False,
                    skipped=max(1, int(steps == 0)),
                    notes=["early_stopped by in-flight visual arbitration"],
                )
            except Exception:
                pass
        else:
            try:
                from hexashell.benches.results import Move as SingleMove  # type: ignore[import]

                return SingleMove(
                    reached=False,
                    moved=(steps > 0),
                    target=target_xyz,
                    target_angles=ang,
                    at=tcp,
                    angles=ang,
                    err_mm=err_mm,
                    err_deg=0.0,
                    steps=int(steps),
                    blocked=True,
                    dry_run=False,
                    notes=["early_stopped by in-flight visual arbitration"],
                )
            except Exception:
                pass
        return types.SimpleNamespace(
            ok=False,
            reached=False,
            moved=(steps > 0),
            blocked=True,
            dropped=False,
            at=tcp,
            angles=ang,
            target=target_xyz,
            steps=int(steps),
            early_stopped=True,
            notes=["early_stopped by in-flight visual arbitration"],
        )

    def _parse_goto_target(
        self,
        args: tuple,
        kwargs: Mapping[str, Any],
    ) -> Optional[Tuple[Optional[str], Tuple[float, float, float]]]:
        """Extract `(arm, target_xyz)` if `goto` targets a plain 3D point; return None for relative/multi-point/Thing."""
        if kwargs.get("by") is not None:
            return None
        arm: Optional[str] = None
        xyz_raw: Any = None
        if self._is_dual:
            if len(args) >= 2 and isinstance(args[0], str):
                if args[0] == "both":
                    return None
                arm = args[0].strip().lower()
                xyz_raw = args[1]
            elif len(args) == 1 and isinstance(args[0], str):
                arm = args[0].strip().lower()
                xyz_raw = kwargs.get("xyz")
            elif isinstance(kwargs.get("arm"), str):
                if kwargs["arm"] == "both":
                    return None
                arm = kwargs["arm"].strip().lower()
                xyz_raw = args[0] if len(args) >= 1 else kwargs.get("xyz")
            else:
                return None
        else:
            if len(args) >= 1:
                xyz_raw = args[0]
            else:
                xyz_raw = kwargs.get("xyz")
        if hasattr(xyz_raw, "tolist") and getattr(xyz_raw, "ndim", None) == 1 and getattr(xyz_raw, "size", None) == 3:
            xyz_raw = xyz_raw.tolist()
        if (
            isinstance(xyz_raw, (list, tuple))
            and len(xyz_raw) == 3
            and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in xyz_raw)
        ):
            pt = (float(xyz_raw[0]), float(xyz_raw[1]), float(xyz_raw[2]))
            if all(math.isfinite(v) for v in pt):
                return (arm, pt)
        return None

    @staticmethod
    def _coerce_finite_xyz3(raw: Any) -> Optional[Tuple[float, float, float]]:
        if hasattr(raw, "tolist") and getattr(raw, "ndim", None) == 1 and getattr(raw, "size", None) == 3:
            raw = raw.tolist()
        if (
            isinstance(raw, (list, tuple))
            and len(raw) == 3
            and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in raw)
        ):
            pt = (float(raw[0]), float(raw[1]), float(raw[2]))
            if all(math.isfinite(v) for v in pt):
                return pt
        return None

    def _parse_goto_relative_by(
        self,
        args: tuple,
        kwargs: Mapping[str, Any],
    ) -> Optional[Tuple[Optional[str], Optional[Tuple[float, float, float]], Tuple[float, float, float]]]:
        """CAG: Extract `(arm, base_xyz_or_none, delta_xyz)` for `goto(..., by=(dx, dy, dz))`.
        Matches BOTH `hexashell/robot/proxy.py` (`args=(arm, None)` or `(arm, base_xyz)`) and direct calls
        (`args=(arm,)` / `args=` / `args=(None,)`). Strictly fail-closed on `arm='both'`, duplicate arm/xyz
        collisions, non-3D/Thing base targets, booleans, or non-finite values."""
        delta = self._coerce_finite_xyz3(kwargs.get("by"))
        if delta is None:
            return None
        arm: Optional[str] = None
        base_raw: Any = None
        if self._is_dual:
            if len(args) == 2 and isinstance(args[0], str) and ("arm" not in kwargs) and ("xyz" not in kwargs):
                arm = args[0].strip().lower()
                base_raw = args[1]
            elif len(args) == 1 and isinstance(args[0], str) and ("arm" not in kwargs):
                arm = args[0].strip().lower()
                base_raw = kwargs.get("xyz")
            elif len(args) == 0 and isinstance(kwargs.get("arm"), str):
                arm = kwargs["arm"].strip().lower()
                base_raw = kwargs.get("xyz")
            else:
                return None
            if arm not in ("left", "right"):
                return None
        else:
            if "arm" in kwargs:
                return None
            if len(args) == 0:
                base_raw = kwargs.get("xyz")
            elif len(args) == 1 and ("xyz" not in kwargs):
                base_raw = args[0]
            else:
                return None
        base_xyz: Optional[Tuple[float, float, float]] = None
        if base_raw is not None:
            base_xyz = self._coerce_finite_xyz3(base_raw)
            if base_xyz is None:
                return None
        return (arm, base_xyz, delta)

    def _confirm_preempt_safe(self, streamer: Any, decision: Any) -> None:
        if streamer is not None and decision is not None and hasattr(streamer, "confirm_preemption"):
            try:
                streamer.confirm_preemption(decision)
            except Exception:
                pass

    def _update_active_motion_safe(
        self,
        streamer: Any,
        target_xyz: Tuple[float, float, float],
        angles: Optional[Tuple[float, float, float]],
        *,
        active_obs_ts: float,
        active_summary: str,
        arm: Optional[str],
    ) -> None:
        if streamer is not None and hasattr(streamer, "update_active_motion"):
            try:
                streamer.update_active_motion(
                    target_xyz,
                    angles,
                    active_obs_ts=active_obs_ts,
                    active_summary=active_summary,
                    arm=arm,
                )
            except Exception:
                pass

    def _stop_motion_safe(self, streamer: Any, *, keep_fresh: bool, drain_inflight: bool) -> None:
        try:
            streamer.stop_motion(keep_fresh=keep_fresh, drain_inflight=drain_inflight)
        except TypeError:
            streamer.stop_motion(keep_fresh=keep_fresh)

    def _start_motion_safe(
        self,
        streamer: Any,
        active_obs_ts: float,
        target_xyz: Tuple[float, float, float],
        *,
        active_angles: Optional[Tuple[float, float, float]],
        arm: Optional[str],
        active_summary: str,
    ) -> None:
        try:
            streamer.start_motion(
                active_obs_ts,
                target_xyz,
                active_angles=active_angles,
                arm=arm,
                active_summary=active_summary,
            )
        except TypeError:
            streamer.start_motion(active_obs_ts, target_xyz, active_angles=active_angles, arm=arm)

    def _advance_cell_motion_idx(self, streamer: Any) -> int:
        cur_tseq = int(getattr(streamer, "_current_turn_seq", 0))
        if cur_tseq != self._cell_turn_seq:
            self._cell_turn_seq = cur_tseq
            self._cell_motion_idx = 0
        idx = self._cell_motion_idx
        self._cell_motion_idx += 1
        return idx

    def _eval_in_motion_safe(
        self,
        streamer: Any,
        target_xyz: Tuple[float, float, float],
        cur_angles: Optional[Tuple[float, float, float]],
        *,
        active_obs_ts: float,
        arm: Optional[str],
        between_call: bool,
        active_summary: str = "",
    ) -> Any:
        try:
            return streamer.evaluate_in_motion(
                target_xyz,
                cur_angles,
                active_obs_ts=active_obs_ts,
                overlay_fn=self._in_motion_overlay_fn,
                ik_check_fn=self._ik_check_fn,
                arm=arm,
                active_summary=active_summary,
                between_call=between_call,
            )
        except TypeError:
            try:
                return streamer.evaluate_in_motion(
                    target_xyz,
                    cur_angles,
                    active_obs_ts=active_obs_ts,
                    overlay_fn=self._in_motion_overlay_fn,
                    ik_check_fn=self._ik_check_fn,
                    arm=arm,
                    between_call=between_call,
                )
            except TypeError:
                return streamer.evaluate_in_motion(
                    target_xyz,
                    cur_angles,
                    active_obs_ts=active_obs_ts,
                    overlay_fn=self._in_motion_overlay_fn,
                    ik_check_fn=self._ik_check_fn,
                    arm=arm,
                )

    def _validate_switch_ik(
        self,
        new_xyz: Tuple[float, float, float],
        new_angles: Optional[Tuple[float, float, float]],
        arm: Optional[str],
    ) -> bool:
        if self._ik_check_fn is None:
            return True
        try:
            try:
                res = self._ik_check_fn(new_xyz, new_angles, arm=arm)
            except TypeError:
                res = self._ik_check_fn(new_xyz, new_angles)
            if isinstance(res, Mapping) and res.get("ok") is False:
                return False
        except Exception:
            pass
        return True

    def _extract_switch_pose(
        self,
        decision: Any,
    ) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]], float]:
        cand = getattr(decision, "candidate", None)
        new_xyz = getattr(decision, "target_xyz", None)
        if new_xyz is None and cand is not None:
            c_targets = getattr(cand, "targets_xyz", None)
            if c_targets and len(c_targets) >= 1:
                new_xyz = c_targets[0]
        pt: Optional[Tuple[float, float, float]] = None
        if new_xyz is not None and len(new_xyz) >= 3:
            pt = (float(new_xyz[0]), float(new_xyz[1]), float(new_xyz[2]))
        c_ang = getattr(decision, "angles", None)
        if c_ang is None and cand is not None:
            c_ang = getattr(cand, "angles_deg", None)
        ang: Optional[Tuple[float, float, float]] = None
        if c_ang is not None and len(c_ang) >= 3:
            ang = (float(c_ang[0]), float(c_ang[1]), float(c_ang[2]))
        cand_ts = float(getattr(cand, "obs_ts", 0.0) or getattr(decision, "obs_ts", 0.0) or time.monotonic())
        return pt, ang, cand_ts

    def _run_tool_with_async_overlap(
        self, name: str, args: tuple, kwargs: dict, streamer: Any, prep: Any = None, cag: Any = None
    ) -> Any:
        """Execute a non-chunked physical motion tool (`gripper`/`home`/`both`/unparsed `goto`) with async + contingency + CAG overlap."""
        op = str(name or "").strip().lower()
        self._cancel_speculative_handles(reason=f"subsequent_op:{op}", cag_live=cag)
        arm = self._extract_op_arm(op, args, kwargs)
        call_idx = self._advance_cell_motion_idx(cag if (cag is not None and getattr(getattr(cag, 'config', None), 'unified_inmotion_bridge', False)) else (streamer if streamer is not None else (prep if prep is not None else cag)))
        tcp = self._read_tcp_xyz(arm=arm)
        anchor = tcp if tcp is not None else (0.0, 0.0, 0.0)
        summary = self._build_op_summary(op, args, kwargs, arm, anchor if op == "goto" else None)
        m_t0 = time.monotonic()
        m_seq = m_cell_idx = m_turn_seq = 0
        m_source = ""
        m_hard_epoch: Optional[int] = None
        pre_h: Optional[bool] = None
        pre_ah: Optional[Dict[str, Optional[bool]]] = None
        rel_arms = self._released_arms_for_op(op, args, kwargs, arm)
        if cag is not None:
            cur_cag_tseq = int(getattr(cag, "_current_turn_seq", 0))
            if self._cag_cell_aborted_turn_seq != cur_cag_tseq:
                self._cag_cell_aborted_turn_seq = -1
                self._cag_cell_abort_reason = ""
            m_hard_epoch = cag.scheduler.latest_snapshot().hard_epoch
            m_seq, m_cell_idx, m_turn_seq, m_source = cag.next_motion_seq()
            self._cag_motion_start_ts = m_t0
            self._cag_active_motion_seq = m_seq
            pre_h, pre_ah, _ = self._read_holding_and_arms(arm=arm)
        obs_ts, slot = self._sample_live_slot(
            streamer,
            arm=arm,
            motion_seq=(m_seq if cag is not None else None),
            active_summary=(summary if cag is not None else None),
            is_in_motion=(True if cag is not None else None),
        )
        if streamer is not None and call_idx >= 1:
            decision = self._eval_in_motion_safe(
                streamer,
                anchor,
                None,
                active_obs_ts=obs_ts,
                arm=arm,
                between_call=True,
                active_summary=summary,
            )
            act = str(getattr(decision, "action", "continue_active") or "continue_active")
            if act in ("early_stop", "slow_thinking"):
                self._cancel_speculative_handles(reason=act, cag_live=cag)
                self._stop_motion_safe(streamer, keep_fresh=False, drain_inflight=False)
                if prep is not None:
                    self._partial_move_turn_seq = -1
                    prep.record_motion_outcome(success=False, early_stopped=True)
                    prep.invalidate_wave()
                if op == "gripper":
                    return self._make_early_stop_grip(arm, args, kwargs)
                return self._make_early_stop_move(arm, anchor, None, anchor, steps=0)

        if prep is not None:
            self._start_contingency_wave(
                prep,
                slot,
                op_name=op,
                has_grip_arg=(op == "gripper" or kwargs.get("grip") is not None),
                cell_motion_count=call_idx + 1,
                action_summary=summary,
            )
        if streamer is not None:
            self._start_motion_safe(streamer, obs_ts, anchor, active_angles=None, arm=arm, active_summary=summary)
        early_stopped = False
        exc_raised = False
        res = None
        try:
            res = self._session.dispatch(name, args, kwargs)
            if streamer is not None:
                self._publish_live_obs(streamer, arm=arm)
                if hasattr(streamer, "poll_preemption"):
                    post_p = streamer.poll_preemption(clear=True)
                    if post_p is not None and str(getattr(post_p, "action", "")) in ("early_stop", "slow_thinking"):
                        self._confirm_preempt_safe(streamer, post_p)
                        early_stopped = True
                if not early_stopped and hasattr(streamer, "reset_early_stop_streak"):
                    streamer.reset_early_stop_streak()
            return res
        except BaseException:
            exc_raised = True
            raise
        finally:
            self._finalize_cag_motion(
                cag,
                op=op,
                arm=arm,
                m_seq=m_seq,
                m_cell_idx=m_cell_idx,
                m_turn_seq=m_turn_seq,
                m_source=m_source,
                t_start=m_t0,
                res=res,
                early_stopped=early_stopped,
                exc_raised=exc_raised,
                pre_holding=pre_h,
                pre_arms_holding=pre_ah,
                released_arms=rel_arms,
                origin_hard_epoch=m_hard_epoch,
            )
            self._finalize_contingency_motion(prep, res, early_stopped=early_stopped, exc_raised=exc_raised)
            if streamer is not None:
                keep = (not early_stopped) and (not exc_raised)
                self._stop_motion_safe(streamer, keep_fresh=keep, drain_inflight=keep)

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        op = str(name or "").strip().lower()
        if bool(kwargs.get("dry_run", False)):
            return self._session.dispatch(name, args, kwargs)

        streamer = self._streamer_getter()
        prep = self._get_contingency()
        cag = self._get_cag()
        if streamer is None and prep is None and cag is None:
            return self._session.dispatch(name, args, kwargs)

        # Wave-v3.3/v3.4 :
        # 1. Post-motion plain `robot.look` inside a motion cell (no crop/zoom/marks/masks/grid; returns NO 3D coords,
        #    only refreshes RGB images that S1 Decision2 already sees!) preserves warm S2/contingency waves & publishes fresh RGB.
        # 2. Passive read-only queries (`state`/`image`/`task`/`camera`) preserve warm waves.
        # 3. Pure perception `look`, annotated/cropped `look(...)`, coordinate discovery ops (`find`/`measure`/
        #    `look_crop`/`to_world`/`to_pixel`/`things`), `wait`, and failed `look` ALWAYS reset `_cell_motion_idx` & hard-flush!
        if op not in _MOTION_OPS:
            if (
                op == "look"
                and (kwargs.get("grid") is False or kwargs.get("grid") is None)
                and all(
                    kwargs.get(k) is None or kwargs.get(k) is False
                    for k in ("crop", "zoom", "marks", "masks", "note")
                )
            ):
                owner = (
                    cag
                    if (cag is not None and getattr(getattr(cag, "config", None), "unified_inmotion_bridge", False))
                    else (streamer if streamer is not None else (prep if prep is not None else cag))
                )
                cur_tseq = int(getattr(owner, "_current_turn_seq", 0))
                prep_tseq = int(getattr(prep, "_current_turn_seq", cur_tseq)) if prep is not None else cur_tseq
                has_pm_fn = getattr(prep, "has_partial_move_wave", None) if prep is not None else None
                partial_active = (
                    (self._partial_move_turn_seq == prep_tseq and prep_tseq >= 0)
                    or bool(callable(has_pm_fn) and has_pm_fn(prep_tseq))
                )
                # spec guard: Never preserve a partial-move wave across ANY post-motion `look`!
                if (not partial_active) and self._cell_turn_seq == cur_tseq and self._cell_motion_idx > 0:
                    # CAG Track 7.5B: `hexashell/robot/proxy.py:look` ALWAYS passes all 7 kwargs
                    # (`grid`, `marks`, `masks`, `crop`, `zoom`, `tile`, `note`). Preserve Early Live-S2 ONLY
                    # for plain `look` / `look('cam', tile=<bool>)` with strictly default/inactive values
                    # for all other keys (`grid` must be False/None, `marks/masks/crop/zoom/note` must be None)!
                    _allowed_look_keys = frozenset({"tile", "grid", "marks", "masks", "crop", "zoom", "note"})
                    _tile_val = kwargs.get("tile", False)
                    _grid_val = kwargs.get("grid", False)
                    is_plain_look_early_s2 = (
                        set(kwargs.keys()) <= _allowed_look_keys
                        and type(_tile_val) is bool
                        and (_grid_val is False or _grid_val is None)
                        and all(kwargs.get(k) is None for k in ("marks", "masks", "crop", "zoom", "note"))
                        and (len(args) <= 1)
                        and ((not args) or isinstance(args[0], str))
                    )
                    if not is_plain_look_early_s2:
                        self._cancel_speculative_handles(reason="non_plain_look", cag_live=cag)
                    try:
                        res_look = self._session.dispatch(name, args, kwargs)
                    except BaseException:
                        self._cancel_speculative_handles(reason="look_exception", cag_live=cag)
                        self._cell_motion_idx = 0
                        self._partial_move_turn_seq = -1
                        if streamer is not None:
                            self._stop_motion_safe(streamer, keep_fresh=False, drain_inflight=False)
                        if prep is not None:
                            prep.invalidate_wave()
                        if cag is not None:
                            cag.on_motion_exception("look_exception")
                        raise
                    if streamer is not None or cag is not None:
                        self._publish_live_obs(streamer, arm=None)
                    return res_look
            if op not in _PASSIVE_READONLY_OPS:
                self._cancel_speculative_handles(reason=f"in_cell_op:{op}", cag_live=cag)
                self._cell_motion_idx = 0
                self._partial_move_turn_seq = -1
                # guard: NEVER clear same-cell abort latch on intervening non-motion ops in the SAME committed turn!
                cur_cag_tseq = int(getattr(cag, "_current_turn_seq", -2)) if cag is not None else -2
                if self._cag_cell_aborted_turn_seq != cur_cag_tseq:
                    self._cag_cell_aborted_turn_seq = -1
                    self._cag_cell_abort_reason = ""
                if streamer is not None:
                    self._stop_motion_safe(streamer, keep_fresh=False, drain_inflight=False)
                if prep is not None:
                    prep.invalidate_wave()
                if cag is not None:
                    cag.on_non_motion_op(op)
            try:
                res_non_motion = self._session.dispatch(name, args, kwargs)
            except BaseException:
                self._cancel_speculative_handles(reason="passive_op_exc", cag_live=cag)
                if cag is not None:
                    cag.on_motion_exception("passive_op_exc")
                raise
            if op in _PERCEPTION_OPS and op not in _PASSIVE_READONLY_OPS:
                cur_tseq_p = int(getattr(cag, "_current_turn_seq", 0) or 0) if cag is not None else 0
                snap_p = self._progress_ledger.record_perception(turn=cur_tseq_p, op=op)
                self._push_progress_ledger(cag, snap_p)
            return res_non_motion

        # Hyper-Fluid Mid-Motion Fail-Fast Abort (`CAG_MID_PREEMPT=1`, guard):
        # Strictly bound to committed `turn_seq` (no `_cell_motion_idx > 0` bypass, survives intervening non-motion ops)!
        if (
            cag is not None
            and (
                getattr(getattr(cag, "config", None), "mid_preempt_enabled", False)
                or (
                    self._is_inmotion_visual_preempt_enabled(cag)
                    and str(self._cag_cell_abort_reason or "").startswith("visual_anomaly:")
                )
            )
            and self._cag_cell_aborted_turn_seq > 0
            and self._cag_cell_aborted_turn_seq == int(getattr(cag, "_current_turn_seq", -2))
        ):
            self._cancel_speculative_handles(reason="mid_preempt_tail_skip", cag_live=cag)
            if hasattr(cag, "record_mid_preempt_tail_skip"):
                cag.record_mid_preempt_tail_skip()
            ab_arm = self._extract_op_arm(op, args, kwargs)
            if op == "gripper":
                return self._make_early_stop_grip(ab_arm, args, kwargs)
            ab_tcp = self._read_tcp_xyz(arm=ab_arm) or (0.0, 0.0, 0.0)
            return self._make_early_stop_move(ab_arm, ab_tcp, None, ab_tcp, steps=0)

        if op != "goto":
            return self._run_tool_with_async_overlap(name, args, kwargs, streamer, prep=prep, cag=cag)

        is_relative_by = False
        parsed = self._parse_goto_target(args, kwargs)
        if parsed is not None:
            arm, target_xyz = parsed
            tcp = self._read_tcp_xyz(arm=arm)
            if tcp is None or not all(math.isfinite(v) for v in tcp):
                return self._run_tool_with_async_overlap(name, args, kwargs, streamer, prep=prep, cag=cag)
        else:
            parsed_by = self._parse_goto_relative_by(args, kwargs)
            if parsed_by is None:
                return self._run_tool_with_async_overlap(name, args, kwargs, streamer, prep=prep, cag=cag)
            arm, base_xyz, delta_xyz = parsed_by
            tcp = self._read_tcp_xyz(arm=arm)
            if tcp is None or not all(math.isfinite(v) for v in tcp):
                return self._run_tool_with_async_overlap(name, args, kwargs, streamer, prep=prep, cag=cag)
            origin_xyz = base_xyz if base_xyz is not None else tcp
            target_xyz = (origin_xyz[0] + delta_xyz[0], origin_xyz[1] + delta_xyz[1], origin_xyz[2] + delta_xyz[2])
            if not all(math.isfinite(v) for v in target_xyz):
                return self._run_tool_with_async_overlap(name, args, kwargs, streamer, prep=prep, cag=cag)
            is_relative_by = True

        call_idx = self._advance_cell_motion_idx(cag if (cag is not None and getattr(getattr(cag, 'config', None), 'unified_inmotion_bridge', False)) else (streamer if streamer is not None else (prep if prep is not None else cag)))
        is_between_call = call_idx >= 1
        if is_between_call:
            self._cancel_speculative_handles(reason="subsequent_goto", cag_live=cag)
        switches_done = 0
        dist = math.dist(tcp, target_xyz)
        dz = target_xyz[2] - tcp[2]

        if is_relative_by or self._chunk_m <= 0.0 or self._max_chunks <= 1 or dist <= self._chunk_m:
            # Wave-v3.3/v3.4/v3.6: Atomic goto (ZERO extra settle-step tax when chunking disabled or dist <= chunk_m!)
            # + zero-tax between-call switch/stop + fixed-freq in-flight S1 monitoring + S2-Serves-S1 contingency wave!
            cur_angles: Optional[Tuple[float, float, float]] = None
            if all(kwargs.get(k) is not None for k in ("pitch", "yaw", "roll")):
                try:
                    cur_angles = (float(kwargs["pitch"]), float(kwargs["yaw"]), float(kwargs["roll"]))
                except (TypeError, ValueError):
                    cur_angles = None
            active_obs_ts, slot = self._sample_live_slot(streamer, arm=arm)
            eff_target = target_xyz
            eff_kw = dict(kwargs)
            eff_args = args

            use_unified_bc = bool(
                cag is not None
                and is_between_call
                and getattr(getattr(cag, "config", None), "unified_inmotion_bridge", False)
            )
            legacy_dec = None
            if streamer is not None and is_between_call:
                legacy_dec = self._eval_in_motion_safe(
                    streamer,
                    eff_target,
                    cur_angles,
                    active_obs_ts=active_obs_ts,
                    arm=arm,
                    between_call=True,
                    active_summary=self._build_op_summary("goto", eff_args, eff_kw, arm, eff_target),
                )
                act = str(getattr(legacy_dec, "action", "continue_active") or "continue_active")
                if act in ("early_stop", "slow_thinking"):
                    self._cancel_speculative_handles(reason=act, cag_live=cag)
                    self._stop_motion_safe(streamer, keep_fresh=False, drain_inflight=False)
                    if prep is not None:
                        self._partial_move_turn_seq = -1
                        prep.record_motion_outcome(success=False, early_stopped=True)
                        prep.invalidate_wave()
                    return self._make_early_stop_move(arm, tcp, cur_angles, eff_target, steps=0)
            if use_unified_bc and switches_done < self._max_switches:
                try:
                    pre_h_bc, pre_ah_bc, _ = self._read_holding_and_arms(arm=arm)
                    insp_fn = getattr(cag, "inspect_in_motion_switch", None)
                    if callable(insp_fn):
                        sw = insp_fn(
                            active_target=eff_target,
                            active_angles=cur_angles,
                            arm=arm,
                            current_tcp=tcp,
                            active_summary=self._build_op_summary("goto", eff_args, eff_kw, arm, eff_target),
                            between_call=True,
                            ik_check_fn=self._ik_check_fn,
                        )
                        sw_val = self._validate_unified_cag_switch(
                            sw,
                            arm=arm,
                            switches_done=switches_done,
                            pre_holding=pre_h_bc,
                            pre_arms_holding=pre_ah_bc,
                            cur_angles=cur_angles,
                        )
                        if sw_val is not None:
                            new_pt, new_ang, new_ts = sw_val
                            eff_target = new_pt
                            eff_kw.pop("grip", None)
                            eff_kw.pop("xyz", None)
                            eff_kw.pop("by", None)
                            eff_kw.pop("arm", None)
                            if new_ang is not None:
                                cur_angles = new_ang
                                eff_kw["pitch"], eff_kw["yaw"], eff_kw["roll"] = cur_angles
                            active_obs_ts = new_ts
                            eff_args = (arm, list(eff_target)) if (self._is_dual and arm is not None) else (list(eff_target),)
                            switches_done += 1
                            self._cancel_speculative_handles(reason="in_motion_switch", cag_live=cag)
                except Exception:
                    pass
            elif legacy_dec is not None:
                act = str(getattr(legacy_dec, "action", "continue_active") or "continue_active")
                if act == "switch" and switches_done < self._max_switches:
                    new_pt, new_ang, new_ts = self._extract_switch_pose(legacy_dec)
                    if new_pt is not None and self._validate_switch_ik(new_pt, new_ang, arm):
                        eff_target = new_pt
                        eff_kw.pop("grip", None)
                        eff_kw.pop("xyz", None)
                        eff_kw.pop("by", None)
                        eff_kw.pop("arm", None)
                        if new_ang is not None:
                            cur_angles = new_ang
                            eff_kw["pitch"], eff_kw["yaw"], eff_kw["roll"] = cur_angles
                        active_obs_ts = new_ts
                        eff_args = (arm, list(eff_target)) if (self._is_dual and arm is not None) else (list(eff_target),)
                        switches_done += 1
                        self._cancel_speculative_handles(reason="streamer_switch", cag_live=cag)


            early_stopped = False
            exc_raised = False
            mid_preempt_abort_g = ""
            drop_latch_g = [False]
            res = None
            act_summary = self._build_op_summary("goto", eff_args, eff_kw, arm, eff_target)
            m_t0 = time.monotonic()
            m_seq = m_cell_idx = m_turn_seq = 0
            m_source = ""
            m_hard_epoch_g: Optional[int] = None
            pre_h_g: Optional[bool] = None
            pre_ah_g: Optional[Dict[str, Optional[bool]]] = None
            rel_arms_g = self._released_arms_for_op("goto", eff_args, eff_kw, arm)
            early_s2_launched_g = False
            pre_s1_launched_g = False
            has_grip_g = eff_kw.get("grip") is not None
            will_change_grip_g = has_grip_g
            if cag is not None:
                cur_cag_tseq = int(getattr(cag, "_current_turn_seq", 0))
                if self._cag_cell_aborted_turn_seq != cur_cag_tseq:
                    self._cag_cell_aborted_turn_seq = -1
                    self._cag_cell_abort_reason = ""
                m_hard_epoch_g = cag.scheduler.latest_snapshot().hard_epoch
                m_seq, m_cell_idx, m_turn_seq, m_source = cag.next_motion_seq()
                self._cag_motion_start_ts = m_t0
                self._cag_active_motion_seq = m_seq
                pre_h_g, pre_ah_g, _ = self._read_holding_and_arms(arm=arm)
                will_change_grip_g = self._grip_will_change_holding(
                    eff_kw.get("grip"),
                    pre_holding=pre_h_g,
                    arm=arm,
                    pre_arms_holding=pre_ah_g,
                    is_dual=self._is_dual,
                )
                self._sample_live_slot(None, arm=arm, motion_seq=m_seq, active_summary=act_summary, is_in_motion=True)
                _early_on_g = (not will_change_grip_g) and self._is_early_live_s2_enabled()
                _pre_s1_on_g = (not will_change_grip_g) and self._is_inmotion_pre_s1_enabled(cag)
                if _early_on_g or _pre_s1_on_g:
                    move_dist_m = math.inf
                    eta_g: Optional[float] = None
                    pre_s1_lead_g = self._get_inmotion_pre_s1_lead_s(cag) if _pre_s1_on_g else 0.0
                    pre_s1_max_rem_g = (
                        self._get_inmotion_pre_s1_max_rem_d(cag, lead_s=pre_s1_lead_g) if _pre_s1_on_g else 0.055
                    )
                    max_gate_g = max(0.055, pre_s1_max_rem_g)
                    try:
                        move_dist_m = math.dist(tcp, eff_target)
                        if math.isfinite(move_dist_m) and move_dist_m <= max_gate_g:
                            est_fn = getattr(cag, "estimate_motion_eta_rem_s", None)
                            if callable(est_fn):
                                raw_eta = est_fn(move_dist_m, 0.0, 0.0)
                                if (
                                    not isinstance(raw_eta, bool)
                                    and isinstance(raw_eta, (int, float))
                                    and math.isfinite(float(raw_eta))
                                ):
                                    eta_g = float(raw_eta)
                    except Exception:
                        eta_g = None
                    if math.isfinite(move_dist_m) and eta_g is not None:
                        if _early_on_g and move_dist_m <= 0.055 and 0.0 <= eta_g <= 0.8:
                            try:
                                early_s2_launched_g = bool(
                                    self._maybe_prelaunch_early_s2(
                                        cag, eta_rem_s=eta_g, obs_now=m_t0, arm=arm, tcp=tcp, call_idx=call_idx
                                    )
                                )
                            except Exception:
                                self._cancel_early_s2(reason="early_s2_error")
                        if _pre_s1_on_g and move_dist_m <= pre_s1_max_rem_g and 0.0 <= eta_g <= pre_s1_lead_g:
                            try:
                                pre_s1_launched_g = bool(
                                    self._maybe_launch_pre_arrival_s1(
                                        cag,
                                        expected_target_xyz=eff_target,
                                        eta_rem_s=eta_g,
                                        obs_now=m_t0,
                                        arm=arm,
                                        call_idx=call_idx,
                                    )
                                )
                            except Exception:
                                self._cancel_pre_arrival_s1(cag, reason="pre_s1_error")
            try:
                if prep is not None:
                    self._start_contingency_wave(
                        prep,
                        slot,
                        op_name="goto",
                        move_dist_m=math.dist(tcp, eff_target),
                        delta_z_m=(eff_target[2] - tcp[2]),
                        has_grip_arg=has_grip_g,
                        cell_motion_count=call_idx + 1,
                        action_summary=act_summary,
                    )
                if streamer is not None:
                    self._start_motion_safe(
                        streamer,
                        active_obs_ts,
                        eff_target,
                        active_angles=cur_angles,
                        arm=arm,
                        active_summary=act_summary,
                    )
            except BaseException:
                if early_s2_launched_g:
                    self._cancel_early_s2(reason="post_launch_exc")
                if pre_s1_launched_g:
                    self._cancel_pre_arrival_s1(cag, reason="post_launch_exc")
                raise
            try:
                while not _is_session_over(self._session):
                    try:
                        if streamer is not None or cag is not None:
                            with self._mid_motion_step_hook(
                                streamer,
                                arm,
                                can_switch_fn=lambda: switches_done < self._max_switches,
                                cag=cag,
                                pre_holding=pre_h_g,
                                pre_arms_holding=pre_ah_g,
                                # guard: Never exempt planned grip='open' during mid-motion transport; exempt ONLY at destination (<2cm)!
                                released_arms=set(),
                                planned_release_arms=rel_arms_g,
                                start_tcp=tcp,
                                target_xyz=eff_target,
                                motion_start_ts=m_t0,
                                motion_turn_seq=m_turn_seq,
                                drop_latch_out=drop_latch_g,
                                active_angles=cur_angles,
                                has_grip_arg=will_change_grip_g,
                                call_idx=call_idx,
                            ):
                                res = self._session.dispatch("goto", eff_args, eff_kw)
                        else:
                            res = self._session.dispatch("goto", eff_args, eff_kw)
                        if streamer is not None:
                            if hasattr(streamer, "record_micro_chunk"):
                                streamer.record_micro_chunk()
                            self._publish_live_obs(streamer, arm=arm)
                            if hasattr(streamer, "poll_preemption"):
                                post_p = streamer.poll_preemption(clear=True)
                                if post_p is not None and str(getattr(post_p, "action", "")) in ("early_stop", "slow_thinking"):
                                    self._confirm_preempt_safe(streamer, post_p)
                                    early_stopped = True
                            if not early_stopped and hasattr(streamer, "reset_early_stop_streak"):
                                streamer.reset_early_stop_streak()
                        return res
                    except _InFlightPreempt as pre:
                        p_act = str(getattr(pre.decision, "action", "early_stop"))
                        cur_tcp_now = self._read_tcp_xyz(arm=arm) or tcp
                        if p_act == "switch":
                            if switches_done < self._max_switches:
                                new_pt, new_ang, new_ts = self._extract_switch_pose(pre.decision)
                                if new_pt is not None and self._validate_switch_ik(new_pt, new_ang, arm):
                                    self._confirm_preempt_safe(streamer, pre.decision)
                                    eff_target = new_pt
                                    eff_kw.pop("grip", None)
                                    has_grip_g = False
                                    will_change_grip_g = False
                                    rel_arms_g = set()
                                    eff_kw.pop("xyz", None)
                                    eff_kw.pop("by", None)
                                    eff_kw.pop("arm", None)
                                    if new_ang is not None:
                                        cur_angles = new_ang
                                        eff_kw["pitch"], eff_kw["yaw"], eff_kw["roll"] = cur_angles
                                    active_obs_ts = new_ts
                                    eff_args = (arm, list(eff_target)) if (self._is_dual and arm is not None) else (list(eff_target),)
                                    switches_done += 1
                                    self._cancel_speculative_handles(reason="streamer_switch", cag_live=cag)
                                    sw_sum = self._build_op_summary("goto", eff_args, eff_kw, arm, eff_target)
                                    self._update_active_motion_safe(
                                        streamer,
                                        eff_target,
                                        cur_angles,
                                        active_obs_ts=active_obs_ts,
                                        active_summary=sw_sum,
                                        arm=arm,
                                    )
                                    _ts_sw, slot_sw = self._sample_live_slot(streamer, arm=arm)
                                    if prep is not None:
                                        self._start_contingency_wave(
                                            prep,
                                            slot_sw,
                                            op_name="goto",
                                            move_dist_m=math.dist(cur_tcp_now, eff_target),
                                            delta_z_m=(eff_target[2] - cur_tcp_now[2]),
                                            has_grip_arg=False,
                                            cell_motion_count=call_idx + 1,
                                            action_summary=sw_sum,
                                            force_restart=True,
                                        )
                                    continue
                            continue
                        if pre.is_cag_mid_preempt:
                            mid_preempt_abort_g = pre.mid_preempt_reason or "mid_preempt"
                            res = self._make_early_stop_move(
                                arm,
                                cur_tcp_now,
                                cur_angles,
                                eff_target,
                                steps=pre.steps_taken,
                            )
                            return res
                        self._confirm_preempt_safe(streamer, pre.decision)
                        early_stopped = True
                        rem_m = math.dist(cur_tcp_now, eff_target)
                        if rem_m > 0.005 and hasattr(streamer, "record_early_stop_saved"):
                            est_steps_saved = max(1, int(round(rem_m / 0.01)))
                            streamer.record_early_stop_saved(steps_saved=est_steps_saved, wall_saved_s=min(5.0, rem_m * 10.0))
                        res = self._make_early_stop_move(
                            arm,
                            cur_tcp_now,
                            cur_angles,
                            eff_target,
                            steps=pre.steps_taken,
                        )
                        return res
                res = self._make_early_stop_move(arm, tcp, cur_angles, eff_target, steps=0)
                return res
            except BaseException:
                exc_raised = True
                raise
            finally:
                # R-guard: Once an un-reacquired mid-transport drop latched, preserve it through finalization (even if target reached with grip='open'!)
                if (not mid_preempt_abort_g) and drop_latch_g[0]:
                    mid_preempt_abort_g = "unexpected_holding_drop"
                g_completed_clean = (
                    (not mid_preempt_abort_g)
                    and (not early_stopped)
                    and (not exc_raised)
                    and (not bool(getattr(res, "blocked", False)))
                    and (not bool(getattr(res, "dropped", False)))
                    and (getattr(res, "reached", None) is True)
                    and self._is_at_terminal_target(res, arm, eff_target)
                )
                eff_rel_g = rel_arms_g if g_completed_clean else set()
                self._finalize_cag_motion(
                    cag,
                    op="goto",
                    arm=arm,
                    m_seq=m_seq,
                    m_cell_idx=m_cell_idx,
                    m_turn_seq=m_turn_seq,
                    m_source=m_source,
                    t_start=m_t0,
                    res=res,
                    early_stopped=early_stopped,
                    exc_raised=exc_raised,
                    pre_holding=pre_h_g,
                    pre_arms_holding=pre_ah_g,
                    released_arms=eff_rel_g,
                    origin_hard_epoch=m_hard_epoch_g,
                    forced_abort_reason=mid_preempt_abort_g,
                )
                self._finalize_contingency_motion(prep, res, early_stopped=early_stopped, exc_raised=exc_raised)
                if streamer is not None:
                    keep = (not early_stopped) and (not exc_raised)
                    self._stop_motion_safe(streamer, keep_fresh=keep, drain_inflight=keep)

        # Chunked preemptable execution for long moves (> chunk_m, capped at max_chunks=2); `grip` applied ONLY on final chunk!
        base_kw = dict(kwargs)
        final_grip = base_kw.pop("grip", None)
        base_kw.pop("xyz", None)
        base_kw.pop("arm", None)
        cur_angles = None
        if all(base_kw.get(k) is not None for k in ("pitch", "yaw", "roll")):
            try:
                cur_angles = (float(base_kw["pitch"]), float(base_kw["yaw"]), float(base_kw["roll"]))
            except (TypeError, ValueError):
                cur_angles = None

        active_obs_ts, slot = self._sample_live_slot(streamer, arm=arm)
        if streamer is not None and is_between_call:
            pre_dec = self._eval_in_motion_safe(
                streamer,
                target_xyz,
                cur_angles,
                active_obs_ts=active_obs_ts,
                arm=arm,
                between_call=True,
                active_summary=self._build_op_summary("goto", args, kwargs, arm, target_xyz),
            )
            pre_act = str(getattr(pre_dec, "action", "continue_active") or "continue_active")
            if pre_act in ("early_stop", "slow_thinking"):
                self._cancel_speculative_handles(reason=pre_act, cag_live=cag)
                self._stop_motion_safe(streamer, keep_fresh=False, drain_inflight=False)
                if prep is not None:
                    self._partial_move_turn_seq = -1
                    prep.record_motion_outcome(success=False, early_stopped=True)
                    prep.invalidate_wave()
                return self._make_early_stop_move(arm, tcp, cur_angles, target_xyz, steps=0)
            if pre_act == "switch" and switches_done < self._max_switches:
                new_pt, new_ang, new_ts = self._extract_switch_pose(pre_dec)
                if new_pt is not None and self._validate_switch_ik(new_pt, new_ang, arm):
                    target_xyz = new_pt
                    final_grip = None
                    if new_ang is not None:
                        cur_angles = new_ang
                    active_obs_ts = new_ts
                    switches_done += 1
                    self._cancel_speculative_handles(reason="streamer_switch", cag_live=cag)

        chunk_summary = self._build_op_summary("goto", args, kwargs, arm, target_xyz)
        if prep is not None:
            self._start_contingency_wave(
                prep,
                slot,
                op_name="goto",
                move_dist_m=math.dist(tcp, target_xyz),
                delta_z_m=(target_xyz[2] - tcp[2]),
                has_grip_arg=(final_grip is not None),
                cell_motion_count=call_idx + 1,
                action_summary=chunk_summary,
            )
        if streamer is not None:
            self._start_motion_safe(
                streamer,
                active_obs_ts,
                target_xyz,
                active_angles=cur_angles,
                arm=arm,
                active_summary=chunk_summary,
            )
        m_t0 = time.monotonic()
        m_seq = m_cell_idx = m_turn_seq = 0
        m_source = ""
        m_hard_epoch_c: Optional[int] = None
        pre_h_c: Optional[bool] = None
        pre_ah_c: Optional[Dict[str, Optional[bool]]] = None
        executed_rel_arms_c: Set[str] = set()
        chunk_abort_reason = ""
        if cag is not None:
            cur_cag_tseq = int(getattr(cag, "_current_turn_seq", 0))
            if self._cag_cell_aborted_turn_seq != cur_cag_tseq:
                self._cag_cell_aborted_turn_seq = -1
                self._cag_cell_abort_reason = ""
            m_hard_epoch_c = cag.scheduler.latest_snapshot().hard_epoch
            m_seq, m_cell_idx, m_turn_seq, m_source = cag.next_motion_seq()
            self._cag_motion_start_ts = m_t0
            self._cag_active_motion_seq = m_seq
            pre_h_c, pre_ah_c, _ = self._read_holding_and_arms(arm=arm)
            self._sample_live_slot(None, arm=arm, motion_seq=m_seq, active_summary=chunk_summary, is_in_motion=True)
        last_move: Any = None
        early_stopped = False
        exc_raised = False
        # guard: Rolling per-chunk holding state catches mid-chunk False -> True -> False drops!
        chunk_prev_h: Optional[bool] = pre_h_c
        chunk_prev_ah: Optional[Dict[str, Optional[bool]]] = dict(pre_ah_c) if pre_ah_c else None
        try:
            cur_tcp = tcp
            cur_target = target_xyz
            while not _is_session_over(self._session):
                rem_dist = math.dist(cur_tcp, cur_target)
                n_chunks = min(self._max_chunks, max(1, int(math.ceil(rem_dist / self._chunk_m))))
                switched = False
                stopped = False
                for step_i in range(1, n_chunks + 1):
                    frac = float(step_i) / float(n_chunks)
                    wp = [
                        cur_tcp[0] + frac * (cur_target[0] - cur_tcp[0]),
                        cur_tcp[1] + frac * (cur_target[1] - cur_tcp[1]),
                        cur_tcp[2] + frac * (cur_target[2] - cur_tcp[2]),
                    ]
                    chunk_kw = dict(base_kw)
                    if cur_angles is not None:
                        chunk_kw["pitch"], chunk_kw["yaw"], chunk_kw["roll"] = cur_angles
                    if step_i == n_chunks and final_grip is not None:
                        chunk_kw["grip"] = final_grip
                    chunk_rel_arms = self._released_arms_for_op("goto", (), chunk_kw, arm)
                    will_change_grip_chunk = self._grip_will_change_holding(
                        chunk_kw.get("grip"),
                        pre_holding=chunk_prev_h,
                        arm=arm,
                        pre_arms_holding=chunk_prev_ah,
                        is_dual=self._is_dual,
                    )
                    chunk_args: tuple = (arm, wp) if (self._is_dual and arm is not None) else (wp,)
                    chunk_drop_latch = [False]
                    # CAG Track 7.5B (Early Live-S2: strictly `<= 0.055m`, 5mm below `0.06m` `consume_drift`)
                    # + CAG/8.3 Track 8B (Pre-Arrival In-Motion S1: lead-scaled `[0.055, 0.14]m` pre-final-chunk trigger!).
                    _early_on_ch = self._is_early_live_s2_enabled()
                    _pre_s1_on_ch = self._is_inmotion_pre_s1_enabled(cag)
                    if (
                        step_i == n_chunks
                        and cag is not None
                        and (not will_change_grip_chunk)
                        and (not _is_session_over(self._session))
                        and (_early_on_ch or _pre_s1_on_ch)
                    ):
                        live_tcp_ch = None
                        now_ch = 0.0
                        rem_d_ch = math.inf
                        eta_ch: Optional[float] = None
                        pre_s1_lead_ch = self._get_inmotion_pre_s1_lead_s(cag) if _pre_s1_on_ch else 0.0
                        pre_s1_max_rem_ch = (
                            self._get_inmotion_pre_s1_max_rem_d(cag, lead_s=pre_s1_lead_ch) if _pre_s1_on_ch else 0.055
                        )
                        max_gate_ch = max(0.055, pre_s1_max_rem_ch)
                        try:
                            live_tcp_ch = self._read_tcp_xyz(arm=arm)
                            if (
                                live_tcp_ch is not None
                                and all(math.isfinite(v) for v in live_tcp_ch)
                                and all(math.isfinite(v) for v in cur_target)
                            ):
                                rem_d_ch = math.dist(live_tcp_ch, cur_target)
                                if math.isfinite(rem_d_ch) and rem_d_ch <= max_gate_ch:
                                    now_ch = time.monotonic()
                                    el_ch = max(0.0, now_ch - m_t0) if step_i > 1 else 0.0
                                    mv_ch = (
                                        math.dist(cur_tcp, live_tcp_ch)
                                        if (step_i > 1 and all(math.isfinite(v) for v in cur_tcp))
                                        else 0.0
                                    )
                                    est_fn = getattr(cag, "estimate_motion_eta_rem_s", None)
                                    if callable(est_fn):
                                        raw_eta_ch = est_fn(rem_d_ch, el_ch, mv_ch)
                                        if (
                                            not isinstance(raw_eta_ch, bool)
                                            and isinstance(raw_eta_ch, (int, float))
                                            and math.isfinite(float(raw_eta_ch))
                                        ):
                                            eta_ch = float(raw_eta_ch)
                        except Exception:
                            eta_ch = None
                        if live_tcp_ch is not None and eta_ch is not None and math.isfinite(rem_d_ch):
                            if _early_on_ch and rem_d_ch <= 0.055 and 0.0 <= eta_ch <= 0.8:
                                try:
                                    self._maybe_prelaunch_early_s2(
                                        cag,
                                        eta_rem_s=eta_ch,
                                        obs_now=now_ch,
                                        arm=arm,
                                        tcp=live_tcp_ch,
                                        call_idx=call_idx,
                                    )
                                except Exception:
                                    self._cancel_early_s2(reason="early_s2_error")
                            if _pre_s1_on_ch and rem_d_ch <= pre_s1_max_rem_ch and 0.0 <= eta_ch <= pre_s1_lead_ch:
                                try:
                                    self._maybe_launch_pre_arrival_s1(
                                        cag,
                                        expected_target_xyz=cur_target,
                                        eta_rem_s=eta_ch,
                                        obs_now=now_ch,
                                        arm=arm,
                                        call_idx=call_idx,
                                    )
                                except Exception:
                                    self._cancel_pre_arrival_s1(cag, reason="pre_s1_error")
                    try:
                        if streamer is not None or cag is not None:
                            with self._mid_motion_step_hook(
                                streamer,
                                arm,
                                can_switch_fn=lambda: switches_done < self._max_switches,
                                cag=cag,
                                pre_holding=chunk_prev_h,
                                pre_arms_holding=chunk_prev_ah,
                                # guard: Never exempt planned grip='open' during mid-motion chunk transport; exempt ONLY at destination!
                                released_arms=set(),
                                planned_release_arms=chunk_rel_arms,
                                start_tcp=cur_tcp,
                                target_xyz=tuple(wp),
                                motion_start_ts=m_t0,
                                motion_turn_seq=m_turn_seq,
                                drop_latch_out=chunk_drop_latch,
                                active_angles=cur_angles,
                                has_grip_arg=(will_change_grip_chunk or (step_i < n_chunks)),
                                call_idx=call_idx,
                            ):
                                last_move = self._session.dispatch("goto", chunk_args, chunk_kw)
                        else:
                            last_move = self._session.dispatch("goto", chunk_args, chunk_kw)
                    except _InFlightPreempt as pre:
                        p_act = str(getattr(pre.decision, "action", "early_stop"))
                        cur_tcp_now = self._read_tcp_xyz(arm=arm) or cur_tcp
                        if p_act == "switch":
                            if switches_done < self._max_switches:
                                new_pt, new_ang, new_ts = self._extract_switch_pose(pre.decision)
                                if new_pt is not None and self._validate_switch_ik(new_pt, new_ang, arm):
                                    self._confirm_preempt_safe(streamer, pre.decision)
                                    cur_target = new_pt
                                    if new_ang is not None:
                                        cur_angles = new_ang
                                    active_obs_ts = new_ts
                                    final_grip = None
                                    cur_tcp = cur_tcp_now
                                    switches_done += 1
                                    switched = True
                                    self._cancel_speculative_handles(reason="streamer_switch", cag_live=cag)
                                    sw_sum = self._build_op_summary("goto", chunk_args, chunk_kw, arm, cur_target)
                                    self._update_active_motion_safe(
                                        streamer,
                                        cur_target,
                                        cur_angles,
                                        active_obs_ts=active_obs_ts,
                                        active_summary=sw_sum,
                                        arm=arm,
                                    )
                                    _ts_sw, slot_sw = self._sample_live_slot(streamer, arm=arm)
                                    if prep is not None:
                                        self._start_contingency_wave(
                                            prep,
                                            slot_sw,
                                            op_name="goto",
                                            move_dist_m=math.dist(cur_tcp_now, cur_target),
                                            delta_z_m=(cur_target[2] - cur_tcp_now[2]),
                                            has_grip_arg=False,
                                            cell_motion_count=call_idx + 1,
                                            action_summary=sw_sum,
                                            force_restart=True,
                                        )
                                    break
                            cur_tcp = cur_tcp_now
                            switched = True
                            break
                        if pre.is_cag_mid_preempt:
                            chunk_abort_reason = pre.mid_preempt_reason or "mid_preempt"
                            stopped = True
                            last_move = self._make_early_stop_move(
                                arm,
                                cur_tcp_now,
                                cur_angles,
                                cur_target,
                                steps=pre.steps_taken,
                            )
                            break
                        self._confirm_preempt_safe(streamer, pre.decision)
                        stopped = True
                        early_stopped = True
                        rem_m = math.dist(cur_tcp_now, cur_target)
                        if rem_m > 0.005 and hasattr(streamer, "record_early_stop_saved"):
                            streamer.record_early_stop_saved(
                                steps_saved=max(1, int(round(rem_m / 0.01))),
                                wall_saved_s=min(5.0, rem_m * 10.0),
                            )
                        last_move = self._make_early_stop_move(
                            arm,
                            cur_tcp_now,
                            cur_angles,
                            cur_target,
                            steps=pre.steps_taken,
                        )
                        break

                    if streamer is not None and hasattr(streamer, "record_micro_chunk"):
                        streamer.record_micro_chunk()
                    # guard, guard/R2, guard: Compute blocked/dropped FIRST so a failed release chunk NEVER suppresses holding-drop detection!
                    ch_blocked = bool(getattr(last_move, "blocked", False))
                    ch_dropped = bool(getattr(last_move, "dropped", False))
                    # R-guard & guard: Preserve latched mid-transport drop unconditionally; require positive `reached=True` + terminal TCP < 2cm for release!
                    ch_at_target = self._is_at_terminal_target(last_move, arm, tuple(wp))
                    ch_clean_release = bool(
                        chunk_rel_arms
                        and (not chunk_drop_latch[0])
                        and (not ch_blocked)
                        and (not ch_dropped)
                        and getattr(last_move, "reached", None) is True
                        and ch_at_target
                    )
                    effective_chunk_rel = chunk_rel_arms if ch_clean_release else set()
                    if (
                        cag is not None
                        and getattr(getattr(cag, "config", None), "mid_preempt_enabled", False)
                        and not _is_session_over(self._session)
                    ):
                        if self._is_not_executed_result(last_move):
                            chunk_abort_reason = "not_executed"
                            stopped = True
                            break
                        if chunk_drop_latch[0]:
                            chunk_abort_reason = "unexpected_holding_drop"
                            stopped = True
                            break
                        ch_h, ch_ah, _ = self._read_holding_and_arms(arm=arm)
                        if (
                            self._has_unexpected_holding_drop(chunk_prev_h, ch_h, chunk_prev_ah, ch_ah, effective_chunk_rel)
                            or self._has_unexpected_holding_drop(pre_h_c, ch_h, pre_ah_c, ch_ah, effective_chunk_rel)
                        ):
                            chunk_abort_reason = "unexpected_holding_drop"
                            stopped = True
                            break
                        chunk_prev_h = ch_h
                        chunk_prev_ah = dict(ch_ah) if ch_ah else None
                    if _is_session_over(self._session) or ch_dropped or ch_blocked:
                        stopped = True
                        break
                    # guard & R-guard: Record release exemption ONLY after chunk completes cleanly with `reached=True` + terminal TCP < 2cm!
                    if ch_clean_release:
                        executed_rel_arms_c.update(chunk_rel_arms)
                    if streamer is not None or cag is not None:
                        self._publish_live_obs(streamer, arm=arm)
                    if step_i < n_chunks and streamer is not None:
                        decision = streamer.poll_preemption(clear=True) if hasattr(streamer, "poll_preemption") else None
                        if decision is None:
                            decision = self._eval_in_motion_safe(
                                streamer,
                                cur_target,
                                cur_angles,
                                active_obs_ts=active_obs_ts,
                                arm=arm,
                                between_call=False,
                                active_summary=self._build_op_summary("goto", chunk_args, chunk_kw, arm, cur_target),
                            )
                        act = str(getattr(decision, "action", "continue_active") or "continue_active")
                        if act in ("early_stop", "slow_thinking"):
                            self._confirm_preempt_safe(streamer, decision)
                            stopped = True
                            early_stopped = True
                            cur_tcp_now = self._read_tcp_xyz(arm=arm) or tuple(wp)  # type: ignore[assignment]
                            rem_m = math.dist(cur_tcp_now, cur_target)
                            if rem_m > 0.005 and hasattr(streamer, "record_early_stop_saved"):
                                streamer.record_early_stop_saved(
                                    steps_saved=max(1, int(round(rem_m / 0.01))),
                                    wall_saved_s=min(5.0, rem_m * 10.0),
                                )
                            last_move = self._make_early_stop_move(
                                arm,
                                cur_tcp_now,
                                cur_angles,
                                cur_target,
                                steps=int(getattr(last_move, "steps", 0) or 0),
                            )
                            break
                        if act == "switch" and switches_done < self._max_switches:
                            new_pt, new_ang, new_ts = self._extract_switch_pose(decision)
                            if new_pt is not None and self._validate_switch_ik(new_pt, new_ang, arm):
                                self._confirm_preempt_safe(streamer, decision)
                                cur_target = new_pt
                                if new_ang is not None:
                                    cur_angles = new_ang
                                active_obs_ts = new_ts
                                final_grip = None
                                new_tcp = self._read_tcp_xyz(arm=arm)
                                cur_tcp = new_tcp if new_tcp is not None else tuple(wp)  # type: ignore[assignment]
                                switches_done += 1
                                switched = True
                                sw_sum = self._build_op_summary("goto", chunk_args, chunk_kw, arm, cur_target)
                                self._update_active_motion_safe(
                                    streamer,
                                    cur_target,
                                    cur_angles,
                                    active_obs_ts=active_obs_ts,
                                    active_summary=sw_sum,
                                    arm=arm,
                                )
                                if prep is not None:
                                    _ts_sw, slot_sw = self._sample_live_slot(streamer, arm=arm)
                                    self._start_contingency_wave(
                                        prep,
                                        slot_sw,
                                        op_name="goto",
                                        move_dist_m=math.dist(cur_tcp, cur_target),
                                        delta_z_m=(cur_target[2] - cur_tcp[2]),
                                        has_grip_arg=False,
                                        cell_motion_count=call_idx + 1,
                                        action_summary=sw_sum,
                                        force_restart=True,
                                    )
                                break
                if switched and not stopped:
                    continue
                break
            if streamer is not None and not early_stopped and not chunk_abort_reason and hasattr(streamer, "poll_preemption"):
                post_p = streamer.poll_preemption(clear=True)
                if post_p is not None and str(getattr(post_p, "action", "")) in ("early_stop", "slow_thinking"):
                    self._confirm_preempt_safe(streamer, post_p)
                    early_stopped = True
            if streamer is not None and not early_stopped and not chunk_abort_reason and hasattr(streamer, "reset_early_stop_streak"):
                streamer.reset_early_stop_streak()
        except BaseException:
            exc_raised = True
            raise
        finally:
            self._finalize_cag_motion(
                cag,
                op="goto",
                arm=arm,
                m_seq=m_seq,
                m_cell_idx=m_cell_idx,
                m_turn_seq=m_turn_seq,
                m_source=m_source,
                t_start=m_t0,
                res=last_move,
                early_stopped=early_stopped,
                exc_raised=exc_raised,
                pre_holding=pre_h_c,
                pre_arms_holding=pre_ah_c,
                released_arms=executed_rel_arms_c,
                origin_hard_epoch=m_hard_epoch_c,
                forced_abort_reason=chunk_abort_reason,
            )
            self._finalize_contingency_motion(prep, last_move, early_stopped=early_stopped, exc_raised=exc_raised)
            if streamer is not None:
                keep = (not early_stopped) and (not exc_raised)
                self._stop_motion_safe(streamer, keep_fresh=keep, drain_inflight=keep)
        return last_move

def _read_result_status(ep_dir: Optional[Path]) -> tuple[str, str]:
    if ep_dir is None:
        return ("", "")
    res_p = ep_dir / "result.json"
    if not res_p.is_file():
        return ("", "")
    try:
        d = json.loads(res_p.read_text(encoding="utf-8"))
        end = str(d.get("end") or "")
        err = str(d.get("error") or "")
        if not err and end == "error":
            ev_p = ep_dir / "events.jsonl"
            if ev_p.is_file():
                for line in reversed(ev_p.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    if '"kind": "error"' in line:
                        err = line[:300]
                        break
        return (end, err)
    except Exception:
        return ("", "")


def _build_session_state_reader(session: Any) -> Callable[[], Dict[str, Any]]:
    """Main-thread read-only live TCP & gripper holding reader (zero sim steps, dual-arm & single-arm safe)."""
    def _read() -> Dict[str, Any]:
        if _is_session_over(session):
            return {}
        try:
            st = session.dispatch("state", (), {})
        except Exception:
            return {}
        if st is None:
            return {}
        out: Dict[str, Any] = {}
        arms = getattr(st, "arms", None) if not isinstance(st, Mapping) else st.get("arms")
        if isinstance(arms, Mapping) and arms:
            parts: List[str] = []
            arms_holding: Dict[str, bool] = {}
            arms_tcp: Dict[str, Tuple[float, float, float]] = {}
            any_holding = False
            saw_holding = False
            for arm_k in ("left", "right"):
                ast_obj = arms.get(arm_k)
                if ast_obj is None:
                    continue
                at = getattr(ast_obj, "at", None) if not isinstance(ast_obj, Mapping) else ast_obj.get("at")
                h = getattr(ast_obj, "holding", None) if not isinstance(ast_obj, Mapping) else ast_obj.get("holding")
                w = getattr(ast_obj, "width_m", None) if not isinstance(ast_obj, Mapping) else ast_obj.get("width_m")
                if isinstance(h, bool):
                    saw_holding = True
                    arms_holding[arm_k] = h
                    any_holding = any_holding or h
                if isinstance(at, (list, tuple)) and len(at) >= 3:
                    try:
                        pt = (float(at[0]), float(at[1]), float(at[2]))
                        arms_tcp[arm_k] = pt
                        if arm_k == "right" or "tcp_xyz" not in out:
                            out["tcp_xyz"] = pt
                        h_str = f" holding={h}" if isinstance(h, bool) else ""
                        w_str = f" width={float(w):.3f}m" if isinstance(w, (int, float)) else ""
                        parts.append(f"{arm_k}:tcp=({pt[0]:.3f},{pt[1]:.3f},{pt[2]:.3f}){h_str}{w_str}")
                    except (TypeError, ValueError):
                        pass
            if arms_holding:
                out["arms_holding"] = arms_holding
            if arms_tcp:
                out["arms_tcp"] = arms_tcp
            if saw_holding:
                out["holding"] = any_holding
            if parts:
                out["summary"] = "; ".join(parts)
            return out

        arm_obj = getattr(st, "arm", None) if not isinstance(st, Mapping) else st.get("arm")
        has_top_at = (st.get("at") is not None) if isinstance(st, Mapping) else (getattr(st, "at", None) is not None)
        src_obj = arm_obj if (arm_obj is not None and not has_top_at) else st
        at = getattr(src_obj, "at", None) if not isinstance(src_obj, Mapping) else src_obj.get("at")
        holding = getattr(src_obj, "holding", None) if not isinstance(src_obj, Mapping) else src_obj.get("holding")
        if holding is None and arm_obj is not None:
            holding = getattr(arm_obj, "holding", None) if not isinstance(arm_obj, Mapping) else arm_obj.get("holding")
        width_m = getattr(src_obj, "width_m", None) if not isinstance(src_obj, Mapping) else src_obj.get("width_m")
        if width_m is None and arm_obj is not None:
            width_m = getattr(arm_obj, "width_m", None) if not isinstance(arm_obj, Mapping) else arm_obj.get("width_m")
        parts_s: List[str] = []
        if isinstance(at, (list, tuple)) and len(at) >= 3:
            try:
                pt = (float(at[0]), float(at[1]), float(at[2]))
                out["tcp_xyz"] = pt
                parts_s.append(f"tcp=({pt[0]:.3f},{pt[1]:.3f},{pt[2]:.3f})")
            except (TypeError, ValueError):
                pass
        if isinstance(holding, bool):
            out["holding"] = holding
            parts_s.append(f"holding={holding}")
        if isinstance(width_m, (int, float)):
            out["width_m"] = float(width_m)
            parts_s.append(f"width={float(width_m):.3f}m")
        if parts_s:
            out["summary"] = " ".join(parts_s)
        return out

    return _read


_ALLOWED_S1_BACKENDS = frozenset({"decision2", "cloud", "local_vllm", "vllm_logprobs", "auto", "mock"})


def _parse_s1_backend_strict(raw: Any) -> Tuple[bool, str]:
    """Validate optional S1 backend name against a closed allowlist (fail-closed on unknown values)."""
    if raw is None:
        return True, ""
    if type(raw) is not str:
        return False, ""
    norm = raw.strip().lower()
    if not norm:
        return True, ""
    if norm in _ALLOWED_S1_BACKENDS:
        return True, norm
    return False, ""


def _is_local_s1_backend(backend: str) -> bool:
    return backend in ("local_vllm", "vllm_logprobs")


def _is_cloud_s1_backend(backend: str) -> bool:
    return backend in ("decision2", "cloud", "auto")


def _resolve_cag_s1_timeout_s(fallback_s: float) -> float:
    for env_k in ("CAG_S1_TIMEOUT_S", "DECISION2_LOCAL_TIMEOUT_S"):
        raw = os.environ.get(env_k, "").strip()
        if raw:
            try:
                val = float(raw)
                if math.isfinite(val):
                    return max(0.5, min(30.0, val))
            except ValueError:
                pass
    base = float(fallback_s) if math.isfinite(float(fallback_s)) else 5.0
    return max(0.5, min(30.0, min(base, 5.0)))


def _select_raw_s1_backend(explicit_val: Any, env_key: str) -> Any:
    """RUN-guard: Preserve falsey invalid values (False/0/[]/{}) so they fail closed instead of inheriting env."""
    if explicit_val is None or (type(explicit_val) is str and explicit_val == ""):
        return os.environ.get(env_key, "")
    return explicit_val


_RUNNER_LOG = logging.getLogger(__name__)
_PENDING_CLOSE_LOCK = threading.Lock()
_PENDING_CLOSE_TASKS: set[Any] = set()


def _append_init_error(existing: str, token: str) -> str:
    tok = str(token or "").strip()
    if not tok:
        return existing
    if not existing:
        return tok
    parts = [p for p in existing.split(";") if p]
    if tok not in parts:
        parts.append(tok)
    return ";".join(parts)


async def _await_any(aw: Any) -> None:
    await aw


async def _aclose_decision2_client(client: Any) -> bool:
    """RUN-guard: Async S1 client cleanup for callers inside an active event loop (handles any awaitable)."""
    if client is None or not hasattr(client, "close"):
        return True
    try:
        res = client.close()
        if inspect.isawaitable(res):
            await res
        return True
    except Exception as exc:
        _RUNNER_LOG.warning("Decision2 async close failed (%s)", type(exc).__name__)
        return False


async def aclose_pending_decision2_clients(clients: Sequence[Any] = ()) -> bool:
    """RUN-guard: Drain all explicit & pending scheduled close futures via asyncio.wait (wrap_future passed
    directly as Future, stopped foreign loops serialized per loop, individual cancellations isolated)."""
    all_ok = True
    cur_loop = asyncio.get_running_loop()
    drain_futs: List[asyncio.Future[Any]] = []
    for cli in clients:
        drain_futs.append(cur_loop.create_task(_aclose_decision2_client(cli)))
    with _PENDING_CLOSE_LOCK:
        pending = list(_PENDING_CLOSE_TASKS)
    stopped_by_loop: Dict[int, Tuple[asyncio.AbstractEventLoop, List[asyncio.Future[Any]]]] = {}
    for task in pending:
        if isinstance(task, asyncio.Future):
            t_loop = task.get_loop()
            if t_loop is cur_loop:
                drain_futs.append(task)
            elif t_loop.is_running():
                cfut = asyncio.run_coroutine_threadsafe(_await_any(task), t_loop)
                drain_futs.append(asyncio.wrap_future(cfut, loop=cur_loop))
            elif not t_loop.is_closed():
                entry = stopped_by_loop.get(id(t_loop))
                if entry is None:
                    stopped_by_loop[id(t_loop)] = (t_loop, [task])
                else:
                    entry[1].append(task)
    for f_loop, f_tasks in stopped_by_loop.values():
        async def _drain_stopped_group(_group: List[asyncio.Future[Any]] = f_tasks) -> bool:
            await asyncio.wait(_group)
            return all((not ft.cancelled()) and (ft.exception() is None) for ft in _group)

        drain_futs.append(cur_loop.create_task(asyncio.to_thread(f_loop.run_until_complete, _drain_stopped_group())))
    if not drain_futs:
        return True
    await asyncio.wait(drain_futs)
    for t in drain_futs:
        if t.cancelled():
            all_ok = False
            _RUNNER_LOG.warning("Decision2 pending close task cancelled")
        else:
            exc = t.exception()
            if exc is not None:
                all_ok = False
                _RUNNER_LOG.warning("Decision2 pending close task failed (%s)", type(exc).__name__)
            elif t.result() is False:
                all_ok = False
    return all_ok


def _close_decision2_client_sync(client: Any) -> str:
    """RUN-guard: Execute S1 client cleanup without cross-loop worker threads; isolates CancelledError so
    subsequent clients in finally: still get closed."""
    if client is None or not hasattr(client, "close"):
        return "closed"
    try:
        res = client.close()
        if inspect.isawaitable(res):
            try:
                running_loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is None:
                asyncio.run(_await_any(res))
                return "closed"
            task = running_loop.create_task(res if inspect.iscoroutine(res) else _await_any(res))
            with _PENDING_CLOSE_LOCK:
                _PENDING_CLOSE_TASKS.add(task)

            def _log_close_done(t: asyncio.Task[Any]) -> None:
                with _PENDING_CLOSE_LOCK:
                    _PENDING_CLOSE_TASKS.discard(t)
                if t.cancelled():
                    _RUNNER_LOG.warning("Decision2 scheduled close cancelled")
                    return
                try:
                    exc = t.exception()
                except Exception as inner_exc:
                    _RUNNER_LOG.warning("Decision2 scheduled close inspection failed (%s)", type(inner_exc).__name__)
                    return
                if exc is not None:
                    _RUNNER_LOG.warning("Decision2 scheduled close failed (%s)", type(exc).__name__)

            task.add_done_callback(_log_close_done)
            return "scheduled"
        return "closed"
    except (Exception, asyncio.CancelledError) as exc:
        _RUNNER_LOG.warning("Decision2 sync close failed (%s)", type(exc).__name__)
        return "failed"


def run_episode(
    session: Any,
    settings: Any,
    result_dir: Path,
    *,
    mode: str = "v3",
    endpoints_file: str = "",
    api_bases: str = "",
    decision2_url: str = "",
    decision2_model: str = "gemini-decision-2",
    decision2_backend: str = "",
    bok_s1_backend: str = "",
    cag_s1_backend: str = "",
    decision2_timeout_s: Optional[float] = None,
    async_transport: Any = None,
    decision2_transport: Any = None,
    bok_decision2_transport: Any = None,
    cag_decision2_transport: Any = None,
) -> Dict[str, Any]:
    """Execute one HexaShell episode in `--mode baseline` or `--mode v3` (0-line `hexashell/` diff)."""
    from hexashell.runtime.episode import Episode  # type: ignore[import]

    eff_mode = str(mode or "v3").strip().lower()
    if eff_mode not in ("baseline", "v3", "v3_async", "v3_contingency", "v3_cag"):
        raise ValueError(
            f"Unsupported mode={mode!r}; expected 'baseline', 'v3', 'v3_async', 'v3_contingency', or 'v3_cag'"
        )
    use_cag = (eff_mode == "v3_cag") or (eff_mode != "baseline" and _env_bool("RTC_CAG_ENABLED", False))
    env_mc = os.environ.get("RTC_MC_MODE", "").strip().lower()
    # F19: Explicit RTC_MC_MODE=off overrides even `--mode v3_contingency` for clean ablations
    if env_mc == "off" or use_cag:
        use_contingency = False
        eff_mc_mode = "off"
    else:
        use_contingency = (eff_mode == "v3_contingency") or (eff_mode in ("v3", "v3_async") and env_mc in ("adaptive", "fixed"))
        eff_mc_mode = (env_mc if env_mc in ("adaptive", "fixed") else "adaptive") if use_contingency else "off"
    use_unified_bridge_env = bool(use_cag and _env_bool("CAG_UNIFIED_INMOTION_BRIDGE", False))
    use_async_rtc = (
        False
        if use_unified_bridge_env
        else (
            (eff_mode in ("v3_async", "v3_contingency"))
            or use_contingency
            or (eff_mode == "v3" and os.environ.get("RTC_V32_ASYNC", "").strip().lower() in ("1", "true", "yes", "on"))
        )
    )
    if bool(getattr(settings, "depth", False)):
        raise RuntimeError("Pure-RGB compliance violation: settings.depth must be False")
    if bool(getattr(settings, "skills", False)):
        raise RuntimeError("Zero-skills compliance violation: settings.skills must be False")
    if is_local_vllm_model(
        model=str(getattr(settings, "model", "") or ""),
        api_base=str(getattr(settings, "api_base", "") or ""),
    ):
        os.environ.setdefault("OPENAI_API_KEY", "dummy")

    t0 = time.monotonic()
    ep: Any = None
    ep_dir: Optional[Path] = None

    if eff_mode == "baseline":
        with local_vllm_parity_context(settings):
            ep = Episode(session, settings, Path(result_dir))
            ep.run()
        rec = getattr(ep, "rec", None)
        ep_dir = Path(rec.dir) if getattr(rec, "dir", None) is not None else None
        res_end, res_err = _read_result_status(ep_dir)
        return {
            "mode": "baseline",
            "wall_s": round(max(0.0, time.monotonic() - t0), 3),
            "turns": int(getattr(ep, "turns", 0) or 0),
            "end": res_end,
            "error": res_err,
            "record_dir": str(ep_dir) if ep_dir is not None else "",
        }

    endpoint_urls = resolve_endpoints(
        endpoints_file=endpoints_file,
        api_bases=api_bases,
        fallback_url=str(getattr(settings, "api_base", "") or ""),
    )

    admission: Optional[LoadAdmissionController] = None
    if os.environ.get("RTC_S2_ADAPTIVE_ADMISSION", "1").strip().lower() not in ("0", "false", "no", "off"):
        if endpoint_urls:
            admission = LoadAdmissionController(endpoint_urls)

    # BoK timeout defaults to 10.0s (0ms overhead on 200 OK; gives 429 3-4 jittered retries)
    bok_env = os.environ.get("RTC_DECISION2_BOK_TIMEOUT_S", "").strip()
    if bok_env:
        try:
            eff_d2_timeout = max(0.5, float(bok_env))
        except ValueError:
            eff_d2_timeout = 10.0
    elif decision2_timeout_s is not None:
        eff_d2_timeout = max(10.0, float(decision2_timeout_s))
    else:
        eff_d2_timeout = 10.0

    d2_url = str(
        decision2_url
        or os.environ.get("V3_DECISION2_URL")
        or os.environ.get("ROBODIVE_RTC_DECISION2_URL")
        or "https://generativelanguage.googleapis.com/v1beta/decisions"
    ).strip()
    d2_backend = str(
        decision2_backend
        or os.environ.get("DECISION2_BACKEND")
        or os.environ.get("V3_DECISION2_BACKEND")
        or os.environ.get("ROBODIVE_RTC_DECISION2_BACKEND")
        or "decision2"
    ).strip().lower()
    d2_model = str(
        decision2_model
        or os.environ.get("V3_DECISION2_MODEL")
        or os.environ.get("ROBODIVE_RTC_DECISION2_MODEL")
        or "gemini-decision-2"
    ).strip()

    raw_bok_b = _select_raw_s1_backend(bok_s1_backend, "RTC_BOK_S1_BACKEND")
    raw_cag_b = _select_raw_s1_backend(cag_s1_backend, "RTC_CAG_S1_BACKEND")
    bok_b_ok, parsed_bok_b = _parse_s1_backend_strict(raw_bok_b)
    cag_b_ok, parsed_cag_b = _parse_s1_backend_strict(raw_cag_b)
    eff_bok_backend = (parsed_bok_b or d2_backend) if bok_b_ok else ""
    eff_cag_backend = (parsed_cag_b or d2_backend) if cag_b_ok else ""
    eff_cag_timeout = _resolve_cag_s1_timeout_s(eff_d2_timeout)
    local_fb_model = str(getattr(settings, "model", "") or "")

    def _build_s1_client(
        backend_name: str,
        timeout_s: float,
        transport_obj: Any,
    ) -> Tuple[Optional[Decision2Client], bool, str]:
        if not backend_name:
            return None, False, "InvalidS1Backend"
        if not (d2_url or backend_name in ("mock", "local_vllm", "vllm_logprobs", "auto")):
            return None, False, ""
        try:
            cfg = Decision2Config(
                url=d2_url,
                model=d2_model,
                backend=backend_name,
                timeout_s=timeout_s,
                local_fallback_bases=tuple(endpoint_urls),
                local_fallback_model=local_fb_model,
            )
            return Decision2Client(cfg, transport=transport_obj), True, ""
        except Exception as exc:
            return None, False, type(exc).__name__

    d2_bok_client: Optional[Decision2Client] = None
    d2_cag_client: Optional[Decision2Client] = None
    d2_bok_fallback_client: Optional[Decision2Client] = None
    d2_init_ok = False
    d2_init_error = ""
    explicit_bok_fallback = _env_bool("RTC_BOK_LOCAL_FALLBACK", False)
    hybrid_s1_split = (
        (not bok_b_ok)
        or (not cag_b_ok)
        or (eff_bok_backend != eff_cag_backend)
        or (bok_decision2_transport is not None)
        or (cag_decision2_transport is not None)
    )
    created_gateways: List[AgenticRtcGateway] = []
    ep: Any = None

    # RUN-guard: Outer try/finally covers client construction, overlay/proxy setup, and Episode execution
    try:
        if not hybrid_s1_split:
            d2_bok_client, d2_init_ok, d2_init_error = _build_s1_client(
                eff_bok_backend,
                eff_d2_timeout,
                decision2_transport,
            )
            d2_cag_client = d2_bok_client
            if explicit_bok_fallback and _is_cloud_s1_backend(eff_bok_backend):
                if endpoint_urls or os.environ.get("DECISION2_LOCAL_API_BASES", "").strip():
                    d2_bok_fallback_client, _, _ = _build_s1_client(
                        "local_vllm",
                        eff_cag_timeout,
                        cag_decision2_transport,
                    )
        else:
            eff_bok_transport = bok_decision2_transport if bok_decision2_transport is not None else decision2_transport
            if cag_decision2_transport is not None:
                eff_cag_transport = cag_decision2_transport
            elif _is_local_s1_backend(eff_cag_backend) == _is_local_s1_backend(eff_bok_backend):
                eff_cag_transport = decision2_transport
            else:
                eff_cag_transport = None

            if bok_b_ok:
                d2_bok_client, d2_init_ok, d2_init_error = _build_s1_client(
                    eff_bok_backend,
                    eff_d2_timeout,
                    eff_bok_transport,
                )
            else:
                d2_init_ok = False
                d2_init_error = "InvalidBokS1Backend"

            cag_init_healthy = False
            if cag_b_ok:
                d2_cag_client, cag_ok, cag_err = _build_s1_client(
                    eff_cag_backend,
                    eff_cag_timeout,
                    eff_cag_transport,
                )
                if cag_ok and d2_cag_client is not None:
                    cag_init_healthy = True
                    if (
                        bok_b_ok
                        and (not d2_init_ok)
                        and _is_cloud_s1_backend(eff_bok_backend)
                        and _is_local_s1_backend(eff_cag_backend)
                    ):
                        d2_init_ok = True
                else:
                    # RUN-guard: Fail-closed when hybrid CAG client construction fails (never leave use_cag=True with None client)
                    d2_cag_client = None
                    use_cag = False
                    d2_init_ok = False
                    d2_init_error = _append_init_error(d2_init_error, cag_err or "CagS1InitFailed")
            else:
                # RUN-guard: Fail-closed on invalid RTC_CAG_S1_BACKEND — disable CAG route & preserve any BOK error too
                d2_cag_client = None
                use_cag = False
                d2_init_ok = False
                d2_init_error = _append_init_error(d2_init_error, "InvalidCagS1Backend")

            if bok_b_ok and (_is_cloud_s1_backend(eff_bok_backend) or explicit_bok_fallback):
                if d2_cag_client is not None and _is_local_s1_backend(eff_cag_backend):
                    d2_bok_fallback_client = d2_cag_client
                elif endpoint_urls or os.environ.get("DECISION2_LOCAL_API_BASES", "").strip():
                    d2_bok_fallback_client, _, _ = _build_s1_client(
                        "local_vllm",
                        eff_cag_timeout,
                        cag_decision2_transport,
                    )
            if bok_b_ok and cag_init_healthy and d2_bok_client is None and d2_bok_fallback_client is not None:
                d2_init_ok = True

        overlay_fn = build_session_rgb_overlay_renderer(session)
        contingency_overlay_fn = (
            build_session_contingency_overlay_renderer(session) if (use_contingency or use_cag) else None
        )
        in_motion_overlay_fn = build_session_in_motion_overlay_renderer(session) if use_async_rtc else None
        ik_check_fn = build_session_ik_checker(session)
        state_reader_fn = _build_session_state_reader(session) if (use_async_rtc or use_contingency or use_cag) else None
        ep_session: Any = (
            PreemptibleSessionProxy(
                session,
                lambda: (getattr(created_gateways[-1], "streamer", None) if created_gateways else None),
                contingency_getter=(
                    (lambda: (getattr(created_gateways[-1], "contingency_preparer", None) if created_gateways else None))
                    if use_contingency
                    else None
                ),
                cag_getter=(
                    (lambda: (getattr(created_gateways[-1], "cag_engine", None) if created_gateways else None))
                    if use_cag
                    else None
                ),
                gateway_getter=(lambda: (created_gateways[-1] if created_gateways else None)),
                ik_check_fn=ik_check_fn,
                in_motion_overlay_fn=in_motion_overlay_fn,
                step_limit=int(getattr(settings, "max_steps", 0) or 0),
            )
            if (use_async_rtc or use_contingency or use_cag)
            else session
        )

        def _gateway_factory(
            base_url: str,
            api_key: str,
            model: str,
            *,
            reasoning_effort: Optional[str] = "medium",
            max_tokens: Optional[int] = 8192,
            request_timeout_s: float = 900.0,
            retries: int = 40,
            stream: bool = True,
            log: Optional[Callable[[Dict[str, Any]], None]] = None,
            ca_file: Optional[str] = None,
            **extra_kwargs: Any,
        ) -> AgenticRtcGateway:
            gw = AgenticRtcGateway(
                base_url,
                api_key,
                model,
                endpoints=endpoint_urls or [base_url],
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                request_timeout_s=request_timeout_s,
                retries=retries,
                stream=stream,
                log=log,
                ca_file=ca_file,
                bok_timeout_s=eff_d2_timeout,
                admission=admission,
                decision2_client=d2_bok_client,
                cag_decision2_client=d2_cag_client,
                bok_fallback_client=d2_bok_fallback_client,
                bok_s1_backend=eff_bok_backend,
                cag_s1_backend=eff_cag_backend,
                decision2_init_ok=d2_init_ok,
                decision2_init_error=d2_init_error,
                render_overlay_fn=overlay_fn,
                render_contingency_overlay_fn=contingency_overlay_fn,
                cag_single_arm_topology_default=(not _is_dual_arm_session(session)),
                state_reader_fn=state_reader_fn,
                ik_check_fn=ik_check_fn,
                async_rtc_enabled=use_async_rtc,
                mc_mode=eff_mc_mode,
                cag_enabled=use_cag,
                result_dir=Path(result_dir),
                async_transport=async_transport,
                **extra_kwargs,
            )
            created_gateways.append(gw)
            return gw

        use_macro_libero_prompt = (eff_mode != "baseline") and _env_bool("CAG_MACRO_CHUNK_LIBERO", False)
        use_safe_macro_v2_prompt = (eff_mode != "baseline") and _env_bool("RTC_SAFE_MACRO_CHUNK_V2", False)
        with local_vllm_parity_context(
            settings,
            macro_chunk_prompt=use_macro_libero_prompt,
            safe_macro_v2_prompt=use_safe_macro_v2_prompt,
        ):
            with patch_episode_gateway(_gateway_factory):
                ep = Episode(ep_session, settings, Path(result_dir))
                ep.run()
    finally:
        rec = getattr(ep, "rec", None) if ep is not None else None
        ep_dir = Path(rec.dir) if getattr(rec, "dir", None) is not None else None
        ep_success = False
        if ep_dir is not None and (ep_dir / "result.json").is_file():
            try:
                ep_success = bool(json.loads((ep_dir / "result.json").read_text(encoding="utf-8")).get("success", False))
            except Exception:
                ep_success = False
        for gw in created_gateways:
            st_obj = getattr(gw, "streamer", None)
            if st_obj is not None and hasattr(st_obj, "set_episode_success_for_early_stop_saved"):
                try:
                    st_obj.set_episode_success_for_early_stop_saved(ep_success)
                except Exception:
                    pass
            cag_obj = getattr(gw, "cag_engine", None)
            if cag_obj is not None and hasattr(cag_obj, "close"):
                try:
                    cag_obj.close()
                except Exception:
                    pass
            if ep_dir is not None and hasattr(gw, "write_telemetry"):
                try:
                    gw.write_telemetry(ep_dir)
                except Exception:
                    pass
            if hasattr(gw, "close"):
                try:
                    gw.close()
                except Exception:
                    pass
        seen_d2_ids: set[int] = set()
        for s1_cli in (d2_bok_client, d2_cag_client, d2_bok_fallback_client):
            if s1_cli is not None and id(s1_cli) not in seen_d2_ids:
                seen_d2_ids.add(id(s1_cli))
                _close_decision2_client_sync(s1_cli)

    turns_done = int(getattr(ep, "turns", 0) or 0)
    if created_gateways:
        turns_done = max(turns_done, int(getattr(created_gateways[-1], "_native_rtc_turns", 0) or 0))
    res_end, res_err = _read_result_status(ep_dir)
    return {
        "mode": (
            "v3_cag"
            if use_cag
            else ("v3_contingency" if use_contingency else ("v3_async" if use_async_rtc else "v3"))
        ),
        "wall_s": round(max(0.0, time.monotonic() - t0), 3),
        "turns": turns_done,
        "end": res_end,
        "error": res_err,
        "record_dir": str(ep_dir) if ep_dir is not None else "",
    }


def play_robodojo(bridge: Any, info: Dict[str, Any], cfg: Dict[str, Any], result_dir: Path) -> Dict[str, Any]:
    """Clean RoboDojo episode entrypoint (`--mode baseline | v3`, plain `Bridge`, zero legacy `duplex`)."""
    from hexashell.runtime.episode import Settings  # type: ignore[import]
    from hexashell.xpl.session import RoboDojoSession  # type: ignore[import]

    settings = Settings.from_config(cfg)
    settings.depth = False
    settings.skills = False
    if os.environ.get("HEXASHELL_HISTORY_REASONING", "1").strip().lower() in ("1", "true", "yes", "on"):
        settings.history_reasoning = True
    if not getattr(settings, "sam3_url", "") and os.environ.get("HEXASHELL_SAM3_URL"):
        settings.sam3_url = os.environ["HEXASHELL_SAM3_URL"]
    mode = str(cfg.get("mode") or os.environ.get("V3_MODE") or "v3").strip().lower()
    if mode not in ("baseline", "v3", "v3_async", "v3_contingency", "v3_cag"):
        mode = "baseline" if mode == "sync_baseline" else "v3"
    return run_episode(
        RoboDojoSession(bridge, info),
        settings,
        Path(result_dir),
        mode=mode,
        endpoints_file=str(cfg.get("endpoints_file") or os.environ.get("V3_ENDPOINTS_FILE") or ""),
        decision2_url=str(cfg.get("decision2_url") or os.environ.get("V3_DECISION2_URL") or ""),
        decision2_model=str(cfg.get("decision2_model") or os.environ.get("V3_DECISION2_MODEL") or "gemini-decision-2"),
        decision2_backend=str(cfg.get("decision2_backend") or ""),
        bok_s1_backend=cfg.get("bok_s1_backend", ""),
        cag_s1_backend=cfg.get("cag_s1_backend", ""),
    )


def make_robodojo_policy_host(cfg: Dict[str, Any]) -> Any:
    """Create a clean XPolicyLab `PolicyHost` routing directly to `robodive_v3.runner.play_robodojo`."""
    import traceback
    from hexashell.xpl.adapter import PolicyHost  # type: ignore[import]

    class _RoboDiveV3PolicyHost(PolicyHost):
        def _episode(self, bridge: Any, info: Dict[str, Any]) -> None:
            try:
                play_robodojo(bridge, info, self.cfg, Path(self.result_dir))
            except Exception:
                print("[RoboDiveV3] episode failed:\n" + traceback.format_exc(), flush=True)
            finally:
                bridge.finish()

    return _RoboDiveV3PolicyHost(cfg)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m robodive_v3.runner", description="RoboDive v3 unified runner (baseline | v3)")
    ap.add_argument("--bench", default="liberopro2", choices=("liberopro2",))
    ap.add_argument("--mode", default="v3", choices=("baseline", "v3", "v3_async", "v3_contingency", "v3_cag"))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-base", default="")
    ap.add_argument("--model", default="sensenova-roborosi-27b")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--budget-s", type=float, default=600.0)
    ap.add_argument("--sam3-url", default="")
    ap.add_argument("--history-reasoning", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sim-python", default="")
    ap.add_argument("--sim-env-file", default="")
    ap.add_argument("--sim-socket", default="")
    ap.add_argument("--egl", default="")
    ap.add_argument("--endpoints-file", default="")
    ap.add_argument(
        "--decision2-backend",
        default="",
        choices=("", "decision2", "cloud", "local_vllm", "vllm_logprobs", "auto", "mock"),
    )
    ap.add_argument(
        "--bok-s1-backend",
        default="",
        choices=("", "decision2", "cloud", "local_vllm", "vllm_logprobs", "auto", "mock"),
    )
    ap.add_argument(
        "--cag-s1-backend",
        default="",
        choices=("", "decision2", "cloud", "local_vllm", "vllm_logprobs", "auto", "mock"),
    )
    ap.add_argument("--decision2-url", default="https://generativelanguage.googleapis.com/v1beta/decisions")
    ap.add_argument("--decision2-model", default="gemini-decision-2")
    ap.add_argument("--decision2-timeout-s", type=float, default=10.0)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    from hexashell.benches.run import make_session  # type: ignore[import]
    from hexashell.runtime.episode import Settings  # type: ignore[import]

    args = build_arg_parser().parse_args(argv)
    settings = Settings(
        api="openai",
        api_base=args.api_base or os.environ.get("HEXASHELL_API_BASE", "http://127.0.0.1:18400/v1"),
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_turns=int(args.max_turns),
        budget_s=float(args.budget_s),
        sam3_url=args.sam3_url or os.environ.get("HEXASHELL_SAM3_URL", ""),
        history_reasoning=bool(args.history_reasoning),
        depth=False,
        skills=False,
    )
    for item in args.overrides:
        if "=" in item:
            k, v = item.split("=", 1)
            k = k.strip()
            if hasattr(settings, k):
                cur = getattr(settings, k)
                if isinstance(cur, bool):
                    setattr(settings, k, v.strip().lower() in ("1", "true", "yes", "on"))
                elif isinstance(cur, int):
                    setattr(settings, k, int(v))
                elif isinstance(cur, float):
                    setattr(settings, k, float(v))
                else:
                    setattr(settings, k, v)
    settings.depth = False
    settings.skills = False

    session = make_session(
        "liberopro2",
        args.task,
        args.seed,
        python=args.sim_python or None,
        env_file=args.sim_env_file or None,
        egl=args.egl or None,
    )
    if args.sim_socket:
        session.sim_socket = args.sim_socket

    summary = run_episode(
        session,
        settings,
        Path(args.out),
        mode=args.mode,
        endpoints_file=args.endpoints_file,
        decision2_url=args.decision2_url,
        decision2_model=args.decision2_model,
        decision2_backend=args.decision2_backend,
        bok_s1_backend=args.bok_s1_backend,
        cag_s1_backend=args.cag_s1_backend,
        decision2_timeout_s=args.decision2_timeout_s,
    )
    print(json.dumps(summary, ensure_ascii=False))
    if summary.get("end") == "error" or int(summary.get("turns", 0) or 0) == 0:
        if summary.get("error"):
            print(f"[RoboDiveV3] Episode failed (end={summary.get('end')} turns={summary.get('turns')}): {summary['error']}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "PreemptibleSessionProxy",
    "RoboticProgressLedger",
    "build_arg_parser",
    "local_vllm_parity_context",
    "patch_episode_gateway",
    "play_robodojo",
    "resolve_endpoints",
    "run_episode",
]
