"""Unified clean `robodive_v3` episode runner (`--mode baseline | v3`, 0-line `hexashell/` diff).

Executes upstream `hexashell.runtime.episode.Episode(session, settings, result_dir).run()` directly
with ZERO legacy `robodive_v2/duplex` or `StreamingGateway` interception:
- `--mode baseline`: verbatim upstream HexaShell `Episode` + `local_vllm_parity_context`.
- `--mode v3`: injects `robodive_v3.gateway.AgenticRtcGateway` via scoped `patch_episode_gateway`,
  preserving byte-identical prompt/tools/session/REPL parity while enabling K-way racing, order-stat
  perception trimming, pure-RGB `TCP -> target` visual BoK, and read-only `dry_run=True` IK pre-screen.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import json
import math
import numbers
import os
import re
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence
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


@contextlib.contextmanager
def local_vllm_parity_context(settings: Any) -> Iterator[None]:
    """Ensure identical official SenseNova-RoboRSI-27B sampling & API cheatsheet for both baseline and v3."""
    model = str(getattr(settings, "model", "") or "")
    api_base = str(getattr(settings, "api_base", "") or "")
    if not is_local_vllm_model(model=model, api_base=api_base):
        yield
        return

    import hexashell.runtime.episode as _ep_mod  # type: ignore[import]
    _cards = _ep_mod.cards
    import hexashell.runtime.llm as _llm  # type: ignore[import]

    orig_body = _llm.Gateway.body
    orig_sys_prompt = _cards.system_prompt

    def _wrapped_body(gw_self: Any, messages: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        clean_msgs = _sanitize_messages_tool_calls(messages) if isinstance(messages, list) else messages
        body = orig_body(gw_self, clean_msgs, *args, **kwargs)
        body.setdefault("temperature", OFFICIAL_ROBORSI_TEMPERATURE)
        body.setdefault("top_p", OFFICIAL_ROBORSI_TOP_P)
        body.setdefault("top_k", OFFICIAL_ROBORSI_TOP_K)
        if not body.get("max_tokens"):
            body["max_tokens"] = OFFICIAL_ROBORSI_MAX_TOKENS
        eff = str(getattr(gw_self, "reasoning_effort", None) or body.get("reasoning_effort") or "medium").strip().lower()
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
        if HEXASHELL_API_CHEATSHEET.strip() not in base:
            return base.rstrip() + "\n" + HEXASHELL_API_CHEATSHEET
        return base

    _llm.Gateway.body = _wrapped_body  # type: ignore[method-assign]
    _cards.system_prompt = _wrapped_sys_prompt  # type: ignore[assignment]
    try:
        yield
    finally:
        _llm.Gateway.body = orig_body  # type: ignore[method-assign]
        _cards.system_prompt = orig_sys_prompt  # type: ignore[assignment]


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
                        # #39 fleet-wide fix: accept BOTH "url" and "base_url" (used by A800/5000P/Yinhe configs!)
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
    where the robot actually moved and did not drop, refuse, or report hard-failure markers in `why`/`notes` (v3.8.1 `#577`/`#582`)."""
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
# #38 Gate-2 guardrail: passive read-only status/geometry queries do NOT discover new objects or mutate sim,
# so they preserve warm in-flight S2/contingency waves during a motion cell (`goto(); print(robot.state())`).
_PASSIVE_READONLY_OPS = frozenset({"state", "image", "task", "camera"})


class _InFlightPreempt(Exception):
    """Internal control-flow signal raised cleanly after `Driver.transmit()` when fixed-frequency S1 preempts a move."""

    def __init__(self, decision: Any, *, steps_taken: int = 0) -> None:
        super().__init__(str(getattr(decision, "action", "preempt")))
        self.decision = decision
        self.steps_taken = int(steps_taken)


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
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        in_motion_overlay_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        chunk_m: Optional[float] = None,
        max_chunks: Optional[int] = None,
        max_switches_per_goto: int = 3,
        inflight_sample_period_s: Optional[float] = None,
        keep_mc_on_partial_move: Optional[bool] = None,
    ) -> None:
        self._session = session
        self._streamer_getter = streamer_getter
        self._contingency_getter = contingency_getter
        self._cag_getter = cag_getter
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
    ) -> None:
        if cag is None:
            return
        t_end = time.monotonic()
        if not exc_raised and not _is_session_over(self._session):
            self._sample_live_slot(None, arm=arm, motion_seq=m_seq, is_in_motion=False)
        if exc_raised or early_stopped:
            try:
                cag.on_motion_exception("early_stop" if early_stopped else ("episode_end" if _is_session_over(self._session) else "motion_exception"))
            except Exception:
                pass
        elif _is_recoverable_partial_move(res, early_stopped=early_stopped, exc_raised=exc_raised):
            try:
                cag.on_partial_move()
            except Exception:
                pass
        try:
            steps = int(getattr(res, "steps", 0) or 0) if res is not None else 0
            reached = getattr(res, "reached", None) if res is not None else None
            blocked = getattr(res, "blocked", None) if res is not None else None
            holding_after = getattr(res, "holding", None) if res is not None else None
            if holding_after is None and not exc_raised and not _is_session_over(self._session):
                holding_after = self._read_holding_and_arms(arm=arm)[0]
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
        # v3.8.1 (#577): If an earlier sub-motion in THIS SAME cell ended in a partial move where
        # wave invalidation was deferred, strictly invalidate that stale wave now before sub-motion 2 starts fresh!
        cur_tseq = int(getattr(prep, "_current_turn_seq", 0))
        if self._partial_move_turn_seq == cur_tseq and cur_tseq >= 0:
            self._partial_move_turn_seq = -1
            force_restart = True
            try:
                prep.invalidate_wave()
            except Exception:
                pass
        # Cell-level wave lifecycle (#36) & v3.8 Early-Launch MC handoff (#472 P1-02):
        # Single atomic check-and-confirm keeps warm/early wave alive across sub-motions without race windows;
        # falls through to `start_wave()` if no live/ready wave exists for the current turn!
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
    ) -> Iterator[None]:
        """Hook `RoboDojoSession.host.driver.transmit` (0-line `hexashell/` diff) for true mid-motion RGB sampling + O(1) preemption."""
        host = getattr(self._session, "host", None)
        driver = getattr(host, "driver", None) if host is not None else None
        orig_transmit = getattr(driver, "transmit", None) if driver is not None else None
        if not callable(orig_transmit) or getattr(driver, "pair", None) is not None:
            yield
            return

        last_sample_ts = time.monotonic()
        steps_taken = 0
        eff_arm = arm if arm in ("left", "right") else None

        def _wrapped_transmit(joints: Any = None) -> Any:
            nonlocal last_sample_ts, steps_taken
            snap = orig_transmit(joints)
            steps_taken += 1
            now = time.monotonic()
            if (now - last_sample_ts) >= self._inflight_sample_period_s:
                last_sample_ts = self._publish_in_step_robodojo_obs(streamer, host, driver, eff_arm)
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
                    # Lock command to current live joint angles so the arm holds pose cleanly instead of pushing on
                    try:
                        if eff_arm is not None and eff_arm in driver.now.arms:
                            driver.command[eff_arm] = driver.now.arms[eff_arm].joints.copy()
                        else:
                            for ak in driver.rig.arms:
                                if ak in driver.now.arms:
                                    driver.command[ak] = driver.now.arms[ak].joints.copy()
                    except Exception:
                        pass
                    raise _InFlightPreempt(preempt, steps_taken=steps_taken)
            return snap

        driver.transmit = _wrapped_transmit
        try:
            yield
        finally:
            driver.transmit = orig_transmit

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

    def _confirm_preempt_safe(self, streamer: Any, decision: Any) -> None:
        if decision is not None and hasattr(streamer, "confirm_preemption"):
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
        if hasattr(streamer, "update_active_motion"):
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
        arm = self._extract_op_arm(op, args, kwargs)
        call_idx = self._advance_cell_motion_idx(streamer if streamer is not None else (prep if prep is not None else cag))
        tcp = self._read_tcp_xyz(arm=arm)
        anchor = tcp if tcp is not None else (0.0, 0.0, 0.0)
        summary = self._build_op_summary(op, args, kwargs, arm, anchor if op == "goto" else None)
        m_t0 = time.monotonic()
        m_seq = m_cell_idx = m_turn_seq = 0
        m_source = ""
        if cag is not None:
            m_seq, m_cell_idx, m_turn_seq, m_source = cag.next_motion_seq()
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

        # Wave-v3.3/v3.4 (#38/#42/#52/#53):
        # 1. Post-motion plain `robot.look()` inside a motion cell (no crop/zoom/marks/masks/grid; returns NO 3D coords,
        #    only refreshes RGB images that S1 Decision2 already sees!) preserves warm S2/contingency waves & publishes fresh RGB.
        # 2. Passive read-only queries (`state`/`image`/`task`/`camera`) preserve warm waves.
        # 3. Pure perception `look()`, annotated/cropped `look(...)`, coordinate discovery ops (`find`/`measure`/
        #    `look_crop`/`to_world`/`to_pixel`/`things`), `wait`, and failed `look()` ALWAYS reset `_cell_motion_idx` & hard-flush!
        if op not in _MOTION_OPS:
            if op == "look" and not any(kwargs.get(k) for k in ("crop", "zoom", "marks", "masks", "grid")):
                owner = streamer if streamer is not None else (prep if prep is not None else cag)
                cur_tseq = int(getattr(owner, "_current_turn_seq", 0))
                prep_tseq = int(getattr(prep, "_current_turn_seq", cur_tseq)) if prep is not None else cur_tseq
                has_pm_fn = getattr(prep, "has_partial_move_wave", None) if prep is not None else None
                partial_active = (
                    (self._partial_move_turn_seq == prep_tseq and prep_tseq >= 0)
                    or bool(callable(has_pm_fn) and has_pm_fn(prep_tseq))
                )
                # #582 P1-1: Never preserve a partial-move wave across ANY post-motion `look()`!
                if (not partial_active) and self._cell_turn_seq == cur_tseq and self._cell_motion_idx > 0:
                    try:
                        res_look = self._session.dispatch(name, args, kwargs)
                    except BaseException:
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
                self._cell_motion_idx = 0
                self._partial_move_turn_seq = -1
                if streamer is not None:
                    self._stop_motion_safe(streamer, keep_fresh=False, drain_inflight=False)
                if prep is not None:
                    prep.invalidate_wave()
                if cag is not None:
                    cag.on_non_motion_op(op)
            try:
                return self._session.dispatch(name, args, kwargs)
            except BaseException:
                if cag is not None:
                    cag.on_motion_exception("passive_op_exc")
                raise

        if op != "goto":
            return self._run_tool_with_async_overlap(name, args, kwargs, streamer, prep=prep, cag=cag)

        parsed = self._parse_goto_target(args, kwargs)
        if parsed is None:
            return self._run_tool_with_async_overlap(name, args, kwargs, streamer, prep=prep, cag=cag)
        arm, target_xyz = parsed

        tcp = self._read_tcp_xyz(arm=arm)
        if tcp is None:
            return self._run_tool_with_async_overlap(name, args, kwargs, streamer, prep=prep, cag=cag)

        call_idx = self._advance_cell_motion_idx(streamer if streamer is not None else (prep if prep is not None else cag))
        is_between_call = call_idx >= 1
        switches_done = 0
        dist = math.dist(tcp, target_xyz)
        dz = target_xyz[2] - tcp[2]

        if self._chunk_m <= 0.0 or self._max_chunks <= 1 or dist <= self._chunk_m:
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

            if streamer is not None and is_between_call:
                decision = self._eval_in_motion_safe(
                    streamer,
                    eff_target,
                    cur_angles,
                    active_obs_ts=active_obs_ts,
                    arm=arm,
                    between_call=True,
                    active_summary=self._build_op_summary("goto", eff_args, eff_kw, arm, eff_target),
                )
                act = str(getattr(decision, "action", "continue_active") or "continue_active")
                if act in ("early_stop", "slow_thinking"):
                    self._stop_motion_safe(streamer, keep_fresh=False, drain_inflight=False)
                    if prep is not None:
                        self._partial_move_turn_seq = -1
                        prep.record_motion_outcome(success=False, early_stopped=True)
                        prep.invalidate_wave()
                    return self._make_early_stop_move(arm, tcp, cur_angles, eff_target, steps=0)
                if act == "switch" and switches_done < self._max_switches:
                    new_pt, new_ang, new_ts = self._extract_switch_pose(decision)
                    if new_pt is not None and self._validate_switch_ik(new_pt, new_ang, arm):
                        eff_target = new_pt
                        eff_kw.pop("grip", None)
                        eff_kw.pop("xyz", None)
                        eff_kw.pop("arm", None)
                        if new_ang is not None:
                            cur_angles = new_ang
                            eff_kw["pitch"], eff_kw["yaw"], eff_kw["roll"] = cur_angles
                        active_obs_ts = new_ts
                        eff_args = (arm, list(eff_target)) if (self._is_dual and arm is not None) else (list(eff_target),)
                        switches_done += 1

            early_stopped = False
            exc_raised = False
            res = None
            act_summary = self._build_op_summary("goto", eff_args, eff_kw, arm, eff_target)
            m_t0 = time.monotonic()
            m_seq = m_cell_idx = m_turn_seq = 0
            m_source = ""
            if cag is not None:
                m_seq, m_cell_idx, m_turn_seq, m_source = cag.next_motion_seq()
                self._sample_live_slot(None, arm=arm, motion_seq=m_seq, active_summary=act_summary, is_in_motion=True)
            if prep is not None:
                self._start_contingency_wave(
                    prep,
                    slot,
                    op_name="goto",
                    move_dist_m=math.dist(tcp, eff_target),
                    delta_z_m=(eff_target[2] - tcp[2]),
                    has_grip_arg=(eff_kw.get("grip") is not None),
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
            try:
                while not _is_session_over(self._session):
                    try:
                        if streamer is not None or cag is not None:
                            with self._mid_motion_step_hook(
                                streamer,
                                arm,
                                can_switch_fn=lambda: switches_done < self._max_switches,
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
                                    eff_kw.pop("xyz", None)
                                    eff_kw.pop("arm", None)
                                    if new_ang is not None:
                                        cur_angles = new_ang
                                        eff_kw["pitch"], eff_kw["yaw"], eff_kw["roll"] = cur_angles
                                    active_obs_ts = new_ts
                                    eff_args = (arm, list(eff_target)) if (self._is_dual and arm is not None) else (list(eff_target),)
                                    switches_done += 1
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
        if cag is not None:
            m_seq, m_cell_idx, m_turn_seq, m_source = cag.next_motion_seq()
            self._sample_live_slot(None, arm=arm, motion_seq=m_seq, active_summary=chunk_summary, is_in_motion=True)
        last_move: Any = None
        early_stopped = False
        exc_raised = False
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
                    chunk_args: tuple = (arm, wp) if (self._is_dual and arm is not None) else (wp,)
                    try:
                        if streamer is not None or cag is not None:
                            with self._mid_motion_step_hook(
                                streamer,
                                arm,
                                can_switch_fn=lambda: switches_done < self._max_switches,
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
                    if _is_session_over(self._session) or bool(getattr(last_move, "dropped", False)) or bool(getattr(last_move, "blocked", False)):
                        stopped = True
                        break
                    if streamer is not None:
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
            if streamer is not None and not early_stopped and hasattr(streamer, "poll_preemption"):
                post_p = streamer.poll_preemption(clear=True)
                if post_p is not None and str(getattr(post_p, "action", "")) in ("early_stop", "slow_thinking"):
                    self._confirm_preempt_safe(streamer, post_p)
                    early_stopped = True
            if streamer is not None and not early_stopped and hasattr(streamer, "reset_early_stop_streak"):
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
    decision2_timeout_s: Optional[float] = None,
    async_transport: Any = None,
    decision2_transport: Any = None,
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
    use_async_rtc = (eff_mode in ("v3_async", "v3_contingency")) or use_contingency or (
        eff_mode == "v3" and os.environ.get("RTC_V32_ASYNC", "").strip().lower() in ("1", "true", "yes", "on")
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

    d2_client: Optional[Decision2Client] = None
    d2_init_ok = False
    d2_init_error = ""
    if d2_url or d2_backend in ("mock", "local_vllm", "vllm_logprobs", "auto"):
        try:
            d2_cfg = Decision2Config(
                url=d2_url,
                model=d2_model,
                backend=d2_backend,
                timeout_s=eff_d2_timeout,
                local_fallback_bases=tuple(endpoint_urls),
                local_fallback_model=str(getattr(settings, "model", "") or ""),
            )
            d2_client = Decision2Client(d2_cfg, transport=decision2_transport)
            d2_init_ok = True
        except Exception as exc:
            d2_client = None
            d2_init_ok = False
            d2_init_error = type(exc).__name__

    overlay_fn = build_session_rgb_overlay_renderer(session)
    contingency_overlay_fn = (
        build_session_contingency_overlay_renderer(session) if (use_contingency or use_cag) else None
    )
    in_motion_overlay_fn = build_session_in_motion_overlay_renderer(session) if use_async_rtc else None
    ik_check_fn = build_session_ik_checker(session)
    state_reader_fn = _build_session_state_reader(session) if (use_async_rtc or use_contingency or use_cag) else None
    created_gateways: List[AgenticRtcGateway] = []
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
            ik_check_fn=ik_check_fn,
            in_motion_overlay_fn=in_motion_overlay_fn,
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
            decision2_client=d2_client,
            decision2_init_ok=d2_init_ok,
            decision2_init_error=d2_init_error,
            render_overlay_fn=overlay_fn,
            render_contingency_overlay_fn=contingency_overlay_fn,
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

    try:
        with local_vllm_parity_context(settings):
            with patch_episode_gateway(_gateway_factory):
                ep = Episode(ep_session, settings, Path(result_dir))
                ep.run()
    finally:
        rec = getattr(ep, "rec", None)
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
        if d2_client is not None and hasattr(d2_client, "close"):
            try:
                res = d2_client.close()
                if inspect.iscoroutine(res):
                    try:
                        asyncio.run(res)
                    except RuntimeError:
                        res.close()
            except Exception:
                pass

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
    "build_arg_parser",
    "local_vllm_parity_context",
    "patch_episode_gateway",
    "play_robodojo",
    "resolve_endpoints",
    "run_episode",
]
