"""RoboDive v3.3 High-Frequency Decoupled Async Trajectory Streamer & Fixed-Frequency In-Flight Visual Discriminator.

Strictly thread-safe (zero simulator calls from background threads):
- Main thread publishes immutable `LatestObsSlot` snapshots (pure RGB + TCP + stateless pinhole projectors + wire messages).
- Background driver runs TWO truly decoupled fixed-frequency async loops during physical motion (ZERO stop-and-wait):
  1. `_bg_s2_stagger_loop`: dispatches S2 trajectory generation at fixed interval `stagger_s`, never waiting for S1.
  2. `_bg_inflight_discrim_loop`: dispatches S1 (Decision2) visual arbitration at independent fixed interval
     `inflight_discrim_period_s` (with hard per-request timeout, fallback `continue_active`), rendering pure-RGB
     overlays in memory from `LatestObsSlot` and publishing preemption verdicts (`switch` / `early_stop` / `slow_thinking`).
- Main thread polls `poll_preemption()` in O(1) (at mid-motion control steps on RoboDojo or at call/chunk boundaries)
  and runs zero-step-tax between-call `evaluate_in_motion(...)` checks between consecutive motion primitives.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import ssl
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx
import numpy as np
from PIL import Image

from hexashell.runtime.llm import Reply, _whole, read_usage
from robodive_v3.admission import LoadAdmissionController
from robodive_v3.vision_ik import render_in_motion_overlay_from_slot


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, float(default))
    try:
        v = float(raw)
        return max(minimum, v) if math.isfinite(v) else max(minimum, float(default))
    except ValueError:
        return max(minimum, float(default))


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, int(default))
    try:
        return max(minimum, int(raw))
    except ValueError:
        return max(minimum, int(default))


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _encode_rgb_data_url(img: Any, *, quality: int = 88) -> Optional[str]:
    if img is None:
        return None
    pil_img: Optional[Image.Image] = None
    if isinstance(img, Image.Image):
        pil_img = img.convert("RGB")
    elif isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] >= 3:
        arr = img[:, :, :3]
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if float(np.nanmax(arr)) <= 1.0 + 1e-6 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr).convert("RGB")
    if pil_img is None:
        return None
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality))
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass(frozen=True)
class LatestObsSlot:
    """Immutable observation snapshot published ONLY by the main thread."""

    obs_ts: float
    primary_rgb: Any = None
    wrist_rgb: Any = None
    left_wrist_rgb: Any = None
    tcp_xyz: Optional[Tuple[float, float, float]] = None
    task_description: str = ""
    conv_wire: Tuple[Dict[str, Any], ...] = ()
    tools: Tuple[Dict[str, Any], ...] = ()
    projectors: Optional[Mapping[str, Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]]]] = None


@dataclass(frozen=True)
class FreshCandidate:
    """Validated candidate produced asynchronously from a fresh in-motion RGB observation."""

    obs_ts: float
    created_at: float
    reply: Reply
    kind: str  # "action" | "perception"
    code: str
    targets_xyz: Tuple[Tuple[float, float, float], ...] = ()
    angles_deg: Optional[Tuple[float, float, float]] = None
    arm: Optional[str] = None
    reasoning_tokens: int = 0
    endpoint_url: str = ""
    turn_seq: int = 0
    motion_seq: int = 0


@dataclass(frozen=True)
class InMotionDecision:
    """Online visual arbitration verdict (`continue_active` | `switch` | `early_stop` | `slow_thinking`)."""

    action: str  # "continue_active" | "early_stop" | "switch" | "slow_thinking"
    candidate: Optional[FreshCandidate] = None
    target_xyz: Optional[Tuple[float, float, float]] = None
    angles: Optional[Tuple[float, float, float]] = None
    prob: float = 0.0
    margin: float = 0.0
    timed_out: bool = False
    reason: str = ""
    source: str = "boundary"  # "inflight_bg" | "between_call" | "boundary"
    obs_ts: float = 0.0


class FreshCandidatePool:
    """Thread-safe pool of background-generated candidates, ordered newest `obs_ts` first."""

    def __init__(self, *, max_size: int = 12) -> None:
        self._max_size = max(2, int(max_size))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._items: List[FreshCandidate] = []
        self._min_accepted_obs_ts: float = 0.0

    def put(self, cand: FreshCandidate) -> bool:
        with self._cond:
            if cand.obs_ts <= self._min_accepted_obs_ts:
                return False
            self._items.append(cand)
            self._items.sort(key=lambda c: (c.obs_ts, c.created_at), reverse=True)
            if len(self._items) > self._max_size:
                self._items = self._items[: self._max_size]
            self._cond.notify_all()
            return True

    def notify_all(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def wait_for_update(self, timeout: float) -> None:
        with self._cond:
            self._cond.wait(timeout=max(0.001, float(timeout)))

    def get_fresh(
        self,
        *,
        min_obs_ts: float = 0.0,
        max_age_s: float = 4.0,
        max_obs_age_s: float = 8.0,
        kind: Optional[str] = None,
        required_turn_seq: Optional[int] = None,
        limit: int = 3,
        now_ts: Optional[float] = None,
    ) -> List[FreshCandidate]:
        now = time.monotonic() if now_ts is None else float(now_ts)
        eff_obs_age = float(max_obs_age_s) if max_obs_age_s > 0.0 else 0.0
        with self._lock:
            out: List[FreshCandidate] = []
            for c in self._items:
                if c.obs_ts <= min_obs_ts:
                    continue
                if required_turn_seq is not None and c.turn_seq != required_turn_seq:
                    continue
                if max_age_s > 0.0 and (now - c.created_at) > max_age_s:
                    continue
                if eff_obs_age > 0.0 and (now - c.obs_ts) > eff_obs_age:
                    continue
                if kind is not None and c.kind != kind:
                    continue
                out.append(c)
                if len(out) >= limit:
                    break
            return out

    def evict_up_to(self, obs_ts: float) -> None:
        """Advance monotonic watermark and evict all candidates with `c.obs_ts <= obs_ts`."""
        with self._cond:
            self._min_accepted_obs_ts = max(self._min_accepted_obs_ts, float(obs_ts))
            self._items = [c for c in self._items if c.obs_ts > self._min_accepted_obs_ts]

    def reset_for_turn(self, plan_ts: float) -> None:
        """Reset pool for a new turn, advancing watermark to `plan_ts`."""
        with self._cond:
            self._min_accepted_obs_ts = max(self._min_accepted_obs_ts, float(plan_ts))
            self._items.clear()
            self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class AsyncTrajectoryStreamer:
    """Decoupled fixed-frequency background S2 trajectory generator + fixed-frequency S1 in-flight visual discriminator."""

    def __init__(
        self,
        *,
        endpoints: Sequence[str],
        api_key: str,
        body_builder: Callable[[List[Dict[str, Any]], List[Dict[str, Any]], str], Dict[str, Any]],
        pieces_factory: Callable[[], Any],
        classify_fn: Callable[..., Any],
        history_bindings_fn: Callable[[Sequence[Mapping[str, Any]]], Dict[str, Any]],
        run_coro_fn: Callable[[Any], Any],
        decision2_client: Any = None,
        admission: Optional[LoadAdmissionController] = None,
        stagger_s: Optional[float] = None,
        bg_max_inflight: Optional[int] = None,
        switch_min_prob: Optional[float] = None,
        switch_margin: Optional[float] = None,
        stop_min_prob: Optional[float] = None,
        slow_thinking_min_prob: Optional[float] = None,
        slow_thinking_after_early_stops: Optional[int] = None,
        bok_timeout_s: Optional[float] = None,
        inflight_discrim_enabled: Optional[bool] = None,
        inflight_discrim_period_s: Optional[float] = None,
        inflight_d2_timeout_s: Optional[float] = None,
        inflight_d2_max_inflight: Optional[int] = None,
        inflight_allow_no_cand_monitor: Optional[bool] = None,
        bg_s2_enabled: bool = True,
        inflight_drain_s: Optional[float] = None,
        drain_keep_n: Optional[int] = None,
        inflight_min_elapsed_s: Optional[float] = None,
        stream: bool = True,
        ca_file: Optional[str] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._endpoints = list(endpoints)
        self._api_key = api_key
        self._body_builder = body_builder
        self._pieces_factory = pieces_factory
        self._classify_fn = classify_fn
        self._history_bindings_fn = history_bindings_fn
        self._run_coro_fn = run_coro_fn
        self._decision2_client = decision2_client
        self._admission = admission
        self._stream = bool(stream)
        self._bg_s2_enabled = bool(bg_s2_enabled)
        self._ca_file = ca_file
        self._async_transport = async_transport

        self._stagger_s = max(0.05, float(stagger_s)) if stagger_s is not None else _env_float("RTC_V32_STAGGER_S", 0.6, minimum=0.05)
        self._bg_max_inflight = max(1, int(bg_max_inflight)) if bg_max_inflight is not None else _env_int("RTC_V32_BG_MAX_INFLIGHT", 3, minimum=1)
        self._switch_min_prob = max(0.0, float(switch_min_prob)) if switch_min_prob is not None else _env_float("RTC_V32_SWITCH_MIN_PROB", 0.45, minimum=0.0)
        self._switch_margin = max(0.0, float(switch_margin)) if switch_margin is not None else _env_float("RTC_V32_SWITCH_MARGIN", 0.12, minimum=0.0)
        if stop_min_prob is not None:
            self._stop_min_prob = max(0.0, float(stop_min_prob))
        elif os.environ.get("RTC_V33_STOP_MIN_PROB", "").strip():
            self._stop_min_prob = _env_float("RTC_V33_STOP_MIN_PROB", 0.80, minimum=0.0)
        else:
            self._stop_min_prob = _env_float("RTC_V32_STOP_MIN_PROB", 0.80, minimum=0.0)
        self._slow_thinking_min_prob = (
            max(0.0, float(slow_thinking_min_prob))
            if slow_thinking_min_prob is not None
            else _env_float("RTC_V33_SLOW_THINKING_MIN_PROB", 0.60, minimum=0.0)
        )
        self._slow_thinking_after_es = (
            max(1, int(slow_thinking_after_early_stops))
            if slow_thinking_after_early_stops is not None
            else _env_int("RTC_V33_SLOW_THINKING_AFTER_ES", 2, minimum=1)
        )
        self._bok_timeout_s = max(0.05, float(bok_timeout_s)) if bok_timeout_s is not None else _env_float("RTC_DECISION2_BOK_TIMEOUT_S", 10.0, minimum=0.05)
        self._inflight_discrim_enabled = (
            bool(inflight_discrim_enabled)
            if inflight_discrim_enabled is not None
            else _env_bool("RTC_V33_INFLIGHT_DISCRIM", True)
        )
        self._inflight_discrim_period_s = (
            max(0.05, float(inflight_discrim_period_s))
            if inflight_discrim_period_s is not None
            else _env_float("RTC_V33_INFLIGHT_DISCRIM_PERIOD_S", 1.0, minimum=0.05)
        )
        # Default 2.0s works over KML/Yinhe Decision2 proxy RTT (~700-1500ms) while honoring sub-500ms (e.g. 0.25s) cleanly!
        self._inflight_d2_timeout_s = (
            max(0.05, float(inflight_d2_timeout_s))
            if inflight_d2_timeout_s is not None
            else _env_float("RTC_V33_INFLIGHT_D2_TIMEOUT_S", 2.0, minimum=0.05)
        )
        self._inflight_d2_max_inflight = (
            max(1, int(inflight_d2_max_inflight))
            if inflight_d2_max_inflight is not None
            else _env_int("RTC_V33_INFLIGHT_D2_MAX_INFLIGHT", 2, minimum=1)
        )
        self._inflight_allow_no_cand_monitor = (
            bool(inflight_allow_no_cand_monitor)
            if inflight_allow_no_cand_monitor is not None
            else _env_bool("RTC_V33_INFLIGHT_NO_CAND_MONITOR", False)
        )
        self._inflight_drain_s = max(0.0, float(inflight_drain_s)) if inflight_drain_s is not None else _env_float("RTC_V32_INFLIGHT_DRAIN_S", 4.0, minimum=0.0)
        self._drain_keep_n = max(1, int(drain_keep_n)) if drain_keep_n is not None else _env_int("RTC_V32_DRAIN_KEEP_N", 2, minimum=1)
        self._inflight_min_elapsed_s = max(0.0, float(inflight_min_elapsed_s)) if inflight_min_elapsed_s is not None else _env_float("RTC_V32_INFLIGHT_MIN_ELAPSED_S", 0.10, minimum=0.0)

        self._obs_lock = threading.Lock()
        self._latest_obs: Optional[LatestObsSlot] = None
        self._active_motion_info: Optional[Dict[str, Any]] = None
        self._pool = FreshCandidatePool(max_size=12)

        self._bg_lock = threading.Lock()
        self._bg_spawn_stop_evt: Optional[threading.Event] = None
        self._bg_hard_stop_evt: Optional[threading.Event] = None
        self._bg_thread: Optional[threading.Thread] = None
        self._bg_turn_seq: int = 0
        self._draining_entries: List[Tuple[threading.Thread, threading.Event, threading.Event, int]] = []
        self._inflight_lock = threading.Lock()
        self._inflight_meta: Dict[int, Tuple[float, float, int]] = {}  # req_id -> (started_at, obs_ts, turn_seq)
        self._req_seq: int = 0
        self._ep_cursor = 0
        self._current_turn_seq: int = 0
        self._active_reply_code: str = ""
        self._turn_plan_ts: float = 0.0
        self._last_motion_turn_seq: int = -1
        self._motion_seq: int = 0

        # Non-blocking preemption slot populated by `_bg_inflight_discrim_loop`
        self._preempt_lock = threading.Lock()
        self._pending_preempt: Optional[InMotionDecision] = None
        self._pending_preempt_motion_seq: int = 0
        self._pending_preempt_obs_ts: float = 0.0
        self._slow_thinking_requested: bool = False
        self._consec_early_stops: int = 0

        # Observer hooks for downstream extensions (e.g. Track 2 `S2-Serves-S1` ContingencyPreparer)
        self._hooks_lock = threading.Lock()
        self._motion_start_hooks: List[Callable[[Dict[str, Any], Optional[LatestObsSlot]], None]] = []
        self._motion_obs_hooks: List[Callable[[LatestObsSlot], None]] = []
        self._motion_stop_hooks: List[Callable[[bool, bool], None]] = []

        # Non-silent telemetry counters
        self._tel_lock = threading.Lock()
        self._bg_stagger_requests = 0
        self._bg_fresh_candidates = 0
        self._in_motion_d2_checks = 0
        self._in_motion_d2_ok = 0
        self._in_motion_d2_errors = 0
        self._inflight_discrim_bg_calls = 0
        self._inflight_discrim_timeouts = 0
        self._in_motion_switches = 0
        self._in_motion_early_stops = 0
        self._inflight_slow_thinking = 0
        self._inflight_early_stop_saved = 0
        self._inflight_early_stop_steps_saved = 0
        self._inflight_wall_saved_s = 0.0
        self._in_motion_between_call_checks = 0
        self._in_motion_between_call_switches = 0
        self._micro_chunks_executed = 0

    def register_motion_hook(
        self,
        *,
        on_start: Optional[Callable[[Dict[str, Any], Optional[LatestObsSlot]], None]] = None,
        on_obs: Optional[Callable[[LatestObsSlot], None]] = None,
        on_stop: Optional[Callable[[bool, bool], None]] = None,
    ) -> None:
        """Register read-only lifecycle observer hooks (e.g. for `S2-Serves-S1` contingency prep)."""
        with self._hooks_lock:
            if on_start is not None:
                self._motion_start_hooks.append(on_start)
            if on_obs is not None:
                self._motion_obs_hooks.append(on_obs)
            if on_stop is not None:
                self._motion_stop_hooks.append(on_stop)

    def update_context(
        self,
        conv_wire: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        task_description: str = "",
        turn_seq: Optional[int] = None,
        active_reply_code: Optional[str] = None,
    ) -> None:
        """Push latest conversation wire messages, tools & active cell code from `gateway.ask()` (BUG-V3.2-1/#94/#95)."""
        cw = tuple(dict(m) for m in conv_wire)
        tl = tuple(dict(t) for t in tools)
        turn_advanced = False
        new_tseq = self._current_turn_seq
        with self._obs_lock:
            if active_reply_code is not None:
                self._active_reply_code = str(active_reply_code)
            if turn_seq is not None:
                tseq_int = int(turn_seq)
                if tseq_int != self._current_turn_seq:
                    turn_advanced = True
                self._current_turn_seq = tseq_int
                new_tseq = tseq_int
                if turn_advanced or self._turn_plan_ts <= 0.0:
                    self._turn_plan_ts = time.monotonic()
            plan_ts = self._turn_plan_ts
            prev = self._latest_obs
            self._latest_obs = LatestObsSlot(
                obs_ts=prev.obs_ts if prev is not None else time.monotonic(),
                primary_rgb=prev.primary_rgb if prev is not None else None,
                wrist_rgb=prev.wrist_rgb if prev is not None else None,
                left_wrist_rgb=prev.left_wrist_rgb if prev is not None else None,
                tcp_xyz=prev.tcp_xyz if prev is not None else None,
                task_description=task_description or (prev.task_description if prev is not None else ""),
                conv_wire=cw,
                tools=tl,
                projectors=prev.projectors if prev is not None else None,
            )
        if turn_advanced:
            self._cancel_draining_threads(except_turn_seq=new_tseq)
            self._pool.reset_for_turn(plan_ts)
            self.clear_pending_preemption()

    def publish_obs(self, slot: LatestObsSlot) -> None:
        """Called ONLY by the main thread to publish a fresh immutable observation.

        Never pairs stale previous RGB frames or camera projectors with a new `obs_ts`.
        """
        has_live_rgb = (
            slot.primary_rgb is not None
            or slot.wrist_rgb is not None
            or slot.left_wrist_rgb is not None
        )
        with self._obs_lock:
            prev = self._latest_obs
            if not has_live_rgb and prev is not None:
                # Ignore empty-RGB slots so we never advance obs_ts over recycled stale frames
                return
            if prev is not None and (not slot.conv_wire or not slot.tools or not slot.task_description):
                slot = LatestObsSlot(
                    obs_ts=slot.obs_ts,
                    primary_rgb=slot.primary_rgb,
                    wrist_rgb=slot.wrist_rgb,
                    left_wrist_rgb=slot.left_wrist_rgb,
                    tcp_xyz=slot.tcp_xyz,
                    task_description=slot.task_description or prev.task_description,
                    conv_wire=slot.conv_wire if slot.conv_wire else prev.conv_wire,
                    tools=slot.tools if slot.tools else prev.tools,
                    projectors=slot.projectors,
                )
            self._latest_obs = slot
        with self._hooks_lock:
            obs_hooks = list(self._motion_obs_hooks)
        for hk in obs_hooks:
            try:
                hk(slot)
            except Exception:
                pass

    def latest_obs(self) -> Optional[LatestObsSlot]:
        with self._obs_lock:
            return self._latest_obs

    def record_micro_chunk(self) -> None:
        with self._tel_lock:
            self._micro_chunks_executed += 1

    def record_early_stop_saved(self, *, steps_saved: int = 0, wall_saved_s: float = 0.0) -> None:
        with self._tel_lock:
            if steps_saved > 0:
                self._inflight_early_stop_steps_saved += int(steps_saved)
            if wall_saved_s > 0.0 and math.isfinite(wall_saved_s):
                self._inflight_wall_saved_s += float(wall_saved_s)

    def set_episode_success_for_early_stop_saved(self, success: bool) -> None:
        """Set episode-level early-stop recovery count (`1` if early stop fired and episode succeeded)."""
        with self._tel_lock:
            self._inflight_early_stop_saved = 1 if (success and self._in_motion_early_stops > 0) else 0

    def clear_pending_preemption(self) -> None:
        with self._preempt_lock:
            self._pending_preempt = None

    def update_active_motion(
        self,
        target_xyz: Tuple[float, float, float],
        angles: Optional[Tuple[float, float, float]] = None,
        *,
        active_obs_ts: Optional[float] = None,
        active_summary: str = "",
        arm: Optional[str] = None,
    ) -> int:
        """Atomically update active target/angles after an in-motion switch, advancing `motion_seq` so
        any in-flight background S1 probes evaluating the superseded target are cleanly discarded."""
        tgt = tuple(float(x) for x in target_xyz)
        with self._obs_lock:
            prev_info = dict(self._active_motion_info) if self._active_motion_info else {}
            eff_arm = arm if arm is not None else prev_info.get("arm")
            eff_obs_ts = float(active_obs_ts) if active_obs_ts is not None else float(prev_info.get("active_obs_ts", time.monotonic()))
            summary = active_summary or (
                f"goto({eff_arm}, [{tgt[0]:.3f}, {tgt[1]:.3f}, {tgt[2]:.3f}])"
                if eff_arm
                else f"goto([{tgt[0]:.3f}, {tgt[1]:.3f}, {tgt[2]:.3f}])"
            )
            self._motion_seq += 1
            new_mseq = self._motion_seq
            prev_info.update(
                {
                    "active_obs_ts": eff_obs_ts,
                    "target_xyz": tgt,
                    "angles": tuple(float(a) for a in angles) if angles is not None else prev_info.get("angles"),
                    "arm": eff_arm,
                    "active_summary": summary,
                    "motion_seq": new_mseq,
                }
            )
            self._active_motion_info = prev_info
            with self._preempt_lock:
                self._pending_preempt = None
                self._pending_preempt_motion_seq = new_mseq
                self._pending_preempt_obs_ts = 0.0
        return new_mseq

    def poll_preemption(self, *, clear: bool = True) -> Optional[InMotionDecision]:
        """O(1) non-blocking poll of any preemption verdict emitted by `_bg_inflight_discrim_loop`.

        Pure read (does NOT mutate counters/pool); main thread calls `confirm_preemption(dec)` once applied.
        """
        with self._obs_lock:
            cur_mseq = self._motion_seq
        with self._preempt_lock:
            dec = self._pending_preempt
            if dec is None:
                return None
            if self._pending_preempt_motion_seq != cur_mseq:
                self._pending_preempt = None
                return None
            if clear:
                self._pending_preempt = None
        return dec

    def confirm_preemption(self, decision: Optional[InMotionDecision]) -> None:
        """Commit telemetry counters, early-stop streak, slow-thinking escalation, and pool eviction/clear
        ONLY when the main thread actually applies a background `source='inflight_bg'` preemption."""
        if decision is None or getattr(decision, "source", "") != "inflight_bg":
            return
        act = str(getattr(decision, "action", "continue_active") or "continue_active")
        if act == "slow_thinking":
            with self._tel_lock:
                self._inflight_slow_thinking += 1
            with self._preempt_lock:
                self._slow_thinking_requested = True
            self._pool.clear()
        elif act == "early_stop":
            escalate = False
            with self._preempt_lock:
                self._consec_early_stops += 1
                if self._consec_early_stops >= self._slow_thinking_after_es:
                    self._slow_thinking_requested = True
                    escalate = True
            with self._tel_lock:
                self._in_motion_early_stops += 1
                if escalate:
                    self._inflight_slow_thinking += 1
            self._pool.clear()
        elif act == "switch":
            with self._tel_lock:
                self._in_motion_switches += 1
            cand = getattr(decision, "candidate", None)
            if cand is not None:
                self._pool.evict_up_to(cand.obs_ts)

    def consume_slow_thinking_request(self) -> bool:
        """Atomically consume pending slow-thinking escalation flag for `gateway.ask()`."""
        with self._preempt_lock:
            req = self._slow_thinking_requested
            self._slow_thinking_requested = False
            return req

    def reset_early_stop_streak(self) -> None:
        with self._preempt_lock:
            self._consec_early_stops = 0

    def get_fresh_candidates(
        self,
        *,
        min_obs_ts: float = 0.0,
        max_age_s: float = 4.0,
        kind: Optional[str] = None,
        required_turn_seq: Optional[int] = None,
        limit: int = 3,
    ) -> List[FreshCandidate]:
        return self._pool.get_fresh(
            min_obs_ts=min_obs_ts,
            max_age_s=max_age_s,
            kind=kind,
            required_turn_seq=required_turn_seq,
            limit=limit,
        )

    def clear_pool(self) -> None:
        self._pool.clear()

    def telemetry(self) -> Dict[str, Any]:
        with self._tel_lock:
            return {
                "bg_stagger_requests": self._bg_stagger_requests,
                "bg_fresh_candidates": self._bg_fresh_candidates,
                "in_motion_d2_checks": self._in_motion_d2_checks,
                "in_motion_d2_ok": self._in_motion_d2_ok,
                "in_motion_d2_errors": self._in_motion_d2_errors,
                "in_motion_switches": self._in_motion_switches,
                "in_motion_early_stops": self._in_motion_early_stops,
                "in_motion_between_call_checks": self._in_motion_between_call_checks,
                "in_motion_between_call_switches": self._in_motion_between_call_switches,
                "micro_chunks_executed": self._micro_chunks_executed,
                # Canonical v3.3 fixed-frequency in-flight telemetry counters
                "inflight_discrim_calls": self._in_motion_d2_checks,
                "inflight_discrim_bg_calls": self._inflight_discrim_bg_calls,
                "inflight_discrim_ok": self._in_motion_d2_ok,
                "inflight_discrim_errors": self._in_motion_d2_errors,
                "inflight_discrim_timeouts": self._inflight_discrim_timeouts,
                "inflight_switches": self._in_motion_switches,
                "inflight_early_stops": self._in_motion_early_stops,
                "inflight_slow_thinking": self._inflight_slow_thinking,
                "inflight_early_stop_saved": self._inflight_early_stop_saved,
                "inflight_early_stop_steps_saved": self._inflight_early_stop_steps_saved,
                "inflight_wall_saved_s": round(self._inflight_wall_saved_s, 3),
            }

    def active_inflight_count(self, *, required_turn_seq: Optional[int] = None) -> int:
        with self._inflight_lock:
            if required_turn_seq is None:
                return len(self._inflight_meta)
            return sum(1 for (_st, _ots, tseq) in self._inflight_meta.values() if tseq == required_turn_seq)

    def has_hot_inflight(
        self,
        *,
        required_turn_seq: Optional[int] = None,
        min_elapsed_s: Optional[float] = None,
    ) -> bool:
        min_el = self._inflight_min_elapsed_s if min_elapsed_s is None else max(0.0, float(min_elapsed_s))
        now = time.monotonic()
        with self._inflight_lock:
            for started_at, _obs_ts, tseq in self._inflight_meta.values():
                if required_turn_seq is not None and tseq != required_turn_seq:
                    continue
                if (now - started_at) >= min_el:
                    return True
        return False

    def wait_for_fresh_candidates(
        self,
        *,
        timeout_s: float,
        max_age_s: float = 2.0,
        required_turn_seq: Optional[int] = None,
        min_elapsed_s: Optional[float] = None,
        limit: int = 3,
        stop: Optional[Callable[[], bool]] = None,
    ) -> List[FreshCandidate]:
        """Wait up to `timeout_s` for an already-hot in-flight bg stream to land in FreshCandidatePool."""
        if stop is not None and stop():
            return []
        fresh = self._pool.get_fresh(max_age_s=max_age_s, required_turn_seq=required_turn_seq, limit=limit)
        if fresh or timeout_s <= 0.0:
            return fresh
        if not self.has_hot_inflight(required_turn_seq=required_turn_seq, min_elapsed_s=min_elapsed_s):
            return []
        deadline = time.monotonic() + float(timeout_s)
        while True:
            if stop is not None and stop():
                return []
            fresh = self._pool.get_fresh(max_age_s=max_age_s, required_turn_seq=required_turn_seq, limit=limit)
            if fresh:
                return fresh
            if self.active_inflight_count(required_turn_seq=required_turn_seq) <= 0:
                return []
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return []
            self._pool.wait_for_update(timeout=min(0.05, rem))

    def _cancel_draining_threads(self, *, except_turn_seq: Optional[int] = None, join_timeout_s: float = 1.0) -> None:
        with self._bg_lock:
            keep: List[Tuple[threading.Thread, threading.Event, threading.Event, int]] = []
            to_cancel: List[Tuple[threading.Thread, threading.Event, threading.Event, int]] = []
            for entry in self._draining_entries:
                th, sp_evt, hd_evt, tseq = entry
                if not th.is_alive():
                    continue
                if except_turn_seq is not None and tseq == except_turn_seq:
                    keep.append(entry)
                else:
                    to_cancel.append(entry)
            self._draining_entries = keep
        for _th, sp_evt, hd_evt, _tseq in to_cancel:
            sp_evt.set()
            hd_evt.set()
        for th, _sp_evt, _hd_evt, _tseq in to_cancel:
            if th.is_alive():
                th.join(timeout=join_timeout_s)

    def cancel_draining(self) -> None:
        """Hard-cancel all draining background threads (called after prefetch hit/miss in ask())."""
        self._cancel_draining_threads(except_turn_seq=None, join_timeout_s=0.5)

    def start_motion(
        self,
        active_obs_ts: float,
        active_target_xyz: Tuple[float, float, float],
        active_angles: Optional[Tuple[float, float, float]] = None,
        arm: Optional[str] = None,
        *,
        active_summary: str = "",
        extra_meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Start decoupled background S2 streaming + fixed-frequency S1 in-flight visual discrimination."""
        with self._obs_lock:
            turn_seq = self._current_turn_seq
            plan_ts = self._turn_plan_ts
            same_turn = (self._last_motion_turn_seq == turn_seq and plan_ts > 0.0)
        if same_turn:
            # Consecutive motion in the same cell: keep hot in-flight bg S2 streams alive to relay into this motion!
            self.stop_motion(keep_fresh=True, drain_inflight=True)
        else:
            self.stop_motion(keep_fresh=False, drain_inflight=False)
            if plan_ts > 0.0:
                self._pool.evict_up_to(min(plan_ts, float(active_obs_ts)))
            else:
                self._pool.evict_up_to(float(active_obs_ts))

        tgt_tuple = tuple(float(x) for x in active_target_xyz)
        summary = active_summary or (
            f"goto({arm}, [{tgt_tuple[0]:.3f}, {tgt_tuple[1]:.3f}, {tgt_tuple[2]:.3f}])"
            if arm
            else f"goto([{tgt_tuple[0]:.3f}, {tgt_tuple[1]:.3f}, {tgt_tuple[2]:.3f}])"
        )
        m_info: Dict[str, Any] = {
            "active_obs_ts": float(active_obs_ts),
            "target_xyz": tgt_tuple,
            "angles": tuple(float(a) for a in active_angles) if active_angles is not None else None,
            "arm": arm,
            "active_summary": summary,
            "turn_seq": turn_seq,
        }
        if extra_meta:
            m_info.update(dict(extra_meta))

        with self._obs_lock:
            self._last_motion_turn_seq = turn_seq
            self._active_motion_info = dict(m_info)
            self._motion_seq += 1
            motion_seq = self._motion_seq
            slot_snap = self._latest_obs
        m_info["motion_seq"] = motion_seq

        with self._preempt_lock:
            self._pending_preempt = None
            self._pending_preempt_motion_seq = motion_seq
            self._pending_preempt_obs_ts = 0.0

        with self._hooks_lock:
            start_hooks = list(self._motion_start_hooks)
        for hk in start_hooks:
            try:
                hk(dict(m_info), slot_snap)
            except Exception:
                pass

        spawn_stop_evt = threading.Event()
        hard_stop_evt = threading.Event()
        with self._bg_lock:
            self._bg_spawn_stop_evt = spawn_stop_evt
            self._bg_hard_stop_evt = hard_stop_evt
            self._bg_turn_seq = turn_seq
            t = threading.Thread(
                target=self._bg_thread_main,
                args=(spawn_stop_evt, hard_stop_evt, motion_seq, turn_seq),
                name=f"v33-async-driver-{motion_seq}",
                daemon=True,
            )
            self._bg_thread = t
            t.start()

    def stop_motion(self, *, keep_fresh: bool = True, drain_inflight: bool = True) -> None:
        """Stop spawning new bg S2 & S1 requests. If `drain_inflight=True` & `keep_fresh=True`, let the
        freshest hot in-flight S2 streams finish naturally into `FreshCandidatePool` without blocking."""
        with self._hooks_lock:
            stop_hooks = list(self._motion_stop_hooks)
        for hk in stop_hooks:
            try:
                hk(bool(keep_fresh), bool(drain_inflight))
            except Exception:
                pass

        with self._bg_lock:
            spawn_evt = self._bg_spawn_stop_evt
            hard_evt = self._bg_hard_stop_evt
            t = self._bg_thread
            tseq = self._bg_turn_seq
            self._bg_spawn_stop_evt = None
            self._bg_hard_stop_evt = None
            self._bg_thread = None
            self._draining_entries = [e for e in self._draining_entries if e[0].is_alive()]
            if keep_fresh and drain_inflight:
                if t is not None and spawn_evt is not None and hard_evt is not None and t.is_alive():
                    self._draining_entries.append((t, spawn_evt, hard_evt, tseq))
                draining_to_cancel: List[Tuple[threading.Thread, threading.Event, threading.Event, int]] = []
            else:
                draining_to_cancel = list(self._draining_entries)
                self._draining_entries = []

        if keep_fresh and drain_inflight:
            if spawn_evt is not None:
                spawn_evt.set()
            with self._obs_lock:
                self._active_motion_info = None
            return

        if spawn_evt is not None:
            spawn_evt.set()
        if hard_evt is not None:
            hard_evt.set()
        for _th, sp_e, hd_e, _ts in draining_to_cancel:
            sp_e.set()
            hd_e.set()
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        for th, _sp_e, _hd_e, _ts in draining_to_cancel:
            if th.is_alive():
                th.join(timeout=1.0)
        with self._obs_lock:
            self._active_motion_info = None
        if not keep_fresh:
            self._pool.clear()
            self.clear_pending_preemption()

    def close(self) -> None:
        self.stop_motion(keep_fresh=False, drain_inflight=False)

    def _pick_endpoint(self) -> str:
        if not self._endpoints:
            return ""
        eps = list(self._endpoints)
        if self._admission is not None and len(eps) > 1:
            eps.sort(key=lambda u: (self._admission.waiting(u), self._admission.running(u) or 0.0))
            return eps[0]
        ep = eps[self._ep_cursor % len(eps)]
        self._ep_cursor = (self._ep_cursor + 1) % len(eps)
        return ep

    def _build_in_motion_messages(self, slot: LatestObsSlot, motion_info: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Append synthetic Turn `t-1` (when active cell known) + live pure-RGB observation onto `slot.conv_wire` (#94/#95)."""
        msgs: List[Dict[str, Any]] = [dict(m) for m in slot.conv_wire]
        if not msgs:
            return msgs
        tcp_str = f"[{slot.tcp_xyz[0]:.3f}, {slot.tcp_xyz[1]:.3f}, {slot.tcp_xyz[2]:.3f}]" if slot.tcp_xyz else "unknown"
        tgt_str = ""
        act_summary = "robot motion"
        if motion_info:
            if motion_info.get("active_summary"):
                act_summary = str(motion_info["active_summary"])[:140]
            if motion_info.get("target_xyz"):
                tx, ty, tz = motion_info["target_xyz"]
                tgt_str = f" | ACTIVE_TARGET: [{tx:.3f}, {ty:.3f}, {tz:.3f}]"
        with self._obs_lock:
            raw_code = str(self._active_reply_code or "").strip()
        injected_synthetic = bool(raw_code and str(msgs[-1].get("role") or "").strip().lower() != "assistant")
        if injected_synthetic:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "bg_active",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": json.dumps({"code": raw_code}, ensure_ascii=False),
                            },
                        }
                    ],
                }
            )
            pt_lbl = tgt_str.replace(" | ACTIVE_TARGET: ", "") if tgt_str else tcp_str
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": "bg_active",
                    "content": (
                        f"Move: executing/reached {pt_lbl} ({act_summary}).\n"
                        "[Simulated nominal completion of the cell above — emit ONLY the NEXT step after it; NEVER repeat Turn t-1.]"
                    ),
                }
            )
        instr = (
            "The python cell above is completing / has completed. Post-action camera views are captured live and "
            "will be visually verified before execution. Emit ONLY the NEXT physical action `python` tool call "
            "after it — NEVER repeat the executed move or grasp."
            if injected_synthetic
            else "The robot is currently moving. Based on these fresher live RGB views, emit the single best "
            "updated `python` tool call (e.g. corrected `goto` target or next step) if needed."
        )
        parts: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": f"[In-Motion Live Observation | TCP: {tcp_str}{tgt_str}]\n{instr}",
            }
        ]
        # #119/#120: Do NOT attach stale pre-motion RGB after synthetic Turn t-1 tool completion!
        if not injected_synthetic:
            for label, frame in (("primary", slot.primary_rgb), ("wrist", slot.wrist_rgb), ("left_wrist", slot.left_wrist_rgb)):
                url = _encode_rgb_data_url(frame)
                if url is not None:
                    parts.append({"type": "text", "text": f"[picture: {label}]"})
                    parts.append({"type": "image_url", "image_url": {"url": url, "detail": "high"}})
        msgs.append({"role": "user", "content": parts})
        return msgs

    def _bg_thread_main(
        self,
        spawn_stop_evt: threading.Event,
        hard_stop_evt: threading.Event,
        motion_seq: int,
        turn_seq: int,
    ) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._bg_async_driver(spawn_stop_evt, hard_stop_evt, motion_seq, turn_seq))
        except Exception:
            pass
        finally:
            try:
                loop.close()
            except Exception:
                pass

    async def _bg_async_driver(
        self,
        spawn_stop_evt: threading.Event,
        hard_stop_evt: threading.Event,
        motion_seq: int,
        turn_seq: int,
    ) -> None:
        """Run decoupled S2 generation loop + fixed-frequency S1 visual discrimination loop concurrently."""
        s2_task: Optional[asyncio.Task[None]] = (
            asyncio.create_task(self._bg_s2_stagger_loop(spawn_stop_evt, hard_stop_evt, motion_seq, turn_seq))
            if self._bg_s2_enabled
            else None
        )
        discrim_task: Optional[asyncio.Task[None]] = None
        if self._inflight_discrim_enabled and self._decision2_client is not None:
            discrim_task = asyncio.create_task(
                self._bg_inflight_discrim_loop(spawn_stop_evt, hard_stop_evt, motion_seq, turn_seq)
            )
        active_tasks = [t for t in (s2_task, discrim_task) if t is not None]
        try:
            if active_tasks:
                await asyncio.gather(*active_tasks, return_exceptions=True)
        finally:
            for t in active_tasks:
                if not t.done():
                    t.cancel()
            if active_tasks:
                try:
                    await asyncio.wait_for(asyncio.gather(*active_tasks, return_exceptions=True), timeout=1.0)
                except asyncio.TimeoutError:
                    pass

    async def _bg_s2_stagger_loop(
        self,
        spawn_stop_evt: threading.Event,
        hard_stop_evt: threading.Event,
        motion_seq: int,
        turn_seq: int,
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

        inflight: Dict[asyncio.Task[None], float] = {}
        dropped_tasks: List[asyncio.Task[None]] = []
        driver_req_ids: set[int] = set()
        async with httpx.AsyncClient(**client_kwargs) as client:
            try:
                while not spawn_stop_evt.is_set() and not hard_stop_evt.is_set():
                    inflight = {t: ts for t, ts in inflight.items() if not t.done()}

                    eff_cap = self._bg_max_inflight
                    if self._admission is not None:
                        try:
                            eff_cap = max(1, min(eff_cap, int(self._admission.target_k())))
                        except Exception:
                            pass

                    slot = self.latest_obs()
                    with self._obs_lock:
                        m_info = dict(self._active_motion_info) if self._active_motion_info else None

                    total_active = max(len(inflight), self.active_inflight_count())
                    if slot is not None and slot.conv_wire and slot.tools and total_active < eff_cap:
                        ep_url = self._pick_endpoint()
                        if ep_url:
                            with self._tel_lock:
                                self._bg_stagger_requests += 1
                            started_at = time.monotonic()
                            t = asyncio.create_task(
                                self._bg_one_request(
                                    client,
                                    ep_url,
                                    slot,
                                    m_info,
                                    hard_stop_evt,
                                    motion_seq,
                                    turn_seq,
                                    started_at,
                                    driver_req_ids,
                                )
                            )
                            inflight[t] = started_at

                    deadline_sleep = time.monotonic() + self._stagger_s
                    while not spawn_stop_evt.is_set() and not hard_stop_evt.is_set() and time.monotonic() < deadline_sleep:
                        await asyncio.sleep(min(0.05, max(0.005, deadline_sleep - time.monotonic())))

                # On soft stop (drain_inflight=True), keep freshest `drain_keep_n` in-flight S2 tasks draining cleanly!
                if spawn_stop_evt.is_set() and not hard_stop_evt.is_set():
                    inflight = {t: ts for t, ts in inflight.items() if not t.done()}
                    if len(inflight) > self._drain_keep_n:
                        ranked = sorted(inflight.items(), key=lambda kv: kv[1], reverse=True)
                        keep_map = dict(ranked[: self._drain_keep_n])
                        for drop_t, _ts in ranked[self._drain_keep_n :]:
                            if not drop_t.done():
                                drop_t.cancel()
                            dropped_tasks.append(drop_t)
                        inflight = keep_map
                    drain_deadline = time.monotonic() + max(6.0, self._inflight_drain_s + 4.0)
                    while inflight and not hard_stop_evt.is_set() and time.monotonic() < drain_deadline:
                        done_set, _pending = await asyncio.wait(
                            list(inflight.keys()),
                            timeout=0.05,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for dt in done_set:
                            inflight.pop(dt, None)
            finally:
                all_tasks = list(inflight.keys()) + dropped_tasks
                for t in all_tasks:
                    if not t.done():
                        t.cancel()
                if all_tasks:
                    try:
                        await asyncio.wait_for(asyncio.gather(*all_tasks, return_exceptions=True), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
                if driver_req_ids:
                    with self._inflight_lock:
                        for rid in driver_req_ids:
                            self._inflight_meta.pop(rid, None)
                    self._pool.notify_all()

    async def _bg_inflight_discrim_loop(
        self,
        spawn_stop_evt: threading.Event,
        hard_stop_evt: threading.Event,
        motion_seq: int,
        turn_seq: int,
    ) -> None:
        """Independent fixed-frequency in-flight S1 visual discrimination loop (ZERO stop-and-wait, ZERO sim IPC)."""
        bg_d2 = (
            self._decision2_client.fork_for_loop()
            if hasattr(self._decision2_client, "fork_for_loop")
            else self._decision2_client
        )
        d2_tasks: set[asyncio.Task[None]] = set()
        last_checked_obs_ts: float = -1.0
        last_checked_cand_sig: Tuple[Tuple[float, float], ...] = ()
        first_tick = True

        try:
            while not spawn_stop_evt.is_set() and not hard_stop_evt.is_set():
                # Fixed-frequency cadence: sleep first (period_s) so initial motion frame has time to advance
                # and staggered S2/obs updates can arrive; slice into 25ms steps for instant wake on stop_motion.
                wait_s = min(0.15, self._inflight_discrim_period_s) if first_tick else self._inflight_discrim_period_s
                deadline_tick = time.monotonic() + wait_s
                while not spawn_stop_evt.is_set() and not hard_stop_evt.is_set() and time.monotonic() < deadline_tick:
                    await asyncio.sleep(min(0.025, max(0.005, deadline_tick - time.monotonic())))

                if spawn_stop_evt.is_set() or hard_stop_evt.is_set():
                    break

                # Prune finished S1 tasks
                d2_tasks = {t for t in d2_tasks if not t.done()}
                if len(d2_tasks) >= self._inflight_d2_max_inflight:
                    continue

                slot = self.latest_obs()
                with self._obs_lock:
                    m_info = dict(self._active_motion_info) if self._active_motion_info else None
                    plan_ts = self._turn_plan_ts
                    cur_mseq = self._motion_seq
                if slot is None or m_info is None:
                    continue
                if slot.primary_rgb is None and slot.wrist_rgb is None and slot.left_wrist_rgb is None:
                    continue

                arm = m_info.get("arm")
                active_obs_ts = float(m_info.get("active_obs_ts", 0.0) or 0.0)
                eff_min_ts = min(active_obs_ts, plan_ts) if plan_ts > 0.0 else active_obs_ts
                req_tseq = turn_seq if plan_ts > 0.0 else None
                raw_fresh = self._pool.get_fresh(
                    min_obs_ts=eff_min_ts,
                    max_age_s=6.0,
                    kind="action",
                    required_turn_seq=req_tseq,
                    limit=3,
                )
                valid_cands: List[Tuple[FreshCandidate, str]] = []
                for c in raw_fresh:
                    if arm is not None and c.arm is not None and c.arm != arm:
                        continue
                    valid_cands.append((c, ""))

                if not valid_cands and not self._inflight_allow_no_cand_monitor:
                    continue

                cand_sig = (cur_mseq,) + tuple((c.obs_ts, c.created_at) for c, _ in valid_cands)
                # Fire on first tick, on active target switch (cur_mseq changed), or on fresher RGB / new candidates!
                if not first_tick and slot.obs_ts <= last_checked_obs_ts and cand_sig == last_checked_cand_sig:
                    continue
                first_tick = False
                last_checked_obs_ts = slot.obs_ts
                last_checked_cand_sig = cand_sig

                probe_task = asyncio.create_task(
                    self._bg_one_discrim_probe(
                        bg_d2,
                        slot,
                        m_info,
                        valid_cands,
                        spawn_stop_evt,
                        hard_stop_evt,
                        cur_mseq,
                    )
                )
                d2_tasks.add(probe_task)
            # #38 item 3: on soft stop (e.g. end of 0.45s sub-motion), let already-in-flight S1 probes land
            # briefly instead of cancelling 8/9 probes mid-RTT!
            if spawn_stop_evt.is_set() and not hard_stop_evt.is_set() and d2_tasks:
                d2_drain_dl = time.monotonic() + min(1.5, self._inflight_d2_timeout_s)
                while d2_tasks and not hard_stop_evt.is_set() and time.monotonic() < d2_drain_dl:
                    done_set, d2_tasks = await asyncio.wait(
                        d2_tasks,
                        timeout=min(0.05, max(0.005, d2_drain_dl - time.monotonic())),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done_set:
                        continue
        finally:
            for t in list(d2_tasks):
                if not t.done():
                    t.cancel()
            if d2_tasks:
                try:
                    await asyncio.wait_for(asyncio.gather(*d2_tasks, return_exceptions=True), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
            if bg_d2 is not self._decision2_client and hasattr(bg_d2, "close"):
                try:
                    await bg_d2.close()
                except Exception:
                    pass

    async def _bg_one_discrim_probe(
        self,
        bg_d2: Any,
        slot: LatestObsSlot,
        m_info: Dict[str, Any],
        valid_cands: List[Tuple[FreshCandidate, str]],
        spawn_stop_evt: threading.Event,
        hard_stop_evt: threading.Event,
        motion_seq: int,
    ) -> None:
        target_xyz = m_info.get("target_xyz") or (0.0, 0.0, 0.0)
        arm = m_info.get("arm")
        active_summary = str(m_info.get("active_summary") or "")
        if not active_summary:
            tx, ty, tz = target_xyz
            active_summary = f"goto([{tx:.3f}, {ty:.3f}, {tz:.3f}])"

        cand_metas: List[Dict[str, Any]] = []
        d2_cands: List[Dict[str, Any]] = []
        for idx, (c, ik_tag) in enumerate(valid_cands):
            cand_metas.append(
                {
                    "candidate_id": f"cand_{idx}",
                    "index": idx,
                    "code": c.code,
                    "targets_xyz": [list(xyz) for xyz in c.targets_xyz],
                    "arm": c.arm or arm,
                }
            )
            d2_cands.append(
                {
                    "candidate_id": f"cand_{idx}",
                    "code": c.code,
                    "summary": c.code.splitlines()[0][:120] if c.code else "",
                    "targets_xyz": [list(xyz) for xyz in c.targets_xyz],
                    "ik_status": ik_tag,
                    "arm": c.arm or arm,
                }
            )

        overlay_rgb = render_in_motion_overlay_from_slot(
            slot,
            target_xyz,
            cand_metas,
            projectors=slot.projectors,
            max_candidates=3,
        )
        if overlay_rgb is None:
            return
        if isinstance(overlay_rgb, dict) and "_overlay_meta" in overlay_rgb:
            overlay_rgb = {k: v for k, v in overlay_rgb.items() if k != "_overlay_meta"}

        with self._tel_lock:
            self._in_motion_d2_checks += 1
            self._inflight_discrim_bg_calls += 1

        try:
            try:
                verdict = await bg_d2.select_in_motion(
                    slot.task_description,
                    active_summary,
                    d2_cands,
                    overlay_rgb=overlay_rgb,
                    timeout_s=self._inflight_d2_timeout_s,
                    allow_empty_cands=self._inflight_allow_no_cand_monitor,
                )
            except TypeError:
                verdict = await bg_d2.select_in_motion(
                    slot.task_description,
                    active_summary,
                    d2_cands,
                    overlay_rgb=overlay_rgb,
                    timeout_s=self._inflight_d2_timeout_s,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            with self._tel_lock:
                self._in_motion_d2_errors += 1
            return

        if hard_stop_evt.is_set():
            return

        if bool(getattr(verdict, "timed_out", False)):
            with self._tel_lock:
                self._in_motion_d2_errors += 1
                if "timeout" in str(getattr(verdict, "reason", "")).lower():
                    self._inflight_discrim_timeouts += 1
            return

        with self._tel_lock:
            self._in_motion_d2_ok += 1

        decision = self._interpret_in_motion_verdict(
            verdict,
            valid_cands,
            source="inflight_bg",
            obs_ts=slot.obs_ts,
            between_call=False,
            evict_on_switch=False,
            commit_state=False,  # pure: counters/streak/pool mutate ONLY when main thread calls confirm_preemption()
        )
        with self._preempt_lock:
            if self._pending_preempt_motion_seq != motion_seq:
                return
            if slot.obs_ts < self._pending_preempt_obs_ts:
                # Out-of-order stale probe from an older frame: discard cleanly!
                return
            if slot.obs_ts > self._pending_preempt_obs_ts:
                # Newer frame ALWAYS advances watermark; newer `continue_active` clears stale older preemption!
                self._pending_preempt_obs_ts = slot.obs_ts
                self._pending_preempt = None if decision.action == "continue_active" else decision
            elif decision.action != "continue_active":
                # Same-frame tie-break: prefer safety stops over switches
                cur = self._pending_preempt
                if cur is None or cur.action == "switch" or decision.action in ("early_stop", "slow_thinking"):
                    self._pending_preempt = decision

    def _interpret_in_motion_verdict(
        self,
        verdict: Any,
        valid_cands: List[Tuple[FreshCandidate, str]],
        *,
        source: str,
        obs_ts: float,
        between_call: bool = False,
        evict_on_switch: bool = True,
        commit_state: bool = True,
    ) -> InMotionDecision:
        probs = getattr(verdict, "probs", None)
        if not isinstance(probs, Mapping):
            return InMotionDecision(action="continue_active", reason="missing_probs", source=source, obs_ts=obs_ts)

        def _p(key: str) -> Optional[float]:
            v = probs.get(key)
            if v is None:
                return None
            try:
                fv = float(v)
                return fv if (math.isfinite(fv) and 0.0 <= fv <= 1.0) else None
            except (TypeError, ValueError):
                return None

        p_cont = _p("continue_active") or 0.0
        p_stop = _p("early_stop") or 0.0
        p_slow = _p("slow_thinking") or 0.0
        choice = str(getattr(verdict, "choice", "continue_active") or "continue_active").strip().lower()

        if choice == "slow_thinking" and p_slow >= self._slow_thinking_min_prob:
            if commit_state:
                with self._tel_lock:
                    self._inflight_slow_thinking += 1
                with self._preempt_lock:
                    self._slow_thinking_requested = True
                self._pool.clear()
            return InMotionDecision(
                action="slow_thinking",
                prob=p_slow,
                margin=p_slow - p_cont,
                reason="slow_thinking",
                source=source,
                obs_ts=obs_ts,
            )

        if choice == "early_stop" and p_stop >= self._stop_min_prob:
            escalate = False
            if commit_state:
                with self._preempt_lock:
                    self._consec_early_stops += 1
                    if self._consec_early_stops >= self._slow_thinking_after_es:
                        self._slow_thinking_requested = True
                        escalate = True
                with self._tel_lock:
                    self._in_motion_early_stops += 1
                    if escalate:
                        self._inflight_slow_thinking += 1
                self._pool.clear()
            return InMotionDecision(
                action="early_stop",
                prob=p_stop,
                margin=p_stop - p_cont,
                reason=("early_stop_escalate_slow" if escalate else "early_stop"),
                source=source,
                obs_ts=obs_ts,
            )

        if choice.startswith("switch_c"):
            try:
                s_idx = int(choice.replace("switch_c", "", 1))
            except ValueError:
                s_idx = -1
            if 0 <= s_idx < len(valid_cands):
                p_sw = _p(choice)
                if p_sw is not None and p_sw >= self._switch_min_prob and (p_sw - p_cont) >= self._switch_margin - 1e-9:
                    sw_cand = valid_cands[s_idx][0]
                    if commit_state:
                        with self._tel_lock:
                            self._in_motion_switches += 1
                            if between_call:
                                self._in_motion_between_call_switches += 1
                        if evict_on_switch:
                            self._pool.evict_up_to(sw_cand.obs_ts)
                    return InMotionDecision(
                        action="switch",
                        candidate=sw_cand,
                        target_xyz=sw_cand.targets_xyz[0] if sw_cand.targets_xyz else None,
                        angles=sw_cand.angles_deg,
                        prob=p_sw,
                        margin=p_sw - p_cont,
                        reason=choice,
                        source=source,
                        obs_ts=obs_ts,
                    )

        return InMotionDecision(action="continue_active", prob=p_cont, margin=0.0, reason="continue_active", source=source, obs_ts=obs_ts)

    async def _bg_one_request(
        self,
        client: httpx.AsyncClient,
        endpoint_url: str,
        slot: LatestObsSlot,
        motion_info: Optional[Mapping[str, Any]],
        hard_stop_evt: threading.Event,
        motion_seq: int,
        turn_seq: int,
        started_at: float,
        driver_req_ids: set[int],
    ) -> None:
        msgs = self._build_in_motion_messages(slot, motion_info)
        if not msgs:
            return
        tools = list(slot.tools)
        payload = json.dumps(self._body_builder(msgs, tools, "auto"), ensure_ascii=False).encode("utf-8", "replace")
        history_env = self._history_bindings_fn(msgs)
        parts = self._pieces_factory()
        with self._inflight_lock:
            self._req_seq += 1
            req_id = self._req_seq
            self._inflight_meta[req_id] = (started_at, slot.obs_ts, turn_seq)
            driver_req_ids.add(req_id)
        t0 = started_at
        done = False
        try:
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

            if status != 200 or not isinstance(data, dict) or not data.get("choices"):
                return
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
                seconds=max(0.0, time.monotonic() - t0),
                raw_message=msg,
            )
            cls = self._classify_fn(reply, racer_idx=0, endpoint_url=endpoint_url, history_env=history_env, arrived_at=time.monotonic())
            # Never store syntax_error, no_tool, or irreversible finish() in background pool!
            if cls.kind not in ("action", "perception"):
                return
            if hard_stop_evt.is_set():
                return
            cand = FreshCandidate(
                obs_ts=slot.obs_ts,
                created_at=time.monotonic(),
                reply=reply,
                kind=cls.kind,
                code=cls.code,
                targets_xyz=tuple(cls.targets_xyz),
                angles_deg=cls.angles_deg,
                arm=cls.arm,
                reasoning_tokens=int((usage or {}).get("reasoning", 0) or len(str(reply.reasoning or "")) // 4),
                endpoint_url=endpoint_url,
                turn_seq=turn_seq,
                motion_seq=motion_seq,
            )
            if self._pool.put(cand):
                with self._tel_lock:
                    self._bg_fresh_candidates += 1
        except asyncio.CancelledError:
            raise
        except Exception:
            return
        finally:
            with self._inflight_lock:
                self._inflight_meta.pop(req_id, None)
            self._pool.notify_all()

    def evaluate_in_motion(
        self,
        active_target_xyz: Tuple[float, float, float],
        active_angles: Optional[Tuple[float, float, float]] = None,
        *,
        active_obs_ts: float = 0.0,
        overlay_fn: Optional[Callable[[Tuple[float, float, float], Sequence[Dict[str, Any]]], Any]] = None,
        ik_check_fn: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
        arm: Optional[str] = None,
        task_description: str = "",
        active_summary: str = "",
        deadline: Optional[float] = None,
        timeout_s: Optional[float] = None,
        between_call: bool = False,
    ) -> InMotionDecision:
        """Called on the main thread between micro-chunks or consecutive motion calls to arbitrate active `A` vs fresh `C0..C2`."""
        if between_call:
            with self._tel_lock:
                self._in_motion_between_call_checks += 1
        if self._decision2_client is None or overlay_fn is None:
            return InMotionDecision(action="continue_active", reason="no_client_or_overlay")

        with self._obs_lock:
            plan_ts = self._turn_plan_ts
            cur_tseq = self._current_turn_seq
        eff_min_ts = min(float(active_obs_ts), plan_ts) if plan_ts > 0.0 else float(active_obs_ts)
        req_tseq = cur_tseq if plan_ts > 0.0 else None
        fresh = self._pool.get_fresh(
            min_obs_ts=eff_min_ts,
            max_age_s=6.0,
            kind="action",
            required_turn_seq=req_tseq,
            limit=3,
        )
        if not fresh:
            return InMotionDecision(action="continue_active", reason="no_fresh_action_cands")

        # BUG-V3.2-4: Drop cross-arm candidates when active arm is known, then run read-only IK pre-filter
        valid_cands: List[Tuple[FreshCandidate, str]] = []
        for c in fresh:
            if arm is not None and c.arm is not None and c.arm != arm:
                continue
            ik_tag = ""
            if ik_check_fn is not None and c.targets_xyz:
                try:
                    try:
                        res = ik_check_fn(c.targets_xyz[0], c.angles_deg, arm=c.arm or arm)
                    except TypeError:
                        res = ik_check_fn(c.targets_xyz[0], c.angles_deg)
                    if isinstance(res, Mapping):
                        if res.get("ok") is False:
                            continue
                        if res.get("ok") is True:
                            ik_tag = "[IK: ok]"
                except Exception:
                    pass
            valid_cands.append((c, ik_tag))

        if not valid_cands:
            return InMotionDecision(action="continue_active", reason="all_fresh_ik_unreachable")

        cand_metas: List[Dict[str, Any]] = []
        d2_cands: List[Dict[str, Any]] = []
        for idx, (c, ik_tag) in enumerate(valid_cands):
            cand_metas.append(
                {
                    "candidate_id": f"cand_{idx}",
                    "index": idx,
                    "code": c.code,
                    "targets_xyz": [list(xyz) for xyz in c.targets_xyz],
                    "arm": c.arm or arm,
                }
            )
            d2_cands.append(
                {
                    "candidate_id": f"cand_{idx}",
                    "code": c.code,
                    "summary": c.code.splitlines()[0][:120] if c.code else "",
                    "targets_xyz": [list(xyz) for xyz in c.targets_xyz],
                    "ik_status": ik_tag,
                    "arm": c.arm or arm,
                }
            )

        try:
            try:
                overlay_rgb = overlay_fn(active_target_xyz, cand_metas, arm=arm)
            except TypeError:
                overlay_rgb = overlay_fn(active_target_xyz, cand_metas)
        except Exception:
            overlay_rgb = None
        if overlay_rgb is None:
            return InMotionDecision(action="continue_active", reason="overlay_none")
        if isinstance(overlay_rgb, dict) and "_overlay_meta" in overlay_rgb:
            overlay_rgb = {k: v for k, v in overlay_rgb.items() if k != "_overlay_meta"}

        tx, ty, tz = active_target_xyz
        eff_summary = active_summary or (
            f"goto({arm}, [{tx:.3f}, {ty:.3f}, {tz:.3f}])" if arm else f"goto([{tx:.3f}, {ty:.3f}, {tz:.3f}])"
        )
        slot = self.latest_obs()
        task_txt = task_description or (slot.task_description if slot else "")
        base_to = float(timeout_s) if timeout_s is not None else self._inflight_d2_timeout_s
        eff_to = (
            min(base_to, max(0.05, deadline - time.monotonic()))
            if deadline is not None
            else max(0.05, base_to)
        )

        with self._tel_lock:
            self._in_motion_d2_checks += 1
        try:
            verdict = self._run_coro_fn(
                self._decision2_client.select_in_motion(
                    task_txt,
                    eff_summary,
                    d2_cands,
                    overlay_rgb=overlay_rgb,
                    timeout_s=eff_to,
                )
            )
        except Exception as exc:
            with self._tel_lock:
                self._in_motion_d2_errors += 1
            return InMotionDecision(action="continue_active", timed_out=True, reason=type(exc).__name__)

        if bool(getattr(verdict, "timed_out", False)):
            reason = str(getattr(verdict, "reason", "TimeoutError"))
            with self._tel_lock:
                self._in_motion_d2_errors += 1
                if "timeout" in reason.lower():
                    self._inflight_discrim_timeouts += 1
            return InMotionDecision(
                action="continue_active",
                timed_out=True,
                reason=reason,
            )

        with self._tel_lock:
            self._in_motion_d2_ok += 1

        return self._interpret_in_motion_verdict(
            verdict,
            valid_cands,
            source=("between_call" if between_call else "boundary"),
            obs_ts=(slot.obs_ts if slot is not None else time.monotonic()),
            between_call=between_call,
            evict_on_switch=True,
        )


__all__ = [
    "AsyncTrajectoryStreamer",
    "FreshCandidate",
    "FreshCandidatePool",
    "InMotionDecision",
    "LatestObsSlot",
]
