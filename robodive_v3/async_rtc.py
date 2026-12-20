"""RoboDive v3.2 High-Frequency Staggered Async Trajectory Streamer & In-Motion Arbitration.

Strictly thread-safe:
- Main thread publishes immutable `LatestObsSlot` snapshots (pure RGB + TCP + wire messages).
- Background thread NEVER calls any simulator API; it only streams staggered vLLM requests
  using the latest `LatestObsSlot` and stores validated `FreshCandidate` objects in `FreshCandidatePool`.
- Main thread calls `evaluate_in_motion(...)` between micro-chunks to trigger online Decision2
  visual arbitration (`continue_active` / `early_stop` / `switch_c0..c2`).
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
    """Online visual arbitration verdict returned between micro-chunks."""

    action: str  # "continue_active" | "early_stop" | "switch"
    candidate: Optional[FreshCandidate] = None
    target_xyz: Optional[Tuple[float, float, float]] = None
    angles: Optional[Tuple[float, float, float]] = None
    prob: float = 0.0
    margin: float = 0.0
    timed_out: bool = False
    reason: str = ""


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
    """Staggered background trajectory generator + online Decision2 in-motion arbiter."""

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
        bok_timeout_s: Optional[float] = None,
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
        self._ca_file = ca_file
        self._async_transport = async_transport

        self._stagger_s = max(0.05, float(stagger_s)) if stagger_s is not None else _env_float("RTC_V32_STAGGER_S", 0.6, minimum=0.05)
        self._bg_max_inflight = max(1, int(bg_max_inflight)) if bg_max_inflight is not None else _env_int("RTC_V32_BG_MAX_INFLIGHT", 3, minimum=1)
        self._switch_min_prob = max(0.0, float(switch_min_prob)) if switch_min_prob is not None else _env_float("RTC_V32_SWITCH_MIN_PROB", 0.45, minimum=0.0)
        self._switch_margin = max(0.0, float(switch_margin)) if switch_margin is not None else _env_float("RTC_V32_SWITCH_MARGIN", 0.12, minimum=0.0)
        self._stop_min_prob = max(0.0, float(stop_min_prob)) if stop_min_prob is not None else _env_float("RTC_V32_STOP_MIN_PROB", 0.60, minimum=0.0)
        self._bok_timeout_s = max(0.5, float(bok_timeout_s)) if bok_timeout_s is not None else _env_float("RTC_DECISION2_BOK_TIMEOUT_S", 5.0, minimum=0.5)
        self._inflight_drain_s = max(0.0, float(inflight_drain_s)) if inflight_drain_s is not None else _env_float("RTC_V32_INFLIGHT_DRAIN_S", 2.0, minimum=0.0)
        self._drain_keep_n = max(1, int(drain_keep_n)) if drain_keep_n is not None else _env_int("RTC_V32_DRAIN_KEEP_N", 2, minimum=1)
        self._inflight_min_elapsed_s = max(0.0, float(inflight_min_elapsed_s)) if inflight_min_elapsed_s is not None else _env_float("RTC_V32_INFLIGHT_MIN_ELAPSED_S", 0.5, minimum=0.0)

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
        self._turn_plan_ts: float = 0.0
        self._last_motion_turn_seq: int = -1
        self._motion_seq: int = 0

        # Non-silent telemetry counters
        self._tel_lock = threading.Lock()
        self._bg_stagger_requests = 0
        self._bg_fresh_candidates = 0
        self._in_motion_d2_checks = 0
        self._in_motion_d2_ok = 0
        self._in_motion_d2_errors = 0
        self._in_motion_switches = 0
        self._in_motion_early_stops = 0
        self._in_motion_between_call_checks = 0
        self._in_motion_between_call_switches = 0
        self._micro_chunks_executed = 0

    def update_context(
        self,
        conv_wire: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        task_description: str = "",
        turn_seq: Optional[int] = None,
    ) -> None:
        """Push latest conversation wire messages & tools from `gateway.ask()` (BUG-V3.2-1)."""
        cw = tuple(dict(m) for m in conv_wire)
        tl = tuple(dict(t) for t in tools)
        turn_advanced = False
        new_tseq = self._current_turn_seq
        with self._obs_lock:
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
            )
        if turn_advanced:
            self._cancel_draining_threads(except_turn_seq=new_tseq)
            self._pool.reset_for_turn(plan_ts)

    def publish_obs(self, slot: LatestObsSlot) -> None:
        """Called ONLY by the main thread to publish a fresh immutable observation."""
        with self._obs_lock:
            prev = self._latest_obs
            if prev is not None and (not slot.conv_wire or not slot.tools):
                slot = LatestObsSlot(
                    obs_ts=slot.obs_ts,
                    primary_rgb=slot.primary_rgb if slot.primary_rgb is not None else prev.primary_rgb,
                    wrist_rgb=slot.wrist_rgb if slot.wrist_rgb is not None else prev.wrist_rgb,
                    left_wrist_rgb=slot.left_wrist_rgb if slot.left_wrist_rgb is not None else prev.left_wrist_rgb,
                    tcp_xyz=slot.tcp_xyz if slot.tcp_xyz is not None else prev.tcp_xyz,
                    task_description=slot.task_description or prev.task_description,
                    conv_wire=slot.conv_wire if slot.conv_wire else prev.conv_wire,
                    tools=slot.tools if slot.tools else prev.tools,
                )
            self._latest_obs = slot

    def latest_obs(self) -> Optional[LatestObsSlot]:
        with self._obs_lock:
            return self._latest_obs

    def record_micro_chunk(self) -> None:
        with self._tel_lock:
            self._micro_chunks_executed += 1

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
    ) -> None:
        """Start background staggered trajectory streaming while the robot executes micro-chunks."""
        with self._obs_lock:
            turn_seq = self._current_turn_seq
            plan_ts = self._turn_plan_ts
            same_turn = (self._last_motion_turn_seq == turn_seq and plan_ts > 0.0)
        if same_turn:
            # Consecutive goto() in the same cell: keep hot in-flight bg streams alive to relay into this motion!
            self.stop_motion(keep_fresh=True, drain_inflight=True)
        else:
            self.stop_motion(keep_fresh=False, drain_inflight=False)
            if plan_ts > 0.0:
                self._pool.evict_up_to(min(plan_ts, float(active_obs_ts)))
            else:
                self._pool.evict_up_to(float(active_obs_ts))
        with self._obs_lock:
            self._last_motion_turn_seq = turn_seq
            self._active_motion_info = {
                "active_obs_ts": float(active_obs_ts),
                "target_xyz": tuple(float(x) for x in active_target_xyz),
                "angles": tuple(float(a) for a in active_angles) if active_angles is not None else None,
                "arm": arm,
            }
            self._motion_seq += 1
            motion_seq = self._motion_seq
        spawn_stop_evt = threading.Event()
        hard_stop_evt = threading.Event()
        with self._bg_lock:
            self._bg_spawn_stop_evt = spawn_stop_evt
            self._bg_hard_stop_evt = hard_stop_evt
            self._bg_turn_seq = turn_seq
            t = threading.Thread(
                target=self._bg_thread_main,
                args=(spawn_stop_evt, hard_stop_evt, motion_seq, turn_seq),
                name=f"v32-async-streamer-{motion_seq}",
                daemon=True,
            )
            self._bg_thread = t
            t.start()

    def stop_motion(self, *, keep_fresh: bool = True, drain_inflight: bool = True) -> None:
        """Stop spawning new bg requests. If `drain_inflight=True` & `keep_fresh=True`, let the
        freshest hot in-flight streams finish naturally into `FreshCandidatePool` without blocking."""
        with self._bg_lock:
            spawn_evt = self._bg_spawn_stop_evt
            hard_evt = self._bg_hard_stop_evt
            t = self._bg_thread
            tseq = self._bg_turn_seq
            self._bg_spawn_stop_evt = None
            self._bg_hard_stop_evt = None
            self._bg_thread = None
            # Prune completed draining threads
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
        """Append a single live pure-RGB in-motion observation message onto `slot.conv_wire` (KV-prefix-preserving)."""
        msgs: List[Dict[str, Any]] = [dict(m) for m in slot.conv_wire]
        if not msgs:
            return msgs
        tcp_str = f"[{slot.tcp_xyz[0]:.3f}, {slot.tcp_xyz[1]:.3f}, {slot.tcp_xyz[2]:.3f}]" if slot.tcp_xyz else "unknown"
        tgt_str = ""
        if motion_info and motion_info.get("target_xyz"):
            tx, ty, tz = motion_info["target_xyz"]
            tgt_str = f" | ACTIVE_TARGET: [{tx:.3f}, {ty:.3f}, {tz:.3f}]"
        parts: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"[In-Motion Live Observation | TCP: {tcp_str}{tgt_str}]\n"
                    "The robot is currently moving. Based on these fresher live RGB views, emit the single best "
                    "updated `python` tool call (e.g. corrected `goto` target or next step) if needed."
                ),
            }
        ]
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
                    # Prune finished tasks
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

                    # Sleep stagger_s in small 50ms slices so stop_motion() wakes immediately
                    deadline_sleep = time.monotonic() + self._stagger_s
                    while not spawn_stop_evt.is_set() and not hard_stop_evt.is_set() and time.monotonic() < deadline_sleep:
                        await asyncio.sleep(min(0.05, max(0.005, deadline_sleep - time.monotonic())))

                # Wave-v3.2.1: On soft stop (drain_inflight=True), keep the freshest `drain_keep_n`
                # in-flight tasks running naturally into FreshCandidatePool instead of killing them!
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
                # Belt-and-suspenders: purge any remaining req_id from this driver so _inflight_meta can never leak
                if driver_req_ids:
                    with self._inflight_lock:
                        for rid in driver_req_ids:
                            self._inflight_meta.pop(rid, None)
                    self._pool.notify_all()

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
        deadline: Optional[float] = None,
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
        active_summary = f"goto([{tx:.3f}, {ty:.3f}, {tz:.3f}])"
        slot = self.latest_obs()
        task_txt = task_description or (slot.task_description if slot else "")
        eff_to = (
            min(self._bok_timeout_s, max(0.5, deadline - time.monotonic()))
            if deadline is not None
            else self._bok_timeout_s
        )

        with self._tel_lock:
            self._in_motion_d2_checks += 1
        try:
            verdict = self._run_coro_fn(
                self._decision2_client.select_in_motion(
                    task_txt,
                    active_summary,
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
            with self._tel_lock:
                self._in_motion_d2_errors += 1
            return InMotionDecision(
                action="continue_active",
                timed_out=True,
                reason=str(getattr(verdict, "reason", "TimeoutError")),
            )

        with self._tel_lock:
            self._in_motion_d2_ok += 1

        probs = getattr(verdict, "probs", None)
        if not isinstance(probs, Mapping):
            return InMotionDecision(action="continue_active", reason="missing_probs")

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
        choice = str(getattr(verdict, "choice", "continue_active") or "continue_active").strip().lower()

        if choice == "early_stop" and p_stop >= self._stop_min_prob:
            with self._tel_lock:
                self._in_motion_early_stops += 1
            # BUG-V3.2-3: Flush stale pre-abort candidates so next ask() replans cleanly from live RGB
            self._pool.clear()
            return InMotionDecision(action="early_stop", prob=p_stop, margin=p_stop - p_cont, reason="early_stop")

        if choice.startswith("switch_c"):
            try:
                s_idx = int(choice.replace("switch_c", "", 1))
            except ValueError:
                s_idx = -1
            if 0 <= s_idx < len(valid_cands):
                p_sw = _p(choice)
                if p_sw is not None and p_sw >= self._switch_min_prob and (p_sw - p_cont) >= self._switch_margin - 1e-9:
                    with self._tel_lock:
                        self._in_motion_switches += 1
                        if between_call:
                            self._in_motion_between_call_switches += 1
                    sw_cand = valid_cands[s_idx][0]
                    # BUG-V3.2-3: Evict switched candidate & older ones so next ask() never replays sw_cand!
                    self._pool.evict_up_to(sw_cand.obs_ts)
                    return InMotionDecision(
                        action="switch",
                        candidate=sw_cand,
                        target_xyz=sw_cand.targets_xyz[0] if sw_cand.targets_xyz else None,
                        angles=sw_cand.angles_deg,
                        prob=p_sw,
                        margin=p_sw - p_cont,
                        reason=choice,
                    )

        return InMotionDecision(action="continue_active", prob=p_cont, margin=0.0, reason="continue_active")


__all__ = [
    "AsyncTrajectoryStreamer",
    "FreshCandidate",
    "FreshCandidatePool",
    "InMotionDecision",
    "LatestObsSlot",
]
