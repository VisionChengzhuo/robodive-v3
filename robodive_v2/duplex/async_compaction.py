"""Inkling-Style `AsyncBackgroundCompactor` for 0 ms Foreground Compaction Swaps (Wave 12).

Triggers asynchronously during physical motion once estimated context usage reaches
`trigger_frac * compact_limit` (default `70%`):
1. Takes an immutable deep snapshot of `messages` at `snapshot_msg_len` without touching
   the active conversation.
2. Summarizes the snapshot on a background daemon worker thread while the robot executes
   physical motion (overlapping summarization latency with motion!).
3. At the next turn boundary, checks non-blockingly (`future.done()` — **0 ms pause**!).
   If ready, composes:
       `head (system + Turn-0 pinned card)` + `[summary_user_msg]` + `in_flight_delta_msgs`
   (catching up cleanly over any turns/tool outputs appended while compaction ran!), swaps
   atomically into `Conversation.replace(...)`, and resets stale Responses API preserved
   encrypted outputs cleanly.
4. Fail-closed: if the background summarizer fails or returns empty text, discards cleanly
   with zero mutation of the live conversation.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import dataclass
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .contracts import mono_now

SUMMARY_PREFIX = "Another language model started to solve this problem and produced a summary of its thinking process."

# Callable(snapshot_messages, cancel_event) -> (summary_text, usage_dict)
SummaryFn = Callable[[List[Dict[str, Any]], threading.Event], Tuple[str, Dict[str, int]]]


@dataclass(frozen=True)
class CompactionDraft:
    """Completed background compaction summary awaiting non-blocking 0 ms swap."""

    snapshot_msg_len: int
    snapshot_turn: int
    head_len: int
    summary_text: str
    usage: Dict[str, int]
    started_mono: float
    ready_mono: float

    @property
    def bg_duration_s(self) -> float:
        return max(0.0, self.ready_mono - self.started_mono)


@dataclass(frozen=True)
class CompactionSwapResult:
    """Outcome of a non-blocking `try_swap_*` call at a turn boundary."""

    swapped: bool
    reason: str
    foreground_pause_s: float = 0.0
    bg_duration_s: float = 0.0
    delta_messages_preserved: int = 0
    messages_before: int = 0
    messages_after: int = 0
    pictures_removed: int = 0


def _clean_delta_messages(delta_msgs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ensure in-flight delta messages start cleanly (never starting with an orphaned `tool` msg)."""
    out = [copy.deepcopy(m) for m in delta_msgs]
    while out and str(out[0].get("role") or "") == "tool":
        out.pop(0)
    return out


class AsyncBackgroundCompactor:
    """Non-blocking background context compactor with in-flight delta catch-up and 0 ms swap."""

    def __init__(
        self,
        *,
        trigger_frac: float = 0.70,
        summarize_fn: Optional[SummaryFn] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.trigger_frac = max(0.30, min(0.95, float(trigger_frac)))
        self._summarize_fn = summarize_fn
        self._clock = clock
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robodive-async-compact")
        self._inflight_future: Optional[Future[Optional[CompactionDraft]]] = None
        self._inflight_cancel: Optional[threading.Event] = None
        self._ready_draft: Optional[CompactionDraft] = None
        self._compaction_seq: int = 0
        self._last_compacted_turn: int = -1

        # Telemetry
        self.triggered_count: int = 0
        self.swapped_count: int = 0
        self.discarded_count: int = 0
        self.delta_messages_preserved_total: int = 0
        self.total_bg_duration_s: float = 0.0
        self.total_fg_pause_s: float = 0.0

    def reset_episode(self) -> None:
        self.cancel_inflight()
        with self._lock:
            self._ready_draft = None
            self._compaction_seq = 0
            self._last_compacted_turn = -1
            self.triggered_count = 0
            self.swapped_count = 0
            self.discarded_count = 0
            self.delta_messages_preserved_total = 0
            self.total_bg_duration_s = 0.0
            self.total_fg_pause_s = 0.0

    def close(self) -> None:
        self.cancel_inflight()
        self._executor.shutdown(wait=False)

    def cancel_inflight(self) -> None:
        with self._lock:
            if self._inflight_cancel is not None:
                self._inflight_cancel.set()
            self._inflight_future = None
            self._inflight_cancel = None

    @property
    def is_inflight(self) -> bool:
        with self._lock:
            return self._inflight_future is not None and not self._inflight_future.done()

    @property
    def has_ready_draft(self) -> bool:
        self._harvest_done_locked_safe()
        with self._lock:
            return self._ready_draft is not None

    def should_trigger(self, *, estimated_tokens: int, compact_limit: int, current_turn: int) -> bool:
        if compact_limit <= 0 or estimated_tokens <= 0:
            return False
        threshold = int(float(compact_limit) * self.trigger_frac)
        if estimated_tokens < threshold:
            return False
        with self._lock:
            if current_turn <= self._last_compacted_turn:
                return False
            if self._ready_draft is not None:
                return False
            if self._inflight_future is not None and not self._inflight_future.done():
                return False
        return True

    def maybe_trigger_during_motion(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        head_len: int,
        estimated_tokens: int,
        compact_limit: int,
        current_turn: int,
        summarize_fn: Optional[SummaryFn] = None,
    ) -> Tuple[bool, str]:
        """Launch background compaction during physical motion if `estimated_tokens >= 70% * compact_limit`."""
        fn = summarize_fn or self._summarize_fn
        if fn is None:
            return False, "no_summarize_fn"
        if compact_limit <= 0:
            return False, "compaction_disabled"
        threshold = int(float(compact_limit) * self.trigger_frac)
        if estimated_tokens < threshold:
            return False, f"below_trigger({estimated_tokens}<{threshold})"
        if len(messages) <= max(1, int(head_len)):
            return False, "nothing_after_head"

        with self._lock:
            if current_turn <= self._last_compacted_turn:
                return False, "already_compacted_this_turn"
            if self._ready_draft is not None:
                return False, "draft_already_ready"
            if self._inflight_future is not None and not self._inflight_future.done():
                return False, "compaction_already_inflight"

            snap_msgs = copy.deepcopy([dict(m) for m in messages])
            snap_len = len(snap_msgs)
            snap_head = max(1, min(int(head_len), snap_len))
            cancel_ev = threading.Event()
            t0 = mono_now(self._clock)
            self._inflight_cancel = cancel_ev
            self.triggered_count += 1

            def _bg_worker() -> Optional[CompactionDraft]:
                try:
                    if cancel_ev.is_set():
                        return None
                    summary_txt, usage = fn(snap_msgs, cancel_ev)
                    if cancel_ev.is_set():
                        return None
                    clean_txt = str(summary_txt or "").strip()
                    if not clean_txt:
                        return None
                    t1 = mono_now(self._clock)
                    return CompactionDraft(
                        snapshot_msg_len=snap_len,
                        snapshot_turn=int(current_turn),
                        head_len=snap_head,
                        summary_text=clean_txt,
                        usage=dict(usage or {}),
                        started_mono=t0,
                        ready_mono=t1,
                    )
                except Exception:
                    return None

            self._inflight_future = self._executor.submit(_bg_worker)
            return True, f"triggered_at_{estimated_tokens}/{compact_limit}"

    def _harvest_done_locked_safe(self) -> None:
        with self._lock:
            fut = self._inflight_future
            if fut is None or not fut.done():
                return
            self._inflight_future = None
            self._inflight_cancel = None
            try:
                draft = fut.result(timeout=0.0)
            except Exception:
                draft = None
            if draft is None:
                self.discarded_count += 1
            else:
                self._ready_draft = draft

    def _build_compacted_messages(
        self,
        current_messages: Sequence[Dict[str, Any]],
        draft: CompactionDraft,
        *,
        state_note: str = "",
    ) -> Tuple[List[Dict[str, Any]], int]:
        head = [copy.deepcopy(m) for m in current_messages[: draft.head_len]]
        # In-flight delta messages appended AFTER snapshot while background summary ran!
        raw_delta = current_messages[draft.snapshot_msg_len :] if len(current_messages) > draft.snapshot_msg_len else []
        delta = _clean_delta_messages(raw_delta)

        note_suffix = (
            f"\n\n{state_note}"
            if state_note
            else (
                f"\n\n[Async background compaction {self._compaction_seq + 1}, "
                f"summarized through turn {draft.snapshot_turn}; {len(delta)} in-flight delta messages preserved. "
                "The Python session with its variables, robot and scene are unchanged.]"
            )
        )
        summary_msg: Dict[str, Any] = {
            "role": "user",
            "content": f"{SUMMARY_PREFIX}\n\n{draft.summary_text}{note_suffix}",
        }
        return head + [summary_msg] + delta, len(delta)

    def try_swap_into_messages(
        self,
        current_messages: List[Dict[str, Any]],
        *,
        current_turn: int,
        state_note: str = "",
    ) -> Tuple[Optional[List[Dict[str, Any]]], CompactionSwapResult]:
        """Non-blocking 0 ms swap into a plain message list if a background draft is ready."""
        t0 = mono_now(self._clock)
        self._harvest_done_locked_safe()
        with self._lock:
            draft = self._ready_draft
            if draft is None:
                reason = "inflight_not_ready" if (self._inflight_future is not None) else "no_draft"
                return None, CompactionSwapResult(swapped=False, reason=reason)
            self._ready_draft = None
            if len(current_messages) < draft.head_len:
                self.discarded_count += 1
                return None, CompactionSwapResult(swapped=False, reason="conversation_shorter_than_head")

            new_msgs, delta_n = self._build_compacted_messages(
                current_messages, draft, state_note=state_note
            )
            self._compaction_seq += 1
            self._last_compacted_turn = max(int(current_turn), draft.snapshot_turn)
            self.swapped_count += 1
            self.delta_messages_preserved_total += delta_n
            self.total_bg_duration_s += draft.bg_duration_s
            fg_pause = max(0.0, mono_now(self._clock) - t0)
            self.total_fg_pause_s += fg_pause
            res = CompactionSwapResult(
                swapped=True,
                reason="swapped_0ms",
                foreground_pause_s=fg_pause,
                bg_duration_s=draft.bg_duration_s,
                delta_messages_preserved=delta_n,
                messages_before=len(current_messages),
                messages_after=len(new_msgs),
            )
            return new_msgs, res

    def try_swap_into_conversation(
        self,
        conv: Any,
        *,
        current_turn: int,
        gateway: Any = None,
        state_note: str = "",
    ) -> CompactionSwapResult:
        """Non-blocking 0 ms swap into a HexaShell `Conversation` (and reset stale gateway outputs)."""
        cur_msgs = getattr(conv, "messages", None)
        if not isinstance(cur_msgs, list):
            return CompactionSwapResult(swapped=False, reason="invalid_conversation")
        new_msgs, res = self.try_swap_into_messages(
            cur_msgs, current_turn=current_turn, state_note=state_note
        )
        if not res.swapped or new_msgs is None:
            return res
        removed = conv.replace(new_msgs) if hasattr(conv, "replace") else []
        # Clear stale Responses API preserved encrypted outputs after compaction boundary
        if gateway is not None and hasattr(gateway, "_preserved_outputs"):
            try:
                gateway._preserved_outputs.clear()
                if hasattr(gateway, "_preserved_msg_fingerprints"):
                    gateway._preserved_msg_fingerprints.clear()
            except Exception:
                pass
        return CompactionSwapResult(
            swapped=True,
            reason=res.reason,
            foreground_pause_s=res.foreground_pause_s,
            bg_duration_s=res.bg_duration_s,
            delta_messages_preserved=res.delta_messages_preserved,
            messages_before=res.messages_before,
            messages_after=len(conv.messages),
            pictures_removed=len(removed) if removed else 0,
        )

    def telemetry_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "trigger_frac": self.trigger_frac,
                "triggered_count": self.triggered_count,
                "swapped_count": self.swapped_count,
                "discarded_count": self.discarded_count,
                "delta_messages_preserved_total": self.delta_messages_preserved_total,
                "total_bg_duration_s": round(self.total_bg_duration_s, 6),
                "total_fg_pause_s": round(self.total_fg_pause_s, 6),
            }
