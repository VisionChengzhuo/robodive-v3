"""SWAN All-Turn Async SAM 3 Pre-Warmer & Single-Flight `CachedSam3Client`.

Implements S4 ("Speculate Wide, Answer Narrow") strictly inside `robodive_v2/perception/`:
- `extract_instruction_noun_phrases(instruction)`: 100% task-agnostic regex/NLP noun-phrase
  extraction from the episode instruction string (zero hardcoded task/object lists).
- `CachedSam3Client`: drop-in wrapper around `hexashell.vision.sam3_client.Sam3Client`
  providing single-flight request deduplication & bounded single-episode caching for both
  `upload(image)` and `segment(image, ...)`. In-stream speculative queries and live cell
  `find`/`measure` calls coalesce onto one RPC with 0 ms duplicate wait.
- `SwanScenePrewarmer`: launches asynchronously during Turn-1 cloud TTFT AND on every
  inter-turn cloud wait / post-motion settle using `ThreadPoolExecutor(max_workers=4)`:
    1. Pre-uploads & pre-encodes head + wrist pure-RGB images to SAM 3 (`sam.upload()`).
    2. Speculatively pre-segments extracted noun phrases / active queries on the pinned
       `frame_id` into `CachedSam3Client`.
    3. Optionally pre-triangulates / measures into `EpisodeThingCache` pinned strictly to
       `frame_id` (auto-invalidated on any robot motion / frame change, zero cross-episode
       persistence).

Hard compliance invariants:
- Pure RGB only (rejects any simulator depth keys via `assert_zero_sim_depth_obs`).
- Zero task/object hardcoding; zero cross-episode persistence (`reset_episode()` wipes all state).
- Strictly non-blocking background execution (never delays `sim_motion` or mutates `sync_baseline`).
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import os
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .depth_guard import assert_zero_sim_depth_obs, is_forbidden_sim_depth_key
from .thing_cache import CachedThingGeom, EpisodeThingCache

_ENV_TRUE = frozenset({"1", "true", "yes", "on"})


def env_flag_enabled(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in _ENV_TRUE


def compute_rgb_image_id(rgb: np.ndarray) -> str:
    """Compute the exact content SHA-256 `image_id` used by `services/sam3_server.py`."""
    arr = np.ascontiguousarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(
            f"image must be H x W x 3 uint8 RGB, got shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}"
        )
    h, w = int(arr.shape[0]), int(arr.shape[1])
    digest = hashlib.sha256(b"%dx%d:" % (h, w))
    digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 100% Task-Agnostic Local Noun-Phrase Extractor (zero hardcoded task lists)
# ---------------------------------------------------------------------------
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[,.;:!?/()\[\]]+|\b(?:and|then|while|before|after|until|using|with|into|onto|from|to|on|in|inside|within|near|beside|next\s+to|above|below|over|under|between|across|through|toward|towards|against|along|around|at|by|for|of)\b)",
    flags=re.IGNORECASE,
)

_LEADING_ACTION_VERBS = frozenset(
    {
        "pick",
        "place",
        "put",
        "move",
        "grasp",
        "grab",
        "lift",
        "drop",
        "push",
        "pull",
        "press",
        "turn",
        "rotate",
        "twist",
        "align",
        "slide",
        "insert",
        "open",
        "close",
        "shut",
        "reach",
        "take",
        "bring",
        "stack",
        "sort",
        "arrange",
        "organize",
        "hold",
        "release",
        "set",
        "fill",
        "empty",
        "clean",
        "wipe",
        "fold",
        "unfold",
        "fasten",
        "tighten",
        "loosen",
        "plug",
        "unplug",
        "pour",
        "scoop",
        "flip",
        "hang",
        "mount",
        "remove",
        "extract",
        "retrieve",
        "transfer",
        "carry",
        "deliver",
        "insert",
        "fit",
        "seat",
        "position",
        "locate",
        "find",
        "measure",
        "check",
        "ensure",
        "make",
        "keep",
        "leave",
        "return",
        "use",
        "need",
        "must",
        "should",
        "please",
        "carefully",
        "gently",
        "slowly",
        "firmly",
        "completely",
        "fully",
        "first",
        "finally",
        "next",
        "start",
        "begin",
        "continue",
        "finish",
        "complete",
    }
)

_DETERMINERS_AND_FILLERS = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "each",
        "every",
        "all",
        "both",
        "any",
        "some",
        "its",
        "their",
        "your",
        "our",
        "my",
        "one",
        "two",
        "three",
        "four",
        "up",
        "down",
        "out",
        "off",
        "away",
        "back",
        "backwards",
        "forwards",
        "together",
        "apart",
        "properly",
        "correctly",
        "securely",
        "neatly",
        "upright",
        "flat",
        "straight",
    }
)

_STOP_NOUNS = frozenset(
    {
        "it",
        "them",
        "they",
        "itself",
        "themselves",
        "something",
        "anything",
        "nothing",
        "here",
        "there",
        "where",
        "way",
        "side",
        "order",
        "position",
        "location",
        "place",
        "spot",
        "area",
        "region",
        "zone",
        "center",
        "middle",
        "end",
        "top",
        "bottom",
        "left",
        "right",
        "front",
        "back",
        "robot",
        "arm",
        "arms",
        "gripper",
        "grippers",
        "hand",
        "hands",
        "workspace",
        "head",
        "wrist",
        "left_wrist",
        "right_wrist",
        "agentview",
        "camera",
        "table",
        "tabletop",
        "surface",
        "step",
        "task",
        "goal",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]*")


def extract_instruction_noun_phrases(instruction: str, *, max_phrases: int = 8) -> List[str]:
    """Extract concise, task-agnostic candidate object noun phrases from a natural instruction.

    Uses purely generic clause splitting + leading-verb/determiner trimming (zero task names,
    zero hardcoded object dictionaries). Preserves adjective + noun modifiers (e.g. "red mug",
    "wooden tray") and returns deduplicated lowercase phrases in mention order.
    """
    text = str(instruction or "").strip()
    if not text or max_phrases <= 0:
        return []

    phrases: List[str] = []
    seen: set[str] = set()

    for raw_clause in _CLAUSE_SPLIT_RE.split(text):
        tokens = [t.lower().replace("_", " ").strip() for t in _TOKEN_RE.findall(raw_clause)]
        # Flatten any underscore-expanded tokens cleanly
        flat: List[str] = []
        for tok in tokens:
            for sub in tok.split():
                if sub:
                    flat.append(sub)
        if not flat:
            continue

        # Strip leading imperative/auxiliary verbs, adverbs, and determiners
        idx = 0
        while idx < len(flat) and (
            flat[idx] in _LEADING_ACTION_VERBS
            or flat[idx] in _DETERMINERS_AND_FILLERS
            or flat[idx] in ("be", "is", "are", "was", "were", "being", "been", "have", "has", "do", "does", "so", "as", "if", "not")
        ):
            idx += 1

        # Trim trailing adverbial/particle words
        end = len(flat)
        while end > idx and (
            flat[end - 1] in _DETERMINERS_AND_FILLERS
            or flat[end - 1] in _LEADING_ACTION_VERBS
        ):
            end -= 1

        span = flat[idx:end]
        if not span:
            continue

        # If a verb appears mid-span (e.g. "red cube sitting"), keep the noun phrase before it
        trimmed: List[str] = []
        for tok in span:
            if tok in _LEADING_ACTION_VERBS or (len(tok) > 4 and tok.endswith("ing") and trimmed):
                break
            if tok in ("is", "are", "was", "were", "that", "which", "who"):
                break
            trimmed.append(tok)

        if not trimmed:
            continue

        # Cap phrase length to last 4 tokens (preserves adjectives + head noun)
        if len(trimmed) > 4:
            trimmed = trimmed[-4:]

        # Reject phrases consisting solely of stop nouns / directional words / short filler
        if all(t in _STOP_NOUNS or t in _DETERMINERS_AND_FILLERS or len(t) <= 1 for t in trimmed):
            continue
        if trimmed[-1] in _STOP_NOUNS and len(trimmed) == 1:
            continue

        cand = " ".join(trimmed)
        if cand not in seen:
            seen.add(cand)
            phrases.append(cand)
            if len(phrases) >= int(max_phrases):
                break

    return phrases


# ---------------------------------------------------------------------------
# Single-Flight `CachedSam3Client`
# ---------------------------------------------------------------------------
def _canonical_points(points: Any) -> Optional[Tuple[Tuple[float, float], ...]]:
    if points is None:
        return None
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape == (2,):
        arr = arr[None]
    return tuple((round(float(p[0]), 2), round(float(p[1]), 2)) for p in arr)


def _canonical_labels(labels: Any) -> Optional[Tuple[int, ...]]:
    if labels is None:
        return None
    return tuple(int(v) for v in labels)


def _canonical_box(box: Any) -> Optional[Tuple[float, float, float, float]]:
    if box is None:
        return None
    vals = [round(float(v), 2) for v in box]
    if len(vals) != 4:
        return None
    return (vals[0], vals[1], vals[2], vals[3])


class CachedSam3Client:
    """Thread-safe single-flight deduplicating wrapper around `Sam3Client`.

    Guarantees:
    - Single-flight `upload(image)`: concurrent pre-warmer and live callers uploading the
      same RGB image share ONE `/image` RPC.
    - Single-flight `segment(image, ...)`: if a speculative `prefetch()` is in-flight for
      the exact same `(image_id, prompt)`, a live `segment()` call joins the existing Future
      (0 ms duplicate RPC wait); if already completed, returns immediately from bounded LRU.
    - Strictly single-episode cache: `reset_episode()` wipes all cached masks and uploaded
      tracking (zero cross-episode persistence).
    - Cleanly toggleable (`enabled=False` or `ROBODIVE_ENABLE_SAM3_SINGLE_FLIGHT=0` passes
      directly through to the wrapped client).
    """

    def __init__(
        self,
        sam_client: Any,
        *,
        enabled: Optional[bool] = None,
        max_cached_segments: int = 256,
        max_uploaded_ids: int = 256,
        max_workers: int = 4,
    ) -> None:
        self._inner = sam_client
        self.enabled = env_flag_enabled("ROBODIVE_ENABLE_SAM3_SINGLE_FLIGHT", True) if enabled is None else bool(enabled)
        self._max_cached_segments = max(1, int(max_cached_segments))
        self._max_uploaded_ids = max(1, int(max_uploaded_ids))
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="sam3-sf")
        self._lock = threading.Lock()
        self._uploaded_ids: OrderedDict[str, None] = OrderedDict()
        self._inflight_uploads: Dict[str, Future[str]] = {}
        self._segment_cache: OrderedDict[Tuple[Any, ...], List[Any]] = OrderedDict()
        self._inflight_segments: Dict[Tuple[Any, ...], Future[List[Any]]] = {}
        self._episode_gen: int = 0
        self._stats: Dict[str, int] = {
            "upload_calls": 0,
            "upload_rpc": 0,
            "upload_cache_hits": 0,
            "upload_coalesced": 0,
            "segment_calls": 0,
            "segment_rpc": 0,
            "segment_cache_hits": 0,
            "segment_coalesced": 0,
            "prefetch_submitted": 0,
        }

    @property
    def inner(self) -> Any:
        return self._inner

    @property
    def url(self) -> str:
        return str(getattr(self._inner, "url", ""))

    @property
    def stats(self) -> Dict[str, Any]:
        inner_stats = getattr(self._inner, "stats", {})
        out = dict(inner_stats) if isinstance(inner_stats, Mapping) else {}
        out.update(self.stats_snapshot())
        return out

    def stats_snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def reset_episode(self) -> None:
        """Clear all cached segmentations and upload hints (zero cross-episode persistence)."""
        with self._lock:
            self._episode_gen += 1
            self._segment_cache.clear()
            self._uploaded_ids.clear()
            for fut in self._inflight_segments.values():
                fut.cancel()
            self._inflight_segments.clear()
            for fut in self._inflight_uploads.values():
                fut.cancel()
            self._inflight_uploads.clear()

    def close(self) -> None:
        self.reset_episode()
        self._pool.shutdown(wait=False)
        if hasattr(self._inner, "close"):
            self._inner.close()

    def health(self) -> dict:
        return self._inner.health()

    def available(self) -> bool:
        return bool(self._inner.available())

    def __enter__(self) -> "CachedSam3Client":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- single-flight upload ------------------------------------------------

    def _start_or_join_upload(self, rgb: np.ndarray, img_id: str) -> Tuple[Optional[str], Optional[Future[str]], bool]:
        """Returns `(cached_id, inflight_future, is_owner)`."""
        with self._lock:
            self._stats["upload_calls"] += 1
            if img_id in self._uploaded_ids:
                self._uploaded_ids.move_to_end(img_id)
                self._stats["upload_cache_hits"] += 1
                return img_id, None, False
            existing = self._inflight_uploads.get(img_id)
            if existing is not None:
                self._stats["upload_coalesced"] += 1
                return None, existing, False
            fut: Future[str] = Future()
            self._inflight_uploads[img_id] = fut
            return None, fut, True

    def _execute_upload_owner(self, rgb: np.ndarray, img_id: str, fut: Future[str], ep_gen: int) -> str:
        try:
            with self._lock:
                self._stats["upload_rpc"] += 1
            res_id = str(self._inner.upload(rgb))
            with self._lock:
                if self._episode_gen == ep_gen:
                    self._uploaded_ids[img_id] = None
                    self._uploaded_ids.move_to_end(img_id)
                    while len(self._uploaded_ids) > self._max_uploaded_ids:
                        self._uploaded_ids.popitem(last=False)
            if not fut.done():
                fut.set_result(res_id)
            return res_id
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            with self._lock:
                if self._inflight_uploads.get(img_id) is fut:
                    self._inflight_uploads.pop(img_id, None)

    def upload(self, image: np.ndarray) -> str:
        """Single-flight synchronous upload; joins any in-flight prewarm upload for the same frame."""
        if not self.enabled:
            return str(self._inner.upload(image))
        rgb = np.ascontiguousarray(image)
        img_id = compute_rgb_image_id(rgb)
        ep_gen = self._episode_gen
        cached, fut, is_owner = self._start_or_join_upload(rgb, img_id)
        if cached is not None:
            return cached
        assert fut is not None
        if is_owner:
            return self._execute_upload_owner(rgb, img_id, fut, ep_gen)
        return str(fut.result())

    def prewarm_image(self, image: np.ndarray) -> Future[str]:
        """Fire-and-forget async `sam.upload(image)` using single-flight deduplication."""
        rgb = np.ascontiguousarray(image)
        if not self.enabled:
            return self._pool.submit(self._inner.upload, rgb)
        img_id = compute_rgb_image_id(rgb)
        ep_gen = self._episode_gen
        cached, fut, is_owner = self._start_or_join_upload(rgb, img_id)
        if cached is not None:
            done_f: Future[str] = Future()
            done_f.set_result(cached)
            return done_f
        assert fut is not None
        if is_owner:
            self._pool.submit(self._execute_upload_owner, rgb, img_id, fut, ep_gen)
        return fut

    # -- single-flight segment -----------------------------------------------

    @staticmethod
    def _segment_key(
        img_id: str,
        *,
        text: str | None,
        points: Sequence | None,
        labels: Sequence[int] | None,
        box: Sequence[float] | None,
        max_masks: int,
        min_score: float,
        multimask: bool | None,
    ) -> Tuple[Any, ...]:
        text_norm = " ".join(str(text).strip().lower().split()) if text is not None else None
        return (
            img_id,
            text_norm,
            _canonical_points(points),
            _canonical_labels(labels),
            _canonical_box(box),
            int(max_masks),
            round(float(min_score), 5),
            None if multimask is None else bool(multimask),
        )

    def _start_or_join_segment(
        self,
        key: Tuple[Any, ...],
        *,
        count_call: bool,
    ) -> Tuple[Optional[List[Any]], Optional[Future[List[Any]]], bool]:
        with self._lock:
            if count_call:
                self._stats["segment_calls"] += 1
            cached = self._segment_cache.get(key)
            if cached is not None:
                self._segment_cache.move_to_end(key)
                if count_call:
                    self._stats["segment_cache_hits"] += 1
                return list(cached), None, False
            existing = self._inflight_segments.get(key)
            if existing is not None:
                if count_call:
                    self._stats["segment_coalesced"] += 1
                return None, existing, False
            fut: Future[List[Any]] = Future()
            self._inflight_segments[key] = fut
            return None, fut, True

    def _execute_segment_owner(
        self,
        rgb: np.ndarray,
        img_id: str,
        key: Tuple[Any, ...],
        fut: Future[List[Any]],
        ep_gen: int,
        kwargs: Dict[str, Any],
    ) -> List[Any]:
        try:
            # Wait for any in-flight upload of the same frame so `/segment` never races `/image`
            with self._lock:
                up_fut = self._inflight_uploads.get(img_id)
            if up_fut is not None:
                try:
                    up_fut.result()
                except Exception:
                    pass
            with self._lock:
                self._stats["segment_rpc"] += 1
            res = list(self._inner.segment(rgb, **kwargs))
            with self._lock:
                if self._episode_gen == ep_gen:
                    self._uploaded_ids[img_id] = None
                    self._uploaded_ids.move_to_end(img_id)
                    self._segment_cache[key] = list(res)
                    self._segment_cache.move_to_end(key)
                    while len(self._segment_cache) > self._max_cached_segments:
                        self._segment_cache.popitem(last=False)
            if not fut.done():
                fut.set_result(res)
            return list(res)
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            with self._lock:
                if self._inflight_segments.get(key) is fut:
                    self._inflight_segments.pop(key, None)

    def segment(
        self,
        image: np.ndarray,
        *,
        text: str | None = None,
        points: Sequence | None = None,
        labels: Sequence[int] | None = None,
        box: Sequence[float] | None = None,
        max_masks: int = 8,
        min_score: float = 0.0,
        multimask: bool | None = None,
    ) -> List[Any]:
        """Single-flight synchronous segment; coalesces with any in-flight speculative prefetch."""
        kwargs = {
            "text": text,
            "points": points,
            "labels": labels,
            "box": box,
            "max_masks": max_masks,
            "min_score": min_score,
            "multimask": multimask,
        }
        if not self.enabled:
            return list(self._inner.segment(image, **kwargs))
        rgb = np.ascontiguousarray(image)
        img_id = compute_rgb_image_id(rgb)
        key = self._segment_key(img_id, **kwargs)
        ep_gen = self._episode_gen
        cached, fut, is_owner = self._start_or_join_segment(key, count_call=True)
        if cached is not None:
            return cached
        assert fut is not None
        if is_owner:
            return self._execute_segment_owner(rgb, img_id, key, fut, ep_gen, kwargs)
        return list(fut.result())

    def prefetch(
        self,
        image: np.ndarray,
        *,
        text: str | None = None,
        points: Sequence | None = None,
        labels: Sequence[int] | None = None,
        box: Sequence[float] | None = None,
        max_masks: int = 8,
        min_score: float = 0.0,
        multimask: bool | None = None,
    ) -> Future[List[Any]]:
        """Launch non-blocking background single-flight segmentation."""
        rgb = np.ascontiguousarray(image)
        kwargs = {
            "text": text,
            "points": points,
            "labels": labels,
            "box": box,
            "max_masks": max_masks,
            "min_score": min_score,
            "multimask": multimask,
        }
        if not self.enabled:
            return self._pool.submit(self._inner.segment, rgb, **kwargs)
        img_id = compute_rgb_image_id(rgb)
        key = self._segment_key(img_id, **kwargs)
        ep_gen = self._episode_gen
        cached, fut, is_owner = self._start_or_join_segment(key, count_call=False)
        if cached is not None:
            done_f: Future[List[Any]] = Future()
            done_f.set_result(cached)
            return done_f
        assert fut is not None
        if is_owner:
            with self._lock:
                self._stats["prefetch_submitted"] += 1
            self._pool.submit(self._execute_segment_owner, rgb, img_id, key, fut, ep_gen, kwargs)
        return fut


# ---------------------------------------------------------------------------
# SWAN All-Turn Async Scene Pre-Warmer
# ---------------------------------------------------------------------------
@dataclass
class SwanPrewarmHandle:
    """Handle returned immediately by `SwanScenePrewarmer.prewarm_turn(...)`."""

    frame_id: int
    generation: int
    is_turn1: bool
    cams: Tuple[str, ...]
    queries: Tuple[str, ...]
    upload_futures: Dict[str, Future[str]] = field(default_factory=dict)
    segment_futures: Dict[str, Future[Any]] = field(default_factory=dict)
    measure_futures: Dict[str, Future[Any]] = field(default_factory=dict)
    launched_mono_ts: float = field(default_factory=time.monotonic)
    cancelled: bool = False

    def wait_uploads(self, timeout_s: float = 2.0) -> Dict[str, Optional[str]]:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        out: Dict[str, Optional[str]] = {}
        for cam, fut in self.upload_futures.items():
            rem = max(0.0, deadline - time.monotonic())
            try:
                out[cam] = fut.result(timeout=rem)
            except Exception:
                out[cam] = None
        return out

    def wait_all(self, timeout_s: float = 3.0) -> None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        for group in (self.upload_futures, self.segment_futures, self.measure_futures):
            for fut in group.values():
                rem = max(0.0, deadline - time.monotonic())
                try:
                    fut.result(timeout=rem)
                except Exception:
                    pass


class SwanScenePrewarmer:
    """SWAN All-Turn Async SAM 3 Pre-Warmer (Turn-1 TTFT + inter-turn cloud wait / settle).

    Runs on a bounded `ThreadPoolExecutor(max_workers=4)`:
    1. Immediately pre-uploads head + wrist RGB images to SAM 3 on every turn.
    2. Extracts task-agnostic noun phrases from the instruction (plus any active inter-turn
       queries) and fans out read-only single-flight `/segment` queries on the primary camera.
    3. Optionally pre-triangulates / measures into `EpisodeThingCache` pinned to `frame_id`.
    4. Immediately cancels queued speculative work and invalidates old `frame_id` containment
       entries on any robot motion (`on_motion(new_frame_id)`).
    """

    def __init__(
        self,
        cached_sam: Optional[CachedSam3Client] = None,
        *,
        thing_cache: Optional[EpisodeThingCache] = None,
        enabled: Optional[bool] = None,
        max_workers: int = 4,
        max_queries_turn1: int = 6,
        max_queries_interturn: int = 4,
        primary_cams: Sequence[str] = ("head", "agentview", "front"),
    ) -> None:
        self.cached_sam = cached_sam
        self.thing_cache = thing_cache
        self.enabled = env_flag_enabled("ROBODIVE_ENABLE_SWAN_PREWARMER", False) if enabled is None else bool(enabled)
        self._max_workers = max(1, int(max_workers))
        self._max_queries_turn1 = max(0, int(max_queries_turn1))
        self._max_queries_interturn = max(0, int(max_queries_interturn))
        self._primary_cams = tuple(primary_cams)
        self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="swan-prewarm")
        self._lock = threading.Lock()
        self._min_valid_frame_id: int = 0
        self._generation: int = 0
        self._episode_queries: List[str] = []
        self._active_handles: List[SwanPrewarmHandle] = []
        self._stats: Dict[str, int] = {
            "turns_prewarmed": 0,
            "turn1_prewarms": 0,
            "interturn_prewarms": 0,
            "images_preuploaded": 0,
            "queries_speculated": 0,
            "containment_stored": 0,
            "cancelled_on_motion": 0,
            "stale_skipped": 0,
        }

    def set_sam_client(self, sam_client: Any) -> CachedSam3Client:
        if isinstance(sam_client, CachedSam3Client):
            self.cached_sam = sam_client
        else:
            self.cached_sam = CachedSam3Client(sam_client, max_workers=self._max_workers)
        return self.cached_sam

    def reset_episode(self) -> None:
        """Clear all episode state & cancel pending tasks (zero cross-episode leak)."""
        with self._lock:
            self._generation += 1
            self._min_valid_frame_id = 0
            self._episode_queries.clear()
            for h in self._active_handles:
                h.cancelled = True
                for grp in (h.upload_futures, h.segment_futures, h.measure_futures):
                    for fut in grp.values():
                        fut.cancel()
            self._active_handles.clear()
        if self.cached_sam is not None:
            self.cached_sam.reset_episode()
        if self.thing_cache is not None:
            self.thing_cache.reset()

    def close(self) -> None:
        self.reset_episode()
        self._pool.shutdown(wait=False)

    def on_motion(self, new_frame_id: int) -> int:
        """Invalidate older frame prewarms immediately when robot moves or scene advances."""
        cancelled = 0
        with self._lock:
            self._min_valid_frame_id = max(self._min_valid_frame_id, int(new_frame_id))
            kept: List[SwanPrewarmHandle] = []
            for h in self._active_handles:
                if h.frame_id < self._min_valid_frame_id:
                    h.cancelled = True
                    for grp in (h.segment_futures, h.measure_futures):
                        for fut in grp.values():
                            if fut.cancel():
                                cancelled += 1
                else:
                    kept.append(h)
            self._active_handles = kept
            self._stats["cancelled_on_motion"] += cancelled
        if self.thing_cache is not None:
            self.thing_cache.on_motion(int(new_frame_id))
        return cancelled

    def _is_frame_still_valid(self, frame_id: int, generation: int) -> bool:
        with self._lock:
            return generation == self._generation and int(frame_id) >= self._min_valid_frame_id

    @staticmethod
    def _coerce_thing_to_cached_geom(thing: Any, *, query: str, frame_id: int) -> Optional[CachedThingGeom]:
        if isinstance(thing, CachedThingGeom):
            return CachedThingGeom(
                thing_key=thing.thing_key or query,
                thing_id=thing.thing_id,
                label=thing.label or query,
                center_xyz=thing.center_xyz,
                size=thing.size,
                top_z=thing.top_z,
                bottom_z=thing.bottom_z,
                height_m=thing.height_m,
                yaw_deg=thing.yaw_deg,
                is_round=thing.is_round,
                frame_id=int(frame_id),
                mono_ts=time.monotonic(),
                uncertainty_m=thing.uncertainty_m,
                views=thing.views,
                provenance=thing.provenance or "swan_prewarm_pure_rgb",
            )
        if thing is None or not getattr(thing, "found", False):
            return None
        center = getattr(thing, "center_xyz", None)
        size = getattr(thing, "size", None)
        if center is None or size is None:
            return None
        c = tuple(float(v) for v in center)
        sz = tuple(float(v) for v in size)
        top_z = float(thing.top) if getattr(thing, "top", None) is not None else (c[2] + 0.5 * sz[2])
        height_m = float(sz[2])
        bottom_z = float(thing.on_z) if getattr(thing, "on_z", None) is not None else (top_z - height_m)
        err_mm = getattr(thing, "err_mm", None)
        unc_m = (float(err_mm) / 1000.0) if (err_mm is not None and err_mm > 0) else 0.015
        label = str(getattr(thing, "label", "") or query)
        return CachedThingGeom(
            thing_key=query,
            thing_id=int(getattr(thing, "id", 0)),
            label=label,
            center_xyz=(c[0], c[1], c[2]),
            size=(sz[0], sz[1], sz[2]),
            top_z=round(top_z, 4),
            bottom_z=round(bottom_z, 4),
            height_m=round(height_m, 4),
            yaw_deg=getattr(thing, "grip_yaw", None),
            is_round=bool(getattr(thing, "round", False)),
            frame_id=int(frame_id),
            mono_ts=time.monotonic(),
            uncertainty_m=round(unc_m, 4),
            views=tuple(getattr(thing, "views", ()) or ()),
            provenance="swan_prewarm_pure_rgb",
        )

    def prewarm_turn(
        self,
        *,
        frame_id: int,
        rgb_by_cam: Mapping[str, np.ndarray],
        instruction: str = "",
        extra_queries: Sequence[str] = (),
        measure_fn: Optional[Callable[[str], Any]] = None,
        is_turn1: bool = False,
    ) -> Optional[SwanPrewarmHandle]:
        """Asynchronously pre-upload RGB cameras and speculatively segment/measure noun phrases.

        Safe to call on Turn-1 cloud TTFT AND on every inter-turn cloud wait / post-motion settle.
        Returns a `SwanPrewarmHandle` immediately without blocking the caller.
        """
        if not self.enabled:
            return None

        # Pure-RGB zero-sim-depth compliance enforcement
        assert_zero_sim_depth_obs(rgb_by_cam, context="SwanScenePrewarmer.prewarm_turn")

        clean_rgb: Dict[str, np.ndarray] = {}
        for cam, img in (rgb_by_cam or {}).items():
            if is_forbidden_sim_depth_key(cam) or img is None:
                continue
            arr = np.asarray(img)
            if arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8:
                clean_rgb[str(cam)] = np.ascontiguousarray(arr)

        if not clean_rgb and measure_fn is None:
            return None

        fid = int(frame_id)
        with self._lock:
            if fid < self._min_valid_frame_id:
                self._stats["stale_skipped"] += 1
                return None
            gen = self._generation
            if instruction:
                extracted = extract_instruction_noun_phrases(instruction, max_phrases=max(self._max_queries_turn1, 8))
                for p in extracted:
                    if p not in self._episode_queries:
                        self._episode_queries.append(p)
            base_queries = list(self._episode_queries)

        # Build deduplicated query list for this turn (extra active queries first on inter-turn)
        max_q = self._max_queries_turn1 if is_turn1 else self._max_queries_interturn
        ordered_q: List[str] = []
        seen_q: set[str] = set()
        sources: Iterable[str] = list(extra_queries) + base_queries if not is_turn1 else base_queries + list(extra_queries)
        for q in sources:
            qn = " ".join(str(q or "").strip().lower().split())
            if qn and qn not in seen_q:
                seen_q.add(qn)
                ordered_q.append(qn)
                if len(ordered_q) >= max_q:
                    break

        handle = SwanPrewarmHandle(
            frame_id=fid,
            generation=gen,
            is_turn1=bool(is_turn1),
            cams=tuple(clean_rgb.keys()),
            queries=tuple(ordered_q),
        )

        with self._lock:
            self._stats["turns_prewarmed"] += 1
            if is_turn1:
                self._stats["turn1_prewarms"] += 1
            else:
                self._stats["interturn_prewarms"] += 1
            self._active_handles.append(handle)
            # Keep bounded recent handle history
            if len(self._active_handles) > 8:
                self._active_handles = self._active_handles[-8:]

        # Stage 1 (ALL turns): immediately pre-upload all RGB cameras (head + wrists)
        if self.cached_sam is not None:
            for cam, arr in clean_rgb.items():
                up_fut = self.cached_sam.prewarm_image(arr)
                handle.upload_futures[cam] = up_fut
                with self._lock:
                    self._stats["images_preuploaded"] += 1

        # Pick primary camera for wide noun-phrase segmentation
        primary_rgb: Optional[np.ndarray] = None
        for cname in self._primary_cams:
            if cname in clean_rgb:
                primary_rgb = clean_rgb[cname]
                break
        if primary_rgb is None and clean_rgb:
            primary_rgb = next(iter(clean_rgb.values()))

        # Stage 2: wide single-flight SAM 3 segmentation on primary RGB
        if self.cached_sam is not None and primary_rgb is not None and ordered_q:
            for phrase in ordered_q:
                def _run_seg(q: str = phrase, img: np.ndarray = primary_rgb) -> Any:
                    if not self._is_frame_still_valid(fid, gen) or handle.cancelled:
                        with self._lock:
                            self._stats["stale_skipped"] += 1
                        return None
                    return self.cached_sam.prefetch(img, text=q).result()

                handle.segment_futures[phrase] = self._pool.submit(_run_seg)
                with self._lock:
                    self._stats["queries_speculated"] += 1

        # Stage 3: optional read-only wide triangulation / measure into frame-pinned EpisodeThingCache
        if measure_fn is not None and ordered_q:
            for phrase in ordered_q:
                def _run_measure(q: str = phrase) -> Any:
                    if not self._is_frame_still_valid(fid, gen) or handle.cancelled:
                        with self._lock:
                            self._stats["stale_skipped"] += 1
                        return None
                    res = measure_fn(q)
                    if res is None or not self._is_frame_still_valid(fid, gen) or handle.cancelled:
                        return None
                    if self.thing_cache is not None:
                        geom = self._coerce_thing_to_cached_geom(res, query=q, frame_id=fid)
                        if geom is not None:
                            stored = self.thing_cache.put(geom)
                            if stored is not None:
                                with self._lock:
                                    self._stats["containment_stored"] += 1
                    return res

                handle.measure_futures[phrase] = self._pool.submit(_run_measure)

        return handle

    def stats_snapshot(self) -> Dict[str, int]:
        with self._lock:
            out = dict(self._stats)
        if self.cached_sam is not None:
            for k, v in self.cached_sam.stats_snapshot().items():
                out[f"sam_{k}"] = v
        return out
