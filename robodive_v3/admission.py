"""Lean vLLM/SGLang `/metrics` load-adaptive K admission controller for RoboDive v3."""

from __future__ import annotations

import asyncio
import math
import re
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

LEVEL_FREE = "free"
LEVEL_LOADED = "loaded"
LEVEL_SATURATED = "saturated"
LEVEL_UNKNOWN = "unknown"

_METRICS_RUNNING_RE = re.compile(
    r"^(?:vllm:num_requests_running|sglang:num_running_reqs)(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
    re.MULTILINE,
)
_METRICS_WAITING_RE = re.compile(
    r"^(?:vllm:num_requests_waiting|sglang:num_queue_reqs)(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
    re.MULTILINE,
)


def metrics_url_for(endpoint_url: str) -> str:
    parsed = urllib.parse.urlsplit(str(endpoint_url or "").strip())
    if not parsed.scheme or not parsed.netloc:
        return ""
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/metrics", "", ""))


def parse_serving_metrics(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Sum `num_requests_running` and `num_requests_waiting` across Prometheus lines."""
    if not text:
        return None, None
    run_vals = [float(m.group(1)) for m in _METRICS_RUNNING_RE.finditer(text)]
    wait_vals = [float(m.group(1)) for m in _METRICS_WAITING_RE.finditer(text)]
    running = sum(v for v in run_vals if math.isfinite(v)) if run_vals else None
    waiting = sum(v for v in wait_vals if math.isfinite(v)) if wait_vals else None
    return running, waiting


@dataclass
class EndpointLoad:
    metrics_url: str
    running: Optional[float] = None
    waiting: Optional[float] = None
    updated_at: float = 0.0
    ok: bool = False


class LoadAdmissionController:
    """Polls vLLM `/metrics` to adapt concurrency `K`: FREE(5) -> LOADED(2) -> SATURATED(1), unknown fallback(2)."""

    def __init__(
        self,
        endpoint_urls: Sequence[str],
        *,
        k_free: int = 5,
        k_loaded: int = 2,
        k_saturated: int = 1,
        k_fallback: int = 2,
        loaded_waiting_thresh: float = 1.0,
        saturated_waiting_thresh: float = 4.0,
        stale_s: float = 5.0,
        recover_polls: int = 2,
        fetch_fn: Optional[Callable[[str], Awaitable[str]]] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._k_free = max(1, int(k_free))
        self._k_loaded = max(1, int(k_loaded))
        self._k_saturated = max(1, int(k_saturated))
        self._k_fallback = max(1, int(k_fallback))
        self._loaded_wait = float(loaded_waiting_thresh)
        self._saturated_wait = max(self._loaded_wait + 1.0, float(saturated_waiting_thresh))
        self._stale_s = max(0.5, float(stale_s))
        self._recover_polls = max(1, int(recover_polls))
        self._fetch_fn = fetch_fn
        self._clock = clock or time.monotonic

        self._loads: Dict[str, EndpointLoad] = {}
        for u in endpoint_urls:
            mu = metrics_url_for(u)
            if mu and mu not in self._loads:
                self._loads[mu] = EndpointLoad(metrics_url=mu)

        self._level: str = LEVEL_UNKNOWN
        self._recover_streak: int = 0
        self._poll_task: Optional[asyncio.Task[None]] = None

    async def _default_fetch(self, url: str) -> str:
        async with httpx.AsyncClient(timeout=httpx.Timeout(0.35), trust_env=False) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.text

    async def poll_endpoint(self, metrics_url: str) -> bool:
        load = self._loads.get(metrics_url)
        if load is None:
            load = EndpointLoad(metrics_url=metrics_url)
            self._loads[metrics_url] = load
        try:
            fetcher = self._fetch_fn or self._default_fetch
            text = await fetcher(metrics_url)
            running, waiting = parse_serving_metrics(text)
            if running is None and waiting is None:
                load.ok = False
                return False
            load.running = running
            load.waiting = waiting if waiting is not None else 0.0
            load.updated_at = float(self._clock())
            load.ok = True
            return True
        except Exception:
            load.ok = False
            return False

    async def poll_once(self) -> int:
        if not self._loads:
            self._level = LEVEL_UNKNOWN
            return 0
        results = await asyncio.gather(
            *(self.poll_endpoint(mu) for mu in list(self._loads.keys())),
            return_exceptions=True,
        )
        ok_n = sum(1 for r in results if r is True)
        self._update_level()
        return ok_n

    def _fresh_loads(self) -> List[EndpointLoad]:
        now = float(self._clock())
        return [
            ld
            for ld in self._loads.values()
            if ld.ok and (now - ld.updated_at) <= self._stale_s
        ]

    def _raw_level(self) -> str:
        fresh = self._fresh_loads()
        if not fresh:
            return LEVEL_UNKNOWN
        max_wait = max(float(ld.waiting or 0.0) for ld in fresh)
        if max_wait >= self._saturated_wait:
            return LEVEL_SATURATED
        if max_wait >= self._loaded_wait:
            return LEVEL_LOADED
        return LEVEL_FREE

    def _update_level(self) -> None:
        raw = self._raw_level()
        if raw == LEVEL_UNKNOWN:
            self._level = LEVEL_UNKNOWN
            self._recover_streak = 0
            return
        rank = {LEVEL_FREE: 0, LEVEL_LOADED: 1, LEVEL_SATURATED: 2}
        if self._level == LEVEL_UNKNOWN or rank[raw] >= rank[self._level]:
            self._level = raw
            self._recover_streak = 0
        else:
            self._recover_streak += 1
            if self._recover_streak >= self._recover_polls:
                self._level = raw
                self._recover_streak = 0

    @property
    def level(self) -> str:
        return self._level

    def target_k(self) -> int:
        if self._level == LEVEL_FREE:
            return self._k_free
        if self._level == LEVEL_LOADED:
            return self._k_loaded
        if self._level == LEVEL_SATURATED:
            return self._k_saturated
        return self._k_fallback

    def _load_for(self, endpoint_url: str) -> Optional[EndpointLoad]:
        mu = metrics_url_for(endpoint_url)
        ld = self._loads.get(mu)
        if ld is not None and ld.ok and (float(self._clock()) - ld.updated_at) <= self._stale_s:
            return ld
        return None

    def waiting(self, endpoint_url: str) -> int:
        ld = self._load_for(endpoint_url)
        return int(ld.waiting or 0) if ld is not None else 0

    def running(self, endpoint_url: str) -> Optional[float]:
        ld = self._load_for(endpoint_url)
        return ld.running if ld is not None else None

    def schedule_cancel_confirmation(self, endpoint_url: str, *, prev_running: Optional[float] = None) -> None:
        """Non-blocking best-effort replica release poll when a background loop is running."""
        mu = metrics_url_for(endpoint_url)
        if not mu:
            return
        try:
            loop = asyncio.get_running_loop()
            if not loop.is_closed():
                loop.create_task(self.poll_endpoint(mu))
        except RuntimeError:
            pass


__all__ = [
    "EndpointLoad",
    "LEVEL_FREE",
    "LEVEL_LOADED",
    "LEVEL_SATURATED",
    "LEVEL_UNKNOWN",
    "LoadAdmissionController",
    "metrics_url_for",
    "parse_serving_metrics",
]
