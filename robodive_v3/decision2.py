"""Lean async Decision2 visual Best-of-K client for RoboDive v3.

Only implements `select_best_idle` over pure-RGB multi-view trajectory overlays.
Zero 10Hz probing / zero legacy JEV dead code / zero API-key logging.
"""

from __future__ import annotations

import asyncio
import base64
import io
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx
import numpy as np
from PIL import Image


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, int(default))
    try:
        return max(minimum, int(raw))
    except ValueError:
        return max(minimum, int(default))


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Parse HTTP `Retry-After` header (numeric seconds or RFC-7231 HTTP-date) into non-negative seconds."""
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        sec = float(raw)
        if math.isfinite(sec):
            return max(0.0, sec)
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if not math.isfinite(delta):
            return None
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def _clamp01(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(0.0, min(1.0, f))


def _encode_rgb_jpeg_b64(img: Any, *, quality: int = 90) -> Optional[str]:
    """Encode a pure-RGB `PIL.Image` or `np.ndarray` to base64 JPEG (zero depth/GT)."""
    if img is None:
        return None
    pil_img: Optional[Image.Image] = None
    if isinstance(img, Image.Image):
        pil_img = img.convert("RGB")
    elif isinstance(img, np.ndarray):
        arr = img
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.ndim == 3 and arr.shape[2] == 3:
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
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _collect_overlay_jpegs(overlay_rgb: Any, *, quality: int = 90) -> List[Tuple[str, str]]:
    """Extract `(view_label, b64_jpeg)` pairs from `overlay_rgb` (`PIL.Image`, `ndarray`, or `dict`)."""
    out: List[Tuple[str, str]] = []
    if overlay_rgb is None:
        return out
    if isinstance(overlay_rgb, Mapping):
        for k in ("primary", "wrist", "left_wrist"):
            if k in overlay_rgb and overlay_rgb[k] is not None:
                b64 = _encode_rgb_jpeg_b64(overlay_rgb[k], quality=quality)
                if b64:
                    out.append((k, b64))
        for k, v in overlay_rgb.items():
            if k in ("primary", "wrist", "left_wrist") or str(k).startswith("_") or v is None:
                continue
            b64 = _encode_rgb_jpeg_b64(v, quality=quality)
            if b64:
                out.append((str(k), b64))
    else:
        b64 = _encode_rgb_jpeg_b64(overlay_rgb, quality=quality)
        if b64:
            out.append(("primary", b64))
    return out


@dataclass
class Decision2Config:
    url: str = "https://generativelanguage.googleapis.com/v1beta/decisions"
    model: str = "gemini-decision-2"
    backend: str = "decision2"  # "decision2" | "mock"
    timeout_s: float = 10.0
    api_key: str = ""
    api_key_file: str = ""
    proxy: str = ""
    jpeg_quality: int = 90


@dataclass(frozen=True)
class SelectionVerdict:
    choice: str  # "cand_0".."cand_k" | "none_replan"
    probs: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    latency_ms: float = 0.0
    timed_out: bool = False
    reason: str = ""


def _resolve_proxy(explicit_proxy: str) -> Optional[str]:
    if explicit_proxy and explicit_proxy.strip():
        return explicit_proxy.strip()
    for env_k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    return None


def _resolve_api_key(config: Decision2Config) -> str:
    if config.api_key and config.api_key.strip():
        return config.api_key.strip()
    for env_k in ("DECISION2_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    cand_files: List[str] = []
    if config.api_key_file:
        cand_files.append(config.api_key_file)
    env_file = os.environ.get("DECISION2_API_KEY_FILE", "").strip()
    if env_file:
        cand_files.append(env_file)
    cand_files.extend(
        [
            "/ytech_m2v8_hdd/tcz/agentic-rtc/.secrets/decision2_api_key",
            "/ytech_m2v8_hdd/tcz/agentic-rtc/ops/secrets/decision2_api_key.txt",
            str(Path.home() / ".config/decision2/api_key"),
        ]
    )
    for fp in cand_files:
        try:
            p = Path(fp).expanduser()
            if p.is_file():
                txt = p.read_text(encoding="utf-8").strip()
                if txt:
                    return txt
        except OSError:
            continue
    return ""


def build_selection_payload(
    task_description: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    overlay_rgb: Any,
    model: str = "gemini-decision-2",
    jpeg_quality: int = 90,
    include_none_replan: bool = True,
) -> Dict[str, Any]:
    """Construct `POST /v1beta/decisions` multi-candidate visual Best-of-K payload."""
    cands = list(candidates)[:4]
    images = _collect_overlay_jpegs(overlay_rgb, quality=jpeg_quality)
    view_names = ", ".join(lbl for lbl, _ in images) or "none"

    lines = [
        f"TASK: {str(task_description or 'complete manipulation task')[:360]}",
        f"VIEWS ({len(images)}): {view_names}",
        "CANDIDATE TRAJECTORIES (color-coded C0=green, C1=orange, C2=magenta, C3=yellow on overlay):",
    ]
    criteria: Dict[str, str] = {}
    for idx, c in enumerate(cands):
        summary = str(c.get("summary") or c.get("code") or "")[:140].replace("\n", " ")
        ik_status = str(c.get("ik_status") or "").strip()
        xyzs = c.get("targets_xyz") or []
        arm_name = str(c.get("arm") or "").strip().lower()
        arm_str = f" [arm={arm_name}]" if arm_name in ("left", "right") else ""
        xyz_str = f" targets={xyzs[:2]}" if xyzs else ""
        ik_str = f" {ik_status}" if ik_status else ""
        lines.append(f"  - C{idx}:{arm_str} {summary}{xyz_str}{ik_str}")
        criteria[f"cand_{idx}"] = (
            f"Execute C{idx} ({summary[:80]}): most accurate visual target alignment, safest approach/grasp/placement."
        )
    if include_none_replan:
        criteria["none_replan"] = (
            "ALL candidates are clearly misaligned, targeting the wrong location, or unsafe; reject all and replan."
        )

    input_parts: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(lines)}]
    for _lbl, b64 in images:
        input_parts.append(
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "data": b64,
                "resolution": "high",
            }
        )

    return {
        "model": model,
        "input": input_parts,
        "questions": {
            "select_idle": {
                "type": "choice",
                "instructions": (
                    "Compare candidate trajectories C0..Ck on the live RGB views (with projected TCP->target arrows "
                    "when present). Select the single highest-quality candidate to execute, or none_replan if all are bad."
                ),
                "criteria": criteria,
            }
        },
    }




def build_in_motion_payload(
    task_description: str,
    active_summary: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    overlay_rgb: Any,
    model: str = "gemini-decision-2",
    jpeg_quality: int = 90,
    include_slow_thinking: bool = True,
) -> Dict[str, Any]:
    """Construct `POST /v1beta/decisions` online in-motion arbitration payload.

    Exact color legend aligned with `vision_ik.render_in_motion_overlay`:
    `A=cyan` (active remaining trajectory), `C0=green, C1=orange, C2=magenta` (fresh candidates).
    Supports 4-action arbitration (`continue_active` / `switch_c{i}` / `early_stop` / `slow_thinking`)
    and works even with `candidates=[]` for fixed-frequency visual drift/safety monitoring.
    """
    cands = list(candidates)[:3]
    images = _collect_overlay_jpegs(overlay_rgb, quality=jpeg_quality)
    view_names = ", ".join(lbl for lbl, _ in images) or "none"

    lines = [
        f"TASK: {str(task_description or 'complete manipulation task')[:360]}",
        f"VIEWS ({len(images)}): {view_names}",
        f"ACTIVE TRAJECTORY A (color=cyan on overlay): {str(active_summary or '')[:140]}",
    ]
    if cands:
        lines.append("FRESH CANDIDATES FROM NEWER FRAMES (color-coded C0=green, C1=orange, C2=magenta on overlay):")
    else:
        lines.append("FRESH CANDIDATES: none ready yet (monitor active trajectory A on live RGB views).")

    criteria: Dict[str, str] = {
        "continue_active": (
            f"Keep executing active trajectory A ({str(active_summary or '')[:80]}): still accurately aligned and safe."
        ),
        "early_stop": (
            "Abort active trajectory A immediately: imminent collision, wrong target, slip, or severely off-course."
        ),
    }
    if include_slow_thinking:
        criteria["slow_thinking"] = (
            "Pause high-frequency switching and escalate to deep single-path reasoning: ambiguous contact, "
            "persistent drift, or complex recovery needed."
        )
    for idx, c in enumerate(cands):
        summary = str(c.get("summary") or c.get("code") or "")[:140].replace("\n", " ")
        ik_status = str(c.get("ik_status") or "").strip()
        xyzs = c.get("targets_xyz") or []
        arm_name = str(c.get("arm") or "").strip().lower()
        arm_str = f" [arm={arm_name}]" if arm_name in ("left", "right") else ""
        xyz_str = f" targets={xyzs[:2]}" if xyzs else ""
        ik_str = f" {ik_status}" if ik_status else ""
        lines.append(f"  - C{idx}:{arm_str} {summary}{xyz_str}{ik_str}")
        criteria[f"switch_c{idx}"] = (
            f"Hot-swap to fresher candidate C{idx} ({summary[:80]}): clearly better visual alignment with the target than A."
        )

    input_parts: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(lines)}]
    for _lbl, b64 in images:
        input_parts.append(
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "data": b64,
                "resolution": "high",
            }
        )

    if cands:
        instr = (
            "Compare active remaining trajectory A (cyan) against fresher candidates C0..Ck (green/orange/magenta) "
            "on the live RGB views. Choose continue_active if A is still accurate, switch_c{i} if a fresher candidate "
            "corrects drift/offset, early_stop if A is unsafe or off-course"
            + (", or slow_thinking if deep recovery reasoning is needed." if include_slow_thinking else ".")
        )
    else:
        instr = (
            "Monitor active remaining trajectory A (cyan) on the live RGB views. Choose continue_active if A is still "
            "accurately aligned and safe, early_stop if A is unsafe/slipped/off-course"
            + (", or slow_thinking if deep recovery reasoning is needed." if include_slow_thinking else ".")
        )

    return {
        "model": model,
        "input": input_parts,
        "questions": {
            "select_in_motion": {
                "type": "choice",
                "instructions": instr,
                "criteria": criteria,
            }
        },
    }


def build_contingency_payload(
    task_description: str,
    executed_action_summary: str,
    options: Sequence[Mapping[str, Any]],
    *,
    overlay_rgb: Any,
    post_state_summary: str = "",
    model: str = "gemini-decision-2",
    jpeg_quality: int = 90,
) -> Dict[str, Any]:
    """Construct `POST /v1beta/decisions` S1 speculative contingency multiple-choice payload.

    Color legend aligned with `vision_ik.render_contingency_overlay`:
    `A=green, B=orange, C=magenta, D=yellow, E=cyan, F=red, G=lime, H=violet` plus `none_replan`.
    """
    opts = list(options)[:8]
    images = _collect_overlay_jpegs(overlay_rgb, quality=jpeg_quality)
    view_names = ", ".join(lbl for lbl, _ in images) or "none"

    lines = [
        f"TASK: {str(task_description or 'complete manipulation task')[:360]}",
        f"JUST EXECUTED: {str(executed_action_summary or 'robot motion')[:180]}",
    ]
    if str(post_state_summary or "").strip():
        lines.append(f"LIVE POST-ACTION STATE: {str(post_state_summary).strip()[:220]}")
    lines.extend(
        [
            f"LIVE POST-ACTION VIEWS ({len(images)}): {view_names}",
            "PRE-PREPARED CONTINGENCY OPTIONS (color-coded A=green, B=orange, C=magenta, D=yellow, E=cyan, F=red, G=lime, H=violet on overlay):",
        ]
    )
    criteria: Dict[str, str] = {}
    for idx, opt in enumerate(opts):
        oid = str(opt.get("option_id") or chr(ord("A") + idx)).strip().upper()
        key = str(opt.get("option_key") or f"opt_{oid.lower()}").strip().lower()
        color = str(opt.get("color_name") or "").strip()
        sc_title = str(opt.get("scenario_title") or opt.get("scenario_label") or "").strip()
        match_hint = str(opt.get("match_hint") or "").strip()
        summary = str(opt.get("summary") or opt.get("code") or "")[:140].replace("\n", " ")
        ik_status = str(opt.get("ik_status") or "").strip()
        xyzs = opt.get("targets_xyz") or []
        xyz_str = f" targets={xyzs[:2]}" if xyzs else ""
        arm_v = str(opt.get("arm") or "").strip().lower()
        arm_str = f" [arm={arm_v}]" if arm_v in ("left", "right") else ""
        ik_str = f" {ik_status}" if ik_status else ""
        color_str = f" ({color})" if color else ""
        lines.append(f"  - Option {oid}{color_str} [{sc_title}]: {summary}{arm_str}{xyz_str}{ik_str}")
        criteria[key] = (
            f"Select Option {oid} [{sc_title}]: {match_hint} Next action: {summary[:90]}"
        )
    criteria["none_replan"] = (
        "NONE of the pre-prepared options matches what actually happened in the live RGB images, "
        "or all projected trajectories are misaligned/unsafe; reject all and trigger a fresh S2 replan."
    )

    input_parts: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(lines)}]
    for _lbl, b64 in images:
        input_parts.append(
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "data": b64,
                "resolution": "high",
            }
        )

    return {
        "model": model,
        "input": input_parts,
        "questions": {
            "select_contingency": {
                "type": "choice",
                "instructions": (
                    "Inspect the live post-action multi-view RGB images and LIVE POST-ACTION STATE to see what "
                    "ACTUALLY happened after the JUST EXECUTED action (succeeded cleanly, slightly misaligned, "
                    "grasp/contact failed, or disturbed). Choose the single pre-prepared Option A..H whose scenario "
                    "and projected trajectory cleanly advance to the NEXT stage matching reality. NEVER select an "
                    "option that repeats the JUST EXECUTED action, moves backwards, or prematurely opens a holding "
                    "gripper; choose none_replan if none fits safely and accurately."
                ),
                "criteria": criteria,
            }
        },
    }


def parse_selection_response(data: Mapping[str, Any], n_cands: int, *, latency_ms: float) -> SelectionVerdict:
    answers = data.get("answers")
    if not isinstance(answers, Mapping):
        raise ValueError("Decision2 response missing 'answers'")
    ans = (
        answers.get("select_contingency")
        or answers.get("select_in_motion")
        or answers.get("select_idle")
        or next(iter(answers.values()), {})
        or {}
    )
    raw_probs = ans.get("probabilities") or {}
    if not isinstance(raw_probs, Mapping) or not raw_probs:
        raise ValueError("Decision2 response missing 'probabilities'")
    probs: Dict[str, float] = {}
    for k, v in raw_probs.items():
        ks = str(k).strip().lower()
        probs[ks] = _clamp01(v)
    best_key, best_p = max(probs.items(), key=lambda kv: kv[1])
    return SelectionVerdict(
        choice=best_key,
        probs=probs,
        confidence=best_p,
        latency_ms=latency_ms,
        timed_out=False,
        reason="ok",
    )


class Decision2Client:
    """Minimal loop-aware async Decision2 visual BoK client (zero 10Hz polling, zero secret leaks)."""

    def __init__(
        self,
        config: Decision2Config,
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        mock_select_fn: Optional[Callable[[str, Sequence[Mapping[str, Any]], Any], Any]] = None,
        _shared_retry_state: Optional[Tuple[threading.Lock, List[Any]]] = None,
    ) -> None:
        self.config = config
        self._transport = transport
        self._mock_select_fn = mock_select_fn
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop_id: Optional[int] = None
        self._proxy: Optional[str] = _resolve_proxy(config.proxy)
        self._retry_lock, self._retry_box = (
            _shared_retry_state if _shared_retry_state is not None else (threading.Lock(), [0, 0.0])
        )
        with self._retry_lock:
            if len(self._retry_box) < 2:
                self._retry_box.append(0.0)

    def fork_for_loop(self) -> "Decision2Client":
        """Create a loop-isolated sibling client sharing config/transport/retry counters (thread-safe across event loops)."""
        return Decision2Client(
            self.config,
            transport=self._transport,
            mock_select_fn=self._mock_select_fn,
            _shared_retry_state=(self._retry_lock, self._retry_box),
        )

    @property
    def d2_429_retries(self) -> int:
        with self._retry_lock:
            return int(self._retry_box[0])

    async def _post_with_retry(self, payload: Dict[str, Any], headers: Dict[str, str], eff_to: float) -> httpx.Response:
        """POST to Decision2 with multi-attempt jittered exponential backoff + Retry-After on HTTP 429/503."""
        max_retries = _env_int("RTC_DECISION2_MAX_RETRIES", 4, minimum=0)
        min_post_budget = 0.8
        deadline = time.monotonic() + float(eff_to)
        client = self._ensure_http_client()

        # Respect shared monotonic cooldown across sibling forked loops when budget permits (0.0ms on 200 OK).
        with self._retry_lock:
            cd_until = float(self._retry_box[1]) if len(self._retry_box) > 1 else 0.0
        now = time.monotonic()
        if cd_until > now:
            cd_wait = (cd_until - now) + random.uniform(0.02, 0.15)
            if deadline - now - cd_wait >= min_post_budget:
                await asyncio.sleep(cd_wait)

        resp: Optional[httpx.Response] = None
        for attempt in range(max_retries + 1):
            rem = deadline - time.monotonic()
            if rem <= 0.05:
                if resp is not None:
                    break
                raise asyncio.TimeoutError("Decision2 deadline exhausted")
            resp = await asyncio.wait_for(
                client.post(
                    self.config.url,
                    json=payload,
                    headers=headers,
                    timeout=httpx.Timeout(rem, connect=min(rem, 2.0)),
                ),
                timeout=rem,
            )
            if resp.status_code not in (429, 503):
                resp.raise_for_status()
                return resp

            ra_s = _parse_retry_after(resp.headers.get("Retry-After"))
            base = min(3.0, 0.5 * (1.8 ** attempt))
            if ra_s is not None:
                # #189/#190: Clamp large server Retry-After (e.g. >=10s) to <=3.0s matching cd_cap so 7s/10s budgets
                # still execute jittered retries instead of aborting on attempt 0 with 0 retries.
                ra_c = min(ra_s, 3.0)
                delay = random.uniform(0.75 * ra_c, 1.05 * ra_c) if ra_c > 0.0 else random.uniform(0.02, 0.15)
            else:
                delay = random.uniform(0.6 * base, 1.2 * base)

            # Publish bounded shared cooldown (<= 3.0s) so forked sibling loops don't slam the same 429 burst window.
            cd_cap = min(max(0.0, delay), 3.0)
            if cd_cap > 0.0:
                now_cd = time.monotonic()
                with self._retry_lock:
                    if len(self._retry_box) > 1 and now_cd + cd_cap > float(self._retry_box[1]):
                        self._retry_box[1] = now_cd + cd_cap

            if attempt >= max_retries:
                break
            rem_after = deadline - time.monotonic() - delay
            if rem_after < min_post_budget:
                break
            with self._retry_lock:
                self._retry_box[0] = int(self._retry_box[0]) + 1
            await asyncio.sleep(delay)

        assert resp is not None
        resp.raise_for_status()
        return resp

    def _ensure_http_client(self) -> httpx.AsyncClient:
        try:
            cur_loop_id: Optional[int] = id(asyncio.get_running_loop())
        except RuntimeError:
            cur_loop_id = None
        if (
            self._client is not None
            and cur_loop_id is not None
            and self._client_loop_id is not None
            and self._client_loop_id != cur_loop_id
        ):
            # Running event loop changed; drop stale pooled client cleanly.
            self._client = None
            self._client_loop_id = None
        if self._client is None:
            self._client_loop_id = cur_loop_id
            to_s = max(0.5, float(self.config.timeout_s))
            kwargs: Dict[str, Any] = {
                "timeout": httpx.Timeout(to_s, connect=min(to_s, 2.0)),
                "trust_env": False,
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            if self._proxy and self._transport is None:
                try:
                    self._client = httpx.AsyncClient(proxy=self._proxy, **kwargs)
                    return self._client
                except TypeError:
                    self._client = httpx.AsyncClient(proxies=self._proxy, **kwargs)
                    return self._client
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None
            self._client_loop_id = None

    async def select_best_idle(
        self,
        task_description: str,
        candidates: Sequence[Mapping[str, Any]],
        *,
        overlay_rgb: Any = None,
        timeout_s: Optional[float] = None,
        include_none_replan: bool = True,
    ) -> SelectionVerdict:
        t0 = time.perf_counter()
        cands = list(candidates)[:4]
        if len(cands) <= 1:
            return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=0.0, reason="single")

        if self.config.backend == "mock":
            if self._mock_select_fn is not None:
                res = self._mock_select_fn(task_description, cands, overlay_rgb)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    return await res
                return res
            ms = (time.perf_counter() - t0) * 1000.0
            probs = {f"cand_{i}": (0.75 if i == 0 else 0.10) for i in range(len(cands))}
            return SelectionVerdict(choice="cand_0", probs=probs, confidence=0.75, latency_ms=ms, reason="mock_default")

        eff_to = max(0.5, float(timeout_s if timeout_s is not None else self.config.timeout_s))
        payload = build_selection_payload(
            task_description,
            cands,
            overlay_rgb=overlay_rgb,
            model=self.config.model,
            jpeg_quality=self.config.jpeg_quality,
            include_none_replan=include_none_replan,
        )
        headers = {"Content-Type": "application/json"}
        api_key = _resolve_api_key(self.config)
        if api_key:
            headers["x-goog-api-key"] = api_key

        try:
            resp = await self._post_with_retry(payload, headers, eff_to)
            ms = (time.perf_counter() - t0) * 1000.0
            return parse_selection_response(resp.json(), len(cands), latency_ms=ms)
        except (asyncio.TimeoutError, httpx.TimeoutException):
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
        except httpx.HTTPStatusError as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            code = exc.response.status_code if exc.response is not None else 0
            return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=f"HTTP_{code}")
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)


    async def select_in_motion(
        self,
        task_description: str,
        active_summary: str,
        candidates: Sequence[Mapping[str, Any]],
        *,
        overlay_rgb: Any = None,
        timeout_s: Optional[float] = None,
        allow_empty_cands: bool = False,
        include_slow_thinking: bool = True,
    ) -> SelectionVerdict:
        """Online in-motion visual arbitration: `continue_active` / `switch_c0..c2` / `early_stop` / `slow_thinking`."""
        t0 = time.perf_counter()
        cands = list(candidates)[:3]
        if not cands and not allow_empty_cands:
            return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=0.0, reason="no_cands")

        if self.config.backend == "mock":
            if self._mock_select_fn is not None:
                eff_mock_to = max(0.05, float(timeout_s if timeout_s is not None else self.config.timeout_s))
                try:
                    res = self._mock_select_fn(task_description, cands, overlay_rgb)
                    if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                        return await asyncio.wait_for(res, timeout=eff_mock_to)
                    return res
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(choice="continue_active", probs={"continue_active": 0.85, "early_stop": 0.05}, confidence=0.85, latency_ms=ms, reason="mock_default")

        # Honor sub-500ms hard timeouts (e.g. 0.25s) cleanly for fixed-frequency in-flight discrimination
        eff_to = max(0.05, float(timeout_s if timeout_s is not None else self.config.timeout_s))
        payload = build_in_motion_payload(
            task_description,
            active_summary,
            cands,
            overlay_rgb=overlay_rgb,
            model=self.config.model,
            jpeg_quality=self.config.jpeg_quality,
            include_slow_thinking=include_slow_thinking,
        )
        headers = {"Content-Type": "application/json"}
        api_key = _resolve_api_key(self.config)
        if api_key:
            headers["x-goog-api-key"] = api_key

        try:
            resp = await self._post_with_retry(payload, headers, eff_to)
            ms = (time.perf_counter() - t0) * 1000.0
            return parse_selection_response(resp.json(), len(cands), latency_ms=ms)
        except (asyncio.TimeoutError, httpx.TimeoutException):
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
        except httpx.HTTPStatusError as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            code = exc.response.status_code if exc.response is not None else 0
            return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=f"HTTP_{code}")
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)


    async def select_contingency(
        self,
        task_description: str,
        executed_action_summary: str,
        options: Sequence[Mapping[str, Any]],
        *,
        overlay_rgb: Any = None,
        post_state_summary: str = "",
        timeout_s: Optional[float] = None,
    ) -> SelectionVerdict:
        """Fast S1 multiple-choice visual selection over pre-computed contingency options (`opt_a..opt_h` | `none_replan`)."""
        t0 = time.perf_counter()
        opts = list(options)[:8]
        if not opts:
            return SelectionVerdict(
                choice="none_replan",
                probs={"none_replan": 1.0},
                confidence=1.0,
                latency_ms=0.0,
                reason="no_options",
            )
        # F08: Hard pure-RGB gate — never run blind 0-image contingency selection!
        if not _collect_overlay_jpegs(overlay_rgb, quality=self.config.jpeg_quality):
            return SelectionVerdict(
                choice="none_replan",
                probs={"none_replan": 1.0},
                confidence=1.0,
                latency_ms=0.0,
                reason="no_rgb_images",
            )

        if self.config.backend == "mock":
            if self._mock_select_fn is not None:
                res = self._mock_select_fn(task_description, opts, overlay_rgb)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    return await res
                return res
            ms = (time.perf_counter() - t0) * 1000.0
            first_key = str(opts[0].get("option_key") or "opt_a").strip().lower()
            probs = {str(o.get("option_key") or f"opt_{chr(ord('a') + i)}").strip().lower(): 0.05 for i, o in enumerate(opts)}
            probs[first_key] = 0.78
            probs["none_replan"] = 0.08
            return SelectionVerdict(choice=first_key, probs=probs, confidence=0.78, latency_ms=ms, reason="mock_default")

        eff_to = max(0.5, float(timeout_s if timeout_s is not None else self.config.timeout_s))
        payload = build_contingency_payload(
            task_description,
            executed_action_summary,
            opts,
            overlay_rgb=overlay_rgb,
            post_state_summary=post_state_summary,
            model=self.config.model,
            jpeg_quality=self.config.jpeg_quality,
        )
        headers = {"Content-Type": "application/json"}
        api_key = _resolve_api_key(self.config)
        if api_key:
            headers["x-goog-api-key"] = api_key

        try:
            resp = await self._post_with_retry(payload, headers, eff_to)
            ms = (time.perf_counter() - t0) * 1000.0
            return parse_selection_response(resp.json(), len(opts), latency_ms=ms)
        except (asyncio.TimeoutError, httpx.TimeoutException):
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(
                choice="none_replan",
                probs={"none_replan": 1.0},
                confidence=1.0,
                latency_ms=ms,
                timed_out=True,
                reason="TimeoutError",
            )
        except httpx.HTTPStatusError as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            code = exc.response.status_code if exc.response is not None else 0
            return SelectionVerdict(
                choice="none_replan",
                probs={"none_replan": 1.0},
                confidence=1.0,
                latency_ms=ms,
                timed_out=True,
                reason=f"HTTP_{code}",
            )
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(
                choice="none_replan",
                probs={"none_replan": 1.0},
                confidence=1.0,
                latency_ms=ms,
                timed_out=True,
                reason=type(exc).__name__,
            )


__all__ = [
    "Decision2Client",
    "Decision2Config",
    "SelectionVerdict",
    "build_contingency_payload",
    "build_in_motion_payload",
    "build_selection_payload",
    "parse_selection_response",
]
