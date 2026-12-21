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
import re
import threading
import time
import unicodedata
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


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, float(default))
    try:
        v = float(raw)
        return max(minimum, v) if math.isfinite(v) else max(minimum, float(default))
    except ValueError:
        return max(minimum, float(default))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return bool(default)
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _normalize_local_chat_url(raw: str) -> str:
    s = str(raw or "").strip().rstrip("/")
    if not s:
        return ""
    if s.endswith("/chat/completions"):
        return s
    if s.endswith("/v1"):
        return f"{s}/chat/completions"
    return f"{s}/v1/chat/completions"


def _models_url_from_chat_url(chat_url: str) -> str:
    s = str(chat_url or "").strip().rstrip("/")
    if s.endswith("/chat/completions"):
        return s[: -len("/chat/completions")] + "/models"
    if s.endswith("/v1"):
        return f"{s}/models"
    return f"{s}/v1/models"


def _parse_url_list(raw: str) -> List[str]:
    out: List[str] = []
    if not raw:
        return out
    for tok in re.split(r"[\s,;]+", str(raw).strip()):
        u = _normalize_local_chat_url(tok)
        if u and u not in out:
            out.append(u)
    return out


def _is_daily_quota_429(resp: httpx.Response, ra_s: Optional[float]) -> bool:
    """Detect cloud daily-quota exhaustion (Retry-After > 120s or daily/per-day message) to trip circuit breaker immediately."""
    if resp.status_code != 429:
        return False
    if ra_s is not None and math.isfinite(ra_s) and ra_s > 120.0:
        return True
    try:
        low = (resp.text or "").lower()
    except Exception:
        low = ""
    return any(tok in low for tok in ("requests per day", "per day", "daily"))


class _DailyQuotaExhaustedError(RuntimeError):
    """Internal signal raised when cloud Decision2 daily quota is exhausted (0 retries, 0 sleep)."""

    def __init__(self, retry_after_s: float = 3600.0) -> None:
        super().__init__(f"cloud_daily_quota_exhausted(retry_after_s={retry_after_s:.0f})")
        self.retry_after_s = float(retry_after_s)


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
    backend: str = ""  # "" (use DECISION2_BACKEND env -> "cloud") | "decision2" | "cloud" | "local_vllm" | "vllm_logprobs" | "auto" | "mock"
    timeout_s: float = 10.0
    api_key: str = ""
    api_key_file: str = ""
    proxy: str = ""
    jpeg_quality: int = 90
    local_api_bases: Tuple[str, ...] = ()
    local_model: str = ""
    local_api_key: str = ""
    local_timeout_s: Optional[float] = None
    local_disable_thinking: Optional[bool] = None
    local_fallback_bases: Tuple[str, ...] = ()
    local_fallback_model: str = ""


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
        raw_vt = "".join(" " if unicodedata.category(ch)[0] == "C" else ch for ch in str(opt.get("visual_trigger") or ""))
        visual_trigger = re.sub(r"\s+", " ", raw_vt).strip()[:160]
        summary = str(opt.get("summary") or opt.get("code") or "")[:140].replace("\n", " ")
        ik_status = str(opt.get("ik_status") or "").strip()
        xyzs = opt.get("targets_xyz") or []
        xyz_str = f" targets={xyzs[:2]}" if xyzs else ""
        arm_v = str(opt.get("arm") or "").strip().lower()
        arm_str = f" [arm={arm_v}]" if arm_v in ("left", "right") else ""
        ik_str = f" {ik_status}" if ik_status else ""
        color_str = f" ({color})" if color else ""
        vt_line_str = f" | Visual Trigger: {visual_trigger}" if visual_trigger else ""
        lines.append(f"  - Option {oid}{color_str} [{sc_title}]: {summary}{arm_str}{xyz_str}{ik_str}{vt_line_str}")
        if visual_trigger and match_hint:
            crit_desc = f"{match_hint} Visual Trigger: {visual_trigger}."
        elif visual_trigger:
            crit_desc = f"Visual Trigger: {visual_trigger}."
        else:
            crit_desc = match_hint
        criteria[key] = (
            f"Select Option {oid} [{sc_title}]: {crit_desc} Next action: {summary[:90]}"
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


def _resolve_local_api_bases(config: Decision2Config) -> List[str]:
    """Resolve local VLM endpoints: explicit config -> DECISION2_LOCAL_API_BASES -> V3_MC_API_BASES -> V3_API_BASES -> config fallback."""
    out: List[str] = []
    if config.local_api_bases:
        for raw in config.local_api_bases:
            u = _normalize_local_chat_url(raw)
            if u and u not in out:
                out.append(u)
        if out:
            return out
    for env_k in ("DECISION2_LOCAL_API_BASES", "V3_MC_API_BASES", "V3_API_BASES"):
        eps = _parse_url_list(os.environ.get(env_k, ""))
        if eps:
            return eps
    if config.local_fallback_bases:
        for raw in config.local_fallback_bases:
            u = _normalize_local_chat_url(raw)
            if u and u not in out:
                out.append(u)
    return out


def _resolve_local_model_hint(config: Decision2Config) -> str:
    """Resolve local VLM model name cleanly for both shared and hybrid topologies (v3.8).

    Precedence:
    1) Explicit `config.local_model` or `DECISION2_LOCAL_MODEL` (`'auto'` -> `''` triggers `/v1/models`).
    2) If local S1 shares `V3_MC_API_BASES` and `V3_MC_MODEL` is set -> honor `V3_MC_MODEL`.
    3) If local S1 uses dedicated endpoints disjoint from main `V3_API_BASES` / `local_fallback_bases` ->
       return `''` so `LocalVLMDecisionClient` auto-discovers via cached `/v1/models` (avoids 404 model mismatch!).
    4) Otherwise (shared with main S2) -> `V3_MODEL` -> `OPENAI_MODEL` -> `config.local_fallback_model`.
    """
    if config.local_model and config.local_model.strip():
        v = config.local_model.strip()
        return "" if v.lower() == "auto" else v
    env_local = os.environ.get("DECISION2_LOCAL_MODEL", "").strip()
    if env_local:
        return "" if env_local.lower() == "auto" else env_local

    local_eps = set(_resolve_local_api_bases(config))
    mc_eps = set(_parse_url_list(os.environ.get("V3_MC_API_BASES", "")))
    mc_model = os.environ.get("V3_MC_MODEL", "").strip()
    # #472 P1-03: Inherit V3_MC_MODEL ONLY when ALL local endpoints belong to V3_MC_API_BASES!
    if mc_model and local_eps and mc_eps and local_eps.issubset(mc_eps):
        return "" if mc_model.lower() == "auto" else mc_model

    main_eps = set(_parse_url_list(os.environ.get("V3_API_BASES", "")))
    if config.local_fallback_bases:
        main_eps.update(u for u in (_normalize_local_chat_url(raw) for raw in config.local_fallback_bases) if u)
    # Inherit main S2 model ONLY when ALL local endpoints belong to main_eps; on dedicated OR mixed
    # main+MC pools, return "" so LocalVLMDecisionClient auto-discovers per-endpoint via `/v1/models`!
    if local_eps and main_eps and not local_eps.issubset(main_eps):
        return ""
    if local_eps and mc_eps and not main_eps and not local_eps.issubset(mc_eps):
        return ""

    for env_k in ("V3_MODEL", "OPENAI_MODEL"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    if config.local_fallback_model and config.local_fallback_model.strip():
        return config.local_fallback_model.strip()
    return ""


def _resolve_local_api_key(config: Decision2Config) -> str:
    """Resolve local VLM bearer key strictly from local config/env (NEVER fall back to external OPENAI_API_KEY!)."""
    if config.local_api_key and config.local_api_key.strip():
        return config.local_api_key.strip()
    v = os.environ.get("DECISION2_LOCAL_API_KEY", "").strip()
    if v:
        return v
    return "EMPTY"


def _resolve_effective_backend(config: Decision2Config) -> str:
    """Normalize backend to one of: 'mock', 'local_vllm', 'auto', 'cloud'.

    Explicit `config.backend` ALWAYS takes precedence over `DECISION2_BACKEND` env var (#285 P1-3).
    """
    raw = str(config.backend or "").strip().lower()
    if not raw:
        raw = os.environ.get("DECISION2_BACKEND", "").strip().lower()
    if raw == "mock":
        return "mock"
    if raw in ("local_vllm", "vllm_logprobs"):
        return "local_vllm"
    if raw == "auto":
        return "auto"
    return "cloud"


def parse_local_vlm_logprobs(
    data: Mapping[str, Any],
    token_to_key: Mapping[str, str],
    *,
    latency_ms: float,
) -> SelectionVerdict:
    """Parse single-token OpenAI chat completions `top_logprobs` into calibrated `SelectionVerdict`.

    Accepts `finish_reason="length"` normally (expected for `max_tokens=1`), strips whitespace,
    takes max finite logprob per valid choice symbol, floors unseen valid symbols at `min_lp - 10.0`,
    and computes numerically stable softmax probabilities mapped back to the exact canonical keys.
    """
    if not token_to_key:
        raise ValueError("token_to_key must be non-empty")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("Local VLM response missing choices[0]")
    choice0 = choices[0]
    lp_obj = choice0.get("logprobs")
    content_lps = lp_obj.get("content") if isinstance(lp_obj, Mapping) else None
    if not isinstance(content_lps, list) or not content_lps or not isinstance(content_lps[0], Mapping):
        raise ValueError("Local VLM response missing logprobs.content[0]")
    top_lps = content_lps[0].get("top_logprobs")
    if not isinstance(top_lps, list) or not top_lps:
        raise ValueError("Local VLM response missing top_logprobs")

    norm_map = {str(tok).strip().upper(): str(k).strip().lower() for tok, k in token_to_key.items()}
    matched_lps: Dict[str, float] = {}
    for entry in top_lps:
        if not isinstance(entry, Mapping):
            continue
        sym = str(entry.get("token") or "").strip().upper()
        if sym not in norm_map:
            continue
        try:
            lp = float(entry.get("logprob"))  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(lp):
            continue
        key = norm_map[sym]
        prev = matched_lps.get(key)
        if prev is None or lp > prev:
            matched_lps[key] = lp

    if not matched_lps:
        raise ValueError("Local VLM top_logprobs contained no valid choice tokens")

    min_lp = min(matched_lps.values())
    floor_lp = min_lp - 10.0
    all_lps: Dict[str, float] = {}
    for key in norm_map.values():
        all_lps[key] = matched_lps.get(key, floor_lp)

    max_lp = max(all_lps.values())
    exps = {k: math.exp(lp - max_lp) for k, lp in all_lps.items()}
    total = sum(exps.values())
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError("Local VLM softmax normalization failed")

    probs = {k: _clamp01(v / total) for k, v in exps.items()}
    best_key, best_p = max(probs.items(), key=lambda kv: kv[1])
    return SelectionVerdict(
        choice=best_key,
        probs=probs,
        confidence=best_p,
        latency_ms=latency_ms,
        timed_out=False,
        reason="ok_local_vlm",
    )


_LOCAL_VLM_SYSTEM_PROMPT = (
    "You are a fast, precise visual robotics decision discriminator. "
    "Inspect the live multi-view RGB images (including any color-coded trajectory overlays) and candidate options, "
    "then output ONLY the single uppercase choice letter with no explanation, spaces, or punctuation."
)
_BO_K_COLOR_NAMES: Tuple[str, ...] = ("green", "orange", "magenta", "yellow")


def build_local_vlm_messages(
    prompt_text: str,
    images: Sequence[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """Build OpenAI chat-completions multimodal messages preserving all pure-RGB + projected overlay views."""
    user_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for _lbl, b64 in images:
        user_parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{b64}",
                    "detail": "high",
                },
            }
        )
    return [
        {"role": "system", "content": _LOCAL_VLM_SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
    ]


class LocalVLMDecisionClient:
    """Fast open-source local vLLM single-token logprobs S1 discriminator (~150-250ms, infinite RPD, zero proxy)."""

    def __init__(
        self,
        endpoints: Sequence[str],
        *,
        model: str = "",
        api_key: str = "EMPTY",
        timeout_s: Optional[float] = None,
        jpeg_quality: int = 90,
        disable_thinking: Optional[bool] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        _shared_state: Optional[Tuple[threading.Lock, List[Any]]] = None,
    ) -> None:
        self._endpoints: List[str] = [u for u in (_normalize_local_chat_url(e) for e in endpoints) if u]
        self._model_hint: str = str(model or "").strip()
        self._api_key: str = str(api_key or "EMPTY").strip() or "EMPTY"
        self._timeout_s: float = (
            max(0.05, float(timeout_s))
            if timeout_s is not None
            else _env_float("DECISION2_LOCAL_TIMEOUT_S", 3.0, minimum=0.05)
        )
        self._jpeg_quality: int = int(jpeg_quality)
        self._disable_thinking: bool = (
            bool(disable_thinking)
            if disable_thinking is not None
            else _env_bool("DECISION2_LOCAL_DISABLE_THINKING", True)
        )
        self._transport = transport
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop_id: Optional[int] = None
        # _state_box = [rr_cursor_int, per_endpoint_model_cache_dict]
        self._state_lock, self._state_box = (
            _shared_state if _shared_state is not None else (threading.Lock(), [0, {}])
        )
        with self._state_lock:
            if len(self._state_box) < 2 or not isinstance(self._state_box[1], dict):
                self._state_box[1:] = [{}]

    @property
    def endpoints(self) -> Tuple[str, ...]:
        return tuple(self._endpoints)

    @property
    def available(self) -> bool:
        return len(self._endpoints) > 0

    def fork_for_loop(self) -> "LocalVLMDecisionClient":
        return LocalVLMDecisionClient(
            self._endpoints,
            model=self._model_hint,
            api_key=self._api_key,
            timeout_s=self._timeout_s,
            jpeg_quality=self._jpeg_quality,
            disable_thinking=self._disable_thinking,
            transport=self._transport,
            _shared_state=(self._state_lock, self._state_box),
        )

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
            self._client = None
            self._client_loop_id = None
        if self._client is None:
            self._client_loop_id = cur_loop_id
            to_s = max(0.5, float(self._timeout_s))
            kwargs: Dict[str, Any] = {
                "timeout": httpx.Timeout(to_s, connect=min(to_s, 1.5)),
                "trust_env": False,  # Local vLLM endpoints MUST bypass external HTTPS_PROXY!
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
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

    def _next_endpoint(self) -> str:
        with self._state_lock:
            idx = int(self._state_box[0]) % len(self._endpoints)
            self._state_box[0] = idx + 1
            return self._endpoints[idx]

    async def _resolve_model_for_endpoint(self, client: httpx.AsyncClient, chat_url: str, rem_s: float) -> str:
        if self._model_hint:
            return self._model_hint
        with self._state_lock:
            model_cache = self._state_box[1]
            cached = str(model_cache.get(chat_url, "") or "").strip() if isinstance(model_cache, dict) else ""
        if cached:
            return cached
        models_url = _models_url_from_chat_url(chat_url)
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        to_s = max(0.05, min(rem_s, 1.5))
        resp = await asyncio.wait_for(
            client.get(models_url, headers=headers, timeout=httpx.Timeout(to_s, connect=min(to_s, 1.0))),
            timeout=to_s,
        )
        resp.raise_for_status()
        body = resp.json()
        items = body.get("data") if isinstance(body, Mapping) else None
        if isinstance(items, list) and items and isinstance(items[0], Mapping) and items[0].get("id"):
            found = str(items[0]["id"]).strip()
            with self._state_lock:
                if isinstance(self._state_box[1], dict):
                    self._state_box[1][chat_url] = found
            return found
        raise ValueError("Local VLM /v1/models returned no model id")

    async def _decide_once(
        self,
        prompt_text: str,
        images: Sequence[Tuple[str, str]],
        token_to_key: Mapping[str, str],
        *,
        timeout_s: Optional[float] = None,
    ) -> SelectionVerdict:
        if not self._endpoints:
            raise RuntimeError("No local VLM endpoints configured")
        t0 = time.perf_counter()
        eff_to = max(0.05, float(timeout_s if timeout_s is not None else self._timeout_s))
        deadline = time.monotonic() + eff_to
        client = self._ensure_http_client()
        messages = build_local_vlm_messages(prompt_text, images)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            rem = deadline - time.monotonic()
            if rem <= 0.05:
                raise asyncio.TimeoutError("Local VLM deadline exhausted")
            ep_url = self._next_endpoint()
            try:
                model_id = await self._resolve_model_for_endpoint(client, ep_url, rem)
                rem2 = deadline - time.monotonic()
                if rem2 <= 0.05:
                    raise asyncio.TimeoutError("Local VLM deadline exhausted")
                payload: Dict[str, Any] = {
                    "model": model_id,
                    "messages": messages,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": True,
                    "top_logprobs": 20,
                    "stream": False,
                }
                if self._disable_thinking:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                resp = await asyncio.wait_for(
                    client.post(
                        ep_url,
                        json=payload,
                        headers=headers,
                        timeout=httpx.Timeout(rem2, connect=min(rem2, 1.5)),
                    ),
                    timeout=rem2,
                )
                resp.raise_for_status()
                ms = (time.perf_counter() - t0) * 1000.0
                return parse_local_vlm_logprobs(resp.json(), token_to_key, latency_ms=ms)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                last_exc = exc
                if attempt == 0 and (deadline - time.monotonic()) >= 0.4:
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def select_best_idle(
        self,
        task_description: str,
        candidates: Sequence[Mapping[str, Any]],
        *,
        overlay_rgb: Any = None,
        timeout_s: Optional[float] = None,
        include_none_replan: bool = True,
    ) -> SelectionVerdict:
        cands = list(candidates)[:4]
        if len(cands) <= 1:
            return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=0.0, reason="single")
        images = _collect_overlay_jpegs(overlay_rgb, quality=self._jpeg_quality)
        view_names = ", ".join(lbl for lbl, _ in images) or "none"
        letters = [chr(ord("A") + i) for i in range(len(cands))]
        token_to_key: Dict[str, str] = {letters[i]: f"cand_{i}" for i in range(len(cands))}
        legend_parts = [
            f"{letters[i]} = cand_{i} [marker C{i}, {_BO_K_COLOR_NAMES[i]}]"
            for i in range(len(cands))
        ]
        lines = [
            f"TASK: {str(task_description or 'complete manipulation task')[:360]}",
            f"VIEWS ({len(images)}): {view_names}",
            "OVERLAY MARKER LEGEND: " + ", ".join(legend_parts),
            "CANDIDATE TRAJECTORIES:",
        ]
        for idx, c in enumerate(cands):
            ltr = letters[idx]
            col = _BO_K_COLOR_NAMES[idx]
            summary = str(c.get("summary") or c.get("code") or "")[:140].replace("\n", " ")
            ik_status = str(c.get("ik_status") or "").strip()
            xyzs = c.get("targets_xyz") or []
            arm_name = str(c.get("arm") or "").strip().lower()
            arm_str = f" [arm={arm_name}]" if arm_name in ("left", "right") else ""
            xyz_str = f" targets={xyzs[:2]}" if xyzs else ""
            ik_str = f" {ik_status}" if ik_status else ""
            lines.append(f"  {ltr}: C{idx} ({col}){arm_str} {summary}{xyz_str}{ik_str}")
        if include_none_replan:
            token_to_key["N"] = "none_replan"
            lines.append("  N: none_replan (ALL candidates are clearly misaligned, targeting the wrong object/location, or unsafe)")
        valid_str = ", ".join(token_to_key.keys())
        lines.append(
            "Compare the projected trajectories on the live RGB views. "
            f"Reply with ONLY ONE uppercase letter from {{{valid_str}}}:"
        )
        eff_to = min(float(timeout_s), self._timeout_s) if timeout_s is not None else self._timeout_s
        return await self._decide_once("\n".join(lines), images, token_to_key, timeout_s=eff_to)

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
        cands = list(candidates)[:3]
        if not cands and not allow_empty_cands:
            return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=0.0, reason="no_cands")
        images = _collect_overlay_jpegs(overlay_rgb, quality=self._jpeg_quality)
        view_names = ", ".join(lbl for lbl, _ in images) or "none"
        token_to_key: Dict[str, str] = {"K": "continue_active", "S": "early_stop"}
        lines = [
            f"TASK: {str(task_description or 'complete manipulation task')[:360]}",
            f"VIEWS ({len(images)}): {view_names}",
            f"ACTIVE TRAJECTORY (cyan on overlay): {str(active_summary or '')[:140]}",
            "OPTIONS:",
            "  K: continue_active (active trajectory is still accurate and safe)",
            "  S: early_stop (abort immediately: imminent collision, wrong target, slip, or severely off-course)",
        ]
        if include_slow_thinking:
            token_to_key["T"] = "slow_thinking"
            lines.append("  T: slow_thinking (pause switching and escalate to deep single-path recovery reasoning)")
        for idx, c in enumerate(cands):
            ltr = chr(ord("A") + idx)
            col = _BO_K_COLOR_NAMES[idx]
            token_to_key[ltr] = f"switch_c{idx}"
            summary = str(c.get("summary") or c.get("code") or "")[:140].replace("\n", " ")
            ik_status = str(c.get("ik_status") or "").strip()
            xyzs = c.get("targets_xyz") or []
            arm_name = str(c.get("arm") or "").strip().lower()
            arm_str = f" [arm={arm_name}]" if arm_name in ("left", "right") else ""
            xyz_str = f" targets={xyzs[:2]}" if xyzs else ""
            ik_str = f" {ik_status}" if ik_status else ""
            lines.append(f"  {ltr}: switch_c{idx} [marker C{idx}, {col}]{arm_str} {summary}{xyz_str}{ik_str}")
        valid_str = ", ".join(token_to_key.keys())
        lines.append(f"Inspect the live RGB views and reply with ONLY ONE uppercase letter from {{{valid_str}}}:")
        eff_to = min(float(timeout_s), self._timeout_s) if timeout_s is not None else self._timeout_s
        return await self._decide_once("\n".join(lines), images, token_to_key, timeout_s=eff_to)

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
        opts = list(options)[:8]
        if not opts:
            return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=0.0, reason="no_options")
        images = _collect_overlay_jpegs(overlay_rgb, quality=self._jpeg_quality)
        if not images:
            return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=0.0, reason="no_rgb_images")
        view_names = ", ".join(lbl for lbl, _ in images)
        token_to_key: Dict[str, str] = {}
        used_letters: set[str] = set()
        fallback_letters = [chr(ord("A") + i) for i in range(8)]
        lines = [
            f"TASK: {str(task_description or 'complete manipulation task')[:360]}",
            f"JUST EXECUTED: {str(executed_action_summary or 'robot motion')[:180]}",
        ]
        if str(post_state_summary or "").strip():
            lines.append(f"LIVE POST-ACTION STATE: {str(post_state_summary).strip()[:220]}")
        lines.append(f"LIVE POST-ACTION VIEWS ({len(images)}): {view_names}")
        lines.append("PRE-PREPARED CONTINGENCY OPTIONS (color-coded A..H on overlay):")
        for idx, opt in enumerate(opts):
            raw_oid = str(opt.get("option_id") or fallback_letters[idx]).strip().upper()
            oid = raw_oid if (len(raw_oid) == 1 and "A" <= raw_oid <= "H" and raw_oid not in used_letters) else next(
                (ch for ch in fallback_letters if ch not in used_letters), fallback_letters[idx]
            )
            used_letters.add(oid)
            key = str(opt.get("option_key") or f"opt_{oid.lower()}").strip().lower()
            token_to_key[oid] = key
            color = str(opt.get("color_name") or "").strip()
            sc_title = str(opt.get("scenario_title") or opt.get("scenario_label") or "").strip()
            match_hint = str(opt.get("match_hint") or "").strip()
            raw_vt = "".join(" " if unicodedata.category(ch)[0] == "C" else ch for ch in str(opt.get("visual_trigger") or ""))
            visual_trigger = re.sub(r"\s+", " ", raw_vt).strip()[:160]
            summary = str(opt.get("summary") or opt.get("code") or "")[:140].replace("\n", " ")
            ik_status = str(opt.get("ik_status") or "").strip()
            xyzs = opt.get("targets_xyz") or []
            xyz_str = f" targets={xyzs[:2]}" if xyzs else ""
            arm_v = str(opt.get("arm") or "").strip().lower()
            arm_str = f" [arm={arm_v}]" if arm_v in ("left", "right") else ""
            ik_str = f" {ik_status}" if ik_status else ""
            color_str = f" ({color})" if color else ""
            trigger_str = (
                f" | Visual Trigger: {visual_trigger}"
                if visual_trigger
                else (f" — {match_hint}" if match_hint else "")
            )
            lines.append(f"  {oid}: Option {oid}{color_str} [{sc_title}]{arm_str}: {summary}{xyz_str}{ik_str}{trigger_str}")
        token_to_key["N"] = "none_replan"
        lines.append("  N: none_replan (NONE matches what actually happened in the live RGB images, or all options are misaligned/unsafe)")
        valid_str = ", ".join(token_to_key.keys())
        lines.append(
            "Inspect the live post-action multi-view RGB images, LIVE POST-ACTION STATE, colored 3D trajectory markers, "
            "and each option's Visual Trigger to see what ACTUALLY happened. "
            "NEVER select an option that repeats the JUST EXECUTED action, moves backwards, or prematurely opens a holding gripper; "
            f"choose N if none fits safely and accurately. Reply with ONLY ONE uppercase letter from {{{valid_str}}}:"
        )
        eff_to = min(float(timeout_s), self._timeout_s) if timeout_s is not None else self._timeout_s
        return await self._decide_once("\n".join(lines), images, token_to_key, timeout_s=eff_to)


class Decision2Client:
    """Minimal loop-aware async Decision2 visual BoK client (zero 10Hz polling, zero secret leaks)."""

    def __init__(
        self,
        config: Decision2Config,
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        local_transport: Optional[httpx.AsyncBaseTransport] = None,
        mock_select_fn: Optional[Callable[[str, Sequence[Mapping[str, Any]], Any], Any]] = None,
        _shared_retry_state: Optional[Tuple[threading.Lock, List[Any]]] = None,
        _local_client: Optional[LocalVLMDecisionClient] = None,
    ) -> None:
        self.config = config
        self._transport = transport
        self._local_transport = local_transport
        self._mock_select_fn = mock_select_fn
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop_id: Optional[int] = None
        self._proxy: Optional[str] = _resolve_proxy(config.proxy)
        self._retry_lock, self._retry_box = (
            _shared_retry_state if _shared_retry_state is not None else (threading.Lock(), [0, 0.0, 0.0])
        )
        with self._retry_lock:
            while len(self._retry_box) < 3:
                self._retry_box.append(0.0)
        if _local_client is not None:
            self._local_client: Optional[LocalVLMDecisionClient] = _local_client
        else:
            local_eps = _resolve_local_api_bases(config)
            eff_local_transport = (
                local_transport
                if local_transport is not None
                else (transport if _resolve_effective_backend(config) == "local_vllm" else None)
            )
            if local_eps:
                self._local_client = LocalVLMDecisionClient(
                    local_eps,
                    model=_resolve_local_model_hint(config),
                    api_key=_resolve_local_api_key(config),
                    timeout_s=config.local_timeout_s,
                    jpeg_quality=config.jpeg_quality,
                    disable_thinking=config.local_disable_thinking,
                    transport=eff_local_transport,
                )
            else:
                self._local_client = None

    def fork_for_loop(self) -> "Decision2Client":
        """Create a loop-isolated sibling client sharing config/transport/retry/quota state (thread-safe across event loops)."""
        return Decision2Client(
            self.config,
            transport=self._transport,
            local_transport=self._local_transport,
            mock_select_fn=self._mock_select_fn,
            _shared_retry_state=(self._retry_lock, self._retry_box),
            _local_client=(self._local_client.fork_for_loop() if self._local_client is not None else None),
        )

    @property
    def d2_429_retries(self) -> int:
        with self._retry_lock:
            return int(self._retry_box[0])

    @property
    def cloud_quota_exhausted(self) -> bool:
        with self._retry_lock:
            until = float(self._retry_box[2]) if len(self._retry_box) > 2 else 0.0
        return time.monotonic() < until

    def _trip_cloud_daily_quota(self, ra_s: Optional[float]) -> float:
        trip_s = 3600.0
        if ra_s is not None and math.isfinite(ra_s) and ra_s > 0.0:
            trip_s = min(max(float(ra_s), 300.0), 28800.0)
        until = time.monotonic() + trip_s
        with self._retry_lock:
            if len(self._retry_box) > 2 and until > float(self._retry_box[2]):
                self._retry_box[2] = until
        return trip_s

    async def _post_with_retry(self, payload: Dict[str, Any], headers: Dict[str, str], eff_to: float) -> httpx.Response:
        """POST to Decision2 with daily-quota circuit breaker + multi-attempt jittered backoff + Retry-After on HTTP 429/503."""
        # Cloud daily-quota circuit breaker (#276/#282): fail immediately with 0 retries & 0 sleep when daily quota is exhausted!
        with self._retry_lock:
            daily_until = float(self._retry_box[2]) if len(self._retry_box) > 2 else 0.0
            cd_until = float(self._retry_box[1]) if len(self._retry_box) > 1 else 0.0
        now = time.monotonic()
        if daily_until > now:
            raise _DailyQuotaExhaustedError(daily_until - now)

        max_retries = _env_int("RTC_DECISION2_MAX_RETRIES", 4, minimum=0)
        min_post_budget = 0.8
        deadline = now + float(eff_to)
        client = self._ensure_http_client()

        # Respect shared monotonic cooldown across sibling forked loops when budget permits (0.0ms on 200 OK).
        if cd_until > now:
            cd_wait = (cd_until - now) + random.uniform(0.02, 0.15)
            if deadline - now - cd_wait >= min_post_budget:
                await asyncio.sleep(cd_wait)

        resp: Optional[httpx.Response] = None
        for attempt in range(max_retries + 1):
            # #285 P2-5: Re-check shared daily-quota breaker before each attempt so sleeping siblings abort immediately.
            with self._retry_lock:
                daily_now = float(self._retry_box[2]) if len(self._retry_box) > 2 else 0.0
            cur_t = time.monotonic()
            if daily_now > cur_t:
                raise _DailyQuotaExhaustedError(daily_now - cur_t)
            rem = deadline - cur_t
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
            if _is_daily_quota_429(resp, ra_s):
                trip_s = self._trip_cloud_daily_quota(ra_s)
                raise _DailyQuotaExhaustedError(trip_s)

            base = min(3.0, 0.5 * (1.8 ** attempt))
            if ra_s is not None:
                # #189/#190: Clamp transient Retry-After (<=120s) to <=3.0s matching cd_cap so 7s/10s budgets retry cleanly.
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
        if self._local_client is not None:
            await self._local_client.close()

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

        eff_backend = _resolve_effective_backend(self.config)
        if eff_backend == "mock":
            if self._mock_select_fn is not None:
                res = self._mock_select_fn(task_description, cands, overlay_rgb)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    return await res
                return res
            ms = (time.perf_counter() - t0) * 1000.0
            probs = {f"cand_{i}": (0.75 if i == 0 else 0.10) for i in range(len(cands))}
            return SelectionVerdict(choice="cand_0", probs=probs, confidence=0.75, latency_ms=ms, reason="mock_default")

        eff_to = max(0.5, float(timeout_s if timeout_s is not None else self.config.timeout_s))
        deadline = time.monotonic() + eff_to

        async def _try_local(rem_to: Optional[float] = None) -> SelectionVerdict:
            assert self._local_client is not None
            rem_budget = (deadline - time.monotonic()) if rem_to is None else float(rem_to)
            if rem_budget <= 0.05:
                raise asyncio.TimeoutError("Decision2 failover deadline exhausted")
            return await self._local_client.select_best_idle(
                task_description,
                cands,
                overlay_rgb=overlay_rgb,
                timeout_s=rem_budget,
                include_none_replan=include_none_replan,
            )

        if eff_backend == "local_vllm":
            if self._local_client is None or not self._local_client.available:
                ms = (time.perf_counter() - t0) * 1000.0
                return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="no_local_vlm")
            try:
                return await _try_local()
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

        api_key = _resolve_api_key(self.config)
        if eff_backend == "auto" and self._local_client is not None and self._local_client.available:
            if self.cloud_quota_exhausted or (not api_key and self._transport is None):
                try:
                    return await _try_local()
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)

        payload = build_selection_payload(
            task_description,
            cands,
            overlay_rgb=overlay_rgb,
            model=self.config.model,
            jpeg_quality=self.config.jpeg_quality,
            include_none_replan=include_none_replan,
        )
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["x-goog-api-key"] = api_key

        try:
            resp = await self._post_with_retry(payload, headers, max(0.05, deadline - time.monotonic()))
            ms = (time.perf_counter() - t0) * 1000.0
            return parse_selection_response(resp.json(), len(cands), latency_ms=ms)
        except _DailyQuotaExhaustedError:
            if eff_backend == "auto" and self._local_client is not None and self._local_client.available:
                try:
                    return await _try_local()
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(choice="cand_0", probs={"cand_0": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="HTTP_429_DAILY_QUOTA")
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

        eff_backend = _resolve_effective_backend(self.config)
        if eff_backend == "mock":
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
        deadline = time.monotonic() + eff_to

        async def _try_local_im(rem_to: Optional[float] = None) -> SelectionVerdict:
            assert self._local_client is not None
            rem_budget = (deadline - time.monotonic()) if rem_to is None else float(rem_to)
            if rem_budget <= 0.05:
                raise asyncio.TimeoutError("Decision2 in-motion failover deadline exhausted")
            return await self._local_client.select_in_motion(
                task_description,
                active_summary,
                cands,
                overlay_rgb=overlay_rgb,
                timeout_s=rem_budget,
                allow_empty_cands=allow_empty_cands,
                include_slow_thinking=include_slow_thinking,
            )

        if eff_backend == "local_vllm":
            if self._local_client is None or not self._local_client.available:
                ms = (time.perf_counter() - t0) * 1000.0
                return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="no_local_vlm")
            try:
                return await _try_local_im()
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

        api_key = _resolve_api_key(self.config)
        if eff_backend == "auto" and self._local_client is not None and self._local_client.available:
            if self.cloud_quota_exhausted or (not api_key and self._transport is None):
                try:
                    return await _try_local_im()
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)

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
        if api_key:
            headers["x-goog-api-key"] = api_key

        try:
            resp = await self._post_with_retry(payload, headers, max(0.05, deadline - time.monotonic()))
            ms = (time.perf_counter() - t0) * 1000.0
            return parse_selection_response(resp.json(), len(cands), latency_ms=ms)
        except _DailyQuotaExhaustedError:
            if eff_backend == "auto" and self._local_client is not None and self._local_client.available:
                try:
                    return await _try_local_im()
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(choice="continue_active", probs={"continue_active": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="HTTP_429_DAILY_QUOTA")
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

        eff_backend = _resolve_effective_backend(self.config)
        if eff_backend == "mock":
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
        deadline = time.monotonic() + eff_to

        async def _try_local_mc(rem_to: Optional[float] = None) -> SelectionVerdict:
            assert self._local_client is not None
            rem_budget = (deadline - time.monotonic()) if rem_to is None else float(rem_to)
            if rem_budget <= 0.05:
                raise asyncio.TimeoutError("Decision2 contingency failover deadline exhausted")
            return await self._local_client.select_contingency(
                task_description,
                executed_action_summary,
                opts,
                overlay_rgb=overlay_rgb,
                post_state_summary=post_state_summary,
                timeout_s=rem_budget,
            )

        if eff_backend == "local_vllm":
            if self._local_client is None or not self._local_client.available:
                ms = (time.perf_counter() - t0) * 1000.0
                return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="no_local_vlm")
            try:
                return await _try_local_mc()
            except (asyncio.TimeoutError, httpx.TimeoutException):
                ms = (time.perf_counter() - t0) * 1000.0
                return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
            except httpx.HTTPStatusError as exc:
                ms = (time.perf_counter() - t0) * 1000.0
                code = exc.response.status_code if exc.response is not None else 0
                return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=f"HTTP_{code}")
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000.0
                return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)

        api_key = _resolve_api_key(self.config)
        if eff_backend == "auto" and self._local_client is not None and self._local_client.available:
            if self.cloud_quota_exhausted or (not api_key and self._transport is None):
                try:
                    return await _try_local_mc()
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)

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
        if api_key:
            headers["x-goog-api-key"] = api_key

        try:
            resp = await self._post_with_retry(payload, headers, max(0.05, deadline - time.monotonic()))
            ms = (time.perf_counter() - t0) * 1000.0
            return parse_selection_response(resp.json(), len(opts), latency_ms=ms)
        except _DailyQuotaExhaustedError:
            if eff_backend == "auto" and self._local_client is not None and self._local_client.available:
                try:
                    return await _try_local_mc()
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="TimeoutError")
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000.0
                    return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason=type(exc).__name__)
            ms = (time.perf_counter() - t0) * 1000.0
            return SelectionVerdict(choice="none_replan", probs={"none_replan": 1.0}, confidence=1.0, latency_ms=ms, timed_out=True, reason="HTTP_429_DAILY_QUOTA")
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
    "LocalVLMDecisionClient",
    "SelectionVerdict",
    "build_contingency_payload",
    "build_in_motion_payload",
    "build_local_vlm_messages",
    "build_selection_payload",
    "parse_local_vlm_logprobs",
    "parse_selection_response",
]
