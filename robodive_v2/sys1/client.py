"""Low-latency System-1 transport client (TypeSafe JEV primary + KLink Luna/Terra fallback).

Security & compliance invariants:
- Never writes credentials to disk, never logs/prints keys, sanitizes all error strings.
- Reuses loopback `jev_local_bridge` (`http://127.0.0.1:18769/v1/systemone`) with zero
  credential files on training nodes, or HTTPS `https://api.typesafe.ai/v1/systemone`.
- Retains internal KLink Luna (`gpt-6-luna-official`) / Terra (`gpt-6.1-terra-official`)
  as automatic fallback when JEV is unreachable.
- Strictly read-only verdicts: rejects any payload/response containing forbidden motor
  or pose keys (`phases`, `actions`, `tcp_pose`, `joints`, `tool_calls`, `gripper`).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request
from urllib.parse import urlparse

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

from .config import (
    DEFAULT_GATEWAY_BASE_URL,
    DEFAULT_GATEWAY_VISION_MODEL,
    DEFAULT_JEV_MODEL,
    DEFAULT_LUNA_MODEL,
    DEFAULT_TERRA_MODEL,
    Sys1Config,
)

TransportFn = Callable[
    [str, Dict[str, str], Dict[str, Any], float],
    Tuple[int, Dict[str, str], str],
]

ALLOWED_RAW_VERDICTS = frozenset({"PASS", "FAIL", "AMBIGUOUS"})
FORBIDDEN_ACTION_KEYS = frozenset({"phases", "actions", "tcp_pose", "joints", "tool_calls", "gripper"})


def sanitize_error_text(text: str, secret: str = "") -> str:
    """Redact any Bearer token or key substring from logs/reasons."""
    out = str(text or "")
    if secret and len(secret) >= 4:
        out = out.replace(secret, "<REDACTED>")
    out = re.sub(r"Bearer\s+[A-Za-z0-9._\-+/=]+", "Bearer <REDACTED>", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:sk|ts)[-_][A-Za-z0-9._\-]{8,}", "<REDACTED>", out, flags=re.IGNORECASE)
    out = re.sub(r"\bjev[-_](?:live|test|key|tok)[-_][A-Za-z0-9._\-]{6,}", "<REDACTED>", out, flags=re.IGNORECASE)
    return out[:200]


def _host_of(url: str) -> str:
    try:
        return (urlparse(str(url or "")).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return ""


def is_loopback_url(url: str) -> bool:
    return _host_of(url) in ("127.0.0.1", "localhost", "::1")


def is_klink_url(url: str) -> bool:
    h = _host_of(url)
    return h in ("klink", "klink.internal") or h.endswith(".klink.internal")


def is_typesafe_url(url: str) -> bool:
    h = _host_of(url)
    return h == "api.typesafe.ai" or h.endswith(".typesafe.ai")


def validate_endpoint_url(url: str, *, allow_loopback_bridge: bool = True) -> Tuple[bool, str]:
    parsed = urlparse(str(url or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    path = (parsed.path or "").lower()
    if not host:
        return False, "invalid_url"
    if scheme == "https":
        return True, ""
    if scheme == "http":
        if is_klink_url(url):
            return True, ""
        if allow_loopback_bridge and is_loopback_url(url) and "/systemone" in path:
            return True, ""
    return False, "insecure_endpoint_requires_https"


def _read_secret_in_memory(path_str: str) -> str:
    p = Path(str(path_str or "").strip())
    if not p.is_file():
        return ""
    try:
        raw = p.read_text(encoding="utf-8").strip()
    except Exception:
        return ""
    if not raw:
        return ""
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, Mapping):
                mk = obj.get("manual_key")
                if isinstance(mk, Mapping) and isinstance(mk.get("key"), str):
                    return mk["key"].strip()
                for k in ("api_key", "key", "token"):
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        return v.strip()
        except Exception:
            return ""
    for line in raw.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            return s
    return ""


def _resolve_proxy(url: str, explicit_proxy: str = "") -> Optional[str]:
    if is_loopback_url(url) or is_klink_url(url):
        return None
    for cand in (explicit_proxy, os.getenv("SYS1_PROXY") or "", os.getenv("https_proxy") or "", os.getenv("HTTPS_PROXY") or ""):
        s = str(cand or "").strip()
        if s and s.lower() != "direct":
            return s
    return None


@dataclass(frozen=True)
class RawTransportResult:
    """Normalized low-level transport outcome from JEV or KLink fallback."""

    ok: bool
    status: str  # "ok" | "timeout" | "invalid" | "unavailable"
    http_status: int
    backend: str
    model: str
    latency_s: float
    parsed_answers: Mapping[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


def build_jev_subgoal_payload(
    *,
    model: str,
    subgoal: str,
    kind: str,
    task_instruction: str,
    metrics: Mapping[str, Any],
    images: Sequence[Tuple[str, bytes]],
) -> Dict[str, Any]:
    """Build TypeSafe `/v1/systemone` `state + questions + assets` payload for intermediate subgoal verify."""
    state_obj: Dict[str, Any] = {
        "subgoal": str(subgoal or kind),
        "task_goal": str(task_instruction or subgoal),
        "kind": str(kind),
    }
    if metrics:
        state_obj["proprio_and_rgb3d"] = dict(metrics)

    assets: Dict[str, Dict[str, Any]] = {}
    keys: List[str] = []
    for idx, (lbl, jpg) in enumerate(images or ()):
        if not jpg:
            continue
        k = re.sub(r"[^a-zA-Z0-9_]", "_", str(lbl or f"img_{idx}")).strip("_") or f"img_{idx}"
        if k in assets:
            k = f"{k}_{idx}"
        keys.append(k)
        state_obj[k] = k
        assets[k] = {
            "type": "image",
            "format": "jpg",
            "data_base64": base64.b64encode(jpg).decode("ascii").replace("\n", ""),
        }

    view_desc = ", ".join(f"`{k}`" for k in keys) or "the provided state"
    questions: Dict[str, Dict[str, Any]] = {
        "is_occluded": {
            "type": "noul",
            "instructions": f"In {view_desc}, is the key manipulation region heavily occluded or blurry so `subgoal` cannot be judged reliably?",
            "criteria": {
                "true": "Key target or contact region is occluded/blurry; outcome cannot be verified.",
                "false": "Scene is clear enough to judge whether `subgoal` succeeded.",
            },
        },
        "subgoal_achieved": {
            "type": "noul",
            "instructions": f"Inspect {view_desc} and `proprio_and_rgb3d`. Is the intermediate `subgoal` clearly achieved (e.g., object securely grasped, placed cleanly, or mechanism opened)?",
            "criteria": {
                "true": "Clear visual and proprioceptive evidence that the intermediate subgoal succeeded.",
                "false": "Subgoal not achieved, missed grasp, dropped, or unactuated.",
            },
        },
        "state_changed": {
            "type": "noul",
            "instructions": f"Compare before/after views in {view_desc} if present. Did the physical scene progress toward `subgoal`?",
            "criteria": {
                "true": "Target object or articulated mechanism visibly progressed toward subgoal.",
                "false": "No meaningful physical progress occurred.",
            },
        },
        "verdict": {
            "type": "choice",
            "instructions": f"Based on {view_desc} and `proprio_and_rgb3d`, classify intermediate `subgoal` status.",
            "criteria": {
                "PASS": "Subgoal clearly achieved with unobstructed evidence.",
                "FAIL": "Clear visual/physical evidence that subgoal failed or diverged.",
                "AMBIGUOUS": "Occluded, uncertain, or borderline; abstain rather than guess.",
            },
        },
    }
    payload: Dict[str, Any] = {"model": model, "state": state_obj, "questions": questions}
    if assets:
        payload["assets"] = assets
    return payload


def build_jev_batch_corroboration_payload(
    *,
    model: str,
    task_instruction: str,
    targets: Sequence[Mapping[str, Any]],
    full_jpeg: bytes,
    target_detail_jpeg: bytes,
) -> Dict[str, Any]:
    """Build single batch `/v1/systemone` payload with same-frame full + `target_detail` zoom composite."""
    state_obj: Dict[str, Any] = {
        "task_goal": str(task_instruction),
        "coordinate_frame": "original_image",
        "planned_targets": list(targets),
        "full_frame": "full_frame",
        "target_detail": "target_detail",
    }
    assets: Dict[str, Dict[str, Any]] = {}
    if full_jpeg:
        assets["full_frame"] = {
            "type": "image",
            "format": "jpg",
            "data_base64": base64.b64encode(full_jpeg).decode("ascii").replace("\n", ""),
        }
    if target_detail_jpeg:
        assets["target_detail"] = {
            "type": "image",
            "format": "jpg",
            "data_base64": base64.b64encode(target_detail_jpeg).decode("ascii").replace("\n", ""),
        }

    questions: Dict[str, Dict[str, Any]] = {
        "is_occluded": {
            "type": "noul",
            "instructions": "In `full_frame` and `target_detail`, are the planned landing/grasp markers heavily occluded so target placement cannot be verified?",
            "criteria": {
                "true": "Target region is occluded; abstain.",
                "false": "Target region is clearly visible.",
            },
        },
        "batch_corroborated": {
            "type": "noul",
            "instructions": (
                "Inspect `full_frame` (canonical original image coordinates) together with `target_detail` "
                "(zoomed crosshairs on planned targets). Do ALL planned targets land on the intended objects/locations?"
            ),
            "criteria": {
                "true": "All planned crosshairs land cleanly on the intended targets.",
                "false": "At least one crosshair clearly misses its intended target or lands on wrong object/empty space.",
            },
        },
    }
    for idx, tgt in enumerate(targets[:4]):
        tid = re.sub(r"[^a-zA-Z0-9_]", "_", str(tgt.get("target_id") or f"t{idx}")).strip("_")[:32]
        lbl = str(tgt.get("label") or tid)[:80]
        uv = tgt.get("orig_uv") or tgt.get("pixel_uv")
        questions[f"target_ok_{tid}"] = {
            "type": "noul",
            "instructions": (
                f"In `full_frame` (coords {uv}) and tile `{tid}` of `target_detail`, "
                f"does the crosshair accurately land on '{lbl}'?"
            ),
            "criteria": {
                "true": f"Crosshair accurately lands on '{lbl}'.",
                "false": f"Crosshair misses '{lbl}' or lands on a wrong object.",
            },
        }
    payload: Dict[str, Any] = {"model": model, "state": state_obj, "questions": questions}
    if assets:
        payload["assets"] = assets
    return payload


def _extract_klink_text(data: Mapping[str, Any]) -> Tuple[str, int, int, int]:
    usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
    pt = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    ct = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    det = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), Mapping) else {}
    cached = int(det.get("cached_tokens") or 0)

    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip(), pt, ct, cached
    chunks: List[str] = []
    for item in data.get("output") or ():
        if isinstance(item, Mapping):
            for part in item.get("content") or ():
                if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
    if chunks:
        return "".join(chunks).strip(), pt, ct, cached
    choices = data.get("choices") or ()
    if choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message")
        if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
            return msg["content"].strip(), pt, ct, cached
    return "", pt, ct, cached


def parse_strict_klink_verdict(raw_text: str) -> Optional[Dict[str, Any]]:
    """Strict closed-schema JSON verdict parser for KLink Luna/Terra fallback."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    if txt.startswith("```"):
        m = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", txt, flags=re.DOTALL)
        if not m:
            return None
        txt = m.group(1).strip()
    try:
        parsed = json.loads(txt)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    if set(parsed.keys()) & FORBIDDEN_ACTION_KEYS:
        return None
    verdict = str(parsed.get("verdict") or "").strip().upper()
    if verdict not in ALLOWED_RAW_VERDICTS:
        return None
    conf = parsed.get("confidence", 0.5)
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(float(conf)):
        return None
    conf_f = max(0.0, min(1.0, float(conf)))
    p_occ = parsed.get("p_occluded", 0.0)
    p_occ_f = float(p_occ) if isinstance(p_occ, (int, float)) and not isinstance(p_occ, bool) and math.isfinite(float(p_occ)) else 0.0
    return {
        "verdict": {"type": "choice", "choice": verdict, "confidence": conf_f, "probabilities": {verdict: conf_f}},
        "is_occluded": {"type": "noul", "noul": max(0.0, min(1.0, p_occ_f))},
        "subgoal_achieved": {"type": "noul", "noul": conf_f if verdict == "PASS" else (1.0 - conf_f if verdict == "FAIL" else 0.5)},
        "batch_corroborated": {"type": "noul", "noul": conf_f if verdict == "PASS" else (1.0 - conf_f if verdict == "FAIL" else 0.5)},
        "reason": str(parsed.get("reason") or "")[:160],
    }


def build_klink_fallback_payload(
    *,
    model: str,
    prompt_text: str,
    images: Sequence[Tuple[str, bytes]],
) -> Dict[str, Any]:
    """Build KLink `/v1/responses` payload for Luna/Terra fast fallback."""
    content: List[Dict[str, Any]] = [
        {
            "type": "input_text",
            "text": (
                "Strictly read-only visual verification. Output ONLY JSON (no actions/poses): "
                '{"verdict":"PASS"|"FAIL"|"AMBIGUOUS","confidence":0.0-1.0,"p_occluded":0.0-1.0,"reason":"<=15 words"}. '
                + prompt_text
            ),
        }
    ]
    for lbl, jpg in images or ():
        if not jpg:
            continue
        b64 = base64.b64encode(jpg).decode("ascii")
        content.append({"type": "input_text", "text": f"[{lbl}]"})
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})
    return {
        "model": model,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"effort": "none"},
        "max_output_tokens": 160,
        "temperature": 0.0,
    }


def build_gateway_vision_payload(
    *,
    model: str,
    prompt_text: str,
    images: Sequence[Tuple[str, bytes]],
    url: str = DEFAULT_GATEWAY_BASE_URL,
    api_style: str = "auto",
) -> Dict[str, Any]:
    """Build OpenAI-compatible gateway vision verification payload (`claude-haiku-5-5` / `qwen3.8-omni-flash`).

    Strictly read-only JSON verdict output; coordinates in `target_detail` always reference
    the canonical original full frame (`coord_frame='original_image'`).
    """
    style = str(api_style or "auto").strip().lower()
    if style == "auto":
        style = "responses" if "/responses" in str(url or "").lower() else "chat_completions"

    instruction = (
        "Strictly read-only visual verification (ZERO actions, poses, or hard vetoes). "
        "Coordinates always reference the original full camera frame. "
        "Output ONLY JSON: "
        '{"verdict":"PASS"|"FAIL"|"AMBIGUOUS","confidence":0.0-1.0,"p_occluded":0.0-1.0,"reason":"<=15 words"}. '
        + str(prompt_text or "")
    )

    if style == "responses":
        content: List[Dict[str, Any]] = [{"type": "input_text", "text": instruction}]
        for lbl, jpg in images or ():
            if not jpg:
                continue
            b64 = base64.b64encode(jpg).decode("ascii")
            content.append({"type": "input_text", "text": f"[{lbl}]"})
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})
        return {
            "model": model,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": 160,
            "temperature": 0.0,
        }

    msg_content: List[Dict[str, Any]] = [{"type": "text", "text": instruction}]
    for lbl, jpg in images or ():
        if not jpg:
            continue
        b64 = base64.b64encode(jpg).decode("ascii")
        msg_content.append({"type": "text", "text": f"[{lbl}]"})
        msg_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return {
        "model": model,
        "messages": [{"role": "user", "content": msg_content}],
        "max_tokens": 160,
        "temperature": 0.0,
    }


class Sys1TransportClient:
    """Thread-safe JEV primary + KLink Luna/Terra fallback transport with strict budgets."""

    def __init__(
        self,
        config: Optional[Sys1Config] = None,
        *,
        transport_fn: Optional[TransportFn] = None,
    ) -> None:
        self.config = config or Sys1Config()
        self._transport_fn = transport_fn
        self._lock = threading.Lock()
        self._stats: Dict[str, Any] = {
            "calls": 0,
            "jev_calls": 0,
            "fallback_calls": 0,
            "timeouts": 0,
            "invalid": 0,
            "errors": 0,
            "latencies_ms": [],
        }

    def _resolve_key_for(self, url: str) -> str:
        if is_loopback_url(url):
            # Local bridge holds TypeSafe key strictly in bridge memory; training nodes hold ZERO keys!
            return ""
        if is_typesafe_url(url):
            env_k = (os.getenv("TYPESAFE_API_KEY") or "").strip()
            if env_k:
                return env_k
            kf = (os.getenv("TYPESAFE_API_KEY_FILE") or "").strip()
            return _read_secret_in_memory(kf) if kf else ""
        if is_klink_url(url):
            kf = (os.getenv("ASTRA_KLINK_CREDENTIALS_FILE") or "").strip()
            if not kf:
                kf = str(Path.home() / ".config" / "klink" / "profiles" / "prod" / "credentials.json")
            return _read_secret_in_memory(kf)
        for env_name in ("ROBODIVE_SYS1_API_KEY", "LLM_GATEWAY_API_KEY", "OPENAI_API_KEY", "ASTRA_SYS1_API_KEY"):
            val = (os.getenv(env_name) or "").strip()
            if val:
                return val
        return ""

    def _post_http(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout_s: float,
    ) -> Tuple[int, Dict[str, str], str]:
        if self._transport_fn is not None:
            return self._transport_fn(url, headers, payload, timeout_s)
        proxy = _resolve_proxy(url, self.config.proxy_url)
        if httpx is not None:
            kw: Dict[str, Any] = {"http2": False, "timeout": float(timeout_s), "trust_env": False}
            if proxy:
                kw["proxy"] = proxy
            try:
                with httpx.Client(**kw) as client:
                    r = client.post(url, headers=headers, json=payload, timeout=float(timeout_s))
                    return int(r.status_code), {k.lower(): v for k, v in r.headers.items()}, r.text
            except httpx.TimeoutException:
                return 504, {}, json.dumps({"error": "timeout"})
            except Exception as exc:
                return 502, {}, json.dumps({"error": sanitize_error_text(type(exc).__name__)})
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
            if proxy
            else urllib.request.build_opener(urllib.request.ProxyHandler({}))
        )
        try:
            with opener.open(req, timeout=float(timeout_s)) as resp:
                return int(getattr(resp, "status", 200)), {k.lower(): v for k, v in resp.headers.items()}, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            return int(exc.code), {}, sanitize_error_text(body)
        except TimeoutError:
            return 504, {}, json.dumps({"error": "timeout"})
        except Exception as exc:
            return 502, {}, json.dumps({"error": sanitize_error_text(type(exc).__name__)})

    def call_jev(
        self,
        payload: Dict[str, Any],
        *,
        budget_s: float,
        fallback_prompt: str = "",
        fallback_images: Sequence[Tuple[str, bytes]] = (),
    ) -> RawTransportResult:
        """Dispatch a JEV `/v1/systemone` call within `budget_s`, falling back to KLink Luna/Terra if configured."""
        t0 = time.monotonic()
        backend = self.config.normalized_backend()
        with self._lock:
            self._stats["calls"] += 1

        if backend == "disabled":
            return RawTransportResult(
                ok=False, status="unavailable", http_status=0, backend="disabled", model="", latency_s=0.0, reason="sys1_disabled"
            )

        if backend == "jev":
            res = self._call_jev_once(payload, timeout_s=budget_s)
            if res.ok or res.status == "timeout":
                self._record_telemetry(res)
                return res
            # Fallback to Gateway or internal KLink Luna/Terra only if remaining budget allows!
            fb = self.config.normalized_fallback()
            rem = float(budget_s) - (time.monotonic() - t0)
            if fb == "gateway" and rem >= 0.45:
                fb_res = self._call_gateway_once(
                    prompt_text=fallback_prompt or json.dumps(payload.get("state", {}), separators=(",", ":"))[:400],
                    images=fallback_images,
                    timeout_s=rem,
                )
                self._record_telemetry(fb_res, is_fallback=True)
                return fb_res
            if fb in ("luna", "terra") and rem >= 0.45:
                fb_res = self._call_klink_once(
                    backend=fb,
                    prompt_text=fallback_prompt or json.dumps(payload.get("state", {}), separators=(",", ":"))[:400],
                    images=fallback_images,
                    timeout_s=rem,
                )
                self._record_telemetry(fb_res, is_fallback=True)
                return fb_res
            self._record_telemetry(res)
            return res

        if backend in ("gateway", "custom_api"):
            res = self._call_gateway_once(
                prompt_text=fallback_prompt or json.dumps(payload.get("state", {}), separators=(",", ":"))[:400],
                images=fallback_images,
                timeout_s=budget_s,
            )
            self._record_telemetry(res)
            return res

        if backend in ("luna", "terra"):
            res = self._call_klink_once(
                backend=backend,
                prompt_text=fallback_prompt or json.dumps(payload.get("state", {}), separators=(",", ":"))[:400],
                images=fallback_images,
                timeout_s=budget_s,
            )
            self._record_telemetry(res)
            return res

        return RawTransportResult(
            ok=False,
            status="unavailable",
            http_status=0,
            backend=backend,
            model="",
            latency_s=time.monotonic() - t0,
            reason=f"unsupported_backend:{backend}",
        )

    def _call_jev_once(self, payload: Dict[str, Any], *, timeout_s: float) -> RawTransportResult:
        t0 = time.monotonic()
        url = self.config.jev_base_url
        ok_u, err_u = validate_endpoint_url(url, allow_loopback_bridge=self.config.allow_loopback_bridge)
        if not ok_u:
            return RawTransportResult(
                ok=False, status="unavailable", http_status=0, backend="jev", model=self.config.jev_model, latency_s=0.0, reason=err_u
            )
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        secret = self._resolve_key_for(url)
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        if isinstance(payload.get("assets"), Mapping) and payload["assets"]:
            headers["TypeSafe-Danger-Zone-Images"] = "true"
        if is_loopback_url(url):
            headers["X-Jev-Parallel-Votes"] = str(max(1, min(2, int(self.config.jev_parallel_votes))))

        with self._lock:
            self._stats["jev_calls"] += 1
        st, _hdrs, body = self._post_http(url, headers, payload, timeout_s=max(0.1, float(timeout_s)))
        dt = time.monotonic() - t0
        if st == 504 or dt > float(timeout_s) + 0.05:
            return RawTransportResult(
                ok=False, status="timeout", http_status=st, backend="jev", model=self.config.jev_model, latency_s=dt, reason="jev_timeout"
            )
        if not (200 <= st < 300):
            return RawTransportResult(
                ok=False,
                status="unavailable",
                http_status=st,
                backend="jev",
                model=self.config.jev_model,
                latency_s=dt,
                reason=f"jev_http_{st}:{sanitize_error_text(body, secret)}",
            )
        try:
            data = json.loads(body)
        except Exception:
            return RawTransportResult(
                ok=False, status="invalid", http_status=st, backend="jev", model=self.config.jev_model, latency_s=dt, reason="jev_invalid_json"
            )
        if not isinstance(data, Mapping) or not isinstance(data.get("answers"), Mapping) or not data["answers"]:
            return RawTransportResult(
                ok=False, status="invalid", http_status=st, backend="jev", model=self.config.jev_model, latency_s=dt, reason="jev_missing_answers"
            )
        if set(data.keys()) & FORBIDDEN_ACTION_KEYS:
            return RawTransportResult(
                ok=False, status="invalid", http_status=st, backend="jev", model=self.config.jev_model, latency_s=dt, reason="jev_forbidden_keys"
            )
        usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        det = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), Mapping) else {}
        return RawTransportResult(
            ok=True,
            status="ok",
            http_status=st,
            backend="jev",
            model=self.config.jev_model or DEFAULT_JEV_MODEL,
            latency_s=dt,
            parsed_answers=dict(data["answers"]),
            prompt_tokens=int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
            cached_tokens=int(det.get("cached_tokens") or 0),
        )

    def _call_klink_once(
        self,
        *,
        backend: str,
        prompt_text: str,
        images: Sequence[Tuple[str, bytes]],
        timeout_s: float,
    ) -> RawTransportResult:
        t0 = time.monotonic()
        url = self.config.fallback_base_url
        model = self.config.fallback_model or (DEFAULT_TERRA_MODEL if backend == "terra" else DEFAULT_LUNA_MODEL)
        ok_u, err_u = validate_endpoint_url(url, allow_loopback_bridge=self.config.allow_loopback_bridge)
        if not ok_u:
            return RawTransportResult(ok=False, status="unavailable", http_status=0, backend=backend, model=model, latency_s=0.0, reason=err_u)
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        secret = self._resolve_key_for(url)
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        payload = build_klink_fallback_payload(model=model, prompt_text=prompt_text, images=images)
        st, _hdrs, body = self._post_http(url, headers, payload, timeout_s=max(0.1, float(timeout_s)))
        dt = time.monotonic() - t0
        if st == 504 or dt > float(timeout_s) + 0.05:
            return RawTransportResult(ok=False, status="timeout", http_status=st, backend=backend, model=model, latency_s=dt, reason="klink_timeout")
        if not (200 <= st < 300):
            return RawTransportResult(
                ok=False,
                status="unavailable",
                http_status=st,
                backend=backend,
                model=model,
                latency_s=dt,
                reason=f"klink_http_{st}:{sanitize_error_text(body, secret)}",
            )
        try:
            data = json.loads(body)
        except Exception:
            return RawTransportResult(ok=False, status="invalid", http_status=st, backend=backend, model=model, latency_s=dt, reason="klink_invalid_json")
        raw_txt, pt, ct, cached = _extract_klink_text(data)
        parsed = parse_strict_klink_verdict(raw_txt)
        if parsed is None:
            return RawTransportResult(
                ok=False, status="invalid", http_status=st, backend=backend, model=model, latency_s=dt, raw_text=raw_txt[:160], reason="klink_schema_rejected"
            )
        return RawTransportResult(
            ok=True,
            status="ok",
            http_status=st,
            backend=backend,
            model=model,
            latency_s=dt,
            parsed_answers=parsed,
            raw_text=raw_txt[:160],
            prompt_tokens=pt,
            completion_tokens=ct,
            cached_tokens=cached,
        )

    def _call_gateway_once(
        self,
        *,
        prompt_text: str,
        images: Sequence[Tuple[str, bytes]],
        timeout_s: float,
    ) -> RawTransportResult:
        t0 = time.monotonic()
        url = str(self.config.gateway_base_url or DEFAULT_GATEWAY_BASE_URL).strip()
        model = str(self.config.gateway_model or DEFAULT_GATEWAY_VISION_MODEL).strip()
        ok_u, err_u = validate_endpoint_url(url, allow_loopback_bridge=self.config.allow_loopback_bridge)
        if not ok_u:
            return RawTransportResult(
                ok=False, status="unavailable", http_status=0, backend="gateway", model=model, latency_s=0.0, reason=err_u
            )
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        secret = self._resolve_key_for(url)
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        payload = build_gateway_vision_payload(
            model=model,
            prompt_text=prompt_text,
            images=images,
            url=url,
            api_style=self.config.gateway_api_style,
        )
        st, _hdrs, body = self._post_http(url, headers, payload, timeout_s=max(0.1, float(timeout_s)))
        dt = time.monotonic() - t0
        if st == 504 or dt > float(timeout_s) + 0.05:
            return RawTransportResult(
                ok=False, status="timeout", http_status=st, backend="gateway", model=model, latency_s=dt, reason="gateway_timeout"
            )
        if not (200 <= st < 300):
            return RawTransportResult(
                ok=False,
                status="unavailable",
                http_status=st,
                backend="gateway",
                model=model,
                latency_s=dt,
                reason=f"gateway_http_{st}:{sanitize_error_text(body, secret)}",
            )
        try:
            data = json.loads(body)
        except Exception:
            return RawTransportResult(
                ok=False, status="invalid", http_status=st, backend="gateway", model=model, latency_s=dt, reason="gateway_invalid_json"
            )
        raw_txt, pt, ct, cached = _extract_klink_text(data)
        parsed = parse_strict_klink_verdict(raw_txt)
        if parsed is None:
            return RawTransportResult(
                ok=False,
                status="invalid",
                http_status=st,
                backend="gateway",
                model=model,
                latency_s=dt,
                raw_text=raw_txt[:160],
                reason="gateway_schema_rejected",
            )
        if "state_changed" not in parsed:
            v_choice = str((parsed.get("verdict") or {}).get("choice") or "").upper()
            v_conf = float((parsed.get("verdict") or {}).get("confidence") or 0.5)
            parsed["state_changed"] = {"type": "noul", "noul": v_conf if v_choice == "PASS" else 0.5}
        return RawTransportResult(
            ok=True,
            status="ok",
            http_status=st,
            backend="gateway",
            model=model,
            latency_s=dt,
            parsed_answers=parsed,
            raw_text=raw_txt[:160],
            prompt_tokens=pt,
            completion_tokens=ct,
            cached_tokens=cached,
        )

    def _record_telemetry(self, res: RawTransportResult, *, is_fallback: bool = False) -> None:
        with self._lock:
            if is_fallback:
                self._stats["fallback_calls"] += 1
            if res.status == "timeout":
                self._stats["timeouts"] += 1
            elif res.status == "invalid":
                self._stats["invalid"] += 1
            elif not res.ok:
                self._stats["errors"] += 1
            self._stats["latencies_ms"].append(round(res.latency_s * 1000.0, 2))

    def stats_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            lats = list(self._stats["latencies_ms"])
            out = {k: v for k, v in self._stats.items() if k != "latencies_ms"}
        out["p50_ms"] = round(sorted(lats)[len(lats) // 2], 2) if lats else 0.0
        out["count_latencies"] = len(lats)
        return out
