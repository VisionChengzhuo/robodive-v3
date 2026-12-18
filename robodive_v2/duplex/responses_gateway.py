"""Zero-intrusion OpenAI `/v1/responses` Streaming Gateway Adapter for HexaShell & RoboDive v2.

Enables BOTH `sync_baseline` and `robodive_v2` to run seamlessly against OpenAI Responses API
endpoints (e.g., Copilot local proxy `/v1/responses` or Galbot/Yinhe `/v1/responses`) without
modifying any upstream `hexashell/` file:
- Converts HexaShell Chat Completions conversation (`system`/`user`/`assistant`/`tool` + JPEG
  data-URI `image_url` parts) cleanly into Responses API `instructions` + `input` items.
- Converts `tools` to flat Responses API function schemas and passes `reasoning: {"effort": ...}`
  (`high` / `xhigh`), `max_output_tokens`, `stream: true`, `store: false`.
- Parses streaming SSE events (`response.output_text.delta`, `response.output_item.added`,
  `response.function_call_arguments.delta`, `response.function_call_arguments.done`,
  `response.output_item.done`, `response.completed`) AND non-streaming JSON responses.
- Extracts `usage.input_tokens_details.cached_tokens` and `usage.output_tokens_details.reasoning_tokens`
  into HexaShell's canonical `usage` dict (`prompt`/`completion`/`cached`/`reasoning`).
- Preserves upstream `Gateway` retry/backoff/429/5xx/context-too-long (`GatewayError`) semantics.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import httpx

from hexashell.runtime.llm import (
    BILLING_PAUSE,
    BILLING_WAIT,
    OUT_OF_CREDIT,
    RATE_PAUSE,
    RETRY_PAUSE,
    TOO_LONG,
    TRANSIENT,
    TRANSIENT_WAIT,
    Gateway,
    GatewayError,
    Reply,
    _lines,
    _out_of_credit,
    _pause,
    _sse_data,
    _unexplained,
)


def read_responses_usage(usage: Optional[Mapping[str, Any]]) -> Dict[str, int]:
    """Extract canonical `{prompt, completion, cached, cache_creation, reasoning}` from API usage."""
    u = usage or {}
    in_det = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
    out_det = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
    cached = int(
        in_det.get("cached_tokens")
        or u.get("cache_read_input_tokens")
        or in_det.get("cache_read_input_tokens")
        or 0
    )
    cache_creation = int(
        u.get("cache_creation_input_tokens")
        or in_det.get("cache_creation_input_tokens")
        or 0
    )
    raw_prompt = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
    if (u.get("prompt_tokens") is None) and (cached + cache_creation > 0) and raw_prompt < cached:
        raw_prompt = raw_prompt + cached + cache_creation
    out = {
        "prompt": raw_prompt,
        "completion": int(u.get("output_tokens") or u.get("completion_tokens") or 0),
        "cached": cached,
        "reasoning": int(out_det.get("reasoning_tokens") or 0),
    }
    if cache_creation > 0 or ("cache_creation_input_tokens" in u) or ("cache_creation_input_tokens" in in_det):
        out["cache_creation"] = cache_creation
    return out


def chat_tools_to_responses(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert Chat Completions `tools` list into Responses API flat tool definitions."""
    out: List[Dict[str, Any]] = []
    for t in tools:
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            item: Dict[str, Any] = {
                "type": "function",
                "name": str(fn.get("name") or ""),
                "description": str(fn.get("description") or ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            }
            if "strict" in fn:
                item["strict"] = fn["strict"]
            out.append(item)
        else:
            out.append(dict(t))
    return out


def chat_messages_to_responses_input(
    messages: List[Dict[str, Any]],
    *,
    preserved_outputs: Optional[Mapping[int, List[Dict[str, Any]]]] = None,
    system_as_input_role: Optional[str] = None,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Convert HexaShell Chat Completions `messages` into `(instructions, input_items)`."""
    sys_parts: List[str] = []
    items: List[Dict[str, Any]] = []
    assistant_idx = 0

    for msg in messages:
        role = str(msg.get("role") or "")
        content = msg.get("content")

        if role == "system":
            if isinstance(content, str) and content.strip():
                sys_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        sys_parts.append(part["text"])
            continue

        if role == "user":
            if isinstance(content, str):
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": content}],
                    }
                )
            elif isinstance(content, list):
                parts: List[Dict[str, Any]] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype in ("text", "input_text"):
                        parts.append({"type": "input_text", "text": str(part.get("text") or "")})
                    elif ptype == "image_url":
                        img = part.get("image_url")
                        url = img.get("url") if isinstance(img, dict) else str(img or "")
                        if url:
                            img_part: Dict[str, Any] = {"type": "input_image", "image_url": url}
                            if isinstance(img, dict) and img.get("detail"):
                                img_part["detail"] = str(img["detail"])
                            parts.append(img_part)
                    elif ptype == "input_image" and part.get("image_url"):
                        parts.append({"type": "input_image", "image_url": part["image_url"]})
                items.append({"type": "message", "role": "user", "content": parts or [{"type": "input_text", "text": ""}]})
            continue

        if role == "assistant":
            cur_aidx = assistant_idx
            assistant_idx += 1
            if preserved_outputs is not None and cur_aidx in preserved_outputs:
                for raw_item in preserved_outputs[cur_aidx]:
                    if isinstance(raw_item, dict):
                        items.append(dict(raw_item))
                continue
            if isinstance(content, str) and content:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content}],
                    }
                )
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args_val = fn.get("arguments")
                if not isinstance(args_val, str):
                    args_val = json.dumps(args_val or {}, ensure_ascii=False)
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(tc.get("id") or ""),
                        "name": str(fn.get("name") or ""),
                        "arguments": args_val,
                    }
                )
            continue

        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(msg.get("tool_call_id") or ""),
                    "output": str(content if content is not None else "(no output)"),
                }
            )

    instructions = "\n\n".join(sys_parts) if sys_parts else None
    role_in_input = str(system_as_input_role or "").strip().lower()
    if instructions and role_in_input in ("developer", "system"):
        sys_item: Dict[str, Any] = {
            "type": "message",
            "role": role_in_input,
            "content": [{"type": "input_text", "text": instructions}],
        }
        return None, [sys_item, *items]
    return instructions, items


class _ResponsesPieces:
    """Reassembles OpenAI `/v1/responses` SSE stream into HexaShell's canonical answer dict."""

    def __init__(self) -> None:
        self.text: List[str] = []
        self.reasoning: List[str] = []
        self.calls: Dict[int, Dict[str, Any]] = {}
        self._item_to_idx: Dict[str, int] = {}
        self.finish: Optional[str] = None
        self.usage: Dict[str, int] = read_responses_usage(None)
        self.first_s: Optional[float] = None
        self.model: Optional[str] = None
        self.raw_output_items: List[Dict[str, Any]] = []

    def add(self, data: str) -> Optional[Tuple[int, Any, str]]:
        try:
            ev = json.loads(data)
        except ValueError:
            return 0, None, f"unreadable responses SSE event: {data[:300]}"
        if not isinstance(ev, dict):
            return 0, None, f"non-object responses SSE event: {data[:300]}"

        ev_type = str(ev.get("type") or "")
        if ev_type in ("error", "response.failed"):
            err_obj = ev.get("error") or (ev.get("response") or {}).get("error") or ev
            problem = json.dumps(err_obj, ensure_ascii=False)[:500]
            return (403 if _out_of_credit(problem) else 0), ev, problem

        if ev_type == "response.output_text.delta":
            delta = ev.get("delta")
            if isinstance(delta, str):
                self.text.append(delta)
        elif ev_type in ("response.reasoning_summary_text.delta", "response.reasoning.delta"):
            delta = ev.get("delta")
            if isinstance(delta, str):
                self.reasoning.append(delta)
        elif ev_type == "response.output_item.added":
            item = ev.get("item") or {}
            if item.get("type") == "function_call":
                key = str(item.get("id") or item.get("call_id") or len(self.calls))
                idx = self._item_to_idx.setdefault(key, len(self.calls))
                self.calls.setdefault(
                    idx,
                    {
                        "id": str(item.get("call_id") or key),
                        "type": "function",
                        "function": {"name": str(item.get("name") or ""), "arguments": str(item.get("arguments") or "")},
                    },
                )
        elif ev_type == "response.function_call_arguments.delta":
            key = str(ev.get("item_id") or ev.get("call_id") or "0")
            idx = self._item_to_idx.setdefault(key, len(self.calls))
            call = self.calls.setdefault(
                idx,
                {
                    "id": str(ev.get("call_id") or key),
                    "type": "function",
                    "function": {"name": str(ev.get("name") or ""), "arguments": ""},
                },
            )
            delta = ev.get("delta")
            if isinstance(delta, str):
                call["function"]["arguments"] += delta
        elif ev_type == "response.function_call_arguments.done":
            key = str(ev.get("item_id") or ev.get("call_id") or "0")
            idx = self._item_to_idx.setdefault(key, len(self.calls))
            call = self.calls.setdefault(
                idx,
                {
                    "id": str(ev.get("call_id") or key),
                    "type": "function",
                    "function": {"name": str(ev.get("name") or ""), "arguments": ""},
                },
            )
            if isinstance(ev.get("arguments"), str) and not call["function"]["arguments"]:
                call["function"]["arguments"] = ev["arguments"]
            if ev.get("name") and not call["function"]["name"]:
                call["function"]["name"] = str(ev["name"])
        elif ev_type == "response.output_item.done":
            item = ev.get("item") or {}
            if item.get("type") == "function_call":
                key = str(item.get("id") or item.get("call_id") or len(self.calls))
                idx = self._item_to_idx.setdefault(key, len(self.calls))
                call = self.calls.setdefault(
                    idx,
                    {
                        "id": str(item.get("call_id") or key),
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if item.get("call_id"):
                    call["id"] = str(item["call_id"])
                if item.get("name"):
                    call["function"]["name"] = str(item["name"])
                if isinstance(item.get("arguments"), str) and not call["function"]["arguments"]:
                    call["function"]["arguments"] = item["arguments"]
        elif ev_type in ("response.completed", "response.incomplete"):
            resp = ev.get("response") or {}
            if resp.get("model"):
                self.model = str(resp["model"])
            if resp.get("usage"):
                self.usage = read_responses_usage(resp["usage"])
            raw_out = resp.get("output")
            if isinstance(raw_out, list):
                self.raw_output_items = [dict(x) for x in raw_out if isinstance(x, dict)]
            # Fallback: extract any output items if deltas were skipped
            if not self.calls and not self.text:
                self._extract_completed_output(resp.get("output") or [])
            if ev_type == "response.incomplete":
                self.finish = "length"
            else:
                self.finish = "tool_calls" if self.calls else "stop"
        return None

    def _extract_completed_output(self, output_items: Iterable[Mapping[str, Any]]) -> None:
        for item in output_items:
            itype = item.get("type")
            if itype == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        self.text.append(part["text"])
            elif itype == "function_call":
                idx = len(self.calls)
                self.calls[idx] = {
                    "id": str(item.get("call_id") or item.get("id") or f"fc_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(item.get("name") or ""),
                        "arguments": str(item.get("arguments") or ""),
                    },
                }

    def answer(self) -> Tuple[int, Any, Optional[str]]:
        if self.finish is None:
            return 0, None, "the responses stream broke off before response.completed"
        message: Dict[str, Any] = {"role": "assistant", "content": "".join(self.text) or None}
        if self.model:
            message["model"] = self.model
        if self.calls:
            message["tool_calls"] = [self.calls[i] for i in sorted(self.calls)]
        if self.reasoning:
            message["reasoning_content"] = "".join(self.reasoning)
        if self.raw_output_items:
            message["_responses_output"] = list(self.raw_output_items)
        return (
            200,
            {
                "choices": [{"index": 0, "message": message, "finish_reason": self.finish}],
                "usage": {
                    "prompt_tokens": self.usage["prompt"],
                    "completion_tokens": self.usage["completion"],
                    "prompt_tokens_details": {"cached_tokens": self.usage["cached"]},
                    "completion_tokens_details": {"reasoning_tokens": self.usage["reasoning"]},
                },
                "first_s": round(self.first_s or 0.0, 2),
            },
            None,
        )


def parse_whole_responses_json(data: Mapping[str, Any]) -> Tuple[int, Any, Optional[str]]:
    """Convert a non-streaming `/v1/responses` JSON object into HexaShell's canonical answer dict."""
    pieces = _ResponsesPieces()
    pieces.add(json.dumps({"type": "response.completed", "response": data}, ensure_ascii=False))
    return pieces.answer()


_ENCRYPTED_ITEM_ID_RE = re.compile(r"\b(?:cmp|rs)_[A-Za-z0-9_-]+\b")


class ResponsesApiGateway(Gateway):
    """Drop-in HexaShell `Gateway` speaking OpenAI `/v1/responses` (`stream=True` + `tools`)."""

    pieces = _ResponsesPieces

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        reasoning_effort: str | None = "high",
        max_tokens: int | None = 8192,
        request_timeout_s: float = 900.0,
        retries: int = 40,
        stream: bool = True,
        log: Callable[[dict], None] | None = None,
        ca_file: str | None = None,
        prompt_cache_key: str | None = None,
        preserve_reasoning_output: bool = False,
        system_as_input_role: str | None = None,
    ) -> None:
        super().__init__(
            base_url,
            api_key,
            model,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            request_timeout_s=request_timeout_s,
            retries=retries,
            stream=stream,
            log=log,
            ca_file=ca_file,
        )
        base = base_url.rstrip("/")
        self.url = base if base.endswith("/responses") else f"{base}/responses"
        self.prompt_cache_key = str(prompt_cache_key).strip()[:64] if prompt_cache_key else None
        if self.prompt_cache_key:
            self._http.headers["x-litellm-session-id"] = self.prompt_cache_key
        self.preserve_reasoning_output = bool(preserve_reasoning_output)
        clean_sys_role = str(system_as_input_role or "").strip().lower()
        self.system_as_input_role: Optional[str] = clean_sys_role if clean_sys_role in ("developer", "system") else None
        self._preserved_outputs: Dict[int, List[Dict[str, Any]]] = {}
        self._preserved_msg_fingerprints: Dict[int, str] = {}
        self._stripped_reasoning_ids: set[str] = set()
        self._last_assistant_count: int = 0
        self.last_first_s: Optional[float] = None

    @classmethod
    def from_hexashell_gateway(
        cls,
        gw: Gateway,
        *,
        log: Optional[Callable[[dict], None]] = None,
        prompt_cache_key: Optional[str] = None,
        preserve_reasoning_output: bool = False,
        system_as_input_role: Optional[str] = None,
    ) -> "ResponsesApiGateway":
        """Create a `ResponsesApiGateway` reusing the exact auth header & transport config of `gw`."""
        auth = gw._http.headers.get("Authorization", "")
        api_key = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else auth.strip()
        base_url = gw.url
        for suffix in ("/chat/completions", "/responses", "/messages"):
            if base_url.endswith(suffix):
                base_url = base_url[: -len(suffix)]
                break
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=gw.model,
            reasoning_effort=gw.reasoning_effort,
            max_tokens=gw.max_tokens,
            request_timeout_s=gw.request_timeout_s,
            retries=gw.retries,
            stream=gw.stream,
            log=log or gw.log,
            prompt_cache_key=prompt_cache_key,
            preserve_reasoning_output=preserve_reasoning_output,
            system_as_input_role=system_as_input_role,
        )

    def settings(self) -> Dict[str, Any]:
        out = super().settings()
        out["api_protocol"] = "responses"
        if self.prompt_cache_key:
            out["prompt_cache_key"] = self.prompt_cache_key
        if self.preserve_reasoning_output:
            out["preserve_reasoning_output"] = True
        if self.system_as_input_role:
            out["system_as_input_role"] = self.system_as_input_role
        return out

    def strip_corrupted_reasoning_from_error(self, error_text: str) -> int:
        """Strip corrupted `rs_*`/`cmp_*` encrypted reasoning item(s) after a 400 error.

        Returns the number of preserved items removed so the caller can retry cleanly
        without crashing the episode.
        """
        err = str(error_text or "")
        low = err.lower()
        if "encrypted_content" not in low and "invalid_encrypted" not in low and "reasoning" not in low:
            return 0
        bad_ids = set(_ENCRYPTED_ITEM_ID_RE.findall(err))
        removed = 0
        for turn_idx in list(self._preserved_outputs.keys()):
            orig_items = self._preserved_outputs[turn_idx]
            kept: List[Dict[str, Any]] = []
            for it in orig_items:
                it_id = str(it.get("id") or "")
                is_reasoning = it.get("type") == "reasoning" or bool(it.get("encrypted_content"))
                if bad_ids:
                    if it_id and it_id in bad_ids:
                        self._stripped_reasoning_ids.add(it_id)
                        removed += 1
                        continue
                elif is_reasoning:
                    if it_id:
                        self._stripped_reasoning_ids.add(it_id)
                    removed += 1
                    continue
                kept.append(it)
            if kept:
                self._preserved_outputs[turn_idx] = kept
            else:
                self._preserved_outputs.pop(turn_idx, None)
        return removed

    def ask(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
        tool_choice: str = "auto",
    ) -> Reply:
        self.last_first_s = None
        orig_log = self.log

        def _capture_first_s_log(ev: dict) -> None:
            if isinstance(ev, dict):
                fs = ev.get("first_s")
                if isinstance(fs, (int, float)) and fs >= 0:
                    self.last_first_s = float(fs)
            if orig_log is not None:
                orig_log(ev)

        self.log = _capture_first_s_log
        try:
            try:
                reply = super().ask(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
            except GatewayError as exc:
                if self.preserve_reasoning_output and self.strip_corrupted_reasoning_from_error(str(exc)) > 0:
                    reply = super().ask(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
                else:
                    raise
        finally:
            self.log = orig_log
        if self.last_first_s is not None:
            try:
                setattr(reply, "first_s", float(self.last_first_s))
            except Exception:
                pass
        return reply

    @staticmethod
    def _assistant_msg_fingerprint(msg: Mapping[str, Any]) -> str:
        """Deterministic content + tool_call_id fingerprint to detect equal-count history replacement."""
        c = msg.get("content")
        c_str = c if isinstance(c, str) else ("" if c is None else json.dumps(c, ensure_ascii=False, sort_keys=True, default=str))
        tc_ids = []
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, Mapping):
                fn = tc.get("function") or {}
                tc_ids.append((str(tc.get("id") or ""), str(fn.get("name") or ""), str(fn.get("arguments") or "")))
        return json.dumps([c_str, tc_ids], ensure_ascii=False)

    @staticmethod
    def _raw_output_fingerprint(raw_output_items: List[Dict[str, Any]]) -> Optional[str]:
        """Compute canonical assistant fingerprint directly from recorded Responses output items.

        Returns `None` only when `raw_output_items` contains neither `message` nor `function_call`
        items (e.g. synthetic reasoning-only unit fixtures), allowing lazy binding on first `body()`.
        """
        text_parts: List[str] = []
        tc_ids = []
        saw_content_or_call = False
        for it in raw_output_items:
            if not isinstance(it, Mapping):
                continue
            itype = str(it.get("type") or "")
            if itype == "message":
                saw_content_or_call = True
                for part in it.get("content") or []:
                    if isinstance(part, Mapping) and part.get("type") in ("output_text", "text"):
                        t = part.get("text")
                        if isinstance(t, str):
                            text_parts.append(t)
            elif itype == "function_call":
                saw_content_or_call = True
                args_val = it.get("arguments")
                if not isinstance(args_val, str):
                    args_val = json.dumps(args_val or {}, ensure_ascii=False)
                tc_ids.append((str(it.get("call_id") or it.get("id") or ""), str(it.get("name") or ""), args_val))
        if not saw_content_or_call:
            return None
        return json.dumps(["".join(text_parts), tc_ids], ensure_ascii=False)

    def record_assistant_output(
        self,
        assistant_turn_index: int,
        raw_output_items: List[Dict[str, Any]],
        assistant_msg: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Record verbatim `response.output` items and IMMEDIATELY bind expected history fingerprint."""
        if self.preserve_reasoning_output and raw_output_items:
            idx = int(assistant_turn_index)
            cleaned = [
                dict(x)
                for x in raw_output_items
                if isinstance(x, dict) and str(x.get("id") or "") not in self._stripped_reasoning_ids
            ]
            self._preserved_outputs[idx] = cleaned
            # Wave-11 Codex #5 P0-5: bind expected fingerprint AT RECORD TIME (not lazily on first body())
            # so equal-count history replacement BEFORE the first body() call NEVER replays stale outputs!
            if assistant_msg is not None:
                self._preserved_msg_fingerprints[idx] = self._assistant_msg_fingerprint(assistant_msg)
            else:
                fp_raw = self._raw_output_fingerprint(cleaned)
                if fp_raw is not None:
                    self._preserved_msg_fingerprints[idx] = fp_raw
                else:
                    self._preserved_msg_fingerprints.pop(idx, None)

    def body(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
    ) -> Dict[str, Any]:
        # Wave-9/Wave-10 Codex #4 P0-5 compaction & equal-count history replacement guard:
        # 1) If assistant turn count shrank (compaction), clear all preserved outputs.
        # 2) Even if assistant turn count stayed equal, verify each slot's content+tool_call fingerprint
        #    AND function_call call_id consistency so replaced history NEVER replays stale outputs!
        assistant_msgs = [m for m in messages if isinstance(m, Mapping) and m.get("role") == "assistant"]
        cur_a_count = len(assistant_msgs)
        if cur_a_count < self._last_assistant_count:
            self._preserved_outputs.clear()
            self._preserved_msg_fingerprints.clear()
        elif self._preserved_outputs:
            for k in [k for k in self._preserved_outputs if k >= cur_a_count]:
                self._preserved_outputs.pop(k, None)
                self._preserved_msg_fingerprints.pop(k, None)
            for idx, amsg in enumerate(assistant_msgs):
                if idx not in self._preserved_outputs:
                    continue
                fp = self._assistant_msg_fingerprint(amsg)
                raw_items = self._preserved_outputs[idx]
                raw_fc_ids = [
                    str(it.get("call_id") or "")
                    for it in raw_items
                    if isinstance(it, Mapping) and it.get("type") == "function_call" and it.get("call_id")
                ]
                msg_tc_ids = [
                    str(tc.get("id") or "")
                    for tc in (amsg.get("tool_calls") or [])
                    if isinstance(tc, Mapping) and tc.get("id")
                ]
                if raw_fc_ids and raw_fc_ids != msg_tc_ids:
                    self._preserved_outputs.pop(idx, None)
                    self._preserved_msg_fingerprints.pop(idx, None)
                    continue
                prev_fp = self._preserved_msg_fingerprints.get(idx)
                if prev_fp is None:
                    self._preserved_msg_fingerprints[idx] = fp
                elif prev_fp != fp:
                    self._preserved_outputs.pop(idx, None)
                    self._preserved_msg_fingerprints.pop(idx, None)
        self._last_assistant_count = cur_a_count
        instructions, input_items = chat_messages_to_responses_input(
            messages,
            preserved_outputs=(self._preserved_outputs if self.preserve_reasoning_output else None),
            system_as_input_role=self.system_as_input_role,
        )
        body: Dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "store": False,
        }
        if self.preserve_reasoning_output:
            body["include"] = ["reasoning.encrypted_content"]
        if self.prompt_cache_key:
            body["prompt_cache_key"] = self.prompt_cache_key
        if instructions:
            body["instructions"] = instructions
        if tools:
            body["tools"] = chat_tools_to_responses(tools)
            body["tool_choice"] = tool_choice
        if self.max_tokens:
            body["max_output_tokens"] = self.max_tokens
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.stream:
            body["stream"] = True
        return body

    def _post(self, payload: bytes, timeout_s: float) -> Tuple[int, Any, Optional[str]]:
        if self.stream:
            return self._post_stream(payload, timeout_s)
        try:
            response = self._http.post(self.url, content=payload, timeout=timeout_s)
        except httpx.HTTPError as exc:
            return 0, None, f"{type(exc).__name__}: {exc}"
        try:
            data = response.json()
        except ValueError:
            data = None
        if response.status_code != 200:
            text = json.dumps(data)[:500] if data is not None else response.text[:500]
            return response.status_code, data, text
        if not isinstance(data, dict):
            return 0, None, f"unreadable responses answer: {response.text[:300]}"
        return parse_whole_responses_json(data)
