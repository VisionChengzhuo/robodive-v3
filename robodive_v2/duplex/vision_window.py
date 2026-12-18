"""KV-Cache-Safe `HysteresisVisionWindow` for RoboDive v2 Wave 12 (`#9 §3`, `#14/#15`).

Empirical Phase-0 probe (`#14`) proved that mutating already-sent historical images in place
from `detail="auto"` -> `detail="low"` drops prompt KV cache hit rate (`83.4% -> 67.9%`) and
adds `+1.20s` to `+3.42s` latency per turn.

Therefore `HysteresisVisionWindow` enforces four strict invariants:
1. **Turn-0 Immutable Anchor**: The leading `head_messages` (system prompt + Turn-0 task card
   with its pinned start pictures) are NEVER trimmed or mutated across epochs.
2. **Zero In-Place `detail` Mutation**: Already-sent historical `image_url` parts are NEVER
   rewritten from `high`/`auto` to `low`. Any detected mutation raises `ComplianceError`.
3. **Append-Only Within Epoch**: While live image count `<= images_max` and live image bytes
   `<= bytes_max`, the message prefix is 100% byte-identical (exact SHA-256 prefix hash match)
   so server-side prompt KV cache stays hot (`>80%` cached tokens).
4. **Chunked Epoch-Boundary Compaction with Baseline Parity**: Defaults to symmetric
   `images_max=90, images_low=60, bytes_max=10_000_000` (matching baseline `deploy.yml`).
   Only when crossing the high-water mark does it perform a single batched trim down to
   `images_low` / `0.70 * bytes_max`, replacing dropped intermediate images with deterministic
   placeholders while keeping 100% of code, stdout, and exceptions intact.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .contracts import ComplianceError

_OMITTED_PLACEHOLDER = "[earlier observation image omitted; call look() for a current view]"


def _canonical_message_for_hash(msg: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in sorted(msg.keys()):
        if str(k).startswith("_"):
            continue
        v = msg[k]
        if k == "content" and isinstance(v, list):
            parts = []
            for p in v:
                if isinstance(p, Mapping):
                    parts.append({pk: p[pk] for pk in sorted(p.keys()) if not str(pk).startswith("_")})
                else:
                    parts.append(p)
            out[k] = parts
        else:
            out[k] = v
    return out


def compute_prefix_hash(messages: Sequence[Mapping[str, Any]], *, upto_len: Optional[int] = None) -> str:
    """Compute a deterministic SHA-256 hash over the wire-visible prefix of `messages`."""
    n = len(messages) if upto_len is None else max(0, min(len(messages), int(upto_len)))
    canon = [_canonical_message_for_hash(messages[i]) for i in range(n)]
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _extract_image_details(messages: Sequence[Mapping[str, Any]], *, upto_len: int) -> Dict[Tuple[int, int], Tuple[str, Optional[str]]]:
    """Map `(msg_idx, part_idx) -> (url_digest, detail)` for every `image_url` part."""
    out: Dict[Tuple[int, int], Tuple[str, Optional[str]]] = {}
    for mi in range(min(len(messages), upto_len)):
        content = messages[mi].get("content")
        if not isinstance(content, list):
            continue
        for pi, part in enumerate(content):
            if not isinstance(part, Mapping) or part.get("type") != "image_url":
                continue
            iu = part.get("image_url")
            if not isinstance(iu, Mapping):
                continue
            url = str(iu.get("url") or "")
            udig = hashlib.sha256(url.encode("utf-8", "replace")).hexdigest()[:16]
            det = iu.get("detail")
            out[(mi, pi)] = (udig, str(det).strip().lower() if det is not None else None)
    return out


def detect_inplace_detail_mutation(
    prev_messages: Sequence[Mapping[str, Any]],
    next_messages: Sequence[Mapping[str, Any]],
) -> Optional[str]:
    """Return a violation description if any previously sent image had its `detail` mutated in place."""
    shared = min(len(prev_messages), len(next_messages))
    prev_map = _extract_image_details(prev_messages, upto_len=shared)
    next_map = _extract_image_details(next_messages, upto_len=shared)
    for key, (prev_url_dig, prev_det) in prev_map.items():
        if key not in next_map:
            continue
        next_url_dig, next_det = next_map[key]
        if prev_url_dig == next_url_dig and prev_det != next_det:
            return (
                f"In-place image detail mutation at msg[{key[0]}].part[{key[1]}]: "
                f"{prev_det!r} -> {next_det!r} (prohibited per #9 §3 / #14 KV-cache ban)"
            )
    return None


def _count_live_images(messages: Sequence[Mapping[str, Any]]) -> Tuple[int, int]:
    """Return `(image_count, approx_wire_bytes)` across all `image_url` parts in `messages`."""
    count = 0
    total_bytes = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "image_url":
                iu = part.get("image_url")
                url = str(iu.get("url") or "") if isinstance(iu, Mapping) else ""
                count += 1
                total_bytes += len(url)
    return count, total_bytes


@dataclass(frozen=True)
class VisionWindowStepResult:
    """Outcome of one append-only check or epoch-boundary compaction step."""

    trimmed: bool
    dropped_count: int
    epoch_id: int
    live_images: int
    live_bytes: int
    prefix_hash_before: str
    prefix_hash_after: str
    prefix_preserved: bool


class HysteresisVisionWindow:
    """Append-only, Turn-0-pinned, epoch-batched vision window preserving prompt KV cache."""

    def __init__(
        self,
        *,
        images_max: int = 90,
        images_low: int = 60,
        bytes_max: int = 10_000_000,
        head_messages: int = 2,
        symmetric_parity: bool = True,
        baseline_images_max: int = 90,
        baseline_images_low: int = 60,
    ) -> None:
        self.images_max = max(1, int(images_max))
        self.images_low = max(1, min(int(images_low), self.images_max))
        self.bytes_max = max(100_000, int(bytes_max))
        self.head_messages = max(1, int(head_messages))
        self.symmetric_parity = bool(symmetric_parity)
        if self.symmetric_parity and (
            self.images_max != int(baseline_images_max) or self.images_low != int(baseline_images_low)
        ):
            raise ComplianceError(
                f"Symmetric vision window parity violation: "
                f"({self.images_max}, {self.images_low}) != baseline ({baseline_images_max}, {baseline_images_low})"
            )

        self.epoch_id: int = 0
        self.epoch_trims: int = 0
        self.images_trimmed_total: int = 0
        self.prefix_stable_turns: int = 0
        self.inplace_mutations_blocked: int = 0
        self._last_prefix_len: int = 0
        self._last_prefix_hash: Optional[str] = None
        self._last_image_details: Dict[Tuple[int, int], Tuple[str, Optional[str]]] = {}

    def reset_episode(self) -> None:
        self.epoch_id = 0
        self.epoch_trims = 0
        self.images_trimmed_total = 0
        self.prefix_stable_turns = 0
        self.inplace_mutations_blocked = 0
        self._last_prefix_len = 0
        self._last_prefix_hash = None
        self._last_image_details.clear()

    def assert_no_inplace_detail_mutation(self, messages: Sequence[Mapping[str, Any]]) -> None:
        """Fail-closed check that no previously observed image had its `detail` mutated in place."""
        if not self._last_image_details:
            return
        cur_map = _extract_image_details(messages, upto_len=min(len(messages), self._last_prefix_len))
        for key, (prev_udig, prev_det) in self._last_image_details.items():
            if key not in cur_map:
                continue
            cur_udig, cur_det = cur_map[key]
            if prev_udig == cur_udig and prev_det != cur_det:
                self.inplace_mutations_blocked += 1
                raise ComplianceError(
                    f"In-place image detail mutation blocked at msg[{key[0]}].part[{key[1]}]: "
                    f"{prev_det!r} -> {cur_det!r}"
                )

    def apply_to_messages(
        self,
        messages: List[Dict[str, Any]],
        *,
        head_messages: Optional[int] = None,
    ) -> VisionWindowStepResult:
        """Enforce append-only prefix stability within epoch; trim in one batch at high-water mark."""
        self.assert_no_inplace_detail_mutation(messages)
        head = max(1, int(head_messages if head_messages is not None else self.head_messages))

        prev_len = min(self._last_prefix_len, len(messages))
        hash_before = compute_prefix_hash(messages, upto_len=prev_len if prev_len > 0 else len(messages))
        live_imgs, live_bytes = _count_live_images(messages)

        if live_imgs <= self.images_max and live_bytes <= self.bytes_max:
            prefix_preserved = (
                self._last_prefix_hash is None
                or (len(messages) >= self._last_prefix_len and hash_before == self._last_prefix_hash)
            )
            if prefix_preserved and self._last_prefix_hash is not None:
                self.prefix_stable_turns += 1
            self._last_prefix_len = len(messages)
            self._last_prefix_hash = compute_prefix_hash(messages)
            self._last_image_details = _extract_image_details(messages, upto_len=len(messages))
            return VisionWindowStepResult(
                trimmed=False,
                dropped_count=0,
                epoch_id=self.epoch_id,
                live_images=live_imgs,
                live_bytes=live_bytes,
                prefix_hash_before=hash_before,
                prefix_hash_after=self._last_prefix_hash,
                prefix_preserved=prefix_preserved,
            )

        # Epoch-boundary batched compaction: pin `messages[:head]` (Turn-0 anchor!) and keep latest `images_low`
        low_bytes = int(0.70 * self.bytes_max)
        # Collect unpinned image slots in chronological order (strictly after `head`)
        unpinned_slots: List[Tuple[int, int, int]] = []
        for mi in range(head, len(messages)):
            content = messages[mi].get("content")
            if not isinstance(content, list):
                continue
            for pi, part in enumerate(content):
                if isinstance(part, Mapping) and part.get("type") == "image_url":
                    if part.get("_pinned"):
                        continue
                    iu = part.get("image_url")
                    sz = len(str(iu.get("url") or "")) if isinstance(iu, Mapping) else 0
                    unpinned_slots.append((mi, pi, sz))

        to_drop: set[Tuple[int, int]] = set()
        cur_imgs = live_imgs
        cur_bytes = live_bytes
        for mi, pi, sz in unpinned_slots:
            if cur_imgs <= self.images_low and cur_bytes <= low_bytes:
                break
            to_drop.add((mi, pi))
            cur_imgs -= 1
            cur_bytes -= sz

        dropped_n = len(to_drop)
        if dropped_n > 0:
            for mi in range(head, len(messages)):
                content = messages[mi].get("content")
                if not isinstance(content, list):
                    continue
                if any((mi, pi) in to_drop for pi in range(len(content))):
                    new_parts: List[Dict[str, Any]] = []
                    for pi, part in enumerate(content):
                        if (mi, pi) in to_drop:
                            pic_no = part.get("_picture")
                            txt = (
                                f"[picture {pic_no} removed at epoch boundary; call look() for a current one]"
                                if pic_no is not None
                                else _OMITTED_PLACEHOLDER
                            )
                            new_parts.append({"type": "text", "text": txt})
                        else:
                            new_parts.append(part)
                    messages[mi]["content"] = new_parts
            self.epoch_id += 1
            self.epoch_trims += 1
            self.images_trimmed_total += dropped_n

        new_imgs, new_bytes = _count_live_images(messages)
        hash_after = compute_prefix_hash(messages)
        self._last_prefix_len = len(messages)
        self._last_prefix_hash = hash_after
        self._last_image_details = _extract_image_details(messages, upto_len=len(messages))
        return VisionWindowStepResult(
            trimmed=(dropped_n > 0),
            dropped_count=dropped_n,
            epoch_id=self.epoch_id,
            live_images=new_imgs,
            live_bytes=new_bytes,
            prefix_hash_before=hash_before,
            prefix_hash_after=hash_after,
            prefix_preserved=(dropped_n == 0),
        )

    def apply_to_conversation(self, conv: Any) -> VisionWindowStepResult:
        """Apply epoch-boundary hysteresis compaction cleanly to a HexaShell `Conversation`."""
        head = int(getattr(conv, "head", self.head_messages) or self.head_messages)
        msgs = getattr(conv, "messages", None)
        if not isinstance(msgs, list):
            raise TypeError("Conversation must expose a mutable `messages` list")
        self.assert_no_inplace_detail_mutation(msgs)
        # Keep HexaShell Conversation's native limits synchronized (strictly preserving parity)
        conv.images_max = self.images_max
        conv.images_low = self.images_low
        conv.bytes_max = self.bytes_max
        prev_len = min(self._last_prefix_len, len(msgs))
        hash_before = compute_prefix_hash(msgs, upto_len=prev_len if prev_len > 0 else len(msgs))
        dropped = conv.trim() if hasattr(conv, "trim") else []
        dropped_n = len(dropped) if dropped else 0
        if dropped_n > 0:
            self.epoch_id += 1
            self.epoch_trims += 1
            self.images_trimmed_total += dropped_n
            prefix_preserved = False
        else:
            prefix_preserved = (
                self._last_prefix_hash is None
                or (len(msgs) >= self._last_prefix_len and hash_before == self._last_prefix_hash)
            )
            if prefix_preserved and self._last_prefix_hash is not None:
                self.prefix_stable_turns += 1
        live_imgs, live_bytes = (
            conv.live_counts() if hasattr(conv, "live_counts") else _count_live_images(msgs)
        )
        hash_after = compute_prefix_hash(msgs)
        self._last_prefix_len = len(msgs)
        self._last_prefix_hash = hash_after
        self._last_image_details = _extract_image_details(msgs, upto_len=len(msgs))
        return VisionWindowStepResult(
            trimmed=(dropped_n > 0),
            dropped_count=dropped_n,
            epoch_id=self.epoch_id,
            live_images=int(live_imgs),
            live_bytes=int(live_bytes),
            prefix_hash_before=hash_before,
            prefix_hash_after=hash_after,
            prefix_preserved=prefix_preserved,
        )

    def telemetry_dict(self) -> Dict[str, Any]:
        return {
            "images_max": self.images_max,
            "images_low": self.images_low,
            "bytes_max": self.bytes_max,
            "symmetric_parity": self.symmetric_parity,
            "epoch_id": self.epoch_id,
            "epoch_trims": self.epoch_trims,
            "images_trimmed_total": self.images_trimmed_total,
            "prefix_stable_turns": self.prefix_stable_turns,
            "inplace_mutations_blocked": self.inplace_mutations_blocked,
        }
