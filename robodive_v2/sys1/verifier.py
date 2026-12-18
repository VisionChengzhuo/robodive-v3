"""Async System-1 Verifier implementing JEV + Doppio Asymmetric Authority.

Implements the 4 core System-1 mechanisms (all modular & toggleable via `Sys1Config`):
1. Intermediate subgoal confirmation (`silent_finish`) within strict budget (~1.4s text, ~2.5s image)
   to skip an unnecessary System-2 round-trip (end-of-episode relies on official auto-termination).
2. Pre-action batch target corroboration on a single timestamped frame (`full_frame` + `target_detail`
   zoomed composite, with original image coordinates as canonical reference).
3. Strict asymmetric authority (ZERO hard veto): on timeout, invalid response, abstention
   (e.g. occlusion), or disagreement with System-2, NEVER aborts motion; only triggers a
   constrained recheck over the original candidate set at low reasoning effort (zero new params).
4. Same-timestamp evidence tracking & object-agnostic zero-progress deadlock hard interception.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import math
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .client import (
    RawTransportResult,
    Sys1TransportClient,
    TransportFn,
    build_jev_batch_corroboration_payload,
    build_jev_subgoal_payload,
)
from .config import Sys1Config
from .crops import build_target_detail_composite, encode_rgb_jpeg_safe
from .frame_tracker import SameTimestampFrameTracker
from .stall_guard import ObjectAgnosticStallGuard
from .types import (
    BatchCorroborateRequest,
    FrameEnvelope,
    JevVerdict,
    StallVerdict,
    SubgoalVerifyRequest,
)


def _noul_of(answers: Mapping[str, Any], key: str, default: float) -> float:
    node = answers.get(key)
    if not isinstance(node, Mapping):
        return float(default)
    for k in ("noul", "probability", "value"):
        v = node.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return max(0.0, min(1.0, float(v)))
    return float(default)


def _choice_of(answers: Mapping[str, Any], key: str) -> Tuple[str, float]:
    node = answers.get(key)
    if not isinstance(node, Mapping):
        return "", 0.0
    ch = str(node.get("choice") or node.get("value") or "").strip().upper()
    probs = node.get("probabilities")
    if isinstance(probs, Mapping):
        for pk, pv in probs.items():
            if str(pk).strip().upper() == ch and isinstance(pv, (int, float)) and not isinstance(pv, bool):
                return ch, max(0.0, min(1.0, float(pv)))
    c = node.get("confidence")
    if isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(float(c)):
        return ch, max(0.0, min(1.0, float(c)))
    return ch, 0.0


class AsyncSys1Verifier:
    """Non-blocking JEV / Doppio System-1 verifier with strict asymmetric authority."""

    def __init__(
        self,
        config: Optional[Sys1Config] = None,
        *,
        transport_fn: Optional[TransportFn] = None,
    ) -> None:
        self.config = config or Sys1Config()
        self.client = Sys1TransportClient(self.config, transport_fn=transport_fn)
        self.frames = SameTimestampFrameTracker()
        self.stall_guard = ObjectAgnosticStallGuard(
            max_streak=self.config.stall_max_streak,
            visual_l1_eps=self.config.stall_visual_l1_eps,
            tcp_delta_eps_m=self.config.stall_tcp_delta_eps_m,
            gripper_delta_eps=self.config.stall_gripper_delta_eps,
        )
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(self.config.max_concurrency)), thread_name_prefix="sys1-jev")
        self._lock = threading.Lock()
        self._telemetry: Dict[str, int] = {
            "subgoal_requests": 0,
            "silent_finish_count": 0,
            "batch_corroborate_requests": 0,
            "constrained_recheck_count": 0,
            "abstained_count": 0,
            "stale_discarded_count": 0,
            "stall_intercept_count": 0,
        }

    def reset_episode(self) -> None:
        self.frames.reset()
        self.stall_guard.reset()

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def advance_generation(self, generation: int, *, turn_id: int = 0, cell_id: str = "") -> None:
        self.frames.advance_generation(generation, turn_id=turn_id, cell_id=cell_id)

    def observe_frame(
        self,
        envelope: FrameEnvelope,
        *,
        role: str = "obs",
        subgoal_signature: str = "",
    ) -> StallVerdict:
        """Ingest a timestamped pure-RGB frame and evaluate object-agnostic stall guard."""
        self.frames.ingest(envelope, role=role)
        if not self.config.enable_stall_guard or role not in ("post_action", "obs"):
            return StallVerdict(stalled=False, streak=0, reason="stall_guard_disabled", frame_id=envelope.frame_id, mono_ts=envelope.mono_ts)
        sv = self.stall_guard.observe(envelope, subgoal_signature=subgoal_signature)
        if sv.stalled:
            with self._lock:
                self._telemetry["stall_intercept_count"] += 1
        return sv

    # ------------------------------------------------------------------
    # Pillar 1: Intermediate Subgoal Verification (`silent_finish`)
    # ------------------------------------------------------------------
    def verify_subgoal_async(self, req: SubgoalVerifyRequest) -> Future[JevVerdict]:
        """Submit non-blocking intermediate subgoal verification within strict latency budget."""
        return self._pool.submit(self.verify_subgoal_sync, req)

    def verify_subgoal_sync(self, req: SubgoalVerifyRequest) -> JevVerdict:
        t0 = time.monotonic()
        with self._lock:
            self._telemetry["subgoal_requests"] += 1

        if self.config.normalized_backend() == "disabled" or not self.config.enable_silent_finish:
            return JevVerdict(
                req_id=req.req_id,
                status="abstained",
                directive="continue",
                confidence=0.0,
                generation=req.generation,
                frame_id=req.frame_id,
                latency_s=time.monotonic() - t0,
                silent_finish=False,
                reason="silent_finish_disabled",
            )

        req_cell_id = (
            (req.after_frame.cell_id if req.after_frame is not None and req.after_frame.cell_id else "")
            or (req.before_frame.cell_id if req.before_frame is not None and req.before_frame.cell_id else "")
            or None
        )
        if self.frames.is_stale(generation=req.generation, frame_id=req.frame_id, turn_id=req.turn_id, cell_id=req_cell_id):
            with self._lock:
                self._telemetry["stale_discarded_count"] += 1
            return JevVerdict(
                req_id=req.req_id,
                status="abstained",
                directive="continue",
                confidence=0.0,
                generation=req.generation,
                frame_id=req.frame_id,
                latency_s=time.monotonic() - t0,
                silent_finish=False,
                stale_discarded=True,
                reason="stale_request_before_dispatch",
            )

        images: List[Tuple[str, bytes]] = []
        before_env = req.before_frame
        after_env = req.after_frame
        if before_env is not None and not before_env.is_heartbeat:
            for cam in ("head", "agentview", "third_person"):
                if cam in before_env.rgb_by_cam:
                    jpg = encode_rgb_jpeg_safe(before_env.rgb_by_cam[cam])
                    if jpg:
                        images.append(("before_tp", jpg))
                    break
        if after_env is not None and not after_env.is_heartbeat:
            for cam in ("head", "agentview", "third_person"):
                if cam in after_env.rgb_by_cam:
                    jpg = encode_rgb_jpeg_safe(after_env.rgb_by_cam[cam])
                    if jpg:
                        images.append(("after_tp", jpg))
                    break
            for cam in ("wrist", "left_wrist", "right_wrist"):
                if cam in after_env.rgb_by_cam:
                    jpg = encode_rgb_jpeg_safe(after_env.rgb_by_cam[cam])
                    if jpg:
                        images.append((cam, jpg))
        if req.target_detail_crop:
            images.append(("target_detail", encode_rgb_jpeg_safe(req.target_detail_crop)))

        default_budget = self.config.image_budget_s if images else self.config.text_budget_s
        budget_s = min(default_budget, float(req.budget_s)) if req.budget_s is not None else default_budget

        payload = build_jev_subgoal_payload(
            model=self.config.jev_model,
            subgoal=req.subgoal,
            kind=req.kind,
            task_instruction=req.task_instruction,
            metrics=req.metrics,
            images=images,
        )
        res = self.client.call_jev(
            payload,
            budget_s=budget_s,
            fallback_prompt=f"Subgoal: {req.subgoal}. Task: {req.task_instruction}. Metrics: {dict(req.metrics)}",
            fallback_images=images,
        )

        # Post-call staleness check: discard late responses from interrupted turns/generations!
        if self.frames.is_stale(generation=req.generation, frame_id=req.frame_id, turn_id=req.turn_id, cell_id=req_cell_id):
            with self._lock:
                self._telemetry["stale_discarded_count"] += 1
            return JevVerdict(
                req_id=req.req_id,
                status="abstained",
                directive="continue",
                confidence=0.0,
                generation=req.generation,
                frame_id=req.frame_id,
                latency_s=time.monotonic() - t0,
                silent_finish=False,
                backend_used=res.backend,
                stale_discarded=True,
                reason="stale_response_discarded",
            )

        return self._apply_asymmetric_authority_subgoal(req, res, elapsed_s=time.monotonic() - t0)

    def _apply_asymmetric_authority_subgoal(
        self,
        req: SubgoalVerifyRequest,
        res: RawTransportResult,
        *,
        elapsed_s: float,
    ) -> JevVerdict:
        """Enforce Doppio asymmetric authority: NEVER hard-veto; high-conf PASS -> silent_finish."""
        if res.status == "timeout":
            return self._non_veto_fallback(req.req_id, "timeout", req.generation, req.frame_id, elapsed_s, req.candidates, res.backend, res.reason)
        if not res.ok:
            st = "invalid" if res.status == "invalid" else "abstained"
            return self._non_veto_fallback(req.req_id, st, req.generation, req.frame_id, elapsed_s, req.candidates, res.backend, res.reason)

        ans = res.parsed_answers
        p_occ = _noul_of(ans, "is_occluded", 0.0)
        p_ok = _noul_of(ans, "subgoal_achieved", 0.5)
        p_chg = _noul_of(ans, "state_changed", 0.5)
        ch, ch_conf = _choice_of(ans, "verdict")
        raw_sig = {"p_occluded": p_occ, "p_subgoal_achieved": p_ok, "p_state_changed": p_chg, "choice": ch, "choice_conf": ch_conf}

        # Occlusion shield -> always ABSTAINED (never hard-veto!)
        if p_occ >= self.config.occlusion_abstain_threshold or ch == "AMBIGUOUS":
            return self._non_veto_fallback(
                req.req_id, "abstained", req.generation, req.frame_id, elapsed_s, req.candidates, res.backend, f"occluded_or_ambiguous(occ={p_occ:.2f})", raw_sig
            )

        # High-confidence PASS -> `silent_finish=True` (skip System-2 round-trip!)
        # Physical release guard: a `placement_verify` subgoal cannot silently finish while `holding_now` is True.
        holding_blocks_release = bool(req.kind == "placement_verify" and bool(req.metrics.get("holding_now", False)))
        pass_conf = min(p_ok, ch_conf if ch == "PASS" and ch_conf > 0 else p_ok, 1.0 - p_occ)
        if not holding_blocks_release and ch in ("PASS", "") and pass_conf >= self.config.silent_finish_min_conf and p_chg >= 0.35:
            with self._lock:
                self._telemetry["silent_finish_count"] += 1
            return JevVerdict(
                req_id=req.req_id,
                status="pass",
                directive="silent_finish",
                confidence=round(pass_conf, 4),
                generation=req.generation,
                frame_id=req.frame_id,
                latency_s=round(elapsed_s, 4),
                silent_finish=True,
                reason=f"jev_silent_finish(ok={p_ok:.2f},chg={p_chg:.2f},occ={p_occ:.2f})",
                backend_used=res.backend,
                raw_signals=raw_sig,
            )

        # Divergence with System-2 -> NEVER hard-veto; constrained recheck over existing candidates only!
        if ch == "FAIL" or p_ok <= 0.30:
            return self._non_veto_fallback(
                req.req_id,
                "diverge",
                req.generation,
                req.frame_id,
                elapsed_s,
                req.candidates,
                res.backend,
                f"jev_diverge(ok={p_ok:.2f},ch={ch})",
                raw_sig,
            )

        return self._non_veto_fallback(
            req.req_id, "abstained", req.generation, req.frame_id, elapsed_s, req.candidates, res.backend, f"low_confidence(ok={p_ok:.2f})", raw_sig
        )

    # ------------------------------------------------------------------
    # Pillar 2: Same-Frame Pre-Action Batch Target Corroboration
    # ------------------------------------------------------------------
    def corroborate_plan_batch_async(self, req: BatchCorroborateRequest) -> Future[JevVerdict]:
        return self._pool.submit(self.corroborate_plan_batch_sync, req)

    def corroborate_plan_batch_sync(self, req: BatchCorroborateRequest) -> JevVerdict:
        """Corroborate all targets of a System-2 plan in ONE JEV call on the same frame."""
        t0 = time.monotonic()
        with self._lock:
            self._telemetry["batch_corroborate_requests"] += 1

        if self.config.normalized_backend() == "disabled" or not self.config.enable_pre_action_corroboration:
            return JevVerdict(
                req_id=req.req_id,
                status="abstained",
                directive="continue",
                confidence=0.0,
                generation=req.generation,
                frame_id=req.frame.frame_id,
                latency_s=time.monotonic() - t0,
                reason="pre_action_corroboration_disabled",
            )

        if req.frame.is_heartbeat or not req.targets:
            return JevVerdict(
                req_id=req.req_id,
                status="abstained",
                directive="continue",
                confidence=0.0,
                generation=req.generation,
                frame_id=req.frame.frame_id,
                latency_s=time.monotonic() - t0,
                reason="heartbeat_or_empty_targets",
            )

        batch_cell_id = req.frame.cell_id or None
        if self.frames.is_stale(generation=req.generation, frame_id=req.frame.frame_id, turn_id=req.turn_id, cell_id=batch_cell_id):
            with self._lock:
                self._telemetry["stale_discarded_count"] += 1
            return JevVerdict(
                req_id=req.req_id,
                status="abstained",
                directive="continue",
                confidence=0.0,
                generation=req.generation,
                frame_id=req.frame.frame_id,
                latency_s=time.monotonic() - t0,
                stale_discarded=True,
                reason="stale_batch_request",
            )

        # Build same-frame full + target_detail zoom composite anchored to original image coords
        primary_cam = req.targets[0].cam
        rgb = req.frame.rgb_by_cam.get(primary_cam)
        if rgb is None and req.frame.rgb_by_cam:
            primary_cam, rgb = next(iter(req.frame.rgb_by_cam.items()))
        uv_pairs = [(t.target_id, t.pixel_uv) for t in req.targets if t.cam == primary_cam] or [
            (t.target_id, t.pixel_uv) for t in req.targets
        ]
        comp = build_target_detail_composite(rgb, uv_pairs)
        if comp is None:
            return self._non_veto_fallback(
                req.req_id, "invalid", req.generation, req.frame.frame_id, time.monotonic() - t0, req.candidates, "", "composite_build_failed"
            )

        target_dicts = [
            {
                "target_id": t.target_id,
                "label": t.label,
                "cam": t.cam,
                "orig_uv": [round(float(t.pixel_uv[0]), 1), round(float(t.pixel_uv[1]), 1)],
                "coord_frame": "original_image",
                "action_summary": t.action_summary,
            }
            for t in req.targets
        ]
        payload = build_jev_batch_corroboration_payload(
            model=self.config.jev_model,
            task_instruction=req.task_instruction,
            targets=target_dicts,
            full_jpeg=comp.full_jpeg,
            target_detail_jpeg=comp.target_detail_jpeg,
        )
        budget_s = min(self.config.image_budget_s, float(req.budget_s)) if req.budget_s is not None else self.config.image_budget_s
        res = self.client.call_jev(
            payload,
            budget_s=budget_s,
            fallback_prompt=f"Verify planned targets on full_frame + target_detail (original image coords): {target_dicts}",
            fallback_images=[("full_frame", comp.full_jpeg), ("target_detail", comp.target_detail_jpeg)],
        )

        if self.frames.is_stale(generation=req.generation, frame_id=req.frame.frame_id, turn_id=req.turn_id, cell_id=batch_cell_id):
            with self._lock:
                self._telemetry["stale_discarded_count"] += 1
            return JevVerdict(
                req_id=req.req_id,
                status="abstained",
                directive="continue",
                confidence=0.0,
                generation=req.generation,
                frame_id=req.frame.frame_id,
                latency_s=time.monotonic() - t0,
                backend_used=res.backend,
                stale_discarded=True,
                reason="stale_batch_response_discarded",
            )

        elapsed_s = time.monotonic() - t0
        if res.status == "timeout":
            return self._non_veto_fallback(req.req_id, "timeout", req.generation, req.frame.frame_id, elapsed_s, req.candidates, res.backend, res.reason)
        if not res.ok:
            st = "invalid" if res.status == "invalid" else "abstained"
            return self._non_veto_fallback(req.req_id, st, req.generation, req.frame.frame_id, elapsed_s, req.candidates, res.backend, res.reason)

        ans = res.parsed_answers
        p_occ = _noul_of(ans, "is_occluded", 0.0)
        p_batch = _noul_of(ans, "batch_corroborated", 0.5)
        per_t: Dict[str, Dict[str, Any]] = {}
        min_t_prob = 1.0
        for t in req.targets:
            qk = f"target_ok_{t.target_id}"
            pt = _noul_of(ans, qk, p_batch)
            min_t_prob = min(min_t_prob, pt)
            per_t[t.target_id] = {
                "p_ok": round(pt, 4),
                "orig_uv": [round(float(t.pixel_uv[0]), 1), round(float(t.pixel_uv[1]), 1)],
                "coord_frame": "original_image",
            }
        raw_sig = {"p_occluded": p_occ, "p_batch_corroborated": p_batch, "min_target_prob": min_t_prob, "coord_frame": "original_image"}

        if p_occ >= self.config.occlusion_abstain_threshold:
            return self._non_veto_fallback(
                req.req_id, "abstained", req.generation, req.frame.frame_id, elapsed_s, req.candidates, res.backend, f"batch_occluded({p_occ:.2f})", raw_sig, per_t
            )

        conf = min(p_batch, min_t_prob, 1.0 - p_occ)
        if conf >= self.config.corroborate_min_conf:
            return JevVerdict(
                req_id=req.req_id,
                status="pass",
                directive="continue",
                confidence=round(conf, 4),
                generation=req.generation,
                frame_id=req.frame.frame_id,
                latency_s=round(elapsed_s, 4),
                silent_finish=False,
                reason=f"batch_corroborated(p={conf:.2f})",
                backend_used=res.backend,
                per_target_results=per_t,
                raw_signals=raw_sig,
            )

        if p_batch <= self.config.batch_diverge_max_prob:
            return self._non_veto_fallback(
                req.req_id, "diverge", req.generation, req.frame.frame_id, elapsed_s, req.candidates, res.backend, f"batch_diverge(batch={p_batch:.2f},min_t={min_t_prob:.2f})", raw_sig, per_t
            )

        return self._non_veto_fallback(
            req.req_id, "abstained", req.generation, req.frame.frame_id, elapsed_s, req.candidates, res.backend, f"batch_abstained(conf={conf:.2f})", raw_sig, per_t
        )

    def _non_veto_fallback(
        self,
        req_id: str,
        status: str,
        generation: int,
        frame_id: int,
        elapsed_s: float,
        candidates: Tuple[Any, ...],
        backend: str,
        reason: str,
        raw_signals: Optional[Mapping[str, Any]] = None,
        per_target: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> JevVerdict:
        """Asymmetric authority helper: ZERO hard veto!

        - On `diverge` (or optionally abstained/timeout if `enable_constrained_recheck` and
          multiple candidates exist), emits `directive="constrained_recheck"` restricted strictly
          to the EXISTING candidate tuple at low reasoning effort (never inventing new params).
        - Otherwise emits `directive="continue"` so System-2's plan proceeds without interruption.
        """
        with self._lock:
            if status == "abstained":
                self._telemetry["abstained_count"] += 1

        use_recheck = bool(
            self.config.enable_constrained_recheck
            and len(candidates) >= 2
            and status == "diverge"
        )
        if use_recheck:
            with self._lock:
                self._telemetry["constrained_recheck_count"] += 1
            return JevVerdict(
                req_id=req_id,
                status=status,  # type: ignore[arg-type]
                directive="constrained_recheck",
                confidence=0.0,
                generation=generation,
                frame_id=frame_id,
                latency_s=round(elapsed_s, 4),
                silent_finish=False,
                restricted_recheck_candidates=tuple(candidates),
                recheck_reasoning_effort=self.config.recheck_reasoning_effort,
                reason=reason,
                backend_used=backend,
                per_target_results=per_target or {},
                raw_signals=raw_signals or {},
            )

        return JevVerdict(
            req_id=req_id,
            status=status,  # type: ignore[arg-type]
            directive="continue",
            confidence=0.0,
            generation=generation,
            frame_id=frame_id,
            latency_s=round(elapsed_s, 4),
            silent_finish=False,
            reason=reason,
            backend_used=backend,
            per_target_results=per_target or {},
            raw_signals=raw_signals or {},
        )

    def telemetry_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            out = dict(self._telemetry)
        out["transport"] = self.client.stats_snapshot()
        return out
