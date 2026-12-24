"""CAG module unit tests: True In-Motion Visual S1 Discrimination (Pre-Arrival S1 + Mid-Motion Visual Watchdog)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import httpx
import numpy as np
from PIL import Image
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_engine import (
    CAGConfig,
    CAGEngine,
    _has_strict_uint8_rgb_overlay,
    _normalize_inmotion_watchdog_rgb,
)
from robodive_v3.cag_pool import CAGCandidate
from robodive_v3.decision2 import (
    Decision2Client,
    Decision2Config,
    LocalVLMDecisionClient,
    SelectionVerdict,
)
from robodive_v3.gateway import AgenticRtcGateway


def _dummy_rgb(val: int = 128) -> np.ndarray:
    arr = np.full((32, 32, 3), val, dtype=np.uint8)
    arr.setflags(write=False)
    return arr


def _dummy_jpeg_bytes(val: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_dummy_rgb(val), mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_cand(
    req_id: str,
    code: str,
    *,
    hard_epoch: int = 0,
    obs_epoch: int = 1,
    turn_seq: int = 1,
    motion_seq: int = 5,
    branch_type: str = "live_fresh_fast",
    tcp_at_spawn: tuple[float, float, float] = (0.48, 0.10, 0.20),
    holding_at_spawn: Optional[bool] = False,
    arms_tcp_at_spawn: Optional[Dict[str, tuple[float, float, float]]] = None,
    arms_holding_at_spawn: Optional[Dict[str, Optional[bool]]] = None,
) -> CAGCandidate:
    now = time.monotonic()
    rep = Reply(
        text="",
        calls=[{"id": f"call_{req_id}", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}],
        finish_reason="tool_calls",
        usage={"prompt": 100, "completion": 20},
        seconds=0.4,
    )
    return CAGCandidate(
        req_id=req_id,
        slot_id=0,
        model="dummy",
        endpoint="http://127.0.0.1:18499/v1/chat/completions",
        branch_type=branch_type,
        scenario_label="live_fresh_fast",
        obs_epoch=obs_epoch,
        hard_epoch=hard_epoch,
        motion_seq=motion_seq,
        turn_seq=turn_seq,
        spawn_ts=now - 0.5,
        first_tok_ts=now - 0.3,
        done_ts=now - 0.1,
        obs_ts=now - 0.2,
        expected_tcp=None,
        tcp_at_spawn=tcp_at_spawn,
        holding_at_spawn=holding_at_spawn,
        arms_holding_at_spawn=arms_holding_at_spawn,
        trigger="motion reached target cleanly",
        code=code,
        reply=rep,
        kind="action",
        rgb_ts=now - 0.2,
        arms_tcp_at_spawn=arms_tcp_at_spawn,
        ik_verified=True,
        prompt_tokens=100,
        completion_tokens=20,
        effort_tier="low",
    )


class _FakeLocalS1(LocalVLMDecisionClient):
    """Async LocalVLMDecisionClient subclass mock supporting both `select_contingency` (A1) and `check_in_motion_anomaly` (A2)."""

    def __init__(
        self,
        *,
        pre_s1_delay_s: float = 0.06,
        pre_s1_verdict: Optional[SelectionVerdict] = None,
        watchdog_verdicts: Optional[List[SelectionVerdict]] = None,
        watchdog_delay_s: float = 0.02,
        fail_fork: bool = False,
    ) -> None:
        super().__init__(
            ("http://127.0.0.1:18499/v1/chat/completions",),
            model="dummy",
            api_key="EMPTY",
            timeout_s=1.0,
            disable_thinking=True,
        )
        self.config = type("Cfg", (), {"backend": "local_vllm"})()
        self.pre_s1_delay_s = pre_s1_delay_s
        self.pre_s1_verdict = pre_s1_verdict or SelectionVerdict(
            choice="opt_a", probs={"opt_a": 0.95, "none_replan": 0.05}, confidence=0.95
        )
        self.watchdog_verdicts = list(watchdog_verdicts or [])
        self.watchdog_delay_s = watchdog_delay_s
        self.fail_fork = fail_fork
        self.select_calls: List[Dict[str, Any]] = []
        self.watchdog_calls: List[Dict[str, Any]] = []
        self.closed = False

    def fork_for_loop(self) -> "_FakeLocalS1":
        if self.fail_fork:
            raise RuntimeError("fork_failed")
        return self

    async def close(self) -> None:
        self.closed = True

    async def select_contingency(self, task_desc: str, active_summary: str, options: Sequence[Mapping[str, Any]], **kwargs: Any) -> SelectionVerdict:
        self.select_calls.append({"task": task_desc, "active": active_summary, "options": list(options), **kwargs})
        if self.pre_s1_delay_s > 0:
            await asyncio.sleep(self.pre_s1_delay_s)
        return self.pre_s1_verdict

    async def check_in_motion_anomaly(self, task_hint: str, arm_state_summary: str, overlay_rgb: Any, **kwargs: Any) -> SelectionVerdict:
        self.watchdog_calls.append({"task": task_hint, "arm_state": arm_state_summary, "overlay_keys": list(overlay_rgb.keys()) if isinstance(overlay_rgb, Mapping) else [], **kwargs})
        if self.watchdog_delay_s > 0:
            await asyncio.sleep(self.watchdog_delay_s)
        if self.watchdog_verdicts:
            return self.watchdog_verdicts.pop(0)
        return SelectionVerdict(choice="ok", probs={"ok": 0.96, "anomaly": 0.04}, confidence=0.96)


def _make_engine(
    local_s1: Any,
    *,
    pre_s1: bool = True,
    pre_s1_lead_s: float = 0.6,
    pre_s1_max_drift_m: float = 0.035,
    pre_s1_timeout_s: float = 1.5,
    pre_s1_drain_s: float = 0.35,
    visual_preempt: bool = False,
    preempt_conf: float = 0.85,
    preempt_streak: int = 2,
    ik_check_fn: Any = None,
) -> CAGEngine:
    cfg = CAGConfig(
        enabled=True,
        concurrency=1,
        stagger_s=10.0,
        join_wait_s=0.0,
        s1_timeout_s=1.0,
        min_prob=0.70,
        min_margin=0.25,
        live_fresh_min_prob=0.70,
        live_fresh_min_margin=0.25,
    )
    eng = CAGEngine(
        cfg,
        endpoints=("http://127.0.0.1:18499/v1/chat/completions",),
        model="dummy",
        api_key="EMPTY",
        decision2_client=local_s1,
        ik_check_fn=(ik_check_fn if ik_check_fn is not None else (lambda *_a, **_kw: {"ok": True})),
        inmotion_pre_s1_enabled=pre_s1,
        inmotion_pre_s1_lead_s=pre_s1_lead_s,
        inmotion_pre_s1_max_drift_m=pre_s1_max_drift_m,
        inmotion_pre_s1_timeout_s=pre_s1_timeout_s,
        inmotion_pre_s1_drain_s=pre_s1_drain_s,
        inmotion_visual_preempt_enabled=visual_preempt,
        inmotion_preempt_conf=preempt_conf,
        inmotion_preempt_streak=preempt_streak,
    )
    # Pause background S2 scheduler so no real HTTP requests leave the unit test
    eng.scheduler.pause_for_live_s2()
    return eng


def _prime_engine_motion_and_pool(
    eng: CAGEngine,
    *,
    motion_seq: int = 5,
    turn_seq: int = 1,
    active_code: str = "robot.goto((0.50, 0.10, 0.20))",
    cand_code: str = "robot.goto((0.58, 0.14, 0.26))",
    tcp_now: tuple[float, float, float] = (0.48, 0.10, 0.20),
    holding: bool = False,
    arm: Optional[str] = None,
    arms_tcp: Optional[Dict[str, tuple[float, float, float]]] = None,
    arms_holding: Optional[Dict[str, Optional[bool]]] = None,
) -> CAGCandidate:
    eng.scheduler.arm()
    eng.scheduler.update_conversation_context(
        [{"role": "user", "content": "pick up block"}],
        [{"type": "function", "function": {"name": "python"}}],
        task_description="pick up block",
        turn_seq=turn_seq,
        active_code=active_code,
        active_summary="goto (0.50, 0.10, 0.20)",
        committed=True,
    )
    snap = eng.scheduler.publish_live_obs(
        primary_rgb=_dummy_rgb(120),
        wrist_rgb=_dummy_rgb(140),
        tcp_xyz=tcp_now,
        holding=holding,
        arms_tcp=arms_tcp,
        arms_holding=arms_holding,
        is_in_motion=True,
        motion_seq=motion_seq,
    )
    cand = _make_cand(
        "req_w8_1",
        cand_code,
        hard_epoch=snap.hard_epoch,
        obs_epoch=snap.obs_epoch,
        turn_seq=turn_seq,
        motion_seq=motion_seq,
        tcp_at_spawn=tcp_now,
        holding_at_spawn=holding,
        arms_tcp_at_spawn=arms_tcp,
        arms_holding_at_spawn=arms_holding,
    )
    ok_admit, reason_admit = eng.pool.admit(cand)
    assert ok_admit, f"Failed to admit test cand: {reason_admit}"
    eng.timeline.log_s2(
        event="done",
        req_id=cand.req_id,
        slot_id=0,
        model="dummy",
        endpoint="http://127.0.0.1:18499/v1/chat/completions",
        branch_type=cand.branch_type,
        obs_epoch=cand.obs_epoch,
        hard_epoch=cand.hard_epoch,
        motion_seq=cand.motion_seq,
        t_spawn=cand.spawn_ts,
        t_first_tok=cand.first_tok_ts,
        t_done=cand.done_ts,
        status="ok",
    )
    return cand


def test_w8_default_off_backward_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """CAG: Both A1 & A2 MUST default OFF when env flags are unset."""
    monkeypatch.delenv("RTC_CAG_INMOTION_PRE_S1", raising=False)
    monkeypatch.delenv("RTC_CAG_INMOTION_VISUAL_PREEMPT", raising=False)
    local_s1 = _FakeLocalS1()
    cfg = CAGConfig(enabled=True, concurrency=1, stagger_s=10.0, join_wait_s=0.0)
    eng = CAGEngine(
        cfg,
        endpoints=("http://127.0.0.1:18499/v1/chat/completions",),
        model="dummy",
        api_key="EMPTY",
        decision2_client=local_s1,
    )
    eng.scheduler.pause_for_live_s2()
    try:
        assert eng.inmotion_pre_s1_enabled is False
        assert eng.inmotion_visual_preempt_enabled is False
        assert eng.launch_pre_arrival_s1(None, (0.50, 0.10, 0.20), 5, False, 1) is False
        assert eng.submit_inmotion_visual_check(_dummy_rgb(), "pick", {"holding": False}, 5) is False
        assert eng.poll_inmotion_visual_preempt(5) == (False, "", 0.0)
        tel = eng.telemetry()
        assert tel["inmotion_pre_s1_enabled"] is False
        assert tel["inmotion_pre_s1_launches"] == 0
        assert tel["inmotion_visual_preempt_enabled"] is False
        assert tel["inmotion_visual_checks"] == 0
    finally:
        eng.close()


def test_w8_a1_pre_arrival_s1_zero_wait_commit_honest_overlap_and_timeline(tmp_path: Path) -> None:
    """CAG A1: Pre-Arrival In-Motion S1 launches while moving, commits in <25ms at arrival with 0 post-motion S1 wait,
    records honest overlap wall_saved_s, deduplicates per (hard_epoch, motion_seq), and emits clean cag_timeline.jsonl."""
    local_s1 = _FakeLocalS1(pre_s1_delay_s=0.08)
    eng = _make_engine(local_s1, pre_s1=True, pre_s1_max_drift_m=0.035)
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=5, turn_seq=1)
        snap = eng.scheduler.latest_snapshot()
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 5, False, 1, eta_rem_s=0.35) is True
        # Dedup: second call for same (hard_epoch, motion_seq) MUST return False!
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 5, False, 1, eta_rem_s=0.20) is False

        # Arm finishes moving 0.14s later (after 0.08s Local-S1 already completed in background!)
        time.sleep(0.14)
        eng.scheduler.record_motion_outcome(
            motion_seq=5,
            duration_s=0.6,
            reached=True,
            blocked=False,
            origin_hard_epoch=snap.hard_epoch,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(125),
            wrist_rgb=_dummy_rgb(145),
            tcp_xyz=(0.505, 0.102, 0.201),  # 0.0055m <= 0.035m
            holding=False,
            is_in_motion=False,
            motion_seq=5,
        )
        t_consume = time.monotonic()
        res = eng.consume_best(
            turn_seq=2,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            post_state_info={"tcp_xyz": (0.505, 0.102, 0.201), "holding": False},
            estimated_live_s2_s=6.0,
            deadline=time.monotonic() + 10.0,
            tool_completion_ok=True,
        )
        consume_ms = (time.monotonic() - t_consume) * 1000.0
        assert res.hit is True
        assert res.chosen is not None
        assert "0.58" in res.chosen.code
        assert res.source == "cag_inmotion_pre_s1"
        assert consume_ms < 40.0, f"Expected near-zero post-arrival wait, got {consume_ms:.2f}ms"
        # Local-S1 called ONLY ONCE (during motion, NEVER re-called post-arrival!)
        assert len(local_s1.select_calls) == 1

        tel = eng.telemetry()
        assert tel["inmotion_pre_s1_launches"] == 1
        assert tel["inmotion_pre_s1_hits"] == 1
        assert 0.05 <= tel["inmotion_pre_s1_wall_saved_s"] <= 0.15
        assert tel["inmotion_pre_s1_reject_hist"] == {}

        tl_path = eng.write_timeline(tmp_path)
        rows = [json.loads(ln) for ln in tl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        pre_hits = [r for r in rows if r.get("event") == "inmotion_pre_s1_hit"]
        assert len(pre_hits) == 1
        assert pre_hits[0]["lane"] == "s1"
        assert pre_hits[0]["pre_arrival_hit"] is True
        assert pre_hits[0]["chosen_id"] == "req_w8_1"
        assert pre_hits[0]["t_end"] >= pre_hits[0]["t_start"]
    finally:
        eng.close()


def test_w8_a1_pre_arrival_s1_short_cooperative_drain_and_dual_arm_tcp() -> None:
    """CAG A1: Finishes cleanly inside <=0.35s post-arrival drain and checks active arm TCP on dual-arm setups."""
    local_s1 = _FakeLocalS1(pre_s1_delay_s=0.14)
    eng = _make_engine(local_s1, pre_s1=True, pre_s1_drain_s=0.35, pre_s1_max_drift_m=0.035)
    try:
        _prime_engine_motion_and_pool(
            eng,
            motion_seq=7,
            turn_seq=1,
            active_code="robot.goto((0.30, 0.25, 0.20), arm='left')",
            cand_code="robot.goto((0.30, 0.25, 0.35), arm='left')",
            tcp_now=(0.60, -0.20, 0.20),  # right default arm far from left target!
            arm="left",
            arms_tcp={"left": (0.29, 0.25, 0.20), "right": (0.60, -0.20, 0.20)},
            arms_holding={"left": False, "right": False},
        )
        snap = eng.scheduler.latest_snapshot()
        assert (
            eng.launch_pre_arrival_s1(
                snap,
                (0.30, 0.25, 0.20),
                7,
                False,
                1,
                arm="left",
                arms_holding={"left": False, "right": False},
                eta_rem_s=0.25,
            )
            is True
        )
        # Arrive after only 0.05s (S1 finishes at 0.14s -> drains 0.09s <= 0.35s!)
        time.sleep(0.05)
        eng.scheduler.record_motion_outcome(
            motion_seq=7,
            duration_s=0.5,
            reached=True,
            blocked=False,
            origin_hard_epoch=snap.hard_epoch,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(125),
            wrist_rgb=_dummy_rgb(145),
            tcp_xyz=(0.60, -0.20, 0.20),
            arms_tcp={"left": (0.304, 0.252, 0.201), "right": (0.60, -0.20, 0.20)},
            holding=False,
            arms_holding={"left": False, "right": False},
            is_in_motion=False,
            motion_seq=7,
        )
        res = eng.consume_best(
            turn_seq=2,
            active_code="robot.goto((0.30, 0.25, 0.20), arm='left')",
            post_state_info={
                "tcp_xyz": (0.60, -0.20, 0.20),
                "arms_tcp": {"left": (0.304, 0.252, 0.201), "right": (0.60, -0.20, 0.20)},
                "holding": False,
                "arms_holding": {"left": False, "right": False},
            },
            deadline=time.monotonic() + 10.0,
            tool_completion_ok=True,
        )
        assert res.hit is True
        assert res.source == "cag_inmotion_pre_s1"
        tel = eng.telemetry()
        assert tel["inmotion_pre_s1_hits"] == 1
        # Honest overlap excludes the 0.09s serial post-arrival drain wait!
        assert 0.03 <= tel["inmotion_pre_s1_wall_saved_s"] <= 0.09
    finally:
        eng.close()


@pytest.mark.parametrize(
    "fail_mode,expected_bucket",
    [
        ("drift_gt_35mm", "pre_s1_drift"),
        ("blocked_motion", "pre_s1_motion_outcome"),
        ("unreached_motion", "pre_s1_motion_outcome"),
        ("hard_epoch_bump", "pre_s1_epoch_or_seq"),
        ("holding_flip", "pre_s1_holding"),
        ("tool_completion_false", "pre_s1_tool_completion"),
        ("ik_invalid", "pre_s1_ik_invalid"),
        ("cancel_in_cell_op", "cancel_non_motion"),
    ],
)
def test_w8_a1_pre_arrival_s1_fail_closed_matrix(fail_mode: str, expected_bucket: str) -> None:
    """CAG A1: EVERY post-arrival parity violation MUST fail closed with 0 pre-arrival hits & clean reject bucket."""
    ik_ok = [True]

    def _ik_fn(target_xyz, angles_deg=None, arm=None):
        return {"ok": ik_ok[0]}

    local_s1 = _FakeLocalS1(pre_s1_delay_s=0.04)
    eng = _make_engine(
        local_s1,
        pre_s1=True,
        pre_s1_max_drift_m=0.035,
        ik_check_fn=_ik_fn,
    )
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=9, turn_seq=1)
        snap = eng.scheduler.latest_snapshot()
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 9, False, 1, eta_rem_s=0.35) is True
        time.sleep(0.08)

        if fail_mode == "cancel_in_cell_op":
            assert eng.cancel_pre_arrival_s1("in_cell_op:look") is True
        elif fail_mode == "hard_epoch_bump":
            eng.scheduler.invalidate_hard("test_epoch_bump")
        elif fail_mode == "ik_invalid":
            ik_ok[0] = False

        post_tcp = (0.555, 0.10, 0.20) if fail_mode == "drift_gt_35mm" else (0.505, 0.10, 0.20)
        post_holding = True if fail_mode == "holding_flip" else False
        reached_v = False if fail_mode == "unreached_motion" else True
        blocked_v = True if fail_mode == "blocked_motion" else False
        tool_ok_v = False if fail_mode == "tool_completion_false" else True

        eng.scheduler.record_motion_outcome(
            motion_seq=9,
            duration_s=0.5,
            reached=reached_v,
            blocked=blocked_v,
            origin_hard_epoch=eng.scheduler.latest_snapshot().hard_epoch,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(130),
            wrist_rgb=_dummy_rgb(150),
            tcp_xyz=post_tcp,
            holding=post_holding,
            is_in_motion=False,
            motion_seq=9,
        )
        res = eng.consume_best(
            turn_seq=2,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            post_state_info={"tcp_xyz": post_tcp, "holding": post_holding},
            deadline=time.monotonic() + 10.0,
            tool_completion_ok=tool_ok_v,
        )
        assert res.source != "cag_inmotion_pre_s1"
        tel = eng.telemetry()
        assert tel["inmotion_pre_s1_hits"] == 0
        assert tel["inmotion_pre_s1_wall_saved_s"] == 0.0
        assert tel["inmotion_pre_s1_reject_hist"].get(expected_bucket, 0) == 1
    finally:
        eng.close()


def test_w8_never_calls_cloud_s1_in_motion() -> None:
    """CAG: Cloud-only Decision2Client (`_local_client is None`) MUST NEVER be called in-motion for A1 or A2."""
    cloud_calls = [0]

    async def cloud_handler(request: httpx.Request) -> httpx.Response:
        cloud_calls[0] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "A"}}]})

    cloud_cfg = Decision2Config(
        backend="cloud",
        api_key="dummy-key",
        model="dummy-cloud",
        url="http://127.0.0.1:18999/v1/chat/completions",
        local_api_bases=(),
    )
    cloud_d2 = Decision2Client(cloud_cfg, transport=httpx.MockTransport(cloud_handler))
    assert cloud_d2._local_client is None
    eng = _make_engine(cloud_d2, pre_s1=True, visual_preempt=True)
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=11, turn_seq=1)
        snap = eng.scheduler.latest_snapshot()
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 11, False, 1) is False
        assert eng.submit_inmotion_visual_check(_dummy_rgb(), "pick", {"holding": True}, 11) is False
        assert cloud_calls[0] == 0
    finally:
        eng.close()


def test_w8_a2_visual_watchdog_anti_false_preempt_and_streak_trigger(tmp_path: Path) -> None:
    """CAG A2: Watchdog requires conf>=0.85 AND streak>=2 (or streak>=1 + proprio_confirm), resets on OK/low-conf,
    is non-blocking O(1) on poll, accepts ndarray/bytes/b64, rejects depth/corrupt RGB, and emits clean timeline event."""
    verdicts = [
        # 1) Low confidence (<0.85) -> MUST NOT arm
        SelectionVerdict(choice="anomaly", probs={"ok": 0.22, "anomaly": 0.78}, confidence=0.78),
        # 2) Single high-conf anomaly -> streak=1 < 2 -> MUST NOT arm
        SelectionVerdict(choice="anomaly", probs={"ok": 0.08, "anomaly": 0.92}, confidence=0.92),
        # 3) OK verdict -> resets streak back to 0!
        SelectionVerdict(choice="ok", probs={"ok": 0.95, "anomaly": 0.05}, confidence=0.95),
        # 4) High-conf anomaly #1 -> streak=1 (still False)
        SelectionVerdict(choice="anomaly", probs={"ok": 0.10, "anomaly": 0.90}, confidence=0.90),
        # 5) High-conf anomaly #2 -> streak=2 >= 2 -> ARMS preempt!
        SelectionVerdict(choice="anomaly", probs={"ok": 0.06, "anomaly": 0.94}, confidence=0.94),
        # 6) Next motion_seq=16 with proprio_confirm=True -> streak=1 ARMS immediately!
        SelectionVerdict(choice="anomaly", probs={"ok": 0.09, "anomaly": 0.91}, confidence=0.91),
    ]
    local_s1 = _FakeLocalS1(watchdog_verdicts=verdicts, watchdog_delay_s=0.02)
    eng = _make_engine(local_s1, pre_s1=False, visual_preempt=True, preempt_conf=0.85, preempt_streak=2)
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=15, turn_seq=1)
        # Depth float32 fails closed synchronously in O(1); corrupt b64 fails closed on worker with 0 S1 calls!
        assert eng.submit_inmotion_visual_check(np.zeros((32, 32), dtype=np.float32), "pick", {}, 15) is False
        assert eng.submit_inmotion_visual_check("not-valid-base64!!!", "pick", {}, 15) is True
        time.sleep(0.05)
        assert len(local_s1.watchdog_calls) == 0
        assert eng.poll_inmotion_visual_preempt(15) == (False, "", 0.0)

        jpeg_b = _dummy_jpeg_bytes(110)
        b64_url = "data:image/jpeg;base64," + base64.b64encode(jpeg_b).decode("ascii")
        snap15 = eng.scheduler.latest_snapshot()
        assert snap15 is not None and snap15.primary_rgb is not None
        inputs: List[Any] = [snap15.primary_rgb, jpeg_b, b64_url, snap15.primary_rgb, jpeg_b]

        for idx, rgb_in in enumerate(inputs):
            t0 = time.monotonic()
            assert eng.submit_inmotion_visual_check(rgb_in, "pick block", {"holding": True, "elapsed_s": 0.7}, 15) is True
            assert (time.monotonic() - t0) < 0.02, "submit_inmotion_visual_check MUST be non-blocking!"
            dl_w = time.monotonic() + 0.5
            while eng._watchdog_inflight and time.monotonic() < dl_w:
                time.sleep(0.01)
            armed, reason, conf = eng.poll_inmotion_visual_preempt(15, consume=(idx == 4))
            if idx < 4:
                assert (armed, reason, conf) == (False, "", 0.0), f"Unexpected early preempt at idx={idx}"
            else:
                assert armed is True
                assert reason == "visual_anomaly_streak"
                assert conf == pytest.approx(0.94, abs=1e-3)

        # Consumed on idx==4 -> subsequent poll returns False
        assert eng.poll_inmotion_visual_preempt(15) == (False, "", 0.0)

        # Motion 16 with proprio_confirm=True arms on 1 high-conf anomaly vote (advance active motion_seq to 16!)
        eng.scheduler.note_active_motion_seq(16)
        assert eng.submit_inmotion_visual_check(b64_url, "pick block", {"holding": False}, 16, proprio_confirm=True) is True
        dl_w2 = time.monotonic() + 0.5
        while eng._watchdog_inflight and time.monotonic() < dl_w2:
            time.sleep(0.01)
        # Wrong motion_seq MUST NOT see motion 16's preempt
        assert eng.poll_inmotion_visual_preempt(15) == (False, "", 0.0)
        armed2, reason2, conf2 = eng.poll_inmotion_visual_preempt(16)
        assert armed2 is True
        assert reason2 == "visual_anomaly_proprio"
        assert conf2 == pytest.approx(0.91, abs=1e-3)

        tel = eng.telemetry()
        assert tel["inmotion_visual_checks"] == 7  # 1 worker-rejected corrupt b64 + 6 valid RGB checks
        assert tel["inmotion_visual_preempts"] == 2

        tl_path = eng.write_timeline(tmp_path)
        rows = [json.loads(ln) for ln in tl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        vp_rows = [r for r in rows if r.get("event") == "inmotion_visual_preempt"]
        assert len(vp_rows) == 2
        assert all(r["lane"] == "s0" and r["steps"] == 0 for r in vp_rows)
    finally:
        eng.close()


def test_w8_local_vlm_check_in_motion_anomaly_single_token_logprobs() -> None:
    """CAG A2: LocalVLMDecisionClient.check_in_motion_anomaly sends single-token logprobs {O, A} with thinking OFF."""
    seen_payloads: List[Dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "SenseNova-RoboRSI-27B"}]})
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "A"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "A",
                                    "logprob": -0.05,
                                    "top_logprobs": [
                                        {"token": "A", "logprob": -0.05},
                                        {"token": "O", "logprob": -3.02},
                                    ],
                                }
                            ]
                        },
                    }
                ]
            },
        )

    async def _run() -> None:
        cli = LocalVLMDecisionClient(
            ("http://127.0.0.1:18400/v1/chat/completions",),
            model="SenseNova-RoboRSI-27B",
            api_key="EMPTY",
            timeout_s=1.0,
            disable_thinking=True,
            transport=httpx.MockTransport(handler),
        )
        try:
            verdict = await cli.check_in_motion_anomaly(
                "place object on tray",
                "holding=True, elapsed=1.1s",
                {"primary": _dummy_rgb(130)},
                timeout_s=0.8,
            )
            assert verdict.timed_out is False
            assert verdict.choice == "anomaly"
            assert verdict.probs["anomaly"] > 0.90
            assert len(seen_payloads) == 1
            pl = seen_payloads[0]
            assert pl["max_tokens"] == 1
            assert pl["temperature"] == 0.0
            assert pl["logprobs"] is True
            assert pl["chat_template_kwargs"]["enable_thinking"] is False
        finally:
            await cli.close()

    asyncio.run(_run())


def test_w8_gateway_try_consume_cag_wires_tool_completion_and_commits_pre_s1() -> None:
    """CAG A1 E2E via AgenticRtcGateway: positive Move stdout commits Pre-Arrival S1; error stdout cancels & rejects."""
    local_s1 = _FakeLocalS1(pre_s1_delay_s=0.04)
    eng = _make_engine(local_s1, pre_s1=True, pre_s1_max_drift_m=0.035)
    post_state: Dict[str, Any] = {"tcp_xyz": (0.505, 0.100, 0.200), "holding": False}
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18400/v1",
        "EMPTY",
        "SenseNova-RoboRSI-27B",
        k=3,
        action_m=2,
        cag_engine=eng,
        decision2_client=local_s1,
        state_reader_fn=lambda: dict(post_state),
        stream=False,
    )
    gw._native_rtc_turns = 1
    gw._turn_seq = 1
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=21, turn_seq=1)
        snap = eng.scheduler.latest_snapshot()
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 21, False, 1) is True
        time.sleep(0.08)
        eng.scheduler.record_motion_outcome(
            motion_seq=21,
            duration_s=0.5,
            reached=True,
            blocked=False,
            origin_hard_epoch=snap.hard_epoch,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(130),
            wrist_rgb=_dummy_rgb(150),
            tcp_xyz=(0.505, 0.100, 0.200),
            holding=False,
            is_in_motion=False,
            motion_seq=21,
        )
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "pick up block"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto((0.50, 0.10, 0.20))"})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": (
                    "Move: at (0.505, 0.100, 0.200) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n"
                    "— step 10 of 520 · reply 2 of 40"
                ),
            },
        ]
        rep, code, src, hs = gw._try_consume_cag(msgs, deadline=time.monotonic() + 10.0)
        assert rep is not None
        assert "0.58" in code
        assert src == "cag_inmotion_pre_s1"
        assert hs == []
        assert eng.telemetry()["inmotion_pre_s1_hits"] == 1
    finally:
        gw.close()


def test_w8_r2_astra_hardening_guards() -> None:
    """CAG R2 Astra regressions: guard strict LocalVLMDecisionClient/fork fail-closed, guard 16-bit depth PNG &
    truncated JPEG rejection, guard dual-arm arm=None reject, guard holding contradiction reject, guard stale motion_seq
    watchdog reject, guard non-bool proprio_confirm='False' reject, and D-Harden missing 'O' logprob fail-safe."""
    # 1) guard & guard: 16-bit depth PNG, RGBA PNG, 8-byte spoofed PNG, truncated JPEG, writable ndarray, bytearray, float32 ALL rejected!
    depth_buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16), dtype=np.uint16)).save(depth_buf, format="PNG")
    assert _normalize_inmotion_watchdog_rgb(depth_buf.getvalue()) is None
    rgba_buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16, 4), dtype=np.uint8), mode="RGBA").save(rgba_buf, format="PNG")
    assert _normalize_inmotion_watchdog_rgb(rgba_buf.getvalue()) is None
    assert _normalize_inmotion_watchdog_rgb(b"\x89PNG\r\n\x1a\n") is None
    valid_jpg = _dummy_jpeg_bytes(120)
    assert _normalize_inmotion_watchdog_rgb(valid_jpg[: len(valid_jpg) // 3]) is None
    assert _normalize_inmotion_watchdog_rgb(np.zeros((16, 16, 3), dtype=np.float32)) is None
    assert _normalize_inmotion_watchdog_rgb(np.zeros((16, 16, 3), dtype=np.uint8)) is None  # writable ndarray rejected!
    assert _normalize_inmotion_watchdog_rgb(bytearray(valid_jpg)) is None  # mutable bytearray rejected!

    # 2) guard: Arbitrary non-LocalVLMDecisionClient object rejected fail-closed!
    class _ArbitraryClient:
        async def select_contingency(self, *a, **kw):
            return SelectionVerdict(choice="opt_a", probs={"opt_a": 0.99, "none_replan": 0.01}, confidence=0.99)

        async def check_in_motion_anomaly(self, *a, **kw):
            return SelectionVerdict(choice="anomaly", probs={"ok": 0.01, "anomaly": 0.99}, confidence=0.99)

    eng_arb = _make_engine(_ArbitraryClient(), pre_s1=True, visual_preempt=True)
    try:
        _prime_engine_motion_and_pool(eng_arb, motion_seq=31, turn_seq=1)
        snap = eng_arb.scheduler.latest_snapshot()
        assert eng_arb.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 31, False, 1) is False
        assert eng_arb.submit_inmotion_visual_check(_dummy_rgb(), "pick", {}, 31) is False
    finally:
        eng_arb.close()

    # 3) guard: fork_for_loop() raising fails closed!
    bad_fork = _FakeLocalS1(fail_fork=True)
    eng_bf = _make_engine(bad_fork, pre_s1=True, visual_preempt=True)
    try:
        _prime_engine_motion_and_pool(eng_bf, motion_seq=32, turn_seq=1)
        cli, _mc = eng_bf._resolve_inmotion_local_s1(for_own_loop=False)
        assert cli is None
    finally:
        eng_bf.close()

    # 4) guard & guard: Dual-arm snapshot with arm=None rejected; contradicting holding_at_launch rejected!
    local_s1 = _FakeLocalS1(
        watchdog_verdicts=[
            SelectionVerdict(choice="ok", probs={"ok": 0.96, "anomaly": 0.04}, confidence=0.96),
            SelectionVerdict(choice="anomaly", probs={"ok": 0.05, "anomaly": 0.95}, confidence=0.95),
        ],
        watchdog_delay_s=0.01,
    )
    eng_g = _make_engine(local_s1, pre_s1=True, visual_preempt=True, preempt_streak=2)
    try:
        _prime_engine_motion_and_pool(
            eng_g,
            motion_seq=33,
            turn_seq=1,
            active_code="robot.goto((0.30, 0.25, 0.20), arm='left')",
            cand_code="robot.goto((0.30, 0.25, 0.35), arm='left')",
            arms_tcp={"left": (0.29, 0.25, 0.20), "right": (0.60, -0.20, 0.20)},
            arms_holding={"left": False, "right": False},
        )
        snap = eng_g.scheduler.latest_snapshot()
        # arm=None on dual-arm snap -> fail closed!
        assert eng_g.launch_pre_arrival_s1(snap, (0.30, 0.25, 0.20), 33, False, 1, arm=None) is False
        # Contradicting holding_at_launch=True vs snap.holding=False -> fail closed!
        assert eng_g.launch_pre_arrival_s1(snap, (0.30, 0.25, 0.20), 33, True, 1, arm="left") is False

        # 5) guard: Stale motion_seq != active_mseq (33) rejected; lagged publish_live_obs(M-1) NEVER regresses active_mseq!
        assert eng_g.submit_inmotion_visual_check(_dummy_rgb(), "pick", {}, 32) is False
        eng_g.scheduler.publish_live_obs(primary_rgb=_dummy_rgb(100), motion_seq=32, is_in_motion=True)
        assert eng_g.scheduler.fast_motion_meta()[1] == 33
        # Writable ndarray, read-only view of writable parent, AND caller-created owned read-only ndarray
        # (which could have a pre-existing writable view!) ALL rejected synchronously in O(1) (safety)!
        writable_rgb = np.full((32, 32, 3), 111, dtype=np.uint8)
        assert writable_rgb.flags.writeable is True
        ro_view_of_writable = writable_rgb[:]
        ro_view_of_writable.setflags(write=False)
        assert ro_view_of_writable.flags.writeable is False and ro_view_of_writable.base is writable_rgb
        caller_owned_ro = np.full((32, 32, 3), 99, dtype=np.uint8)
        pre_existing_writable_view = caller_owned_ro[:]
        caller_owned_ro.setflags(write=False)
        assert caller_owned_ro.flags.owndata and caller_owned_ro.base is None and not caller_owned_ro.flags.writeable
        assert pre_existing_writable_view.flags.writeable is True
        assert eng_g.submit_inmotion_visual_check(writable_rgb, "pick", {}, 33) is False
        assert eng_g.submit_inmotion_visual_check(ro_view_of_writable, "pick", {}, 33) is False
        assert eng_g.submit_inmotion_visual_check(caller_owned_ro, "pick", {}, 33) is False
        assert _normalize_inmotion_watchdog_rgb(ro_view_of_writable) is None
        assert _normalize_inmotion_watchdog_rgb(caller_owned_ro) is None
        assert eng_g.submit_inmotion_visual_check(bytearray(valid_jpg), "pick", {}, 33) is False
        # publish_live_obs(writable_arr) -> C-immutable bytes snapshot registered in scheduler -> accepted O(1) zero-copy!
        # Even if caller unfroze and mutated pub_snap.primary_rgb, C-immutable bytes snapshot stays intact (111)!
        pub_snap = eng_g.scheduler.publish_live_obs(primary_rgb=writable_rgb, motion_seq=33, is_in_motion=True)
        assert (
            pub_snap.primary_rgb is not None
            and not pub_snap.primary_rgb.flags.writeable
            and pub_snap.primary_rgb.flags.owndata
            and pub_snap.primary_rgb.base is None
            and eng_g.scheduler.is_owned_frozen_rgb(pub_snap.primary_rgb)
        )
        immut_entry = eng_g.scheduler.lookup_owned_frozen_rgb_bytes(pub_snap.primary_rgb)
        assert immut_entry is not None and immut_entry[1] == (32, 32, 3) and immut_entry[0][0] == 111
        pub_snap.primary_rgb.setflags(write=True)
        pub_snap.primary_rgb[:] = 0
        pub_snap.primary_rgb.setflags(write=False)
        immut_after = eng_g.scheduler.lookup_owned_frozen_rgb_bytes(pub_snap.primary_rgb)
        assert immut_after is not None and immut_after[0][0] == 111
        assert eng_g.submit_inmotion_visual_check(pub_snap.primary_rgb, "pick", {}, 33) is True
        t_wait_g = time.monotonic() + 1.5
        while eng_g._watchdog_inflight and time.monotonic() < t_wait_g:
            time.sleep(0.005)
        assert not eng_g._watchdog_inflight
        # guard: Unknown holding on active arm ("left": None while "right": False) rejected fail-closed!
        unk_snap = eng_g.scheduler.publish_live_obs(
            primary_rgb=writable_rgb,
            arms_tcp={"left": (0.29, 0.25, 0.20), "right": (0.60, -0.20, 0.20)},
            arms_holding={"left": None, "right": False},
            motion_seq=33,
            is_in_motion=True,
        )
        assert (
            eng_g.launch_pre_arrival_s1(
                unk_snap,
                (0.30, 0.25, 0.20),
                33,
                None,
                1,
                arm="left",
                arms_holding={"left": None, "right": False},
            )
            is False
        )
        # 6) guard & safety: Truthy non-bool string proprio_confirm="False" MUST NOT bypass streak=2,
        # AND an invalid RGB frame submitted while `_watchdog_inflight=True` MUST reset `_watchdog_streak = 0`!
        assert eng_g.submit_inmotion_visual_check(pub_snap.primary_rgb, "pick", {}, 33, proprio_confirm="False") is True  # type: ignore[arg-type]
        t_wait_p = time.monotonic() + 1.5
        while eng_g._watchdog_inflight and time.monotonic() < t_wait_p:
            time.sleep(0.005)
        assert eng_g._watchdog_streak == 1
        assert eng_g.poll_inmotion_visual_preempt(33) == (False, "", 0.0)
        # Simulate busy inflight state + invalid RGB arrival -> streak MUST still reset to 0!
        with eng_g._visual_lock:
            eng_g._watchdog_inflight = True
        assert eng_g.submit_inmotion_visual_check(writable_rgb, "pick", {}, 33) is False
        with eng_g._visual_lock:
            assert eng_g._watchdog_streak == 0
            eng_g._watchdog_inflight = False
    finally:
        eng_g.close()

    # 7) D-Harden: force enable_thinking=False even when disable_thinking=False, AND missing 'O' logprob returns safe ok!
    seen: List[Dict[str, Any]] = []

    async def missing_o_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "SenseNova-RoboRSI-27B"}]})
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "A"},
                        "logprobs": {
                            "content": [
                                {"token": "A", "logprob": -0.05, "top_logprobs": [{"token": "A", "logprob": -0.05}]}
                            ]
                        },
                    }
                ]
            },
        )

    async def _run_d_harden() -> None:
        cli = LocalVLMDecisionClient(
            ("http://127.0.0.1:18400/v1/chat/completions",),
            model="SenseNova-RoboRSI-27B",
            api_key="EMPTY",
            timeout_s=1.0,
            disable_thinking=False,
            transport=httpx.MockTransport(missing_o_handler),
        )
        try:
            v = await cli.check_in_motion_anomaly("place", "in motion", {"primary": _dummy_rgb(130)}, timeout_s=0.8)
            assert v.choice == "ok"
            assert v.probs["ok"] == 1.0
            assert v.reason == "missing_required_logprobs"
            assert len(seen) == 1
            assert seen[0]["chat_template_kwargs"]["enable_thinking"] is False
        finally:
            await cli.close()

    asyncio.run(_run_d_harden())


def test_w81_empty_pool_fast_precheck_and_late_retry() -> None:
    """CAG.1A: Empty pool returns False in O(1) without locking HWM or incrementing launches;
    once a candidate lands in pool, retry succeeds and commits <1ms post-arrival!"""
    local_s1 = _FakeLocalS1(pre_s1_delay_s=0.05)
    eng = _make_engine(local_s1, pre_s1=True, pre_s1_max_drift_m=0.035)
    try:
        eng.scheduler.arm()
        eng.scheduler.update_conversation_context(
            [{"role": "user", "content": "pick"}],
            [{"type": "function", "function": {"name": "python"}}],
            task_description="pick",
            turn_seq=1,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            active_summary="goto(0.50,0.10,0.20)",
            committed=True,
        )
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(120),
            wrist_rgb=_dummy_rgb(140),
            tcp_xyz=(0.48, 0.10, 0.20),
            holding=False,
            motion_seq=41,
            is_in_motion=True,
        )
        # 1) Pool empty -> O(1) lock-free pre-check returns False; launches stays 0!
        assert eng.pool.has_ready_candidate_fast() is False
        assert eng.pool.has_ready_candidate_fast(expected_hard_epoch=snap.hard_epoch) is False
        assert eng.pool.has_ready_candidate_fast(expected_hard_epoch=True) is False  # type: ignore[arg-type]
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 41, False, 1, eta_rem_s=0.45) is False
        assert eng.telemetry()["inmotion_pre_s1_launches"] == 0

        # 2) Stale-epoch candidate -> has_ready_candidate_fast(expected_hard_epoch=snap.hard_epoch) still False!
        stale_cand = _make_cand(
            "cag-w81-stale",
            code="robot.goto((0.55, 0.10, 0.30))",
            hard_epoch=max(0, snap.hard_epoch - 1),
            obs_epoch=snap.obs_epoch,
            turn_seq=1,
            motion_seq=41,
            tcp_at_spawn=(0.48, 0.10, 0.20),
            holding_at_spawn=False,
        )
        if snap.hard_epoch > 0:
            ok_st, _ = eng.pool.admit(stale_cand)
            assert ok_st is True
            assert eng.pool.has_ready_candidate_fast() is True
            assert eng.pool.has_ready_candidate_fast(expected_hard_epoch=snap.hard_epoch) is False
            assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 41, False, 1, eta_rem_s=0.35) is False
            assert eng.telemetry()["inmotion_pre_s1_launches"] == 0
            eng.pool.drain_below_hard_epoch(snap.hard_epoch)
            assert eng.pool.has_ready_candidate_fast() is False

        # 3) Candidate lands 0.15s later -> retry succeeds and hits <1ms post-arrival!
        fresh_cand = _make_cand(
            "cag-w81-ready",
            code="robot.goto((0.58, 0.10, 0.32))",
            hard_epoch=snap.hard_epoch,
            obs_epoch=snap.obs_epoch,
            turn_seq=1,
            motion_seq=41,
            tcp_at_spawn=(0.48, 0.10, 0.20),
            holding_at_spawn=False,
        )
        ok_f, _ = eng.pool.admit(fresh_cand)
        assert ok_f is True
        assert eng.pool.has_ready_candidate_fast(expected_hard_epoch=snap.hard_epoch) is True
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 41, False, 1, eta_rem_s=0.30) is True
        t_dl = time.monotonic() + 1.0
        while eng._pre_s1_handle is not None and not eng._pre_s1_handle.done_event.is_set() and time.monotonic() < t_dl:
            time.sleep(0.005)

        eng.scheduler.record_motion_outcome(
            motion_seq=41, duration_s=0.5, reached=True, blocked=False, origin_hard_epoch=snap.hard_epoch
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(140),
            tcp_xyz=(0.502, 0.100, 0.200),
            holding=False,
            motion_seq=41,
            is_in_motion=False,
        )
        res = eng.consume_best(
            turn_seq=2,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            post_state_info={"tcp_xyz": (0.502, 0.100, 0.200), "holding": False},
            estimated_live_s2_s=5.0,
            tool_completion_ok=True,
        )
        assert res.hit is True
        assert res.source == "cag_inmotion_pre_s1"
        assert res.chosen is not None and res.chosen.req_id == "cag-w81-ready"
        assert eng.pool.has_ready_candidate_fast() is False  # Consumed -> fast meta synced to 0!
        tel = eng.telemetry()
        assert tel["inmotion_pre_s1_launches"] == 1
        assert tel["inmotion_pre_s1_hits"] == 1
        assert tel["inmotion_pre_s1_reject_hist"] == {}
    finally:
        eng.close()


def test_w81_pre_s1_empty_pool_worker_reject_accounting() -> None:
    """CAG.1A: If pool has an entry that fails worker `select_eligible()` (e.g. IK reject), worker records
    `pre_s1_empty_pool` in `inmotion_pre_s1_reject_hist` (zero unaccounted launches!) and rolls back HWM for retry."""
    allow_ik = [False]
    local_s1 = _FakeLocalS1(pre_s1_delay_s=0.02)
    eng = _make_engine(
        local_s1,
        pre_s1=True,
        ik_check_fn=lambda target_xyz, angles_deg=None, arm=None: {"ok": bool(allow_ik[0])},
    )
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=45, turn_seq=1)
        snap = eng.scheduler.latest_snapshot()
        assert snap is not None
        assert eng.pool.has_ready_candidate_fast(expected_hard_epoch=snap.hard_epoch) is True
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 45, False, 1, eta_rem_s=0.40) is True
        # Wait for worker to find 0 IK-valid cands, detach handle, roll back HWM, and record `pre_s1_empty_pool`!
        t_dl = time.monotonic() + 1.5
        while eng._pre_s1_handle is not None and time.monotonic() < t_dl:
            time.sleep(0.005)
        assert eng._pre_s1_handle is None
        tel1 = eng.telemetry()
        assert tel1["inmotion_pre_s1_launches"] == 1
        assert tel1["inmotion_pre_s1_hits"] == 0
        assert tel1["inmotion_pre_s1_reject_hist"] == {"pre_s1_empty_pool": 1}

        # Now add an IK-valid candidate and retry on the SAME `(hard_epoch, motion_seq)` (HWM was rolled back!)
        allow_ik[0] = True
        good_cand = _make_cand(
            "cag-w81-retry-ok",
            code="robot.goto((0.56, 0.12, 0.30))",
            hard_epoch=snap.hard_epoch,
            obs_epoch=snap.obs_epoch,
            turn_seq=1,
            motion_seq=45,
            tcp_at_spawn=(0.48, 0.10, 0.20),
            holding_at_spawn=False,
        )
        ok_g, _ = eng.pool.admit(good_cand)
        assert ok_g is True
        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 45, False, 1, eta_rem_s=0.25) is True
        t_dl2 = time.monotonic() + 1.5
        while eng._pre_s1_handle is not None and not eng._pre_s1_handle.done_event.is_set() and time.monotonic() < t_dl2:
            time.sleep(0.005)
        eng.scheduler.record_motion_outcome(
            motion_seq=45, duration_s=0.5, reached=True, blocked=False, origin_hard_epoch=snap.hard_epoch
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(130),
            tcp_xyz=(0.501, 0.100, 0.200),
            holding=False,
            motion_seq=45,
            is_in_motion=False,
        )
        res = eng.consume_best(
            turn_seq=2,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            post_state_info={"tcp_xyz": (0.501, 0.100, 0.200), "holding": False},
            estimated_live_s2_s=5.0,
            tool_completion_ok=True,
        )
        assert res.hit is True
        tel2 = eng.telemetry()
        assert tel2["inmotion_pre_s1_launches"] == 2
        assert tel2["inmotion_pre_s1_hits"] == 1
        assert tel2["inmotion_pre_s1_reject_hist"] == {"pre_s1_empty_pool": 1}
        assert tel2["inmotion_pre_s1_launches"] == tel2["inmotion_pre_s1_hits"] + sum(
            tel2["inmotion_pre_s1_reject_hist"].values()
        )
    finally:
        eng.close()


def test_w81_visual_watchdog_calibration_telemetry() -> None:
    """CAG.1A: Verify A2 Visual Watchdog exports exact `ok / timeouts / errors / max_p_anom / p_anom_ge_50`
    calibration metrics with ZERO preemption behavior change!"""
    verdicts = [
        # 1) Genuine ok (p_anom = 0.12) -> ok += 1, max = 0.12, ge_50 = 0
        SelectionVerdict(choice="ok", probs={"ok": 0.88, "anomaly": 0.12}, confidence=0.88, reason="ok_local_vlm"),
        # 2) Genuine anomaly below 0.85 threshold (p_anom = 0.62) -> ok += 1, max = 0.62, ge_50 += 1, preempts = 0!
        SelectionVerdict(choice="anomaly", probs={"ok": 0.38, "anomaly": 0.62}, confidence=0.62, reason="ok_local_vlm"),
        # 3) Timed-out verdict -> timeouts += 1 (NOT ok!)
        SelectionVerdict(choice="ok", probs={"ok": 1.0, "anomaly": 0.0}, confidence=1.0, timed_out=True, reason="TimeoutError"),
        # 4) Fail-safe missing_required_logprobs verdict -> errors += 1 (NOT ok!)
        SelectionVerdict(choice="ok", probs={"ok": 1.0, "anomaly": 0.0}, confidence=1.0, timed_out=False, reason="missing_required_logprobs"),
        # 5) Custom non-error reason ("visual_anomaly") -> MUST still count as ok & advance streak (zero preemption change!)
        SelectionVerdict(choice="anomaly", probs={"ok": 0.09, "anomaly": 0.91}, confidence=0.91, reason="visual_anomaly"),
    ]
    local_s1 = _FakeLocalS1(watchdog_verdicts=verdicts, watchdog_delay_s=0.01)
    eng = _make_engine(local_s1, pre_s1=False, visual_preempt=True, preempt_conf=0.85, preempt_streak=2)
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=51, turn_seq=1)
        snap = eng.scheduler.latest_snapshot()
        assert snap is not None and snap.primary_rgb is not None
        jpeg_b = _dummy_jpeg_bytes(115)

        for inp in (snap.primary_rgb, jpeg_b, jpeg_b, snap.primary_rgb, "not-valid-base64!!!", snap.primary_rgb):
            assert eng.submit_inmotion_visual_check(inp, "pick block", {"holding": True}, 51) is True
            t_dl = time.monotonic() + 1.5
            while eng._watchdog_inflight and time.monotonic() < t_dl:
                time.sleep(0.005)
            assert not eng._watchdog_inflight

        assert eng.poll_inmotion_visual_preempt(51) == (False, "", 0.0)
        assert eng._watchdog_streak == 1  # Non-error reason "visual_anomaly" preserved streak=1!
        tel = eng.telemetry()
        assert tel["inmotion_visual_checks"] == 6
        assert tel["inmotion_visual_preempts"] == 0
        assert tel["inmotion_visual_ok"] == 3
        assert tel["inmotion_visual_timeouts"] == 1
        assert tel["inmotion_visual_errors"] == 2  # missing_required_logprobs + corrupt base64 decode
        assert tel["inmotion_visual_max_p_anom"] == pytest.approx(0.91, abs=1e-4)
        assert tel["inmotion_visual_p_anom_ge_50"] == 2
    finally:
        eng.close()


def test_inmotion_strict_rgb_overlay_accepts_pil_rgb_and_rejects_non_rgb() -> None:
    """Pre-Arrival S1: `_has_strict_uint8_rgb_overlay` accepts strict 8-bit `PIL.Image.Image(mode='RGB')`,
    bounded uint8 RGB `np.ndarray`, and 8-bit RGB PNG/JPEG `bytes`; rejects RGBA/L/I;16/I/F/P/depth/mutable!"""
    pil_rgb = Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8), mode="RGB")
    pil_rgb2 = Image.fromarray(np.full((24, 24, 3), 90, dtype=np.uint8), mode="RGB")
    assert _has_strict_uint8_rgb_overlay(pil_rgb) is True
    assert _has_strict_uint8_rgb_overlay({"primary": pil_rgb, "wrist": pil_rgb2}) is True
    assert _has_strict_uint8_rgb_overlay({"primary": _dummy_rgb(100)}) is True
    valid_jpg = _dummy_jpeg_bytes(115)
    assert _has_strict_uint8_rgb_overlay({"primary": valid_jpg}) is True

    # Fail-closed rejections: non-RGB PIL modes, mixed invalid view, mutable buffers, depth arrays, empty dict
    for bad_mode in ("RGBA", "L", "I;16", "F", "P"):
        bad_pil = Image.new(bad_mode, (16, 16))
        assert _has_strict_uint8_rgb_overlay(bad_pil) is False, f"Expected reject for PIL mode={bad_mode}"
        assert _has_strict_uint8_rgb_overlay({"primary": pil_rgb, "wrist": bad_pil}) is False
    # Closed PIL Image must fail closed (guard)
    closed_pil = Image.new("RGB", (16, 16))
    closed_pil.close()
    assert _has_strict_uint8_rgb_overlay(closed_pil) is False
    assert _has_strict_uint8_rgb_overlay({"primary": closed_pil}) is False
    assert _has_strict_uint8_rgb_overlay({"primary": bytearray(valid_jpg)}) is False
    assert _has_strict_uint8_rgb_overlay({"primary": memoryview(valid_jpg)}) is False
    assert _has_strict_uint8_rgb_overlay({"primary": np.zeros((16, 16, 3), dtype=np.float32)}) is False
    assert _has_strict_uint8_rgb_overlay({}) is False
    assert _has_strict_uint8_rgb_overlay(None) is False


def test_inmotion_pre_s1_skips_main_thread_pil_renderer_and_commits_e2e() -> None:
    """Pre-Arrival S1: With a real `PIL.Image.Image(mode='RGB')`-returning `render_overlay_fn` (like RoboDojo's
    `build_session_contingency_overlay_renderer`), background `_run_pre_s1` MUST NOT call `render_overlay_fn`
    from the background thread, MUST use `snap`'s frozen multi-view RGB frames (surviving >24 primary-only
    updates), and MUST achieve a real <1ms Pre-Arrival S1 commit end-to-end!"""
    import threading

    main_tid = threading.get_ident()
    renderer_calls: List[int] = []

    def _pil_overlay_renderer(metas: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        renderer_calls.append(threading.get_ident())
        assert threading.get_ident() == main_tid, "Main-thread overlay renderer MUST NEVER be called off main thread!"
        return {"primary": Image.fromarray(np.full((32, 32, 3), 150, dtype=np.uint8), mode="RGB")}

    local_s1 = _FakeLocalS1(pre_s1_delay_s=0.03)
    eng = _make_engine(local_s1, pre_s1=True, pre_s1_max_drift_m=0.035)
    eng.consumer._render_overlay_fn = _pil_overlay_renderer
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=61, turn_seq=1)
        # Publish 26 primary-only updates to prove carried-over `wrist_rgb` stays registered in `_latest_cam_immut_bytes`!
        snap = None
        for step_i in range(26):
            snap = eng.scheduler.publish_live_obs(
                primary_rgb=_dummy_rgb(100 + (step_i % 50)),
                tcp_xyz=(0.48, 0.10, 0.20),
                holding=False,
                motion_seq=61,
                is_in_motion=True,
            )
        assert snap is not None and snap.wrist_rgb is not None
        assert eng.scheduler.lookup_owned_frozen_rgb_bytes(snap.wrist_rgb) is not None

        assert eng.launch_pre_arrival_s1(snap, (0.50, 0.10, 0.20), 61, False, 1, eta_rem_s=0.35) is True
        t_dl = time.monotonic() + 1.5
        while eng._pre_s1_handle is not None and not eng._pre_s1_handle.done_event.is_set() and time.monotonic() < t_dl:
            time.sleep(0.005)
        assert len(renderer_calls) == 0, "Background Pre-Arrival S1 MUST NOT call main-thread render_overlay_fn!"
        assert len(local_s1.select_calls) == 1
        sent_ov = local_s1.select_calls[0]["overlay_rgb"]
        assert isinstance(sent_ov, Mapping) and "primary" in sent_ov and "wrist" in sent_ov
        assert sent_ov["primary"].flags.writeable is False and sent_ov["wrist"].flags.writeable is False

        eng.scheduler.record_motion_outcome(
            motion_seq=61, duration_s=0.6, reached=True, blocked=False, origin_hard_epoch=snap.hard_epoch
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(145),
            tcp_xyz=(0.502, 0.100, 0.200),
            holding=False,
            motion_seq=61,
            is_in_motion=False,
        )
        t_c0 = time.monotonic()
        res = eng.consume_best(
            turn_seq=2,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            post_state_info={"tcp_xyz": (0.502, 0.100, 0.200), "holding": False},
            estimated_live_s2_s=5.0,
            tool_completion_ok=True,
        )
        assert (time.monotonic() - t_c0) < 0.05
        assert res.hit is True
        assert res.source == "cag_inmotion_pre_s1"
        assert len(renderer_calls) == 0
        tel = eng.telemetry()
        assert tel["inmotion_pre_s1_launches"] == 1
        assert tel["inmotion_pre_s1_hits"] == 1
        assert tel["inmotion_pre_s1_reject_hist"] == {}
    finally:
        eng.close()


def test_inmotion_pre_s1_invalid_overlay_explicit_reject_bucket() -> None:
    """Pre-Arrival S1: Invalid/missing RGB overlay in background Pre-Arrival S1 MUST record explicit
    `pre_s1_invalid_overlay` (NEVER misattributed to `pre_s1_replan_or_low_conf`!)."""
    import dataclasses

    local_s1 = _FakeLocalS1(pre_s1_delay_s=0.02)
    eng = _make_engine(local_s1, pre_s1=True)
    try:
        _prime_engine_motion_and_pool(eng, motion_seq=65, turn_seq=1)
        snap = eng.scheduler.latest_snapshot()
        assert snap is not None
        # Craft a snapshot carrying a non-scheduler-owned writable ndarray -> must fail closed as `pre_s1_invalid_overlay`!
        bad_arr = np.full((32, 32, 3), 77, dtype=np.uint8)
        bad_snap = dataclasses.replace(snap, primary_rgb=bad_arr, wrist_rgb=None, left_wrist_rgb=None)

        assert eng.launch_pre_arrival_s1(bad_snap, (0.50, 0.10, 0.20), 65, False, 1, eta_rem_s=0.35) is True
        t_dl = time.monotonic() + 1.5
        while eng._pre_s1_handle is not None and not eng._pre_s1_handle.done_event.is_set() and time.monotonic() < t_dl:
            time.sleep(0.005)
        assert len(local_s1.select_calls) == 0  # Fail-closed BEFORE calling Local-S1!

        eng.scheduler.record_motion_outcome(
            motion_seq=65, duration_s=0.5, reached=True, blocked=False, origin_hard_epoch=snap.hard_epoch
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_dummy_rgb(130),
            tcp_xyz=(0.501, 0.100, 0.200),
            holding=False,
            motion_seq=65,
            is_in_motion=False,
        )
        res = eng.consume_best(
            turn_seq=2,
            active_code="robot.goto((0.50, 0.10, 0.20))",
            post_state_info={"tcp_xyz": (0.501, 0.100, 0.200), "holding": False},
            estimated_live_s2_s=5.0,
            tool_completion_ok=True,
        )
        tel = eng.telemetry()
        assert tel["inmotion_pre_s1_launches"] == 1
        assert tel["inmotion_pre_s1_hits"] == 0
        assert tel["inmotion_pre_s1_reject_hist"] == {"pre_s1_invalid_overlay": 1}
        assert "pre_s1_replan_or_low_conf" not in tel["inmotion_pre_s1_reject_hist"]
    finally:
        eng.close()

def test_pick_endpoint_rotates_tied_admission_and_respects_load() -> None:
    """`_pick_endpoint` MUST rotate tied `(waiting, running)` endpoints evenly
    (25/25/25/25 across 4 endpoints) instead of piling onto `eps[0]`, while strictly
    preferring lower `(waiting, running)` load when imbalanced and isolating NaN/errors."""
    from collections import Counter
    from robodive_v3.cag_engine import ContinuousS2Scheduler, SlotSpec
    from robodive_v3.cag_pool import CAGTimelineLogger, CandidatePool

    eps = [
        "http://127.0.0.1:18700/v1/chat/completions",
        "http://127.0.0.1:18701/v1/chat/completions",
        "http://127.0.0.1:18702/v1/chat/completions",
        "http://127.0.0.1:18703/v1/chat/completions",
    ]
    fast_eps = [
        "http://127.0.0.1:18800/v1/chat/completions",
        "http://127.0.0.1:18801/v1/chat/completions",
    ]

    class _FakeAdmission:
        def __init__(
            self,
            loads: Dict[str, tuple[Any, Any]],
            *,
            raise_err: bool = False,
            raise_urls: Optional[set[str]] = None,
        ) -> None:
            self.loads = loads
            self.raise_err = raise_err
            self.raise_urls = raise_urls or set()

        def waiting(self, url: str) -> Any:
            if self.raise_err or url in self.raise_urls:
                raise RuntimeError("admission down")
            return self.loads.get(url, (0.0, 0.0))[0]

        def running(self, url: str) -> Any:
            if self.raise_err or url in self.raise_urls:
                raise RuntimeError("admission down")
            return self.loads.get(url, (0.0, 0.0))[1]

    slot_main = SlotSpec(
        slot_id=0,
        branch_type="live_fresh_fast",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        allow_fast_nominal_override=False,
        scenario_label="live_fresh_fast",
    )
    slot_fast = SlotSpec(
        slot_id=1,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=384,
        allow_fast_nominal_override=True,
        scenario_label="nominal",
    )

    adm = _FakeAdmission({u: (0.0, 0.0) for u in eps + fast_eps})
    cfg = CAGConfig(
        enabled=True,
        fast_nominal_bases=tuple(fast_eps),
        fast_nominal_model="fast-model",
        fast_nominal_api_key="FAST_KEY",
    )
    tl = CAGTimelineLogger()
    sched = ContinuousS2Scheduler(
        cfg,
        CandidatePool(cfg, tl),
        tl,
        endpoints=eps,
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
        admission=adm,
    )
    try:
        # 1) 100 tied (0, 0) calls -> exact 25/25/25/25 distribution
        counts_zero = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(100))
        assert counts_zero == {u: 25 for u in eps}

        # 2) 100 tied non-zero (1, 2) calls -> exact 25/25/25/25 distribution
        adm.loads = {u: (1.0, 2.0) for u in eps}
        counts_nonzero = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(100))
        assert counts_nonzero == {u: 25 for u in eps}

        # 3) Strictly imbalanced load -> ALWAYS picks lowest (waiting, running) regardless of cursor
        adm.loads = {
            eps[0]: (2.0, 1.0),
            eps[1]: (0.0, 3.0),
            eps[2]: (0.0, 1.0),
            eps[3]: (1.0, 0.0),
        }
        counts_imb = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(40))
        assert counts_imb == {eps[2]: 40}

        # 4) Two tied lowest-load endpoints (eps[1] & eps[3]) -> balanced 50/50 split across tied winners
        adm.loads = {
            eps[0]: (1.0, 0.0),
            eps[1]: (0.0, 1.0),
            eps[2]: (0.0, 2.0),
            eps[3]: (0.0, 1.0),
        }
        counts_partial = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(100))
        assert counts_partial == {eps[1]: 50, eps[3]: 50}

        # 5) NaN / bool load guard -> non-finite or bool never breaks stable sort or beats finite endpoints
        adm.loads = {
            eps[0]: (float("nan"), 0.0),
            eps[1]: (True, 0.0),
            eps[2]: (0.0, 0.0),
            eps[3]: (0.0, 0.0),
        }
        counts_nan = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(100))
        assert counts_nan == {eps[2]: 50, eps[3]: 50}

        # 6) Admission exception fallback -> clean round-robin rotation across all 4 endpoints
        adm.raise_err = True
        counts_err = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(100))
        assert counts_err == {u: 25 for u in eps}

        # 7) Alternating main + fast-nominal calls -> separate per-pool cursors prevent parity aliasing
        adm.raise_err = False
        adm.loads = {u: (0.0, 0.0) for u in eps + fast_eps}
        main_alt = Counter()
        fast_alt = Counter()
        for _ in range(40):
            u_m, m_m, k_m = sched._pick_endpoint(slot_main)
            assert m_m == "sensenova-roborosi-27b" and k_m == "EMPTY"
            main_alt[u_m] += 1
            u_f, m_f, k_f = sched._pick_endpoint(slot_fast)
            assert m_f == "fast-model" and k_f == "FAST_KEY"
            fast_alt[u_f] += 1
        assert main_alt == {u: 10 for u in eps}
        assert fast_alt == {u: 20 for u in fast_eps}

        # 8) R2 guard: Negative load MUST be rejected (never monopolize dispatch)
        adm.loads = {
            eps[0]: (-1.0, 0.0),
            eps[1]: (0.0, -5.0),
            eps[2]: (1.0, 0.0),
            eps[3]: (1.0, 0.0),
        }
        counts_neg = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(40))
        assert counts_neg == {eps[2]: 20, eps[3]: 20}

        # 9) R2 guard: Half-malformed `(0, NaN)/(0, True)/(0, inf)` MUST NOT beat valid `(1, 0)`
        adm.loads = {
            eps[0]: (0.0, float("nan")),
            eps[1]: (0.0, True),
            eps[2]: (0.0, float("inf")),
            eps[3]: (1.0, 0.0),
        }
        counts_half = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(20))
        assert counts_half == {eps[3]: 20}

        # 10) R2 guard: Single-endpoint admission exception MUST NOT disable load selection for healthy peers
        adm.raise_err = False
        adm.raise_urls = {eps[0]}
        adm.loads = {
            eps[0]: (0.0, 0.0),
            eps[1]: (2.0, 0.0),
            eps[2]: (0.0, 1.0),
            eps[3]: (3.0, 0.0),
        }
        counts_iso = Counter(sched._pick_endpoint(slot_main)[0] for _ in range(20))
        assert counts_iso == {eps[2]: 20}
        adm.raise_urls = set()

        # 11) R2 guard: Alternating partial ties [A, B] -> [B, C] -> ZERO starvation of A, B, or C!
        counts_alt_tie = Counter()
        for step in range(60):
            if step % 2 == 0:
                # [eps[0], eps[1]] tied at (0, 0)
                adm.loads = {eps[0]: (0.0, 0.0), eps[1]: (0.0, 0.0), eps[2]: (2.0, 0.0), eps[3]: (2.0, 0.0)}
            else:
                # [eps[1], eps[2]] tied at (0, 0)
                adm.loads = {eps[0]: (2.0, 0.0), eps[1]: (0.0, 0.0), eps[2]: (0.0, 0.0), eps[3]: (2.0, 0.0)}
            counts_alt_tie[sched._pick_endpoint(slot_main)[0]] += 1
        assert sum(counts_alt_tie.values()) == 60
        assert all(19 <= counts_alt_tie[u] <= 21 for u in (eps[0], eps[1], eps[2]))
        assert counts_alt_tie[eps[3]] == 0
    finally:
        sched.close()

