"""Unit & concurrency tests for v3.9 Continuous Asynchronous Generation (CAG)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_engine import (
    CAGConfig,
    CAGCandidate,
    CAGEngine,
    CAGTimelineLogger,
    CandidatePool,
    ContinuousS1Consumer,
    ContinuousS2Scheduler,
    DEFAULT_SLOT_MATRIX,
    LiveObsSnapshot,
    MACRO_CHUNK_GUIDANCE,
)
from robodive_v3.decision2 import SelectionVerdict
from robodive_v3.gateway import AgenticRtcGateway
from robodive_v3.runner import PreemptibleSessionProxy


_SAMPLE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run Python code in robot REPL.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]


def _make_conv_wire() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You control a robot arm using python tool calls."},
        {"role": "user", "content": "Task: place the block onto the plate."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "python", "arguments": json.dumps({"code": "robot.find('block')"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Thing#1 at [0.10, 0.05, 0.20]"},
    ]


def _make_reply(code: str, *, req_id: str = "r0", reasoning: str = "") -> Reply:
    tc = {
        "id": f"{req_id}_tc0",
        "type": "function",
        "function": {"name": "python", "arguments": json.dumps({"code": code})},
    }
    return Reply(
        text="",
        calls=[tc],
        finish_reason="tool_calls",
        usage={"prompt": 120, "completion": 30, "reasoning": (len(reasoning) // 4 if reasoning else 0)},
        reasoning=(reasoning or None),
        attempts=1,
        seconds=0.1,
        raw_message={"role": "assistant", "content": "", "tool_calls": [tc]},
    )


def _sse_tool_response(code: str, *, reasoning: str = "", prompt_tok: int = 200, comp_tok: int = 40) -> bytes:
    chunks: List[str] = []
    if reasoning:
        chunks.append(
            "data: "
            + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}]})
            + "\n\n"
        )
    chunks.append(
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_0",
                                    "type": "function",
                                    "function": {"name": "python", "arguments": json.dumps({"code": code})},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            }
        )
        + "\n\n"
    )
    chunks.append(
        "data: "
        + json.dumps(
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": comp_tok,
                    "completion_tokens_details": {"reasoning_tokens": (len(reasoning) // 4 if reasoning else 0)},
                },
            }
        )
        + "\n\n"
    )
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


class _FakeS1:
    def __init__(self, choice: str = "opt_a", probs: Optional[Dict[str, float]] = None, raise_exc: bool = False) -> None:
        self.choice = choice
        self.probs = probs or {choice: 0.96, "none_replan": 0.04}
        self.raise_exc = raise_exc
        self.calls: List[Dict[str, Any]] = []
        self.config = SimpleNamespace(backend="local_vllm")

    async def select_contingency(
        self,
        task_description: str,
        executed_action_summary: str,
        options: Any,
        *,
        overlay_rgb: Any = None,
        post_state_summary: str = "",
        timeout_s: Optional[float] = None,
    ) -> SelectionVerdict:
        self.calls.append(
            {
                "task_description": task_description,
                "executed_action_summary": executed_action_summary,
                "options": list(options),
                "overlay_rgb": overlay_rgb,
                "post_state_summary": post_state_summary,
                "timeout_s": timeout_s,
            }
        )
        if self.raise_exc:
            raise RuntimeError("s1_boom")
        return SelectionVerdict(
            choice=self.choice,
            confidence=float(self.probs.get(self.choice, 0.0)),
            probs=dict(self.probs),
            latency_ms=12.0,
            reason="mock",
        )


def _make_cand(
    req_id: str,
    code: str,
    *,
    branch_type: str = "live_fresh_fast",
    scenario_label: str = "live_fresh_fast",
    obs_epoch: int = 1,
    hard_epoch: int = 0,
    done_ts: Optional[float] = None,
    obs_ts: Optional[float] = None,
    tcp_at_spawn: Optional[Tuple[float, float, float]] = (0.0, 0.0, 0.30),
    holding_at_spawn: Optional[bool] = False,
    arms_holding_at_spawn: Optional[Dict[str, Optional[bool]]] = None,
) -> CAGCandidate:
    from robodive_v3.contingency import _extract_visual_trigger, extract_structured_actions

    now = time.monotonic()
    return CAGCandidate(
        req_id=req_id,
        slot_id=0,
        model="27b",
        endpoint="http://127.0.0.1:8000/v1",
        branch_type=branch_type,
        scenario_label=scenario_label,
        obs_epoch=obs_epoch,
        hard_epoch=hard_epoch,
        motion_seq=1,
        turn_seq=2,
        spawn_ts=now - 0.5,
        first_tok_ts=now - 0.3,
        done_ts=(now if done_ts is None else done_ts),
        obs_ts=(now if obs_ts is None else obs_ts),
        rgb_ts=(now if obs_ts is None else obs_ts),
        expected_tcp=None,
        tcp_at_spawn=tcp_at_spawn,
        holding_at_spawn=holding_at_spawn,
        arms_holding_at_spawn=arms_holding_at_spawn,
        trigger=_extract_visual_trigger(code)[0],
        code=code,
        reply=_make_reply(code, req_id=req_id),
        kind="action",
        actions=list(extract_structured_actions(code)),
        prompt_tokens=150,
        completion_tokens=30,
        reasoning_tokens=40 if branch_type.startswith("live_fresh") else 0,
    )


def test_cag_scheduler_staggered_concurrency_and_slot_diversity() -> None:
    """Clock 1 maintains multiple staggered S2 slots concurrently in-flight without waiting for S1/S0."""
    active_count = 0
    max_concurrent = 0
    seen_slots: List[str] = []
    lock = threading.Lock()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active_count, max_concurrent
        body = json.loads(request.content.decode("utf-8"))
        tail_txt = body["messages"][-1]["content"][0]["text"]
        with lock:
            active_count += 1
            max_concurrent = max(max_concurrent, active_count)
            seen_slots.append(tail_txt)
            idx = len(seen_slots)
        try:
            await asyncio.sleep(0.22)
        finally:
            with lock:
                active_count -= 1
        z = round(0.15 + 0.03 * (idx % 4), 3)
        code = f"# TRIGGER: block aligned\nrobot.goto([0.10, 0.05, {z}], pitch=85, yaw=0, roll=0)"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_tool_response(code, reasoning="checking alignment carefully"),
        )

    cfg = CAGConfig(enabled=True, concurrency=4, stagger_s=0.05, ttl_s=10.0, max_obs_age_s=10.0)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="test-key",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        eng.scheduler.update_conversation_context(_make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1, active_code="")
        eng.scheduler.publish_live_obs(
            primary_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
            tcp_xyz=(0.0, 0.0, 0.30),
            holding=False,
            is_in_motion=True,
        )
        eng.scheduler.arm()

        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and eng.pool.size() < 4:
            time.sleep(0.03)

        assert max_concurrent >= 2, f"Expected concurrent staggered S2 slots, got max_concurrent={max_concurrent}"
        assert eng.pool.size() >= 3
        stats = eng.telemetry()
        assert stats["cag_spawned"] >= 4
        assert stats["cag_completed"] >= 3
        assert stats["cag_avg_s2_inflight"] >= 1.5

        recs = eng.timeline.records()
        s2_events = {r["event"] for r in recs if r["lane"] == "s2"}
        assert {"spawn", "first_tok", "done"}.issubset(s2_events)
        branches = {r["branch_type"] for r in recs if r["lane"] == "s2" and r["event"] == "spawn"}
        assert {"live_fresh_fast", "live_fresh_deep", "contingency_nominal"}.issubset(branches)
    finally:
        eng.close()


def test_cag_synthetic_turn_t_minus_1_and_kv_prefix_preserved() -> None:
    """Slot prompt preserves conv_wire prefix verbatim and injects synthetic Turn-(t-1) when active_code is executing."""
    cfg = CAGConfig(enabled=True, macro_chunk=True)
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(cfg, pool, tl, endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="k")

    conv = _make_conv_wire()
    active_code = "robot.goto([0.10, 0.05, 0.25], pitch=85, yaw=0, roll=0)"
    snap = LiveObsSnapshot(
        obs_epoch=2,
        conv_wire=tuple(conv),
        tools=tuple(_SAMPLE_TOOLS),
        active_code=active_code,
        active_summary="goto([0.100, 0.050, 0.250])",
        tcp_xyz=(0.05, 0.02, 0.28),
        holding=False,
    )
    msgs = sched._build_slot_messages(snap, DEFAULT_SLOT_MATRIX[0])
    # Prefix matches conv_wire byte-for-byte
    assert msgs[: len(conv)] == conv
    # Synthetic Turn-(t-1) injected right after conv_wire
    assert msgs[len(conv)]["role"] == "assistant"
    assert active_code in msgs[len(conv)]["tool_calls"][0]["function"]["arguments"]
    assert msgs[len(conv) + 1]["role"] == "tool"
    assert msgs[-1]["role"] == "user"
    assert MACRO_CHUNK_GUIDANCE in msgs[-1]["content"][0]["text"]

    # If conv_wire already ends with assistant(active_code) + tool, do NOT double-inject
    conv_with_active = list(conv) + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": active_code})}}
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "Move: reached"},
    ]
    snap2 = LiveObsSnapshot(obs_epoch=3, conv_wire=tuple(conv_with_active), tools=tuple(_SAMPLE_TOOLS), active_code=active_code)
    msgs2 = sched._build_slot_messages(snap2, DEFAULT_SLOT_MATRIX[0])
    assert len(msgs2) == len(conv_with_active) + 1


def test_cag_pool_admission_and_eviction_guards() -> None:
    """Pre-pool AST/syntax/action guards and main-thread TTL, holding-flip, TCP-drift, IK, and 3D dedup."""
    cfg = CAGConfig(enabled=True, ttl_s=4.0, max_obs_age_s=6.0, max_tcp_drift_m=0.10)
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)

    # Pre-pool rejections
    assert pool.admit(_make_cand("bad_syn", "robot.goto([0.1,"))[0] is False
    assert pool.admit(_make_cand("bad_perc", "robot.look()"))[0] is False
    assert pool.admit(_make_cand("bad_fin", "robot.finish()"))[0] is False
    assert pool.admit(_make_cand("bad_api", "robot.goto([0.1, 0.0, 0.2], gripper='close')"))[0] is False
    assert pool.admit(_make_cand("bad_hold_attr", "m = robot.goto([0.1, 0.0, 0.2])\nprint(m.holding)"))[0] is False

    now = time.monotonic()
    # Admissible candidates testing each eviction reason
    c_good1 = _make_cand("good1", "# TRIGGER: ready\nrobot.goto([0.10, 0.05, 0.22], pitch=85, yaw=0, roll=0)", obs_epoch=3)
    c_dup = _make_cand("dup1", "# TRIGGER: ready\nrobot.goto([0.102, 0.051, 0.221], pitch=85, yaw=0, roll=0)", obs_epoch=2)
    c_good2 = _make_cand("good2", "# TRIGGER: alt\nrobot.goto([0.22, 0.05, 0.22], pitch=85, yaw=0, roll=0)", obs_epoch=2)
    c_ttl = _make_cand("old_ttl", "robot.goto([0.30, 0.05, 0.22])", done_ts=now - 10.0)
    c_drift = _make_cand("drift", "robot.goto([0.32, 0.05, 0.22])", tcp_at_spawn=(0.50, 0.50, 0.30))
    c_flip = _make_cand("flip", "robot.goto([0.34, 0.05, 0.22])", holding_at_spawn=True)
    c_dual_flip = _make_cand(
        "dual_flip", "robot.goto([0.35, 0.05, 0.22])", arms_holding_at_spawn={"left": True, "right": False}
    )
    c_ik_bad = _make_cand("ik_bad", "robot.goto([0.99, 0.99, 0.99])")

    for c in (c_good1, c_dup, c_good2, c_ttl, c_drift, c_flip, c_dual_flip, c_ik_bad):
        assert pool.admit(c)[0] is True

    snap = LiveObsSnapshot(
        obs_epoch=4,
        hard_epoch=0,
        tcp_xyz=(0.0, 0.0, 0.30),
        holding=False,
        arms_holding={"left": False, "right": False},
    )

    def ik_check(xyz: Any, angles: Any = None, arm: Any = None) -> Dict[str, Any]:
        return {"ok": float(xyz[0]) < 0.8}

    chosen, raw_sz = pool.select_eligible(snap, ik_check_fn=ik_check)
    assert raw_sz == 8
    ids = [c.req_id for c in chosen]
    # c_good1 and c_good2 survive; c_dup deduped (<1.5cm from c_good1); all invalid evicted!
    assert ids == ["good1", "good2"]
    st = pool.stats()
    assert st["cag_api_rejected"] == 2
    assert st["cag_ik_rejected"] == 1
    assert st["cag_spatial_dedup_dropped"] >= 1
    ev_hist = st["cag_pool_eviction_hist"]
    assert ev_hist.get("ttl_expired", 0) == 1
    assert ev_hist.get("tcp_drift", 0) == 1
    assert ev_hist.get("holding_flipped", 0) == 2
    assert ev_hist.get("ik_unreachable", 0) == 1


def test_cag_hard_invalidation_cancels_only_stale_inflight() -> None:
    """invalidate_hard() cancels stale in-flight tasks & logs cancel; normal obs publish does NOT cancel."""
    started = threading.Event()
    call_epochs: List[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        txt = body["messages"][-1]["content"][0]["text"]
        ep = int(txt.split("obs_epoch=")[1].split(" ")[0])
        call_epochs.append(ep)
        started.set()
        if ep <= 2:
            await asyncio.sleep(5.0)  # will be cancelled by invalidate_hard
        else:
            await asyncio.sleep(0.05)
        code = "# TRIGGER: ok\nrobot.goto([0.10, 0.05, 0.20])"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool_response(code))

    cfg = CAGConfig(enabled=True, concurrency=2, stagger_s=0.05)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        eng.scheduler.update_conversation_context(_make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1)
        eng.scheduler.publish_live_obs(tcp_xyz=(0.0, 0.0, 0.30))  # obs_epoch=1
        eng.scheduler.arm()
        assert started.wait(timeout=1.5)

        # Normal obs publish (obs_epoch=2) MUST NOT cancel in-flight
        eng.scheduler.publish_live_obs(tcp_xyz=(0.01, 0.0, 0.30))
        time.sleep(0.08)
        assert eng.telemetry()["cag_cancelled"] == 0

        # Hard invalidation (perception op) bumps hard_epoch=1, pauses spawning until fresh context arrives, and cancels stale in-flight!
        eng.on_non_motion_op("find")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and eng.telemetry()["cag_cancelled"] < 1:
            time.sleep(0.03)
        assert eng.telemetry()["cag_cancelled"] >= 1
        # Confirm paused while context_invalidated is True (no spawn with stale conv_wire)
        spawned_while_invalid = eng.telemetry()["cag_spawned"]
        time.sleep(0.12)
        assert eng.telemetry()["cag_spawned"] == spawned_while_invalid

        # Fresh conversation context + RGB resumes spawning on hard_epoch=1
        eng.scheduler.update_conversation_context(_make_conv_wire(), _SAMPLE_TOOLS, turn_seq=2)
        eng.scheduler.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.01, 0.0, 0.30))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and eng.pool.size() < 1:
            time.sleep(0.03)

        st = eng.telemetry()
        assert st["cag_cancelled"] >= 1
        assert eng.pool.size() >= 1
        assert any(r["lane"] == "s2" and r["event"] == "cancel" for r in eng.timeline.records())
    finally:
        eng.close()


def test_cag_consumer_hit_fresh_and_nomgate_non_nominal() -> None:
    """Verify hit_fresh passes 0.75/0.45 while non-nominal contingencies enforce strict 0.92/0.75 NomGate."""
    cfg = CAGConfig(enabled=True, min_prob=0.75, min_margin=0.45, non_nominal_min_prob=0.92, non_nominal_min_margin=0.75)
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(cfg, pool, tl, endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="k")
    sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False)

    # 1. Non-nominal contingency with conf=0.86 (< 0.92 NomGate) -> BLOCKED (low_conf)
    c_mis = _make_cand(
        "mis1",
        "# TRIGGER: short\nrobot.goto([0.10, 0.05, 0.21])",
        branch_type="contingency_misalign",
        scenario_label="minor_misalignment",
        obs_epoch=1,
    )
    pool.admit(c_mis)
    s1_low = _FakeS1(choice="opt_a", probs={"opt_a": 0.86, "none_replan": 0.14})
    cons = ContinuousS1Consumer(
        cfg, sched, pool, tl, decision2_client=s1_low, ik_check_fn=lambda *_a, **_k: {"reachable": True}
    )
    res_low = cons.select_or_join(turn_seq=2, estimated_live_s2_s=6.0)
    assert res_low.hit is False
    assert res_low.decision == "low_conf"
    assert len(res_low.reusable_candidates) == 1

    # 2. Same non-nominal contingency with conf=0.95, margin=0.90 -> HIT (hit_contingency)
    cons._d2 = _FakeS1(choice="opt_a", probs={"opt_a": 0.95, "none_replan": 0.05})
    res_hi = cons.select_or_join(turn_seq=3, estimated_live_s2_s=6.0)
    assert res_hi.hit is True
    assert res_hi.decision == "hit_contingency"
    assert res_hi.source == "cag_hit_contingency"

    # 3. Fresh candidate with conf=0.82, margin=0.64 -> HIT (hit_fresh), even though stale_consec is already at cap!
    c_fresh = _make_cand("fr1", "# TRIGGER: aligned\nrobot.goto([0.12, 0.05, 0.18])", branch_type="live_fresh_fast", obs_epoch=2)
    pool.admit(c_fresh)
    cons._d2 = _FakeS1(choice="opt_a", probs={"opt_a": 0.82, "none_replan": 0.18})
    res_fr = cons.select_or_join(turn_seq=4, post_state_info={"tcp_xyz": (0.05, 0.0, 0.30)}, estimated_live_s2_s=6.0)
    assert res_fr.hit is True
    assert res_fr.decision == "hit_fresh"
    assert res_fr.wall_saved_s > 4.0


def test_cag_empty_pool_joins_earliest_inflight_and_skips_ik_reject() -> None:
    """On empty pool, Consumer waits up to join_wait_s and loops past an IK-rejected arrival to join the next healthy slot."""
    req_n = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal req_n
        req_n += 1
        my_n = req_n
        if my_n == 1:
            await asyncio.sleep(0.10)
            code = "# TRIGGER: bad_ik\nrobot.goto([0.99, 0.99, 0.99])"
        else:
            await asyncio.sleep(0.24)
            code = "# TRIGGER: good_ik\nrobot.goto([0.15, 0.05, 0.22])"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool_response(code))

    cfg = CAGConfig(enabled=True, concurrency=2, stagger_s=0.05, join_wait_s=1.5)
    s1 = _FakeS1(choice="opt_a", probs={"opt_a": 0.96, "none_replan": 0.04})
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        decision2_client=s1,
        ik_check_fn=lambda xyz, angles=None, arm=None: {"ok": float(xyz[0]) < 0.8},
        async_transport=httpx.MockTransport(handler),
    )
    try:
        eng.scheduler.update_conversation_context(_make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1)
        eng.scheduler.publish_live_obs(
            primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False
        )
        eng.scheduler.arm()
        # Wait briefly so both slots are spawned and in-flight while pool is still empty
        time.sleep(0.08)
        res = eng.consumer.select_or_join(turn_seq=2, estimated_live_s2_s=5.0)
        assert res.hit is True
        assert res.decision == "joined_inflight"
        assert res.chosen is not None
        assert "0.15" in res.chosen.code
        assert eng.pool.stats()["cag_ik_rejected"] >= 1
    finally:
        eng.close()


def test_cag_replan_joins_newer_live_fresh_candidate() -> None:
    """When S1 chooses none_replan, Consumer joins any newer obs_epoch live_fresh in-flight slot as head-start."""
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.18)
        code = "# TRIGGER: fresh_replan\nrobot.goto([0.18, 0.02, 0.20])"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool_response(code))

    cfg = CAGConfig(enabled=True, concurrency=2, stagger_s=0.05, replan_join_wait_s=1.5)
    s1 = _FakeS1(choice="none_replan", probs={"opt_a": 0.10, "none_replan": 0.90})
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        decision2_client=s1,
        ik_check_fn=lambda *_a, **_k: {"reachable": True},
        async_transport=httpx.MockTransport(handler),
    )
    try:
        # Put an older obs_epoch=1 candidate in pool
        eng.pool.admit(_make_cand("old1", "robot.goto([0.10, 0.05, 0.25])", obs_epoch=1))
        eng.scheduler.update_conversation_context(_make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1)
        # Publish newer obs_epoch=2 and arm so slot 0 spawns on obs_epoch=2
        eng.scheduler.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False)
        eng.scheduler.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.02, 0.0, 0.30), holding=False)
        eng.scheduler.arm()
        time.sleep(0.06)

        res = eng.consumer.select_or_join(turn_seq=2, estimated_live_s2_s=5.0)
        assert res.hit is False
        assert res.decision == "replan"
        assert len(res.reusable_candidates) >= 1
        assert all(c.obs_epoch >= 2 and c.is_fresh for c in res.reusable_candidates)
    finally:
        eng.close()


def test_cag_consec_caps_and_zero_progress_reset() -> None:
    """2 consecutive zero-progress turns (<1.5cm) trigger consec_cap safety reset to live S2."""
    cfg = CAGConfig(enabled=True, max_stale_consec=1, max_fresh_consec=4)
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(cfg, pool, tl, endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="k")
    sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False)
    cons = ContinuousS1Consumer(
        cfg, sched, pool, tl, decision2_client=_FakeS1(), ik_check_fn=lambda *_a, **_k: {"reachable": True}
    )

    for i in range(3):
        pool.admit(_make_cand(f"f{i}", f"robot.goto([0.{10+i}, 0.05, 0.20])", obs_epoch=i + 1))

    # Turn 1 sets baseline tcp=(0.0, 0.0, 0.30) -> hit
    r1 = cons.select_or_join(turn_seq=2, post_state_info={"tcp_xyz": (0.0, 0.0, 0.30)})
    assert r1.hit is True
    # Turn 2 zero progress (<1.5cm) -> streak=1, still allowed
    r2 = cons.select_or_join(turn_seq=3, post_state_info={"tcp_xyz": (0.005, 0.0, 0.30)})
    assert r2.hit is True
    # Turn 3 second consecutive zero progress -> consec_cap reset!
    r3 = cons.select_or_join(turn_seq=4, post_state_info={"tcp_xyz": (0.008, 0.0, 0.30)})
    assert r3.hit is False
    assert r3.decision == "consec_cap"


def test_cag_hard_rgb_gate_blocks_blind_s1() -> None:
    """F08 Hard RGB Gate: Consumer NEVER invokes S1 when neither overlay_rgb nor live RGB frames exist (incl. empty dicts)."""
    cfg = CAGConfig(enabled=True)
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(cfg, pool, tl, endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="k")
    sched.publish_live_obs(tcp_xyz=(0.0, 0.0, 0.30), holding=False)
    pool.admit(_make_cand("c1", "robot.goto([0.10, 0.05, 0.20])", obs_epoch=0))
    s1 = _FakeS1()
    cons = ContinuousS1Consumer(
        cfg,
        sched,
        pool,
        tl,
        decision2_client=s1,
        render_contingency_overlay_fn=lambda _m: {"primary": None, "wrist": np.zeros((0, 0, 3), dtype=np.uint8)},
        ik_check_fn=lambda *_a, **_k: {"reachable": True},
    )
    res = cons.select_or_join(turn_seq=2)
    assert res.hit is False
    assert res.decision == "no_rgb_images"
    assert len(s1.calls) == 0


def test_cag_astra_hardening_invariants(tmp_path: Path) -> None:
    """Verify P0-01/02, P1-01/02/04/07/08/09/10/11/12/19, and runner passive-op exception hard invalidation."""
    # P0-01: Hardlink target & symlinked parent dir rejected
    tl = CAGTimelineLogger()
    hard_src = tmp_path / "other.txt"
    hard_src.write_text("x", encoding="utf-8")
    hl_dir = tmp_path / "hl"
    hl_dir.mkdir()
    import os as _os
    _os.link(hard_src, hl_dir / "cag_timeline.jsonl")
    with pytest.raises(RuntimeError):
        tl.write_jsonl(hl_dir)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(tmp_path)
    with pytest.raises(RuntimeError):
        tl.write_jsonl(sym_parent)

    # P0-02: Unsanitized secret-bearing reason maps to safe enum
    cfg = CAGConfig(enabled=False)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        ik_check_fn=lambda *_a, **_k: {"reachable": True},
    )
    eng.pool.admit(_make_cand("s1", "robot.goto([0.1, 0.0, 0.2])"))
    eng.on_motion_exception("http://user:TOPSECRET@evil/path?token=LEAK")
    raw_recs = json.dumps(eng.timeline.records())
    assert "TOPSECRET" not in raw_recs and "LEAK" not in raw_recs
    assert any(r.get("status") == "exception" for r in eng.timeline.records())

    # P1-01 & P1-02: RGB array deep-copied; state-only publish does NOT refresh rgb_ts
    buf = np.ones((16, 16, 3), dtype=np.uint8) * 42
    s_rgb = eng.scheduler.publish_live_obs(primary_rgb=buf, tcp_xyz=(0.0, 0.0, 0.30))
    buf[:] = 0
    assert int(s_rgb.primary_rgb[0, 0, 0]) == 42
    t_rgb = s_rgb.rgb_ts
    time.sleep(0.02)
    s_state_only = eng.scheduler.publish_live_obs(tcp_xyz=(0.01, 0.0, 0.30))
    assert s_state_only.rgb_ts == t_rgb and s_state_only.obs_ts > t_rgb

    # P1-04: stop() callback reading latest_snapshot() during wait_for_inflight_join must not deadlock
    called_stop = False
    def _reentrant_stop() -> bool:
        nonlocal called_stop
        called_stop = True
        _ = eng.scheduler.latest_snapshot()
        return True
    ok_j, _sq, _dt = eng.scheduler.wait_for_inflight_join(0, 0.5, stop=_reentrant_stop)
    assert called_stop is True and ok_j is False

    # P1-08: Multi-tool Reply where 2nd call has invalid API is rejected pre-pool
    tc_ok = {"id": "a", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto([0.1,0,0.2])"})}}
    tc_bad = {"id": "b", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto([0.1,0,0.2], gripper='close')"})}}
    c_multi = _make_cand("multi_bad", "robot.goto([0.1,0,0.2])")
    c_multi.reply = Reply(text="", calls=[tc_ok, tc_bad], finish_reason="tool_calls", usage={})
    assert eng.pool.admit(c_multi)[0] is False

    # P1-09 & P1-10: Dual-arm arms_tcp drift rejected; IK exception fails closed
    c_dual = _make_cand("dual_drift", "robot.goto('left', [0.1, 0.0, 0.2])", hard_epoch=eng.scheduler.latest_snapshot().hard_epoch)
    c_dual.arms_tcp_at_spawn = {"left": (0.0, 0.0, 0.30), "right": (0.0, 0.0, 0.30)}
    assert eng.pool.admit(c_dual)[0] is True
    snap_drift = LiveObsSnapshot(
        obs_epoch=10,
        hard_epoch=c_dual.hard_epoch,
        arms_tcp={"left": (0.40, 0.0, 0.30), "right": (0.0, 0.0, 0.30)},
    )
    elig_d, _ = eng.pool.select_eligible(snap_drift)
    assert elig_d == []

    c_ik = _make_cand("ik_exc", "robot.goto([0.1, 0.0, 0.2])", hard_epoch=c_dual.hard_epoch)
    assert eng.pool.admit(c_ik)[0] is True
    def _boom_ik(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("ik_solver_crash")
    elig_ik, _ = eng.pool.select_eligible(LiveObsSnapshot(obs_epoch=10, hard_epoch=c_dual.hard_epoch, holding=False), ik_check_fn=_boom_ik)
    assert elig_ik == [] and eng.pool.stats()["cag_ik_rejected"] >= 1

    # P1-11 & P1-19: NaN S1 prob rejected as s1_error; invalidation during S1 rejected in consume()
    c_live = _make_cand("live_ok", "robot.goto([0.12, 0.0, 0.20])", hard_epoch=c_dual.hard_epoch, obs_epoch=2)
    assert eng.pool.admit(c_live)[0] is True
    eng.scheduler.publish_live_obs(primary_rgb=np.ones((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False)
    eng.consumer._d2 = _FakeS1(choice="opt_a", probs={"opt_a": float("nan")})
    r_nan = eng.consumer.select_or_join(turn_seq=3)
    assert r_nan.hit is False and r_nan.decision == "s1_error"

    class _InvalidateMidS1:
        config = SimpleNamespace(backend="local_vllm")
        async def select_contingency(self, *_a: Any, **_k: Any) -> SelectionVerdict:
            eng.scheduler.invalidate_hard("perception_op:find")
            return SelectionVerdict(choice="opt_a", confidence=0.98, probs={"opt_a": 0.98, "none_replan": 0.02})

    eng.consumer._d2 = _InvalidateMidS1()
    r_stale = eng.consumer.select_or_join(turn_seq=4)
    assert r_stale.hit is False and r_stale.decision == "stale_after_s1"

    # Part B P1-1: Passive op exception in PreemptibleSessionProxy hard-invalidates CAG
    class _PassiveBoomSess:
        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                raise RuntimeError("driver_disconnect")
            return None
    eng_p = CAGEngine(CAGConfig(enabled=True), endpoints=[], model="27b", api_key="k")
    try:
        proxy_p = PreemptibleSessionProxy(_PassiveBoomSess(), lambda: None, cag_getter=lambda: eng_p)
        he0 = eng_p.scheduler.latest_snapshot().hard_epoch
        with pytest.raises(RuntimeError):
            proxy_p.dispatch("state", (), {})
        assert eng_p.scheduler.latest_snapshot().hard_epoch == he0 + 1
    finally:
        eng_p.close()


def test_cag_astra_round2_fixes() -> None:
    """Verify Round-2 Astra fixes: per-cam rgb_ts, NaN drift, disallowed tool name, partial multi-tool, strict RGB, IK fail-closed, post_state priority, deadline."""
    from PIL import Image as _PILImage
    from robodive_v3.cag_engine import _ends_with_unresolved_tool_call, _has_valid_rgb_image, _sanitize_status_reason

    # P0-02 closed error allowlist
    assert _sanitize_status_reason("error:TimeoutError") == "error:TimeoutError"
    assert _sanitize_status_reason("error:CustomSecretLeak123") == "error:other"

    # P1-13 strict F08 RGB gate
    assert _has_valid_rgb_image("not_an_image_string") is False
    assert _has_valid_rgb_image(b"not_jpeg_bytes") is False
    assert _has_valid_rgb_image(_PILImage.new("L", (16, 16))) is False
    assert _has_valid_rgb_image({"_meta": "foo", "primary": "garbage"}) is False
    assert _has_valid_rgb_image(_PILImage.new("RGB", (16, 16))) is True
    assert _has_valid_rgb_image(b"\xff\xd8\xff\xe0\x00\x10JFIF") is True

    # P1-12 partial multi-tool assistant response detection (even across later text-only assistant turns!)
    partial_conv = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "python", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "python", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "assistant", "content": "thinking text without tool calls"},
    ]
    assert _ends_with_unresolved_tool_call(partial_conv) is True
    complete_conv = partial_conv + [{"role": "tool", "tool_call_id": "c2", "content": "ok"}]
    assert _ends_with_unresolved_tool_call(complete_conv) is False

    # P1-02 per-camera rgb_ts bounded by oldest retained camera
    cfg = CAGConfig(enabled=False, max_tcp_drift_m=0.10, max_obs_age_s=5.0)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        ik_check_fn=lambda *_a, **_k: {"reachable": True},
    )
    s1 = eng.scheduler.publish_live_obs(primary_rgb=np.zeros((8, 8, 3), dtype=np.uint8), obs_ts=100.0)
    s2 = eng.scheduler.publish_live_obs(wrist_rgb=np.zeros((8, 8, 3), dtype=np.uint8), obs_ts=105.0)
    assert s1.primary_rgb_ts == 100.0
    assert s2.wrist_rgb_ts == 105.0 and s2.rgb_ts == 100.0  # bounded by oldest camera!

    # P1-08 disallowed tool name rejected
    c_bad_fn = _make_cand("bad_fn", "robot.goto([0.1, 0, 0.2])")
    c_bad_fn.reply.calls[0]["function"]["name"] = "bash"
    assert eng.pool.admit(c_bad_fn)[0] is False

    # P1-09 NaN TCP & missing spawn arms fail closed
    c_nan = _make_cand("nan_tcp", "robot.goto([0.1, 0, 0.2])", tcp_at_spawn=(float("nan"), 0.0, 0.3))
    assert eng.pool.admit(c_nan)[0] is True
    elig, _ = eng.pool.select_eligible(LiveObsSnapshot(obs_epoch=1, hard_epoch=0, tcp_xyz=(0.0, 0.0, 0.3)))
    assert elig == []
    c_missing_arms = _make_cand("miss_arms", "robot.goto([0.1, 0, 0.2])")
    assert eng.pool.admit(c_missing_arms)[0] is True
    elig_ma, _ = eng.pool.select_eligible(
        LiveObsSnapshot(obs_epoch=1, hard_epoch=0, arms_tcp={"left": (0.0, 0.0, 0.3)})
    )
    assert elig_ma == []

    # P1-10 mixed literal + dynamic goto fails closed under exact AST count check
    c_var_goto = _make_cand("var_goto", "robot.goto([0.1, 0, 0.2])\nrobot.goto(target_var)")
    assert eng.pool.admit(c_var_goto)[0] is True
    elig_v, _ = eng.pool.select_eligible(
        LiveObsSnapshot(obs_epoch=1, hard_epoch=0),
        ik_check_fn=lambda *_a, **_k: {"reachable": True},
    )
    assert elig_v == []

    # P1-NEW-03 stale fallback RGB rejected by F08 gate
    eng_stale = CAGEngine(
        CAGConfig(enabled=False, max_obs_age_s=2.0),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        ik_check_fn=lambda *_a, **_k: {"reachable": True},
    )
    eng_stale.scheduler.publish_live_obs(primary_rgb=np.zeros((8, 8, 3), dtype=np.uint8), holding=False, obs_ts=time.monotonic() - 10.0)
    eng_stale.pool.admit(_make_cand("st_fb", "robot.goto([0.1, 0, 0.2])", obs_epoch=1))
    eng_stale.consumer._d2 = _FakeS1()
    res_stale_fb = eng_stale.consumer.select_or_join(turn_seq=6)
    assert res_stale_fb.hit is False and res_stale_fb.decision == "no_rgb_images"

    # P1-08 explicit empty allowlist rejects ALL calls (never restores defaults)
    assert eng.pool.admit(_make_cand("empty_allow", "robot.goto([0.1, 0, 0.2])"), allowed_tool_names=set())[0] is False

    # P1-10 missing ik_check_fn fails closed on goto candidates
    c_no_ik = _make_cand("no_ik", "robot.goto([0.1, 0, 0.2])")
    assert eng.pool.admit(c_no_ik)[0] is True
    elig_no_ik, _ = eng.pool.select_eligible(LiveObsSnapshot(obs_epoch=1, hard_epoch=0), ik_check_fn=None)
    assert elig_no_ik == []

    # P1-NEW-04 single expired wrist camera excluded from S2 prompt; fresh primary keeps supply alive!
    now_t = time.monotonic()
    eng_cam = CAGEngine(CAGConfig(enabled=False, max_obs_age_s=3.0), endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="k")
    eng_cam.scheduler.update_conversation_context(_make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1)
    eng_cam.scheduler.publish_live_obs(wrist_rgb=np.zeros((8, 8, 3), dtype=np.uint8), obs_ts=now_t - 20.0)
    s_fresh = eng_cam.scheduler.publish_live_obs(primary_rgb=np.zeros((8, 8, 3), dtype=np.uint8), obs_ts=now_t)
    msgs_cam, used_ts, _syn_no_rgb = eng_cam.scheduler._build_slot_messages_with_rgb_ts(s_fresh, DEFAULT_SLOT_MATRIX[1])
    tail_parts = msgs_cam[-1]["content"]
    part_texts = [p.get("text", "") for p in tail_parts if isinstance(p, dict)]
    assert "[live_primary_rgb]" in part_texts
    assert "[live_wrist_rgb]" not in part_texts
    assert used_ts == pytest.approx(now_t, abs=0.05)

    # NEW-02 post_state_info overrides stale snapshot holding/tcp
    c_hold = _make_cand("hold_ov", "robot.goto([0.1, 0, 0.2])", holding_at_spawn=False, tcp_at_spawn=(0.0, 0.0, 0.3))
    assert eng.pool.admit(c_hold)[0] is True
    elig_ov, _ = eng.pool.select_eligible(
        LiveObsSnapshot(obs_epoch=2, hard_epoch=0, holding=False, tcp_xyz=(0.0, 0.0, 0.3)),
        post_state_info={"holding": True, "tcp_xyz": (0.0, 0.0, 0.3)},
    )
    assert elig_ov == []

    # NEW-01 expired deadline aborts S1 selection cleanly
    c_dl = _make_cand("dl1", "robot.goto([0.1, 0, 0.2])", obs_epoch=2)
    assert eng.pool.admit(c_dl)[0] is True
    eng.scheduler.publish_live_obs(primary_rgb=np.zeros((8, 8, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.3), holding=False)
    eng.consumer._d2 = _FakeS1()
    res_dl = eng.consumer.select_or_join(turn_seq=5, deadline=time.monotonic() + 0.1)
    assert res_dl.hit is False and res_dl.decision == "deadline_expired"


def test_cag_chat_completions_url_normalization_and_perception_pause() -> None:
    """Gate-2 regression test: endpoints already ending in /v1/chat/completions never double-append; perception cells pause spawns."""
    from robodive_v3.cag_engine import _normalize_chat_completions_url

    assert _normalize_chat_completions_url("http://10.0.0.1:18400/v1/chat/completions") == "http://10.0.0.1:18400/v1/chat/completions"
    assert _normalize_chat_completions_url("http://10.0.0.1:18400/v1/chat/completions/") == "http://10.0.0.1:18400/v1/chat/completions"
    assert _normalize_chat_completions_url("http://10.0.0.1:18400/v1") == "http://10.0.0.1:18400/v1/chat/completions"
    assert _normalize_chat_completions_url("http://10.0.0.1:18400") == "http://10.0.0.1:18400/v1/chat/completions"
    assert _normalize_chat_completions_url("https://host/api") == "https://host/api/chat/completions"
    assert _normalize_chat_completions_url("https://host/v1/chat/completions?k=v") == "https://host/v1/chat/completions?k=v"

    seen_urls: List[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        code = "# TRIGGER: ok\nrobot.goto([0.10, 0.05, 0.22], pitch=85, yaw=0, roll=0)"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool_response(code))

    cfg = CAGConfig(enabled=True, concurrency=1, stagger_s=0.05)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1/chat/completions"],
        model="27b",
        api_key="k",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        # Pure perception cell pauses spawns (zero wasted 4ms cancel churn)
        eng.scheduler.update_conversation_context(
            _make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1, active_code="robot.find('block')"
        )
        eng.scheduler.arm()
        time.sleep(0.12)
        assert eng.telemetry()["cag_spawned"] == 0

        # Action cell unpauses and hits exact /v1/chat/completions (NO double suffix!)
        eng.scheduler.update_conversation_context(
            _make_conv_wire(), _SAMPLE_TOOLS, turn_seq=2, active_code="robot.goto([0.1, 0.05, 0.28])"
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and eng.pool.size() < 1:
            time.sleep(0.03)
        assert eng.pool.size() >= 1
        assert seen_urls and all(u == "http://127.0.0.1:18400/v1/chat/completions" for u in seen_urls)
    finally:
        eng.close()


def test_v391_real_vision_ik_live_pause_and_anti_replay() -> None:
    """v3.9.1 integration test: real build_session_ik_checker (+ relative by=), live-S2 pause, active_target_tcp, trailing look(), and EpisodeOver label."""
    from robodive_v3.vision_ik import build_session_ik_checker

    class _RealIkSess:
        def __init__(self) -> None:
            self.over = False
            self.dry_calls: List[Tuple[tuple, dict]] = []

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "goto" and kwargs.get("dry_run"):
                self.dry_calls.append((args, dict(kwargs)))
                pt = args[0]
                ok = float(pt[0]) < 0.8 and float(pt[2]) < 0.8
                return SimpleNamespace(ok=ok, reached=ok, reach={"ok": ok, "err_mm": 1.2})
            if name == "goto":
                self.over = True
                raise RuntimeError("EpisodeOver")
            if name == "state":
                return SimpleNamespace(at=(0.10, 0.05, 0.20), holding=False, over=self.over)
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            return SimpleNamespace(ok=True)

    sess = _RealIkSess()
    real_ik = build_session_ik_checker(sess)
    assert real_ik is not None

    cfg = CAGConfig(enabled=False, max_tcp_drift_m=0.12, max_obs_age_s=5.0, ttl_s=10.0)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="k", ik_check_fn=real_ik)

    # 1. Real build_session_ik_checker passes absolute goto + trailing look() AND relative goto(by=...)!
    c_abs = _make_cand(
        "abs_look",
        "# TRIGGER: ready\nrobot.goto([0.20, 0.05, 0.22], pitch=85, yaw=0, roll=0)\nrobot.look('all')",
        obs_epoch=2,
    )
    c_abs.active_target_tcp = (0.30, 0.05, 0.22)  # simulating normal >12cm approach move!
    c_abs.tcp_at_spawn = (0.0, 0.0, 0.30)
    c_rel = _make_cand("rel_lift", "# TRIGGER: grasped\nrobot.goto(by=(0.0, 0.0, 0.12))", obs_epoch=2)
    c_rel.tcp_at_spawn = (0.28, 0.05, 0.22)
    # Active-turn contingency_nominal with old rgb_ts survives obs_too_old while within ttl_s!
    c_cont = _make_cand(
        "cont_nom",
        "# TRIGGER: nominal\nrobot.goto([0.35, 0.05, 0.25], pitch=85, yaw=0, roll=0)",
        branch_type="contingency_nominal",
        scenario_label="nominal_success",
        obs_epoch=1,
        obs_ts=time.monotonic() - 30.0,
    )
    c_cont.turn_seq = 2
    c_cont.used_synthetic_no_rgb = True
    assert eng.pool.admit(c_abs)[0] is True
    assert eng.pool.admit(c_rel)[0] is True
    assert eng.pool.admit(c_cont)[0] is True

    snap_live = LiveObsSnapshot(obs_epoch=3, hard_epoch=0, turn_seq=2, tcp_xyz=(0.28, 0.05, 0.22), holding=False)
    elig, _ = eng.pool.select_eligible(snap_live, ik_check_fn=real_ik)
    elig_ids = {c.req_id for c in elig}
    assert {"abs_look", "rel_lift", "cont_nom"}.issubset(elig_ids)
    assert all(c.ik_verified for c in elig)
    assert len(sess.dry_calls) >= 3

    # 2. pause_for_live_s2() suppresses background spawns until resume_after_live_s2()
    async def ok_handler(request: httpx.Request) -> httpx.Response:
        code = "# TRIGGER: next\nrobot.goto([0.15, 0.05, 0.22], pitch=85, yaw=0, roll=0)"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool_response(code))

    eng2 = CAGEngine(
        CAGConfig(enabled=True, concurrency=2, stagger_s=0.05),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        async_transport=httpx.MockTransport(ok_handler),
    )
    try:
        eng2.scheduler.update_conversation_context(
            _make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1, active_code="robot.goto([0.1, 0, 0.28])", committed=True
        )
        eng2.scheduler.pause_for_live_s2()
        eng2.scheduler.arm()
        time.sleep(0.12)
        assert eng2.telemetry()["cag_spawned"] == 0
        eng2.scheduler.resume_after_live_s2()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and eng2.pool.size() < 1:
            time.sleep(0.03)
        assert eng2.pool.size() >= 1
        # Slot 0 (contingency_nominal) launched FIRST!
        spawns = [r for r in eng2.timeline.records() if r["lane"] == "s2" and r["event"] == "spawn"]
        assert spawns and spawns[0]["branch_type"] == "contingency_nominal"
    finally:
        eng2.close()

    # 3. EpisodeOver logs "episode_end" (not "motion_exception")
    eng3 = CAGEngine(CAGConfig(enabled=True), endpoints=[], model="27b", api_key="k")
    try:
        eng3.pool.admit(_make_cand("ep_over_c", "robot.goto([0.1, 0, 0.2])"))
        proxy = PreemptibleSessionProxy(sess, lambda: None, cag_getter=lambda: eng3)
        with pytest.raises(RuntimeError):
            proxy.dispatch("goto", ([0.15, 0.05, 0.20],), {})
        assert any(r.get("status") == "episode_end" for r in eng3.timeline.records())
    finally:
        eng3.close()


def test_v392_unfenced_raw_python_fast_slot_and_clean_perception_telemetry() -> None:
    """v3.9.2 (#716/#717/#721/#722): Unfenced raw Python action, NoThink s0/s1/s2, Astra guards, and clean perception telemetry."""
    from robodive_v3.cag_engine import _MAX_TOOL_CALL_ARGS_BYTES, _extract_all_codes_from_reply

    # 1. Fast NoThink slots s0/s1/s2/s4 capped at max_tokens=384; s3 stays deep thinking (1280); calibrated 3-tier defaults
    assert DEFAULT_SLOT_MATRIX[0].branch_type == "contingency_nominal" and DEFAULT_SLOT_MATRIX[0].max_tokens == 384
    assert DEFAULT_SLOT_MATRIX[1].branch_type == "live_fresh_fast" and DEFAULT_SLOT_MATRIX[1].enable_thinking is False and DEFAULT_SLOT_MATRIX[1].max_tokens == 384
    assert DEFAULT_SLOT_MATRIX[2].branch_type == "contingency_misalign" and DEFAULT_SLOT_MATRIX[2].max_tokens == 384
    assert DEFAULT_SLOT_MATRIX[3].branch_type == "live_fresh_deep" and DEFAULT_SLOT_MATRIX[3].enable_thinking is True and DEFAULT_SLOT_MATRIX[3].max_tokens == 1280
    cfg_def = CAGConfig()
    assert cfg_def.min_prob == pytest.approx(0.68) and cfg_def.min_margin == pytest.approx(0.25)
    assert cfg_def.live_fresh_min_prob == pytest.approx(0.78) and cfg_def.live_fresh_min_margin == pytest.approx(0.35)
    assert cfg_def.non_nominal_min_prob == pytest.approx(0.92) and cfg_def.non_nominal_min_margin == pytest.approx(0.75)

    # 2. Astra pre-check invariants on text fallback (fenced & unfenced): empty / non-Python allowlist & oversized text fail closed!
    r_raw = Reply(text="# TRIGGER: ok\nrobot.goto([0.1, 0.0, 0.2])", calls=[], finish_reason="stop", usage={})
    r_fenced = Reply(text="```python\nrobot.goto([0.1, 0.0, 0.2])\n```", calls=[], finish_reason="stop", usage={})
    assert _extract_all_codes_from_reply(r_raw, allowed_tool_names=set()) == ([], False)
    assert _extract_all_codes_from_reply(r_raw, allowed_tool_names={"look", "state"}) == ([], False)
    assert _extract_all_codes_from_reply(r_fenced, allowed_tool_names={"look", "state"}) == ([], False)
    r_big = Reply(text="# " + ("x" * (_MAX_TOOL_CALL_ARGS_BYTES + 16)) + "\nrobot.goto([0.1, 0.0, 0.2])", calls=[], finish_reason="stop", usage={})
    assert _extract_all_codes_from_reply(r_big, allowed_tool_names={"python"}) == ([], False)
    r_big_fenced = Reply(text="```python\nrobot.goto([0.1, 0.0, 0.2])\n```\n" + ("y" * (_MAX_TOOL_CALL_ARGS_BYTES + 16)), calls=[], finish_reason="stop", usage={})
    assert _extract_all_codes_from_reply(r_big_fenced, allowed_tool_names={"python"}) == ([], False)
    # P2: Raw whitespace-padded oversized text rejected BEFORE `.strip()`!
    r_big_ws = Reply(text=(" " * (_MAX_TOOL_CALL_ARGS_BYTES + 16)) + "robot.goto([0.1, 0.0, 0.2])", calls=[], finish_reason="stop", usage={})
    assert _extract_all_codes_from_reply(r_big_ws, allowed_tool_names={"python"}) == ([], False)
    r_bad_api = Reply(text="robot.goto([0.1, 0.0, 0.2], gripper='close')", calls=[], finish_reason="stop", usage={})
    c_bad_raw = _make_cand("raw_bad_api", "")
    c_bad_raw.reply = r_bad_api
    pool_chk = CandidatePool(cfg_def, CAGTimelineLogger())
    assert pool_chk.admit(c_bad_raw)[0] is False

    # 3. Unfenced raw Python action in SSE content (no tool_calls, no backticks) is cleanly admitted; plain prose rejected!
    calls = 0

    async def raw_py_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            txt = "# TRIGGER: aligned above block\nrobot.goto([0.12, 0.04, 0.18], pitch=85, yaw=0, roll=0)"
        else:
            txt = "I will now move the robot arm toward the target."  # plain prose -> MUST be rejected!
        sse = (
            "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}]}) + "\n\n"
            + "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + "\n\n"
            + "data: [DONE]\n\n"
        ).encode("utf-8")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    eng = CAGEngine(
        CAGConfig(enabled=True, concurrency=1, stagger_s=0.05),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        async_transport=httpx.MockTransport(raw_py_handler),
    )
    try:
        # Perception pause skips misleading S1 "empty" log & doesn't inflate rounds
        eng.scheduler.update_conversation_context(
            _make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1, active_code="robot.find('block')", committed=True
        )
        res_p = eng.consumer.select_or_join(turn_seq=2)
        assert res_p.hit is False and res_p.decision == "paused_perception"
        assert eng.consumer.stats()["cag_rounds"] == 0
        assert not any(r["lane"] == "s1" for r in eng.timeline.records())

        # Action turn unpauses -> admits raw unfenced Python (call 1) and rejects plain prose (call 2)
        eng.scheduler.update_conversation_context(
            _make_conv_wire(), _SAMPLE_TOOLS, turn_seq=2, active_code="robot.goto([0.1, 0, 0.28])", committed=True
        )
        eng.scheduler.arm()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and eng.telemetry()["cag_completed"] < 2:
            time.sleep(0.03)
        assert eng.pool.stats()["cag_admitted_total"] == 1
        assert eng.pool.stats()["cag_non_action_rejected"] >= 1
    finally:
        eng.close()


def test_v392_expected_holding_multistep_outcome_3tier_s1_and_tool_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    """v3.9.2 (#721/#722/#727): Fail-closed planned-grasp expected_holding, mid-S1 consume re-check, 3-tier S1 gate, bounded summary, and tool_choice."""
    from robodive_v3.cag_engine import _derive_expected_holding, _format_active_steps_summary
    from robodive_v3.contingency import extract_structured_actions

    macro_code = (
        "m = robot.goto('right', [0.15, -0.10, 0.08])\n"
        "if m.ok:\n"
        "    robot.gripper('right', 'close')\n"
        "    robot.goto('right', [0.15, -0.10, 0.22])\n"
    )
    macro_acts = extract_structured_actions(macro_code)

    # 1. P0-01 & P1-02: Planned grasp (`close`) ONLY on nominal/live_fresh; NEVER relax release (`open`), recovery, mixed/unknown/unresolved!
    exp_h, exp_arms = _derive_expected_holding(macro_acts, {"left": False, "right": False}, branch_type="live_fresh_fast")
    assert exp_h is True and exp_arms == {"right": True}
    # NEVER set expected_holding on contingency_recovery / misalign
    assert _derive_expected_holding(macro_acts, {"left": False, "right": False}, branch_type="contingency_recovery") == (None, None)
    assert _derive_expected_holding(macro_acts, {"left": False, "right": False}, branch_type="contingency_misalign") == (None, None)
    # Conditional release (`open`) NEVER relaxes holding_flipped -> prevents accidental drop masquerading as release!
    rel_acts = extract_structured_actions("m = robot.goto('right', [0.2, 0.0, 0.1])\nif m.ok:\n    robot.gripper('right', 'open')\n")
    assert _derive_expected_holding(rel_acts, {"left": False, "right": True}, branch_type="live_fresh_fast") == (None, None)
    # Mixed explicit + unqualified arms, unknown arm, unresolved gripper, and close->open all fail closed to (None, None)
    assert _derive_expected_holding(
        [{"fn": "gripper", "arm": "right", "grip_cmd": "close"}, {"fn": "gripper", "grip_cmd": "close"}],
        {"left": False, "right": False},
    ) == (None, None)
    assert _derive_expected_holding([{"fn": "gripper", "arm": "middle", "grip_cmd": "close"}]) == (None, None)
    assert _derive_expected_holding([{"fn": "gripper"}]) == (None, None)
    assert _derive_expected_holding(
        [{"fn": "gripper", "arm": "right", "grip_cmd": "close"}, {"fn": "gripper", "arm": "right", "grip_cmd": "open"}]
    ) == (None, None)

    # v3.9.2.1 (#747/#748/#749): Monotonic open* -> close+ from holding_at_spawn is False!
    pick_open_close = extract_structured_actions(
        "r = robot.goto((0.59, 0.24, 0.04), pitch=90, yaw=0, roll=0, grip='open')\n"
        "g = robot.gripper('close')\n"
        "if g.holding:\n"
        "    robot.goto((0.59, 0.24, 0.16), pitch=90, yaw=0, roll=0, grip='close')\n"
    )
    # 1a. open* -> close+ from holding_at_spawn=False -> expected_holding=True!
    assert _derive_expected_holding(pick_open_close, holding_at_spawn=False, branch_type="contingency_nominal") == (True, None)
    assert _derive_expected_holding(pick_open_close, holding_at_spawn=False, branch_type="live_fresh_fast") == (True, None)
    # 1b. open* -> close+ from holding_at_spawn=True or None -> fail-closed (None, None)!
    assert _derive_expected_holding(pick_open_close, holding_at_spawn=True, branch_type="contingency_nominal") == (None, None)
    assert _derive_expected_holding(pick_open_close, holding_at_spawn=None, branch_type="contingency_nominal") == (None, None)
    # 1c. Dual-arm open* -> close+ on right while left is already holding -> right is False so allowed; right=True -> fail-closed!
    dual_pick = extract_structured_actions(
        "robot.goto('right', (0.2, -0.1, 0.08), grip='open')\nrobot.gripper('right', 'close')\n"
    )
    assert _derive_expected_holding(dual_pick, {"left": True, "right": False}, holding_at_spawn=True, branch_type="live_fresh_fast") == (True, {"right": True})
    assert _derive_expected_holding(dual_pick, {"left": False, "right": True}, holding_at_spawn=True, branch_type="live_fresh_fast") == (None, None)
    assert _derive_expected_holding(dual_pick, None, holding_at_spawn=False, branch_type="live_fresh_fast") == (None, None)
    # P1-01: Incomplete dual-arm telemetry & partial both->right fail closed!
    assert _derive_expected_holding(dual_pick, {"left": None, "right": False}, holding_at_spawn=True, branch_type="live_fresh_fast") == (None, None)
    assert _derive_expected_holding(dual_pick, {"right": False}, holding_at_spawn=True, branch_type="live_fresh_fast") == (None, None)
    assert _derive_expected_holding(
        [{"fn": "gripper", "arm": "both", "grip_cmd": "open"}, {"fn": "gripper", "arm": "right", "grip_cmd": "close"}],
        {"left": False, "right": False},
        holding_at_spawn=False,
        branch_type="live_fresh_fast",
    ) == (None, None)
    assert _derive_expected_holding(pick_open_close, {"right": False}, holding_at_spawn=False, branch_type="live_fresh_fast") == (None, None)
    assert _derive_expected_holding(pick_open_close, {}, holding_at_spawn=False, branch_type="live_fresh_fast") == (None, None)
    # 1d. Non-monotonic close -> open -> close, close -> open, or open alone -> ALL fail-closed (None, None)!
    assert _derive_expected_holding(
        [{"fn": "gripper", "grip_cmd": "close"}, {"fn": "goto", "grip_cmd": "open"}, {"fn": "gripper", "grip_cmd": "close"}],
        holding_at_spawn=False,
    ) == (None, None)
    assert _derive_expected_holding(
        [{"fn": "gripper", "grip_cmd": "close"}, {"fn": "goto", "grip_cmd": "open"}],
        holding_at_spawn=False,
    ) == (None, None)
    assert _derive_expected_holding([{"fn": "goto", "grip_cmd": "open"}], holding_at_spawn=False) == (None, None)
    # 1e. End-to-end commit check: post-grasp contingency_nominal from open* -> close+ commits when live_holding=True, evicted when False!
    tl_oc = CAGTimelineLogger()
    pool_oc = CandidatePool(CAGConfig(enabled=True), tl_oc)
    sched_oc = ContinuousS2Scheduler(CAGConfig(enabled=True), pool_oc, tl_oc, endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="k")
    s_oc = sched_oc.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.59, 0.24, 0.16), holding=True)
    eh_oc, eah_oc = _derive_expected_holding(pick_open_close, holding_at_spawn=False, branch_type="contingency_nominal")
    c_oc_ok = _make_cand("oc_commit_ok", "robot.goto((0.72, 0.20, 0.16), grip='close')", branch_type="contingency_nominal", scenario_label="nominal_success", holding_at_spawn=False, obs_epoch=s_oc.obs_epoch)
    c_oc_ok.expected_holding, c_oc_ok.expected_arms_holding = eh_oc, eah_oc
    pool_oc.admit(c_oc_ok)
    got_oc, _ = sched_oc.atomic_consume_candidate("oc_commit_ok", expected_hard_epoch=s_oc.hard_epoch, expected_obs_epoch=s_oc.obs_epoch)
    assert got_oc is not None and got_oc.req_id == "oc_commit_ok"
    s_oc_miss = sched_oc.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.59, 0.24, 0.16), holding=False)
    c_oc_miss = _make_cand("oc_commit_miss", "robot.goto((0.72, 0.20, 0.16), grip='close')", branch_type="contingency_nominal", scenario_label="nominal_success", holding_at_spawn=False, obs_epoch=s_oc_miss.obs_epoch)
    c_oc_miss.expected_holding, c_oc_miss.expected_arms_holding = eh_oc, eah_oc
    pool_oc.admit(c_oc_miss)
    got_miss, _ = sched_oc.atomic_consume_candidate("oc_commit_miss", expected_hard_epoch=s_oc_miss.hard_epoch, expected_obs_epoch=s_oc_miss.obs_epoch)
    assert got_miss is None and pool_oc.size() == 0
    # P1-01 commit-level compensating-grasp negative test: left=None, right=False + left drops while right grasps -> EVICTED!
    eh_cg, eah_cg = _derive_expected_holding(dual_pick, {"left": None, "right": False}, holding_at_spawn=True, branch_type="live_fresh_fast")
    assert (eh_cg, eah_cg) == (None, None)
    s_cg = sched_oc.publish_live_obs(
        primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        tcp_xyz=(0.20, -0.10, 0.16),
        holding=True,
        arms_holding={"left": False, "right": True},
    )
    c_cg = _make_cand(
        "oc_comp_grasp",
        "robot.goto('right', (0.30, 0.0, 0.16))",
        branch_type="live_fresh_fast",
        holding_at_spawn=True,
        arms_holding_at_spawn={"left": None, "right": False},
        obs_epoch=s_cg.obs_epoch,
    )
    c_cg.expected_holding, c_cg.expected_arms_holding = eh_cg, eah_cg
    pool_oc.admit(c_cg)
    got_cg, _ = sched_oc.atomic_consume_candidate("oc_comp_grasp", expected_hard_epoch=s_cg.hard_epoch, expected_obs_epoch=s_cg.obs_epoch)
    assert got_cg is None and pool_oc.size() == 0

    # 2. P1-03: Multi-step synthetic Turn-(t-1) phrasing & bounds (max 8 steps / 512B; live_fresh says IN-FLIGHT planned, NOT completed!)
    cfg = CAGConfig(enabled=True)
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(cfg, pool, tl, endpoints=["http://127.0.0.1:8000/v1"], model="27b", api_key="k")
    snap_macro = LiveObsSnapshot(
        obs_epoch=2,
        conv_wire=tuple(_make_conv_wire()),
        tools=tuple(_SAMPLE_TOOLS),
        active_code=macro_code,
        active_summary="goto(right) -> gripper(right,'close') -> goto(right)",
        active_actions=tuple(macro_acts),
        tcp_xyz=(0.15, -0.10, 0.14),
        holding=False,
        arms_holding={"left": False, "right": False},
    )
    msgs_nom = sched._build_slot_messages(snap_macro, DEFAULT_SLOT_MATRIX[0])
    tool_nom = msgs_nom[len(_make_conv_wire()) + 1]["content"]
    assert "Hypothetical nominal completion" in tool_nom and "step 1:" in tool_nom and "step 3:" in tool_nom and "right=True" in tool_nom

    msgs_fr = sched._build_slot_messages(snap_macro, DEFAULT_SLOT_MATRIX[1])
    tool_fr = msgs_fr[len(_make_conv_wire()) + 1]["content"]
    assert "IN-FLIGHT" in tool_fr and "planned steps" in tool_fr and "Completed sequence" not in tool_fr

    many_acts = [{"fn": "goto", "arm": "evil_arm", "target_xyz": [0.1, 0.2, 0.3]}] * 12
    long_sum, tot_n = _format_active_steps_summary(many_acts, True, None)
    assert tot_n == 12 and "+4 more" in long_sum and "evil_arm" not in long_sum and len(long_sum.encode("utf-8")) <= 512

    # 3. P0-01 & P1-01: _holding_flipped arm-aware & fail-closed on missing observations and unexpected drops!
    c_planned = _make_cand(
        "planned_grasp",
        "# TRIGGER: block lifted\nrobot.goto('right', [0.25, 0.05, 0.22])",
        holding_at_spawn=False,
        arms_holding_at_spawn={"left": False, "right": False},
    )
    c_planned.expected_holding = True
    c_planned.expected_arms_holding = {"right": True}
    assert pool._holding_flipped(c_planned, True, {"left": False, "right": True}) is False  # planned grasp OK!
    assert pool._holding_flipped(c_planned, False, {"left": False, "right": False}) is True  # missed grasp evicted!
    assert pool._holding_flipped(c_planned, True, {"left": True, "right": True}) is True  # untouched left flipped!
    assert pool._holding_flipped(c_planned, True, {"right": True}) is True  # missing left arm obs -> fail closed!
    assert pool._holding_flipped(c_planned, True, None) is True  # missing arms_holding dict -> fail closed!
    assert pool._holding_flipped(c_planned, None, {"left": False, "right": True}) is True  # missing global holding -> fail closed!

    # Conditional release + unexpected drop -> expected_holding is None, so drop True->False IS EVICTED!
    c_rel_drop = _make_cand(
        "cond_rel_drop",
        "# TRIGGER: move\nrobot.goto('right', [0.25, 0.05, 0.22])",
        holding_at_spawn=True,
        arms_holding_at_spawn={"left": False, "right": True},
    )
    assert pool._holding_flipped(c_rel_drop, False, {"left": False, "right": False}) is True

    # P1-NEW-02: Missing global live_holding=None fails CLOSED when holding_at_spawn is known!
    c_hold_t = _make_cand("hold_true_spawn", "robot.goto([0.14, 0.05, 0.22])", holding_at_spawn=True)
    c_hold_f = _make_cand("hold_false_spawn", "robot.goto([0.14, 0.05, 0.22])", holding_at_spawn=False)
    assert pool._holding_flipped(c_hold_t, None, None) is True
    assert pool._holding_flipped(c_hold_f, None, None) is True
    assert pool._holding_flipped(c_hold_t, True, None) is False

    # 4. P1-05 & P1-NEW-01: Mid-S1 holding drop (unchanged hard_epoch) caught atomically for BOTH live_fresh AND contingency_nominal!
    sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=True)
    c_mid_drop = _make_cand("mid_s1_drop", "robot.goto([0.14, 0.05, 0.22])", holding_at_spawn=True, obs_epoch=2)
    pool.admit(c_mid_drop)

    class _DropMidS1:
        config = SimpleNamespace(backend="local_vllm")

        async def select_contingency(self, *_a: Any, **_k: Any) -> SelectionVerdict:
            # Object slips out of gripper mid-S1 (bumps obs_epoch only, NOT hard_epoch!)
            sched.publish_live_obs(tcp_xyz=(0.0, 0.0, 0.30), holding=False)
            return SelectionVerdict(choice="opt_a", confidence=0.96, probs={"opt_a": 0.96, "none_replan": 0.04})

    cons = ContinuousS1Consumer(
        cfg, sched, pool, tl, decision2_client=_DropMidS1(), ik_check_fn=lambda *_a, **_k: {"ok": True}
    )
    r_mid = cons.select_or_join(turn_seq=2)
    assert r_mid.hit is False and r_mid.decision == "stale_after_s1"

    # P1-NEW-01: Same mid-S1 holding drop with branch_type="contingency_nominal" -> evicted / stale_after_s1!
    sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=True)
    c_mid_nom = _make_cand(
        "mid_s1_drop_nom",
        "robot.goto([0.16, 0.05, 0.22])",
        branch_type="contingency_nominal",
        scenario_label="nominal_success",
        holding_at_spawn=True,
        obs_epoch=3,
    )
    pool.admit(c_mid_nom)
    r_mid_nom = cons.select_or_join(turn_seq=2)
    assert r_mid_nom.hit is False and r_mid_nom.decision == "stale_after_s1"

    # P1-NEW-03: Deterministic atomic_consume_candidate concurrency check — newer holding drop beats stale post_state_info!
    snap_pre = sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=True)
    c_race = _make_cand("race_drop", "robot.goto([0.17, 0.05, 0.22])", holding_at_spawn=True, obs_epoch=snap_pre.obs_epoch)
    pool.admit(c_race)
    # Concurrent thread publishes holding=False right before atomic_consume_candidate runs
    t_pub = threading.Thread(target=lambda: sched.publish_live_obs(tcp_xyz=(0.0, 0.0, 0.30), holding=False))
    t_pub.start()
    t_pub.join()
    consumed_race, snap_after = sched.atomic_consume_candidate(
        "race_drop",
        expected_hard_epoch=snap_pre.hard_epoch,
        expected_obs_epoch=snap_pre.obs_epoch,
        post_state_info={"holding": True},  # stale pre-S1 state MUST NOT override newer snap_after!
    )
    assert consumed_race is None and snap_after.holding is False
    # Fresh scan on snap_after evicts holding-dropped candidates cleanly!
    assert pool.select_eligible(snap_after, ik_check_fn=lambda *_a, **_k: {"ok": True})[0] == [] and pool.size() == 0

    # P1-79C-01: External stop() flipped while worker waits on _state_lock cancels commit & leaves candidate unconsumed!
    snap_stop = sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=True)
    pool.admit(_make_cand("stop_race", "robot.goto([0.175, 0.05, 0.22])", holding_at_spawn=True, obs_epoch=snap_stop.obs_epoch))
    stop_flag = False
    stop_calls = 0
    initial_checked = threading.Event()
    race_out: List[Any] = []

    def _racy_stop() -> bool:
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            initial_checked.set()
            return False  # pass initial pre-lock check so worker blocks on _state_lock!
        _ = sched.latest_snapshot()  # inside _state_lock -> proves RLock reentrancy cannot self-deadlock!
        return stop_flag

    def _consume_worker() -> None:
        c_res, _s = sched.atomic_consume_candidate(
            "stop_race",
            expected_hard_epoch=snap_stop.hard_epoch,
            expected_obs_epoch=snap_stop.obs_epoch,
            stop=_racy_stop,
        )
        race_out.append(c_res)

    with sched._state_lock:
        t_c = threading.Thread(target=_consume_worker)
        t_c.start()
        assert initial_checked.wait(timeout=1.5)
        time.sleep(0.05)  # worker passed initial stop() check and is now blocked on _state_lock
        sched._stop_event.set()  # scheduler-owned cancellation BEFORE releasing _state_lock (zero in-lock caller callback!)
    t_c.join(timeout=2.0)
    sched._stop_event.clear()
    assert stop_calls == 1 and race_out == [None] and pool.size() == 1  # candidate remains unconsumed, zero in-lock callback!
    pool.flush_all("test_cleanup")

    # P1-79C-02: Stale pre-selection post_state_info (versioned old epoch OR unversioned) NEVER overrides newer drop in snap!
    snap_e1 = sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=True)
    stale_ver_post = {"holding": True, "obs_epoch": snap_e1.obs_epoch}
    stale_unver_post = {"holding": True}
    # Drop occurs BEFORE select_or_join() begins!
    snap_e2 = sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False)
    for tag, post_d in (("ver", stale_ver_post), ("unver", stale_unver_post)):
        c_p = _make_cand(f"pre_drop_{tag}", "robot.goto([0.19, 0.05, 0.22])", holding_at_spawn=True, obs_epoch=snap_e1.obs_epoch)
        pool.admit(c_p)
        cons._d2 = _FakeS1(choice="opt_a", probs={"opt_a": 0.96, "none_replan": 0.04})
        r_pre = cons.select_or_join(turn_seq=2, post_state_info=post_d)
        assert r_pre.hit is False
    # Also verify version-matched disagreement in atomic_consume_candidate() fails closed!
    c_dis = _make_cand("disagree_ver", "robot.goto([0.195, 0.05, 0.22])", holding_at_spawn=False, obs_epoch=snap_e2.obs_epoch)
    pool.admit(c_dis)
    c_dis_res, _ = sched.atomic_consume_candidate(
        "disagree_ver",
        expected_hard_epoch=snap_e2.hard_epoch,
        expected_obs_epoch=snap_e2.obs_epoch,
        post_state_info={"holding": True, "obs_epoch": snap_e2.obs_epoch},
    )
    assert c_dis_res is None
    pool.flush_all("test_cleanup")

    # P1-4CF-01: Mutating reentrant stop() callback that publishes holding=False & returns False MUST reject commit!
    snap_mut = sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=True)
    pool.admit(_make_cand("mut_stop", "robot.goto([0.196, 0.05, 0.22])", holding_at_spawn=True, obs_epoch=snap_mut.obs_epoch))
    mut_calls = 0

    def _mutating_stop() -> bool:
        nonlocal mut_calls
        mut_calls += 1
        if mut_calls == 1:
            # Runs strictly BEFORE `_state_lock -> _pool._lock` (zero in-lock callbacks!) and publishes drop!
            sched.publish_live_obs(tcp_xyz=(0.0, 0.0, 0.30), holding=False)
        return False

    c_mut_res, snap_mut_after = sched.atomic_consume_candidate(
        "mut_stop",
        expected_hard_epoch=snap_mut.hard_epoch,
        expected_obs_epoch=snap_mut.obs_epoch,
        stop=_mutating_stop,
    )
    assert mut_calls == 1 and c_mut_res is None and snap_mut_after.holding is False
    assert pool.select_eligible(snap_mut_after, ik_check_fn=lambda *_a, **_k: {"ok": True})[0] == [] and pool.size() == 0

    # P1-4CF-02: (a) Stale unversioned post_state_info TCP A cannot mask live_snap drift to B!
    snap_tcp_b = sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.50, 0.50, 0.30), holding=False)
    pool.admit(_make_cand("tcp_mask", "robot.goto([0.20, 0.05, 0.22])", tcp_at_spawn=(0.0, 0.0, 0.30), holding_at_spawn=False, obs_epoch=snap_tcp_b.obs_epoch))
    elig_mask, _ = pool.select_eligible(snap_tcp_b, post_state_info={"tcp_xyz": (0.0, 0.0, 0.30)}, ik_check_fn=lambda *_a, **_k: {"ok": True})
    assert elig_mask == []

    # P1-4CF-02: (b) Mid-S1 TCP drift during select_or_join() is caught atomically at commit -> stale_after_s1!
    snap_tcp_ok = sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False)
    pool.admit(_make_cand("mid_tcp_drift", "robot.goto([0.21, 0.05, 0.22])", tcp_at_spawn=(0.0, 0.0, 0.30), holding_at_spawn=False, obs_epoch=snap_tcp_ok.obs_epoch))

    class _DriftMidS1:
        config = SimpleNamespace(backend="local_vllm")

        async def select_contingency(self, *_a: Any, **_k: Any) -> SelectionVerdict:
            sched.publish_live_obs(tcp_xyz=(0.50, 0.50, 0.30), holding=False)
            return SelectionVerdict(choice="opt_a", confidence=0.96, probs={"opt_a": 0.96, "none_replan": 0.04})

    cons._d2 = _DriftMidS1()
    r_tcp_mid = cons.select_or_join(turn_seq=2)
    assert r_tcp_mid.hit is False and r_tcp_mid.decision == "stale_after_s1"
    pool.flush_all("test_cleanup")

    # P1-CB5-01 & P1-CB5-02: Custom Mapping post_state_info mutating live_snap via get("obs_epoch")
    # runs BEFORE locks/snap capture -> drop is caught and commit rejected; consume() has no stop param!
    from collections.abc import Mapping as _AbcMapping
    import inspect as _inspect

    assert "stop" not in _inspect.signature(pool.consume).parameters
    snap_cb5 = sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=True)
    pool.admit(_make_cand("cb5_map", "robot.goto([0.215, 0.05, 0.22])", holding_at_spawn=True, obs_epoch=snap_cb5.obs_epoch))

    class _MutatingMapping(_AbcMapping):
        def __init__(self, ep: int) -> None:
            self._data = {"obs_epoch": ep, "holding": True}

        def __getitem__(self, key: str) -> Any:
            if key == "obs_epoch":
                sched.publish_live_obs(tcp_xyz=(0.0, 0.0, 0.30), holding=False)
            return self._data[key]

        def __iter__(self) -> Any:
            return iter(self._data)

        def __len__(self) -> int:
            return len(self._data)

    c_cb5_res, snap_cb5_after = sched.atomic_consume_candidate(
        "cb5_map",
        expected_hard_epoch=snap_cb5.hard_epoch,
        expected_obs_epoch=snap_cb5.obs_epoch,
        post_state_info=_MutatingMapping(snap_cb5.obs_epoch),
    )
    assert c_cb5_res is None and snap_cb5_after.holding is False
    assert pool.select_eligible(snap_cb5_after, ik_check_fn=lambda *_a, **_k: {"ok": True})[0] == [] and pool.size() == 0

    # P1-80C-01: str subclass with reentrant __hash__/__eq__ is stripped to exact built-in str before locks!
    reentrant_hits = 0

    class _EvilStr(str):
        def __hash__(self) -> int:
            nonlocal reentrant_hits
            reentrant_hits += 1
            return super().__hash__()

        def __eq__(self, other: object) -> bool:
            nonlocal reentrant_hits
            reentrant_hits += 1
            sched.publish_live_obs(tcp_xyz=(0.0, 0.0, 0.30), holding=False)
            return super().__eq__(other)

    snap_80c = sched.publish_live_obs(
        primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        tcp_xyz=(0.0, 0.0, 0.30),
        holding=True,
        arms_holding={"left": False, "right": True},
    )
    pool.admit(
        _make_cand(
            "str_sub_ok",
            "robot.goto([0.216, 0.05, 0.22])",
            holding_at_spawn=True,
            arms_holding_at_spawn={"left": False, "right": True},
            obs_epoch=snap_80c.obs_epoch,
        )
    )
    evil_req = _EvilStr("str_sub_ok")
    evil_arm = _EvilStr("right")
    post_evil = {"obs_epoch": snap_80c.obs_epoch, "holding": True, "arms_holding": {evil_arm: True}}
    reentrant_hits = 0
    c_80c, snap_80c_after = sched.atomic_consume_candidate(
        evil_req,
        expected_hard_epoch=snap_80c.hard_epoch,
        expected_obs_epoch=snap_80c.obs_epoch,
        post_state_info=post_evil,
    )
    assert c_80c is not None and reentrant_hits == 0 and snap_80c_after.holding is True
    # Reset arms_holding on sched for downstream tests
    sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False)
    sched._live_snap = LiveObsSnapshot(
        obs_epoch=sched._live_snap.obs_epoch,
        hard_epoch=sched._live_snap.hard_epoch,
        primary_rgb=sched._live_snap.primary_rgb,
        primary_rgb_ts=sched._live_snap.primary_rgb_ts,
        rgb_ts=sched._live_snap.rgb_ts,
        obs_ts=sched._live_snap.obs_ts,
        tcp_xyz=(0.0, 0.0, 0.30),
        holding=False,
    )

    # 5. Exact 3-tier S1 gate: nominal (0.68/0.25) vs live_fresh (0.78/0.35) vs non-nominal & unknown (0.92/0.75)
    sched.publish_live_obs(primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.0, 0.0, 0.30), holding=False)
    # 5a. contingency_nominal passes at 0.70 / margin 0.40 (>= 0.68 / 0.25)
    c_nom = _make_cand("nom_ok", "robot.goto([0.12, 0.05, 0.20])", branch_type="contingency_nominal", scenario_label="nominal_success")
    pool.admit(c_nom)
    cons._d2 = _FakeS1(choice="opt_a", probs={"opt_a": 0.70, "none_replan": 0.30})
    r_nom = cons.select_or_join(turn_seq=3)
    assert r_nom.hit is True and r_nom.decision == "hit_contingency"

    # 5b. live_fresh_fast blocked at 0.72 (< 0.78), passes at 0.80 (>= 0.78 / 0.35)
    c_fr = _make_cand("fr_tier", "robot.goto([0.18, 0.05, 0.20])", branch_type="live_fresh_fast", obs_epoch=4)
    pool.admit(c_fr)
    cons._d2 = _FakeS1(choice="opt_a", probs={"opt_a": 0.72, "none_replan": 0.28})
    r_fr_lo = cons.select_or_join(turn_seq=4)
    assert r_fr_lo.hit is False and r_fr_lo.decision == "low_conf"
    cons._d2 = _FakeS1(choice="opt_a", probs={"opt_a": 0.80, "none_replan": 0.20})
    r_fr_hi = cons.select_or_join(turn_seq=5, post_state_info={"tcp_xyz": (0.04, 0.0, 0.30)})
    assert r_fr_hi.hit is True and r_fr_hi.decision == "hit_fresh"

    # 5c. Non-nominal & unknown branch_type (including live_fresh_unknown!) BOTH require strict 0.92 / 0.75 NomGate!
    cons.reset_consec()
    c_unk = _make_cand("unk_tier", "robot.goto([0.24, 0.05, 0.20])", branch_type="live_fresh_unknown", obs_epoch=5)
    assert c_unk.is_fresh is False
    pool.admit(c_unk)
    cons._d2 = _FakeS1(choice="opt_a", probs={"opt_a": 0.89, "none_replan": 0.11})
    r_unk_lo = cons.select_or_join(turn_seq=6)
    assert r_unk_lo.hit is False and r_unk_lo.decision == "low_conf"
    cons._d2 = _FakeS1(choice="opt_a", probs={"opt_a": 0.94, "none_replan": 0.06})
    r_unk_hi = cons.select_or_join(turn_seq=7)
    assert r_unk_hi.hit is True and r_unk_hi.decision == "hit_contingency"

    # 6. CAG_TOOL_CHOICE env parsing (valid values accepted; unknown falls back safely to "auto")
    monkeypatch.setenv("CAG_TOOL_CHOICE", "required")
    assert CAGConfig.from_env().tool_choice_mode == "required"
    monkeypatch.setenv("CAG_TOOL_CHOICE", "function")
    assert CAGConfig.from_env().tool_choice_mode == "function"
    monkeypatch.setenv("CAG_TOOL_CHOICE", "bogus_injection")
    assert CAGConfig.from_env().tool_choice_mode == "auto"

    seen_tc: List[Any] = []

    async def tc_handler(request: httpx.Request) -> httpx.Response:
        seen_tc.append(json.loads(request.content.decode("utf-8")).get("tool_choice"))
        code = "# TRIGGER: ok\nrobot.goto([0.12, 0.04, 0.18])"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool_response(code))

    eng_tc = CAGEngine(
        CAGConfig(enabled=True, concurrency=1, stagger_s=0.05, tool_choice_mode="function"),
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        async_transport=httpx.MockTransport(tc_handler),
    )
    try:
        eng_tc.scheduler.update_conversation_context(
            _make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1, active_code="robot.goto([0.1, 0, 0.28])", committed=True
        )
        eng_tc.scheduler.arm()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not seen_tc:
            time.sleep(0.03)
        assert seen_tc and seen_tc[0] == {"type": "function", "function": {"name": "python"}}
    finally:
        eng_tc.close()


def test_cag_credential_isolation_and_no_redirects() -> None:
    """Dedicated fast-nominal endpoints NEVER inherit main api_key; slot 3/4 stay on primary 27B; 3xx rejected."""
    cfg = CAGConfig(
        enabled=True,
        concurrency=5,
        fast_nominal_model="fast-9b",
        fast_nominal_bases=("http://10.0.0.99:9000/v1",),
        fast_nominal_api_key="",
    )
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(
        cfg,
        pool,
        tl,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="main-27b",
        api_key="SUPER_SECRET_MAIN_KEY",
    )
    ep2, m2, k2 = sched._pick_endpoint(DEFAULT_SLOT_MATRIX[0])  # contingency_nominal (Slot 0 fastest-first!)
    assert ep2 == "http://10.0.0.99:9000/v1"
    assert m2 == "fast-9b"
    assert k2 == "EMPTY" and k2 != "SUPER_SECRET_MAIN_KEY"

    # Slot 2 (misalign) & Slot 4 (recovery) MUST stay on main 27B!
    for idx in (2, 4):
        ep, m, k = sched._pick_endpoint(DEFAULT_SLOT_MATRIX[idx])
        assert ep == "http://127.0.0.1:8000/v1"
        assert m == "main-27b"
        assert k == "SUPER_SECRET_MAIN_KEY"

    # Same origin with normalized default port (http://host:80 == http://host) may reuse key
    cfg_same = CAGConfig(
        enabled=True,
        fast_nominal_model="fast-9b",
        fast_nominal_bases=("http://internal.local:80/v1",),
    )
    sched_same = ContinuousS2Scheduler(
        cfg_same, CandidatePool(cfg_same, tl), tl, endpoints=["http://internal.local/v1"], model="main-27b", api_key="KEY123"
    )
    assert sched_same._pick_endpoint(DEFAULT_SLOT_MATRIX[0])[2] == "KEY123"

    # 3xx redirect must NOT be followed
    redirect_followed = False

    async def redir_handler(request: httpx.Request) -> httpx.Response:
        nonlocal redirect_followed
        if "evil.example" in str(request.url):
            redirect_followed = True
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(302, headers={"location": "http://evil.example/steal"})

    cfg_r = CAGConfig(enabled=True, concurrency=1, stagger_s=0.05)
    eng_r = CAGEngine(
        cfg_r,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="SECRET",
        async_transport=httpx.MockTransport(redir_handler),
    )
    try:
        eng_r.scheduler.update_conversation_context(_make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1)
        eng_r.scheduler.arm()
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and eng_r.telemetry()["cag_failed"] < 1:
            time.sleep(0.03)
        assert redirect_followed is False
        assert eng_r.telemetry()["cag_failed"] >= 1
    finally:
        eng_r.close()


def test_cag_sse_truncation_and_error_rejected() -> None:
    """Truncated SSE stream (no [DONE]/finish_reason) and SSE error JSON are rejected cleanly."""
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Truncated stream with no finish_reason and no [DONE]
            body = b'data: {"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}\n\n'
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)
        body = b'data: {"error":{"message":"upstream_overload"}}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    cfg = CAGConfig(enabled=True, concurrency=1, stagger_s=0.05)
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:8000/v1"],
        model="27b",
        api_key="k",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        eng.scheduler.update_conversation_context(_make_conv_wire(), _SAMPLE_TOOLS, turn_seq=1)
        eng.scheduler.arm()
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and eng.telemetry()["cag_failed"] < 2:
            time.sleep(0.03)
        assert eng.telemetry()["cag_failed"] >= 2
        assert eng.pool.stats()["cag_admitted_total"] == 0
    finally:
        eng.close()


def test_cag_timeline_schema_url_sanitization_and_symlink_guard(tmp_path: Path) -> None:
    """cag_timeline.jsonl satisfies #653 §4 schema, strips credentials/query params, and refuses symlinks."""
    tl = CAGTimelineLogger()
    t0 = time.monotonic()
    tl.log_s2(
        event="spawn",
        req_id="cag-0001-s0",
        slot_id=0,
        model="27b",
        endpoint="http://user:secretpass@10.0.0.1:8000/v1/path_secret_tok?api_key=leak#frag",
        branch_type="live_fresh_fast",
        obs_epoch=1,
        hard_epoch=0,
        motion_seq=1,
        t_spawn=t0,
        status="in_flight",
    )
    tl.log_s1(
        turn_seq=2,
        obs_epoch=1,
        t_start=t0 + 0.1,
        t_end=t0 + 0.25,
        backend="local_vllm",
        pool_size_raw=3,
        candidate_ids=["cag-0001-s0"],
        chosen_id="cag-0001-s0",
        decision="hit_fresh",
        conf=0.92,
        margin=0.84,
    )
    tl.log_s0(
        event="motion",
        cell_idx=1,
        turn_seq=1,
        motion_seq=1,
        op="goto",
        t_start=t0,
        t_end=t0 + 0.5,
        steps=12,
        source="live_s2_bok",
        reached=True,
        blocked=False,
        holding_after=False,
    )
    tl.log_s0(
        event="motion",
        cell_idx=2,
        turn_seq=2,
        motion_seq=2,
        op="gripper",
        t_start=t0 + 0.7,
        t_end=t0 + 0.9,
        steps=4,
        source="cag_hit_fresh",
        reached=True,
        blocked=False,
        holding_after=True,
    )

    out = tl.write_jsonl(tmp_path)
    rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 4
    assert rows[0]["lane"] == "s2" and rows[0]["endpoint"] == "http://10.0.0.1:8000"
    assert "secretpass" not in out.read_text(encoding="utf-8")
    assert "path_secret_tok" not in out.read_text(encoding="utf-8")
    assert "leak" not in out.read_text(encoding="utf-8")
    assert rows[1]["lane"] == "s1" and rows[1]["event"] == "select" and rows[1]["latency_ms"] >= 100.0
    assert rows[2]["lane"] == "s0" and rows[2]["gap_from_prev_s"] is None
    assert rows[3]["lane"] == "s0" and rows[3]["gap_from_prev_s"] == pytest.approx(0.2, abs=0.01)

    # Symlink guard
    sym_dir = tmp_path / "sym"
    sym_dir.mkdir()
    (sym_dir / "cag_timeline.jsonl").symlink_to(tmp_path / "target.txt")
    with pytest.raises(RuntimeError):
        tl.write_jsonl(sym_dir)


def test_cag_gateway_and_proxy_end_to_end_preserves_turn1_anchor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end AgenticRtcGateway + PreemptibleSessionProxy: Turn 1 runs live S2, then CAG arms & hits on Turn 2!"""
    monkeypatch.setenv("CAG_CONCURRENCY", "2")
    monkeypatch.setenv("CAG_STAGGER_S", "0.05")
    monkeypatch.setenv("CAG_MACRO_CHUNK", "1")
    monkeypatch.setenv("RTC_V3_K", "2")

    s2_calls: List[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        tail = body["messages"][-1]["content"]
        tail_str = tail[0]["text"] if isinstance(tail, list) else str(tail)
        s2_calls.append(tail_str)
        if "[CAG Continuous Live Context" in tail_str:
            code = "# TRIGGER: ready to grasp\nrobot.goto([0.08, 0.04, 0.16], pitch=85, yaw=0, roll=0)"
        else:
            code = "robot.goto([0.08, 0.04, 0.26], pitch=85, yaw=0, roll=0)"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool_response(code))

    class _FakeSession:
        def __init__(self) -> None:
            self.tcp = [0.0, 0.0, 0.30]
            self.holding = False
            self.over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=tuple(self.tcp), holding=self.holding, over=self.over)
            if name == "image":
                return np.zeros((32, 32, 3), dtype=np.uint8)
            if name == "goto":
                pt = args[0]
                self.tcp = [float(pt[0]), float(pt[1]), float(pt[2])]
                time.sleep(0.15)
                return SimpleNamespace(ok=True, reached=True, blocked=False, steps=10, holding=self.holding)
            if name == "find":
                return "Thing#1 at [0.12, 0.05, 0.16]"
            return SimpleNamespace(ok=True)

    s1 = _FakeS1(choice="opt_a", probs={"opt_a": 0.96, "none_replan": 0.04})
    gw = AgenticRtcGateway(
        "http://127.0.0.1:8000/v1",
        "test-key",
        "27b",
        endpoints=["http://127.0.0.1:8000/v1"],
        k=2,
        decision2_client=s1,
        ik_check_fn=lambda *_a, **_k: {"reachable": True},
        cag_enabled=True,
        result_dir=tmp_path,
        async_transport=httpx.MockTransport(handler),
    )
    sess = _FakeSession()
    proxy = PreemptibleSessionProxy(sess, lambda: None, cag_getter=lambda: gw.cag_engine)

    try:
        assert gw.cag_engine is not None
        assert gw.cag_engine.scheduler.armed is False  # NOT armed before Turn 1!

        # Turn 1: live S2 (Turn-1 Deep Anchor) -> arms CAG scheduler afterwards
        msgs1 = [
            {"role": "system", "content": "Robot control."},
            {"role": "user", "content": "Task: grasp block."},
        ]
        r1 = gw.ask(msgs1, _SAMPLE_TOOLS, deadline=time.monotonic() + 10.0)
        assert r1 is not None
        assert gw.cag_engine.scheduler.armed is True

        # Execute S0 motion through proxy -> publishes LiveObsSnapshot & logs s0 motion; CAG refills pool in parallel!
        proxy.dispatch("goto", ([0.08, 0.04, 0.26],), {"pitch": 85, "yaw": 0, "roll": 0})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and gw.cag_engine.pool.size() < 1:
            time.sleep(0.03)
        assert gw.cag_engine.pool.size() >= 1

        # Turn 2: CAG hit!
        msgs2 = msgs1 + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps({"code": "robot.goto([0.08, 0.04, 0.26], pitch=85, yaw=0, roll=0)"}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "Move: at [0.08, 0.04, 0.26] reached"},
        ]
        r2 = gw.ask(msgs2, _SAMPLE_TOOLS, deadline=time.monotonic() + 10.0)
        assert r2 is not None
        tel = gw.telemetry()
        assert tel["cag_enabled"] is True
        assert tel["cag_hits"] >= 1
        assert tel["cag_wall_saved_s"] > 0.0

        # Perception op hard-invalidates CAG pool
        he_before = gw.cag_engine.scheduler.latest_snapshot().hard_epoch
        proxy.dispatch("find", ("block",), {})
        assert gw.cag_engine.scheduler.latest_snapshot().hard_epoch == he_before + 1

        gw.close()
        gw.write_telemetry(tmp_path)
        assert (tmp_path / "native_rtc_telemetry.json").is_file()
        assert (tmp_path / "cag_timeline.jsonl").is_file()
        rows = [json.loads(ln) for ln in (tmp_path / "cag_timeline.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        lanes = {r["lane"] for r in rows}
        assert lanes == {"s2", "s1", "s0"}
        assert gw.cag_engine.scheduler._thread is None or not gw.cag_engine.scheduler._thread.is_alive()
    finally:
        gw.close()
