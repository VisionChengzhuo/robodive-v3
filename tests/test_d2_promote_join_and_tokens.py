"""CAG tests: opt-in `CAG_DEPTH2_PROMOTE_JOIN_S` bounded unlocked post-validation
promotion join wait + `CAG_DEPTH2_MAX_TOKENS` dedicated Depth-2 token cap."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Dict, List

import httpx
import numpy as np
import pytest

from robodive_v3.cag_engine import CAGEngine
from robodive_v3.cag_pool import CAGConfig, CAGCandidate, Reply
from robodive_v3.contingency import extract_structured_actions
from types import SimpleNamespace


class _DelayedSSEStream(httpx.AsyncByteStream):
    def __init__(self, code: str, delay_s: float) -> None:
        self._code = code
        self._delay_s = delay_s

    async def __aiter__(self):
        if self._delay_s > 0.0:
            await asyncio.sleep(self._delay_s)
        c1 = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_d2",
                                "type": "function",
                                "function": {"name": "python", "arguments": json.dumps({"code": self._code})},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        c2 = {
            "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 22},
        }
        yield f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n".encode("utf-8")


class _FakeS1Accept:
    def select_contingency(self, *a: Any, **kw: Any) -> Any:
        opts = kw.get("options") or (a[1] if len(a) > 1 else [])
        cid = getattr(opts[0], "option_id", "opt_a") if opts else "opt_a"
        return SimpleNamespace(
            choice=cid,
            confidence=0.96,
            probs={cid: 0.96, "none_replan": 0.04},
            probabilities={cid: 0.96, "none_replan": 0.04},
            reason="d2_clean",
            latency_ms=12.0,
            raw_text=cid,
        )


def _setup_parent_and_arrive(
    eng: CAGEngine,
    parent_rid: str,
    parent_code: str = "robot.goto([0.42, 0.06, 0.24])",
) -> tuple[Any, Any]:
    t_boot = time.monotonic() + 3.0
    while getattr(eng.scheduler, "_async_client", None) is None and time.monotonic() < t_boot:
        time.sleep(0.01)
    assert getattr(eng.scheduler, "_async_client", None) is not None
    rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "python",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
            },
        }
    ]
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Task: pick object"}]}]
    parent_acts = extract_structured_actions(parent_code)
    eng.scheduler.publish_live_obs(
        primary_rgb=rgb,
        wrist_rgb=rgb,
        tcp_xyz=(0.30, 0.05, 0.28),
        holding=False,
        is_in_motion=False,
        motion_seq=1,
    )
    snap1 = eng.scheduler.update_conversation_context(
        msgs, tools, turn_seq=2, active_code=parent_code, active_actions=parent_acts, committed=True
    )
    assert snap1 is not None
    now = time.monotonic()
    parent_cand = CAGCandidate(
        req_id=parent_rid,
        slot_id=0,
        model="sensenova-roborosi-27b",
        endpoint="http://ep0:18500/v1",
        branch_type="live_fresh_fast",
        scenario_label="nominal",
        obs_epoch=snap1.obs_epoch,
        hard_epoch=snap1.hard_epoch,
        motion_seq=snap1.motion_seq,
        turn_seq=snap1.turn_seq,
        spawn_ts=now - 0.3,
        first_tok_ts=now - 0.15,
        done_ts=now - 0.05,
        obs_ts=now - 0.3,
        rgb_ts=now - 0.3,
        expected_tcp=(0.42, 0.06, 0.24),
        tcp_at_spawn=(0.30, 0.05, 0.28),
        holding_at_spawn=False,
        arms_holding_at_spawn=None,
        trigger="ready",
        code=parent_code,
        reply=Reply(text=f"```python\n{parent_code}\n```", calls=[], finish_reason="stop", usage={}),
        kind="action",
        actions=parent_acts,
    )
    launched = eng.on_cag_turn_committed(
        parent_cand,
        turn_seq=snap1.turn_seq,
        expected_hard_epoch=snap1.hard_epoch,
        expected_committed_seq=snap1.committed_seq,
    )
    assert launched >= 1

    # Clean arrival at planned_end immediately (while delayed D2 stream is still in-flight!)
    eng.scheduler.publish_live_obs(
        primary_rgb=rgb, wrist_rgb=rgb, tcp_xyz=(0.36, 0.055, 0.26), holding=False, is_in_motion=True, motion_seq=2
    )
    eng.scheduler.publish_live_obs(
        primary_rgb=rgb, wrist_rgb=rgb, tcp_xyz=(0.421, 0.060, 0.241), holding=False, is_in_motion=False, motion_seq=2
    )
    eng.scheduler.note_active_motion_seq(2)
    eng.scheduler.record_motion_outcome(
        motion_seq=2, duration_s=0.5, reached=True, blocked=False, origin_hard_epoch=snap1.hard_epoch
    )
    return eng.scheduler.latest_snapshot(), parent_acts


def test_w87c_default_zero_join_preserves_immediate_cancel() -> None:
    """`depth2_promote_join_s=0.0` (default) MUST preserve exact immediate `promotion_pending_cancelled`."""
    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSEStream("# TRIGGER: next\nrobot.goto([0.52, 0.08, 0.18])", delay_s=0.25),
        )

    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, depth2_slots=1, single_arm_topology=True, depth2_promote_join_s=0.0)
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        snap_arr, acts = _setup_parent_and_arrive(eng, "p_zero_join")
        promoted = eng.promote_depth2_if_clean(
            live_snap=snap_arr,
            active_code="robot.goto([0.42, 0.06, 0.24])",
            active_actions=acts,
            tool_completion_ok=True,
            executed_parent_req_id="p_zero_join",
        )
        assert promoted == 0
        tel = eng.telemetry()
        assert tel["d2_promoted"] == 0
        assert tel["d2_promote_wait_count"] == 0
        assert tel["d2_dropped_reasons"].get("promotion_pending_cancelled", 0) >= 1
    finally:
        eng.close()


def test_w87c_promote_join_rescues_inflight_d2_and_serves_via_consume_best() -> None:
    """`depth2_promote_join_s=1.5` waits outside locks for D2 finishing at +0.20s, revalidates atomically,
    promotes (`d2_promoted=1, d2_promote_wait_hits=1`), and serves via `consume_best`!"""
    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSEStream("# TRIGGER: next\nrobot.goto([0.52, 0.08, 0.18])", delay_s=0.20),
        )

    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        depth2_slots=1,
        single_arm_topology=True,
        depth2_promote_join_s=1.5,
        ttl_s=30.0,
        max_obs_age_s=30.0,
        depth2_max_ttl_s=30.0,
    )
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        decision2_client=_FakeS1Accept(),
        ik_check_fn=lambda *a, **kw: {"ok": True},
        async_transport=httpx.MockTransport(handler),
    )
    try:
        snap_arr, acts = _setup_parent_and_arrive(eng, "p_join_hit")
        promoted = eng.promote_depth2_if_clean(
            live_snap=snap_arr,
            active_code="robot.goto([0.42, 0.06, 0.24])",
            active_actions=acts,
            tool_completion_ok=True,
            executed_parent_req_id="p_join_hit",
            deadline=time.monotonic() + 10.0,
        )
        assert promoted == 1
        tel = eng.telemetry()
        assert tel["d2_promoted"] == 1
        assert tel["d2_promote_wait_count"] == 1
        assert tel["d2_promote_wait_hits"] == 1
        assert tel["d2_promote_wait_total_s"] >= 0.08

        res = eng.consume_best(
            turn_seq=3,
            active_code="robot.goto([0.42, 0.06, 0.24])",
            active_actions=acts,
            post_state_info={"tcp_xyz": (0.421, 0.060, 0.241), "holding": False},
            estimated_live_s2_s=8.0,
            deadline=time.monotonic() + 10.0,
            tool_completion_ok=True,
        )
        assert res.hit is True
        assert res.chosen is not None
        assert res.chosen.branch_type == "depth2_chained"
        assert "0.52" in res.chosen.code
    finally:
        eng.close()


def test_w87c_promote_join_timeout_cancels_fail_closed() -> None:
    """When in-flight D2 exceeds `depth2_promote_join_s`, it cancels fail-closed (`promotion_pending_cancelled`)."""
    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSEStream("# TRIGGER: slow\nrobot.goto([0.52, 0.08, 0.18])", delay_s=2.0),
        )

    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, depth2_slots=1, single_arm_topology=True, depth2_promote_join_s=0.12)
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        snap_arr, acts = _setup_parent_and_arrive(eng, "p_join_timeout")
        promoted = eng.promote_depth2_if_clean(
            live_snap=snap_arr,
            active_code="robot.goto([0.42, 0.06, 0.24])",
            active_actions=acts,
            tool_completion_ok=True,
            executed_parent_req_id="p_join_timeout",
        )
        assert promoted == 0
        tel = eng.telemetry()
        assert tel["d2_promoted"] == 0
        assert tel["d2_promote_wait_count"] == 1
        assert tel["d2_promote_wait_hits"] == 0
        assert tel["d2_dropped_reasons"].get("promotion_pending_cancelled", 0) >= 1
    finally:
        eng.close()


@pytest.mark.parametrize("race_mode", ["hard_epoch", "drop_d2", "stop_flag"])
def test_w87c_promote_join_race_safety_fail_closed(race_mode: str) -> None:
    """Race safety: if `hard_epoch`, `d2_gen` (`drop_depth2`), or `stop` trips during the unlocked wait,
    post-wait atomic revalidation MUST reject promotion 100% fail-closed (`d2_promoted == 0`)."""
    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSEStream("# TRIGGER: race\nrobot.goto([0.52, 0.08, 0.18])", delay_s=0.25),
        )

    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        depth2_slots=1,
        single_arm_topology=True,
        depth2_promote_join_s=1.5,
        ttl_s=30.0,
        max_obs_age_s=30.0,
    )
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        async_transport=httpx.MockTransport(handler),
    )
    stop_flag = {"v": False}
    try:
        snap_arr, acts = _setup_parent_and_arrive(eng, f"p_race_{race_mode}")

        def _trip_race() -> None:
            time.sleep(0.08)
            if race_mode == "hard_epoch":
                eng.scheduler.invalidate_hard("concurrent_reset")
            elif race_mode == "drop_d2":
                eng.drop_depth2("live_s2_preempt")
            elif race_mode == "stop_flag":
                stop_flag["v"] = True

        t = threading.Thread(target=_trip_race, daemon=True)
        t.start()
        promoted = eng.promote_depth2_if_clean(
            live_snap=snap_arr,
            active_code="robot.goto([0.42, 0.06, 0.24])",
            active_actions=acts,
            tool_completion_ok=True,
            executed_parent_req_id=f"p_race_{race_mode}",
            stop=lambda: stop_flag["v"],
        )
        t.join(timeout=2.0)
        assert promoted == 0
        assert eng.telemetry()["d2_promoted"] == 0
        assert eng.pool.size() == 0
    finally:
        eng.close()


def test_w87c_promote_join_skips_wait_when_depth1_pool_already_ready() -> None:
    """spec Tip 1: When a healthy Depth-1 candidate is already in `self.pool`, `promote_depth2_if_clean`
    MUST skip the join wait (`d2_promote_wait_count == 0`) so 0ms Depth-1 hits are never stalled!"""
    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSEStream("# TRIGGER: d2\nrobot.goto([0.52, 0.08, 0.18])", delay_s=0.40),
        )

    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        depth2_slots=1,
        single_arm_topology=True,
        depth2_promote_join_s=2.0,
        ttl_s=30.0,
        max_obs_age_s=30.0,
    )
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        snap_arr, acts = _setup_parent_and_arrive(eng, "p_d1_ready")
        now = time.monotonic()
        d1_code = "robot.goto([0.48, 0.06, 0.20])"
        d1_cand = CAGCandidate(
            req_id="d1_already_ready",
            slot_id=0,
            model="sensenova-roborosi-27b",
            endpoint="http://ep0:18500/v1",
            branch_type="live_fresh_fast",
            scenario_label="nominal",
            obs_epoch=snap_arr.obs_epoch,
            hard_epoch=snap_arr.hard_epoch,
            motion_seq=snap_arr.motion_seq,
            turn_seq=snap_arr.turn_seq,
            spawn_ts=now - 0.2,
            first_tok_ts=now - 0.1,
            done_ts=now - 0.02,
            obs_ts=now - 0.2,
            rgb_ts=now - 0.2,
            expected_tcp=(0.48, 0.06, 0.20),
            tcp_at_spawn=(0.421, 0.060, 0.241),
            holding_at_spawn=False,
            arms_holding_at_spawn=None,
            trigger="ready",
            code=d1_code,
            reply=Reply(text=f"```python\n{d1_code}\n```", calls=[], finish_reason="stop", usage={}),
            kind="action",
            actions=extract_structured_actions(d1_code),
        )
        assert eng.pool.admit(d1_cand)[0]
        t0 = time.monotonic()
        promoted = eng.promote_depth2_if_clean(
            live_snap=snap_arr,
            active_code="robot.goto([0.42, 0.06, 0.24])",
            active_actions=acts,
            tool_completion_ok=True,
            executed_parent_req_id="p_d1_ready",
        )
        dt = time.monotonic() - t0
        assert promoted == 0
        assert dt < 0.20, f"Expected immediate skip when D1 is ready, took {dt:.3f}s"
        assert eng.telemetry()["d2_promote_wait_count"] == 0
    finally:
        eng.close()


def test_w87c_depth2_max_tokens_isolated_from_depth1_and_macro_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """`CAG_DEPTH2_MAX_TOKENS` sets `max_tokens` strictly on Depth-2 HTTP requests (even <256 under
    `safe_macro_chunk_v2=True`) while Depth-1 keeps `bg_max_tokens=512`, and `from_env` clamps cleanly."""
    monkeypatch.setenv("CAG_DEPTH2_CHAIN", "1")
    monkeypatch.setenv("CAG_DEPTH2_PROMOTE_JOIN_S", "1.75")
    monkeypatch.setenv("CAG_DEPTH2_MAX_TOKENS", "192")
    monkeypatch.setenv("CAG_BG_MAX_TOKENS", "512")
    env_cfg = CAGConfig.from_env()
    assert env_cfg.depth2_promote_join_s == pytest.approx(1.75)
    assert env_cfg.depth2_max_tokens == 192
    assert env_cfg.bg_max_tokens == 512

    seen_tokens: Dict[str, List[int]] = {"d2": [], "d1": []}

    async def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        mt = int(body.get("max_tokens", -1))
        txt = json.dumps(body.get("messages", []))
        if "Depth-2" in txt or "QUEUED" in txt or "planned_end" in txt:
            seen_tokens["d2"].append(mt)
        else:
            seen_tokens["d1"].append(mt)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSEStream("# TRIGGER: tok\nrobot.goto([0.52, 0.08, 0.18])", delay_s=0.01),
        )

    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        depth2_slots=1,
        single_arm_topology=True,
        bg_max_tokens=512,
        depth2_max_tokens=192,
        safe_macro_chunk_v2=True,
        depth2_promote_join_s=1.5,
        ttl_s=30.0,
        max_obs_age_s=30.0,
    )
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        async_transport=httpx.MockTransport(handler),
    )
    try:
        snap_arr, acts = _setup_parent_and_arrive(eng, "p_tok_cap")
        promoted = eng.promote_depth2_if_clean(
            live_snap=snap_arr,
            active_code="robot.goto([0.42, 0.06, 0.24])",
            active_actions=acts,
            tool_completion_ok=True,
            executed_parent_req_id="p_tok_cap",
        )
        assert promoted == 1
        assert seen_tokens["d2"] == [192], f"Expected D2 max_tokens=[192], got {seen_tokens}"
        tel = eng.telemetry()
        assert tel["cag_depth2_max_tokens"] == 192
        assert tel["cag_bg_max_tokens"] == 512
        assert tel["cag_depth2_promote_join_s"] == pytest.approx(1.5)
    finally:
        eng.close()
