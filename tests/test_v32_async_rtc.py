"""RoboDive v3.2 unit tests: AsyncTrajectoryStreamer, Decision2.select_in_motion, zero-wait prefetch handoff."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator, Dict, List

import httpx
import numpy as np

from hexashell.runtime.episode import TOOLS as NATIVE_TOOLS
from robodive_v3.async_rtc import AsyncTrajectoryStreamer, LatestObsSlot
from robodive_v3.decision2 import Decision2Client, Decision2Config, build_in_motion_payload
from robodive_v3.gateway import AgenticRtcGateway


class _FastSSE(httpx.AsyncByteStream):
    def __init__(self, chunks: List[str], *, delay_s: float = 0.01) -> None:
        self._chunks = [c.encode("utf-8") for c in chunks]
        self._delay_s = delay_s

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        for c in self._chunks:
            yield c
            await asyncio.sleep(0)


def _sse_goto(xyz: List[float], *, comp_tok: int = 40) -> List[str]:
    args = json.dumps({"code": f"robot.goto({xyz}, pitch=90)"})
    return [
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'call_bg', 'type': 'function', 'function': {'name': 'python', 'arguments': args}}]}}]})}\n\n",
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 120, 'completion_tokens': comp_tok}})}\n\n",
        "data: [DONE]\n\n",
    ]


def _msgs() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a robot controller."},
        {"role": "user", "content": "# Task card\n\npick the cream cheese and place it in the basket"},
    ]


def test_v32_in_motion_payload_schema_and_exact_color_legend() -> None:
    payload = build_in_motion_payload(
        "pick cream cheese",
        "goto([0.50, 0.10, 0.20])",
        [{"code": "robot.goto([0.55, 0.12, 0.18])", "targets_xyz": [[0.55, 0.12, 0.18]], "ik_status": "[IK: ok]"}],
        overlay_rgb={"primary": np.zeros((16, 16, 3), dtype=np.uint8), "wrist": np.zeros((16, 16, 3), dtype=np.uint8)},
    )
    txt = payload["input"][0]["text"]
    assert "A (color=cyan" in txt
    assert "C0=green, C1=orange, C2=magenta" in txt
    assert payload["input"][1]["resolution"] == "high"
    q = payload["questions"]["select_in_motion"]
    assert q["type"] == "choice"
    assert {"continue_active", "early_stop", "switch_c0"} <= set(q["criteria"].keys())


def test_v32_staggered_background_streamer_in_motion_switch_early_stop_and_zero_wait_prefetch() -> None:
    """End-to-end v3.2: staggered bg requests -> fresh candidates -> Decision2 switch & early_stop -> zero-wait ask() prefetch."""
    bg_calls = 0

    def s2_handler(req: httpx.Request) -> httpx.Response:
        nonlocal bg_calls
        bg_calls += 1
        # Newer frames produce corrected target [0.58, 0.14, 0.16]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_goto([0.58, 0.14, 0.16]), delay_s=0.01))

    d2_mode = {"mode": "switch"}

    def d2_handler(req: httpx.Request) -> httpx.Response:
        if d2_mode["mode"] == "switch":
            return httpx.Response(200, json={"answers": {"select_in_motion": {"probabilities": {"continue_active": 0.20, "early_stop": 0.05, "switch_c0": 0.75}}}})
        if d2_mode["mode"] == "early_stop":
            return httpx.Response(200, json={"answers": {"select_in_motion": {"probabilities": {"continue_active": 0.10, "early_stop": 0.85, "switch_c0": 0.05}}}})
        return httpx.Response(200, json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.80, "cand_1": 0.20}}}})

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(d2_handler),
    )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=0.5,
        async_rtc_enabled=True,
        prefetch_max_age_s=5.0,
        prefetch_min_bok_cands=1,
        decision2_client=d2,
        ik_check_fn=lambda xyz, ang, arm=None: {"ok": True, "err_mm": 0.2, "reason": "ok"},
        ik_prescreen_enabled=True,
        render_overlay_fn=lambda _m: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
        async_transport=httpx.MockTransport(s2_handler),
    )
    assert gw.streamer is not None
    # Speed up stagger interval for unit test
    gw.streamer._stagger_s = 0.05

    try:
        t_start = time.monotonic()
        # Publish live in-motion observation (main thread ONLY)
        gw.streamer.publish_obs(
            LatestObsSlot(
                obs_ts=t_start + 0.01,
                primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
                wrist_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
                tcp_xyz=(0.40, 0.05, 0.25),
                task_description="pick cream cheese",
                conv_wire=tuple(_msgs()),
                tools=tuple(NATIVE_TOOLS),
            )
        )
        gw.streamer.start_motion(active_obs_ts=t_start, active_target_xyz=(0.50, 0.10, 0.20))

        # Wait briefly for staggered background streamer to produce >= 1 fresh candidate
        deadline_wait = time.monotonic() + 2.0
        while time.monotonic() < deadline_wait and gw.streamer.telemetry()["bg_fresh_candidates"] < 1:
            time.sleep(0.02)

        assert gw.streamer.telemetry()["bg_stagger_requests"] >= 1
        assert gw.streamer.telemetry()["bg_fresh_candidates"] >= 1
        gw.streamer.record_micro_chunk()

        # 1. Online Decision2 SWITCH decision (p_switch=0.75 >= 0.45, margin=0.55 >= 0.12)
        d2_mode["mode"] = "switch"
        dec_sw = gw.streamer.evaluate_in_motion(
            active_target_xyz=(0.50, 0.10, 0.20),
            active_angles=(90.0, 0.0, 0.0),
            active_obs_ts=t_start,
            overlay_fn=lambda _active, _cands: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
            ik_check_fn=lambda xyz, ang, arm=None: {"ok": True, "err_mm": 0.2, "reason": "ok"},
        )
        assert dec_sw.action == "switch"
        assert dec_sw.candidate is not None
        assert dec_sw.candidate.targets_xyz[0] == (0.58, 0.14, 0.16)

        # Publish a fresher frame so a new candidate arrives after switch evicted the old one
        prev_f = gw.streamer.telemetry()["bg_fresh_candidates"]
        gw.streamer.publish_obs(LatestObsSlot(obs_ts=t_start + 0.05, primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.45, 0.08, 0.22)))
        dl_e = time.monotonic() + 2.0
        while time.monotonic() < dl_e and gw.streamer.telemetry()["bg_fresh_candidates"] <= prev_f:
            time.sleep(0.02)

        # 2. Online Decision2 EARLY_STOP decision (p_stop=0.85 >= 0.80)
        d2_mode["mode"] = "early_stop"
        dec_stop = gw.streamer.evaluate_in_motion(
            active_target_xyz=(0.50, 0.10, 0.20),
            active_angles=(90.0, 0.0, 0.0),
            active_obs_ts=t_start,
            overlay_fn=lambda _active, _cands: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
        )
        assert dec_stop.action == "early_stop"

        # Wait for one new fresh candidate after early_stop cleared the pool, then test zero-wait prefetch!
        prev_fresh = gw.streamer.telemetry()["bg_fresh_candidates"]
        deadline_w2 = time.monotonic() + 2.0
        while time.monotonic() < deadline_w2 and gw.streamer.telemetry()["bg_fresh_candidates"] <= prev_fresh:
            time.sleep(0.02)

        gw.streamer.stop_motion(keep_fresh=True)
        calls_before_ask = bg_calls
        d2_mode["mode"] = "idle"
        reply = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
        assert "0.58" in reply.calls[0]["function"]["arguments"]
        assert bg_calls == calls_before_ask, "Zero-wait prefetch must NOT issue a new vLLM request!"

        tel = gw.telemetry()
        assert tel["bg_stagger_requests"] >= 1
        assert tel["bg_fresh_candidates"] >= 1
        assert tel["in_motion_d2_checks"] == 2
        assert tel["in_motion_d2_ok"] == 2
        assert tel["in_motion_d2_errors"] == 0
        assert tel["in_motion_switches"] == 1
        assert tel["in_motion_early_stops"] == 1
        assert tel["micro_chunks_executed"] == 1
        assert tel["prefetch_hits"] == 1
        assert tel["overlap_saved_s"] > 0.0
    finally:
        gw.close()


def test_v32_bug_fixes_context_push_no_replay_after_switch_and_cross_arm_filter() -> None:
    """Regression for BUG-V3.2-1 (ask() pushes conv_wire/tools), BUG-V3.2-3 (no replay after switch), BUG-V3.2-4 (cross-arm)."""
    req_count = 0

    def s2_handler(req: httpx.Request) -> httpx.Response:
        nonlocal req_count
        req_count += 1
        # Emit right-arm goto on live ask(), left-arm goto on bg requests
        code = 'robot.goto("right", [0.50, -0.15, 0.20])' if req_count <= 2 else 'robot.goto("left", [0.40, 0.20, 0.18])'
        args = json.dumps({"code": code})
        chunks = [
            f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'c1', 'type': 'function', 'function': {'name': 'python', 'arguments': args}}]}}]})}\n\n",
            f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 100, 'completion_tokens': 25}})}\n\n",
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(chunks, delay_s=0.01))

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"answers": {"select_in_motion": {"probabilities": {"continue_active": 0.15, "early_stop": 0.05, "switch_c0": 0.80}}}})
        ),
    )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=1,
        async_rtc_enabled=True,
        decision2_client=d2,
        async_transport=httpx.MockTransport(s2_handler),
    )
    assert gw.streamer is not None
    gw.streamer._stagger_s = 0.04
    try:
        # BUG-V3.2-1: Call update_context via ask() (simulate k=2 so async_transport is used)
        gw._k = 2
        gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
        # Publish ONLY RGB + TCP (empty conv_wire/tools) — streamer MUST already have conv_wire/tools from ask()!
        t0 = time.monotonic()
        gw.streamer.publish_obs(LatestObsSlot(obs_ts=t0 + 0.01, primary_rgb=np.zeros((8, 8, 3), dtype=np.uint8), tcp_xyz=(0.4, 0.0, 0.2)))
        gw.streamer.start_motion(active_obs_ts=t0, active_target_xyz=(0.50, -0.15, 0.20), arm="right")
        dl = time.monotonic() + 1.5
        while time.monotonic() < dl and gw.streamer.telemetry()["bg_fresh_candidates"] < 1:
            time.sleep(0.02)
        assert gw.streamer.telemetry()["bg_stagger_requests"] >= 1, "BUG-V3.2-1: bg streamer must fire after ask()!"
        assert gw.streamer.telemetry()["bg_fresh_candidates"] >= 1

        # BUG-V3.2-4: Active arm is "right", fresh candidate is "left" -> MUST be filtered out (continue_active)!
        dec_cross = gw.streamer.evaluate_in_motion(
            active_target_xyz=(0.50, -0.15, 0.20),
            active_obs_ts=t0,
            arm="right",
            overlay_fn=lambda _a, _c, arm=None: {"primary": np.zeros((8, 8, 3), dtype=np.uint8)},
        )
        assert dec_cross.action == "continue_active"
        assert dec_cross.reason == "all_fresh_ik_unreachable"

        # Now evaluate on matching arm="left" -> switches and evicts switched candidate (BUG-V3.2-3)!
        gw.streamer.stop_motion(keep_fresh=True)
        dec_same = gw.streamer.evaluate_in_motion(
            active_target_xyz=(0.40, 0.10, 0.20),
            active_obs_ts=t0,
            arm="left",
            overlay_fn=lambda _a, _c, arm=None: {"primary": np.zeros((8, 8, 3), dtype=np.uint8)},
        )
        assert dec_same.action == "switch"
        # Pool must now be empty so next ask() does NOT replay the already-switched candidate!
        assert len(gw.streamer.get_fresh_candidates(max_age_s=10.0)) == 0
    finally:
        gw.close()


def test_v32_pool_monotonic_watermark_rejects_late_stale_inflight_put() -> None:
    from hexashell.runtime.llm import Reply
    from robodive_v3.async_rtc import FreshCandidate, FreshCandidatePool

    pool = FreshCandidatePool()
    pool.evict_up_to(10.0)
    stale = FreshCandidate(obs_ts=9.0, created_at=10.5, reply=Reply("", [], "tool_calls", {}), kind="action", code="robot.goto([0.5,0.1,0.2])")
    assert pool.put(stale) is False
    assert len(pool) == 0
    fresh = FreshCandidate(obs_ts=10.5, created_at=10.6, reply=Reply("", [], "tool_calls", {}), kind="action", code="robot.goto([0.5,0.1,0.2])")
    assert pool.put(fresh) is True
    assert len(pool) == 1


def test_v321_short_motion_drain_inflight_and_ask_handoff() -> None:
    """Short motion (0.12s < 0.28s LLM latency): stop_motion(drain_inflight=True) keeps hot
    in-flight bg streams alive so ask() drains them with bg_fresh_candidates>=1, prefetch_hits>=1,
    overlap_saved_s>0, and zero extra live vLLM requests!"""
    req_counts = {"live": 0, "bg": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        last_content = msgs[-1].get("content") if msgs else ""
        is_bg = isinstance(last_content, list) and any(
            isinstance(p, dict) and "[In-Motion Live Observation" in str(p.get("text", ""))
            for p in last_content
        )
        if is_bg:
            req_counts["bg"] += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FastSSE(_sse_goto([0.44, 0.08, 0.20]), delay_s=0.28),
            )
        req_counts["live"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FastSSE(_sse_goto([0.50, 0.10, 0.22]), delay_s=0.01),
        )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=0.2,
        async_rtc_enabled=True,
        prefetch_max_age_s=2.0,
        inflight_drain_s=1.5,
        prefetch_min_bok_cands=1,
        async_transport=httpx.MockTransport(handler),
    )
    assert gw.streamer is not None
    gw.streamer._stagger_s = 0.08
    gw.streamer._inflight_min_elapsed_s = 0.05

    try:
        # Turn 1: live ask() pushes conv_wire + turn_seq=1
        r1 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.5" in r1.calls[0]["function"]["arguments"]
        live_after_turn1 = req_counts["live"]
        assert live_after_turn1 >= 1

        # Simulate short 0.12s goto() (< 0.28s LLM latency): publish obs & start motion
        t_obs = time.monotonic() + 0.001
        gw.streamer.publish_obs(
            LatestObsSlot(
                obs_ts=t_obs,
                primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
                tcp_xyz=(0.30, 0.0, 0.20),
                task_description="pick the cream cheese",
            )
        )
        gw.streamer.start_motion(active_obs_ts=t_obs, active_target_xyz=(0.50, 0.10, 0.22))
        time.sleep(0.12)
        # Motion ends BEFORE 0.28s vLLM finishes -> soft stop drains hot in-flight streams!
        gw.streamer.stop_motion(keep_fresh=True, drain_inflight=True)
        assert gw.streamer.telemetry()["bg_fresh_candidates"] == 0
        assert gw.streamer.has_hot_inflight(required_turn_seq=gw._turn_seq, min_elapsed_s=0.05)

        # Turn 2: ask() waits for the already-hot in-flight bg stream instead of starting from scratch!
        r2 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert "0.44" in r2.calls[0]["function"]["arguments"]
        assert req_counts["live"] == live_after_turn1, f"Expected zero extra live requests on prefetch drain hit, got {req_counts}"
        tel = gw.telemetry()
        assert tel["bg_stagger_requests"] >= 1
        assert tel["bg_fresh_candidates"] >= 1
        assert tel["prefetch_hits"] >= 1
        assert tel["overlap_saved_s"] > 0.0
    finally:
        gw.close()


def test_v321_consecutive_goto_relay_triggers_in_motion_switch_and_early_stop_cancels() -> None:
    """Consecutive goto(above) -> goto(down) within the same cell relays hot bg stream from goto(above)
    into goto(down)'s evaluate_in_motion(), triggering in_motion_d2_ok>=1 & in_motion_switches>=1.
    Also verifies stop_motion(keep_fresh=False, drain_inflight=False) hard-cancels on early_stop."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        last_content = msgs[-1].get("content") if msgs else ""
        is_bg = isinstance(last_content, list) and any(
            isinstance(p, dict) and "[In-Motion Live Observation" in str(p.get("text", ""))
            for p in last_content
        )
        if is_bg:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FastSSE(_sse_goto([0.41, -0.05, 0.14]), delay_s=0.22),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FastSSE(_sse_goto([0.50, 0.10, 0.30]), delay_s=0.01),
        )

    def d2_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"answers": {"select_in_motion": {"probabilities": {"continue_active": 0.12, "early_stop": 0.0, "switch_c0": 0.88}}}},
        )

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(d2_handler),
    )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=0.2,
        async_rtc_enabled=True,
        decision2_client=d2,
        async_transport=httpx.MockTransport(handler),
    )
    assert gw.streamer is not None
    gw.streamer._stagger_s = 0.08

    try:
        gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)

        # Motion 1: goto(above) lasts only 0.10s (< 0.22s bg latency), stops with drain_inflight=True
        t1 = time.monotonic() + 0.001
        gw.streamer.publish_obs(
            LatestObsSlot(obs_ts=t1, primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.3, 0.0, 0.3))
        )
        gw.streamer.start_motion(active_obs_ts=t1, active_target_xyz=(0.50, 0.10, 0.30))
        time.sleep(0.10)
        gw.streamer.stop_motion(keep_fresh=True, drain_inflight=True)

        # Motion 2: consecutive goto(down) in the SAME cell (same turn_seq)
        t2 = time.monotonic() + 0.001
        gw.streamer.publish_obs(
            LatestObsSlot(obs_ts=t2, primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.50, 0.10, 0.30))
        )
        gw.streamer.start_motion(active_obs_ts=t2, active_target_xyz=(0.50, 0.10, 0.15))

        # Wait until goto(above)'s relayed bg request finishes midway through goto(down)
        dec = None
        for _ in range(30):
            time.sleep(0.03)
            dec = gw.streamer.evaluate_in_motion(
                (0.50, 0.10, 0.15),
                active_obs_ts=t2,
                overlay_fn=lambda active_xyz, cands, arm=None: np.zeros((16, 16, 3), dtype=np.uint8),
            )
            if dec.action == "switch":
                break
        assert dec is not None and dec.action == "switch", f"Expected relayed in-motion switch, got {dec}"
        assert dec.target_xyz == (0.41, -0.05, 0.14)
        tel = gw.streamer.telemetry()
        assert tel["in_motion_d2_checks"] >= 1
        assert tel["in_motion_d2_ok"] >= 1
        assert tel["in_motion_switches"] >= 1

        # Hard cancel (early_stop path) must clear pool and stop draining cleanly
        gw.streamer.stop_motion(keep_fresh=False, drain_inflight=False)
        assert len(gw.streamer.get_fresh_candidates(max_age_s=10.0)) == 0
        assert gw.streamer.active_inflight_count() == 0
    finally:
        gw.close()


def test_v321_stop_aborts_drain_and_soft_stop_prune_never_leaks_inflight_meta() -> None:
    """BUG-V3.2.1-1 & BUG-V3.2.1-2 regression:
    - Soft-stop pruning (`bg_max_inflight=3` -> `drain_keep_n=1`) must gather dropped tasks & purge `_inflight_meta`.
    - `stop()` callback firing mid-drain immediately aborts `wait_for_fresh_candidates` & `_try_consume_prefetch`."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        last_content = msgs[-1].get("content") if msgs else ""
        is_bg = isinstance(last_content, list) and any(
            isinstance(p, dict) and "[In-Motion Live Observation" in str(p.get("text", ""))
            for p in last_content
        )
        if is_bg:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FastSSE(_sse_goto([0.42, 0.05, 0.19]), delay_s=0.60),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FastSSE(_sse_goto([0.50, 0.10, 0.22]), delay_s=0.01),
        )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=0.2,
        async_rtc_enabled=True,
        inflight_drain_s=2.0,
        async_transport=httpx.MockTransport(handler),
    )
    assert gw.streamer is not None
    gw.streamer._stagger_s = 0.05
    gw.streamer._bg_max_inflight = 3
    gw.streamer._drain_keep_n = 1
    gw.streamer._inflight_min_elapsed_s = 0.02

    try:
        gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        t_obs = time.monotonic() + 0.001
        gw.streamer.publish_obs(
            LatestObsSlot(obs_ts=t_obs, primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8), tcp_xyz=(0.3, 0.0, 0.2))
        )
        gw.streamer.start_motion(active_obs_ts=t_obs, active_target_xyz=(0.50, 0.10, 0.22))
        # Let 3 staggered bg streams spawn, then soft-stop with drain_keep_n=1 (prunes 2 dropped tasks!)
        time.sleep(0.18)
        gw.streamer.stop_motion(keep_fresh=True, drain_inflight=True)

        # Trigger stop() mid-drain -> wait_for_fresh_candidates & _try_consume_prefetch must abort fast!
        stop_flag = {"stopped": False}
        import threading as _th
        _th.Timer(0.06, lambda: stop_flag.__setitem__("stopped", True)).start()
        t0 = time.monotonic()
        res, hs = gw._try_consume_prefetch(_msgs(), deadline=time.monotonic() + 10.0, stop=lambda: stop_flag["stopped"])
        elapsed = time.monotonic() - t0
        assert res is None and hs == []
        assert elapsed < 0.4, f"Expected immediate stop() abort during drain, took {elapsed:.3f}s"

        # After cancel_draining(), _inflight_meta MUST be completely empty (zero leaked req_ids!)
        assert gw.streamer.active_inflight_count() == 0
        assert not gw.streamer.has_hot_inflight(min_elapsed_s=0.0)
    finally:
        gw.close()

import pytest as _pytest_v361


@_pytest_v361.fixture(autouse=True)
def _disable_v361_smart_k1_for_legacy_2msg_tests(monkeypatch):
    """Legacy v3.0-v3.3 unit tests use synthetic 2-message [system, user] fixtures to test K>1 racing."""
    monkeypatch.setenv("RTC_V361_SMART_K1", "0")
