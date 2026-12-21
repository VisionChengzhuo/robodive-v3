"""RoboDive v3.3 unit tests covering all 5 architectural improvements:
1. Motion-only async streaming (no bg streaming on find/measure/look + stale pool clear)
2. Zero-bypass Visual BoK prefetch (Case A >=2 zero-wait BoK, Case B 1-cand head-start merge, Case C perc discard)
3. Zero-tax between-call in-motion visual switching / early-stop (0 extra chunks)
4. Decoupled fast-perception (RTC_V33_PERC_ORDER=1, 0s tail wait) vs deep-action harvest + ACT_PRIO guard
5. Decision2 single jittered retry on HTTP 429 / 503 within 5.0s budget
"""

from __future__ import annotations

import asyncio
import json
import time
import types
from typing import Any, AsyncIterator, Dict, List

import httpx
import numpy as np

from hexashell.runtime.episode import TOOLS as NATIVE_TOOLS
from hexashell.runtime.llm import Reply
from robodive_v3.async_rtc import FreshCandidate, InMotionDecision, LatestObsSlot
from robodive_v3.decision2 import Decision2Client, Decision2Config
from robodive_v3.gateway import AgenticRtcGateway
from robodive_v3.runner import PreemptibleSessionProxy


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


def _sse_code(code: str, *, comp_tok: int = 40) -> List[str]:
    args = json.dumps({"code": code})
    return [
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'call_0', 'type': 'function', 'function': {'name': 'python', 'arguments': args}}]}}]})}\n\n",
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 100, 'completion_tokens': comp_tok}})}\n\n",
        "data: [DONE]\n\n",
    ]


def _msgs() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a robot controller."},
        {"role": "user", "content": "# Task card\n\npick the red block and place it in the basket"},
    ]


def _make_fc(
    code: str,
    *,
    kind: str = "action",
    targets_xyz: tuple = ((0.45, 0.10, 0.20),),
    turn_seq: int = 1,
    obs_ts: float | None = None,
) -> FreshCandidate:
    now = time.monotonic()
    reply = Reply(
        text="",
        calls=[{"id": "call_bg", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}],
        finish_reason="tool_calls",
        usage={"prompt": 100, "completion": 50},
        reasoning="bg plan",
        attempts=1,
        seconds=2.5,
    )
    return FreshCandidate(
        obs_ts=now if obs_ts is None else obs_ts,
        created_at=now,
        reply=reply,
        kind=kind,
        code=code,
        targets_xyz=targets_xyz,
        turn_seq=turn_seq,
    )


def test_v33_motion_only_streaming_clears_on_find_measure_look() -> None:
    """Change 1: find/measure/look NEVER start bg streaming and ALWAYS clear stale pool; goto/gripper DO stream."""
    class _SpySess:
        def __init__(self) -> None:
            self.calls: List[str] = []
            self.session_over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            self.calls.append(name)
            return types.SimpleNamespace(ok=True, reached=True, at=[0.0, 0.0, 0.0], steps=1)

    class _SpyStreamer:
        def __init__(self) -> None:
            self._current_turn_seq = 1
            self.starts: List[Any] = []
            self.stops: List[tuple[bool, bool]] = []

        def latest_obs(self) -> Any:
            return None

        def publish_obs(self, slot: Any) -> None:
            pass

        def start_motion(self, obs_ts: float, target: Any, **kw: Any) -> None:
            self.starts.append(target)

        def stop_motion(self, *, keep_fresh: bool = True, drain_inflight: bool = True) -> None:
            self.stops.append((keep_fresh, drain_inflight))

        def evaluate_in_motion(self, *args: Any, **kw: Any) -> InMotionDecision:
            return InMotionDecision(action="continue_active")

        def record_micro_chunk(self) -> None:
            pass

    sess = _SpySess()
    st = _SpyStreamer()
    proxy = PreemptibleSessionProxy(sess, lambda: st, chunk_m=0.20, max_chunks=2)

    # Physical motion: goto + gripper trigger bg streaming
    proxy.dispatch("goto", ([0.12, 0.0, 0.0],), {})
    proxy.dispatch("gripper", (), {"open": False})
    assert len(st.starts) == 2
    assert st.stops[-1] == (True, True)

    # Perception stdout tools: find / measure / look NEVER start bg streaming and hard-clear stale pool
    for op in ("find", "measure", "look"):
        prev_starts = len(st.starts)
        proxy.dispatch(op, (), {})
        assert len(st.starts) == prev_starts, f"{op} must NOT start bg streaming!"
        assert st.stops[-1] == (False, False), f"{op} must hard-clear stale bg candidates!"


def test_v33_prefetch_zero_bypass_bok_and_headstart_merge_and_perc_discard() -> None:
    """Change 2:
    - Case A (>=2 fresh action cands): direct Visual BoK with 0 live requests (`prefetch_bok_hits == 1`).
    - Case B (1 fresh action cand): NEVER bypassed raw; merged as head-start (`prefetch_headstart_merges == 1`)
      with `max(1, K - 1)` live replicas and full Visual BoK!
    - Case C (perception-only bg cand): discarded cleanly (`prefetch_discarded_stale >= 1`)."""
    live_calls = {"n": 0}
    d2_calls = {"n": 0}

    def s2_handler(req: httpx.Request) -> httpx.Response:
        live_calls["n"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FastSSE(_sse_code("robot.goto([0.55, 0.05, 0.20], pitch=90)"), delay_s=0.02),
        )

    def d2_handler(req: httpx.Request) -> httpx.Response:
        d2_calls["n"] += 1
        return httpx.Response(
            200,
            json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.25, "cand_1": 0.75}}}},
        )

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(d2_handler),
    )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=3,
        action_m=3,
        action_harvest_s=0.3,
        async_rtc_enabled=True,
        prefetch_max_age_s=5.0,
        prefetch_min_bok_cands=2,
        decision2_client=d2,
        ik_check_fn=lambda xyz, ang, arm=None: {"ok": True, "err_mm": 0.2, "reason": "ok"},
        ik_prescreen_enabled=True,
        render_overlay_fn=lambda _m: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
        async_transport=httpx.MockTransport(s2_handler),
    )
    assert gw.streamer is not None

    try:
        # Case A: 2 fresh action candidates -> zero-wait Visual BoK (0 live vLLM calls!)
        gw._turn_seq = 1
        gw.streamer._pool.put(_make_fc("robot.goto([0.40, 0.01, 0.20])", targets_xyz=((0.40, 0.01, 0.20),), turn_seq=1))
        gw.streamer._pool.put(_make_fc("robot.goto([0.48, 0.02, 0.20])", targets_xyz=((0.48, 0.02, 0.20),), turn_seq=1))
        r_a = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert live_calls["n"] == 0, "Case A (>=2 fresh actions) must NOT launch live vLLM calls!"
        assert d2_calls["n"] == 1, "Case A must run Visual BoK!"
        assert "0.48" in r_a.calls[0]["function"]["arguments"] or "0.4" in r_a.calls[0]["function"]["arguments"]

        # Case B: 1 fresh action candidate -> head-start merge into live race with K-1 = 2 live replicas + Visual BoK!
        cur_tseq = gw._turn_seq
        gw.streamer._pool.put(_make_fc("robot.goto([0.42, 0.03, 0.20])", targets_xyz=((0.42, 0.03, 0.20),), turn_seq=cur_tseq))
        r_b = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert live_calls["n"] == 2, f"Case B (K=3, 1 head-start) must launch K-1=2 live replicas, got {live_calls['n']}"
        assert d2_calls["n"] == 2, "Case B must run Visual BoK on merged [head-start + live] candidates!"
        assert "0.55" in r_b.calls[0]["function"]["arguments"]

        # Case C: perception-only bg candidate -> discarded cleanly, launches full K=3 live replicas!
        cur_tseq = gw._turn_seq
        gw.streamer._pool.put(_make_fc("look()", kind="perception", targets_xyz=(), turn_seq=cur_tseq))
        gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert live_calls["n"] == 5, f"Case C (discarded perc) must launch full K=3 live replicas, got {live_calls['n'] - 2}"

        tel = gw.telemetry()
        assert tel["prefetch_bok_hits"] == 1
        assert tel["prefetch_headstart_merges"] == 1
        assert tel["prefetch_discarded_stale"] >= 1
        assert tel["overlap_saved_s"] > 0.0
    finally:
        gw.close()


def test_v33_between_call_in_motion_switch_and_early_stop_zero_extra_chunks() -> None:
    """Change 3: Consecutive goto() calls in the same cell run zero-tax between-call evaluate_in_motion()
    before call 2 executes, switching target or early-stopping with 0 extra ArmServer steps!"""
    class _SpySess:
        def __init__(self) -> None:
            self.goto_targets: List[List[float]] = []
            self.dry_runs: int = 0
            self.session_over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "goto":
                if kwargs.get("dry_run"):
                    self.dry_runs += 1
                    return types.SimpleNamespace(ok=True, reached=False, at=[0.1, 0.0, 0.0], steps=0)
                self.goto_targets.append(list(args[0]))
                return types.SimpleNamespace(ok=True, reached=True, at=list(args[0]), steps=1)
            return types.SimpleNamespace(ok=True, at=[0.1, 0.0, 0.0])

    class _BetweenCallStreamer:
        def __init__(self, mode: str) -> None:
            self._current_turn_seq = 1
            self._mode = mode
            self.between_checks = 0
            self.between_switches = 0

        def latest_obs(self) -> Any:
            return None

        def publish_obs(self, slot: Any) -> None:
            pass

        def start_motion(self, *args: Any, **kw: Any) -> None:
            pass

        def stop_motion(self, *, keep_fresh: bool = True, drain_inflight: bool = True) -> None:
            pass

        def record_micro_chunk(self) -> None:
            pass

        def evaluate_in_motion(self, *args: Any, between_call: bool = False, **kw: Any) -> InMotionDecision:
            if between_call:
                self.between_checks += 1
                if self._mode == "switch":
                    self.between_switches += 1
                    return InMotionDecision(action="switch", target_xyz=(0.15, 0.05, 0.0))
                if self._mode == "early_stop":
                    return InMotionDecision(action="early_stop")
            return InMotionDecision(action="continue_active")

    # 1. Between-call switch on call 2 (0 extra chunks!)
    sess1 = _SpySess()
    st1 = _BetweenCallStreamer("switch")
    p1 = PreemptibleSessionProxy(sess1, lambda: st1, chunk_m=0.20, max_chunks=2)
    p1.dispatch("goto", ([0.10, 0.0, 0.0],), {})
    p1.dispatch("goto", ([0.12, 0.0, 0.0],), {})
    assert st1.between_checks == 1 and st1.between_switches == 1
    assert len(sess1.goto_targets) == 2, "Zero extra chunks on between-call switch!"
    assert sess1.goto_targets[1] == [0.15, 0.05, 0.0], f"Expected switched target, got {sess1.goto_targets}"

    # 2. Between-call early_stop preempts call 2 BEFORE execution (0 real goto steps!)
    sess2 = _SpySess()
    st2 = _BetweenCallStreamer("early_stop")
    p2 = PreemptibleSessionProxy(sess2, lambda: st2, chunk_m=0.20, max_chunks=2)
    p2.dispatch("goto", ([0.10, 0.0, 0.0],), {})
    res_es = p2.dispatch("goto", ([0.12, 0.0, 0.0],), {})
    assert st2.between_checks == 1
    assert len(sess2.goto_targets) == 1, "Call 2 must be preempted before real goto!"
    assert getattr(res_es, "reached", None) is False and getattr(res_es, "blocked", None) is True and getattr(res_es, "steps", None) == 0


def test_v33_decoupled_fast_perception_and_action_priority_guard() -> None:
    """Change 4: RTC_V33_PERC_ORDER=1 returns immediately on 1st perception replica (0s tail wait),
    while action_priority_after_perc still protects deep-action harvest + Visual BoK!"""
    call_idx = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        idx = call_idx["n"]
        call_idx["n"] += 1
        # Turn 1 (calls 0,1,2): 1 fast perception (0.01s), 2 slow perceptions (0.60s)
        if idx == 0:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("look()"), delay_s=0.01))
        if idx in (1, 2):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("look()"), delay_s=0.60))
        # Turn 2 (calls 3,4,5): action_priority_active -> fast perception (0.01s) must NOT cancel slower actions (0.12s)!
        if idx == 3:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSE(_sse_code("look()"), delay_s=0.01))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FastSSE(_sse_code(f"robot.goto([0.4{idx}, 0.05, 0.20])"), delay_s=0.12),
        )

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.4, "cand_1": 0.6}}}})
        ),
    )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=3,
        action_m=2,
        action_harvest_s=0.5,
        perception_order=3,
        perception_wait_s=2.0,
        action_priority_after_perc=1,
        async_rtc_enabled=True,
        perc_fast_order=1,
        decision2_client=d2,
        render_overlay_fn=lambda _m: {"primary": np.zeros((16, 16, 3), dtype=np.uint8)},
        async_transport=httpx.MockTransport(handler),
    )
    try:
        # Turn 1: perc_fast_order=1 returns immediately on 1st perception without waiting 0.60s!
        t0 = time.monotonic()
        r1 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        el1 = time.monotonic() - t0
        assert "look()" in r1.calls[0]["function"]["arguments"]
        assert el1 < 0.35, f"Expected fast perception return <0.35s, took {el1:.3f}s"

        # Turn 2: _consec_perception_turns == 1 >= action_priority_after_perc -> deep-action harvest wins + Visual BoK!
        r2 = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 10.0)
        assert "goto" in r2.calls[0]["function"]["arguments"]
        tel = gw.telemetry()
        assert tel["perc_fast_returns"] == 1
        assert tel["action_priority_triggered"] >= 1
        assert tel["action_bok_ok"] >= 1
    finally:
        gw.close()


def test_v33_decision2_single_jittered_retry_on_429_and_503() -> None:
    """Change 5: Decision2 retries once with 0.35-0.65s jitter on HTTP 429/503 within 5.0s budget."""
    attempts = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, json={"error": "rate_limited"})
        if attempts["n"] == 3:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(
            200,
            json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.2, "cand_1": 0.8}}}},
        )

    client = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(handler),
    )

    async def _run() -> None:
        try:
            cands = [{"candidate_id": "cand_0", "code": "a"}, {"candidate_id": "cand_1", "code": "b"}]
            v1 = await client.select_best_idle("pick block", cands, overlay_rgb=np.zeros((8, 8, 3), dtype=np.uint8), timeout_s=5.0)
            assert v1.choice == "cand_1" and not v1.timed_out
            assert attempts["n"] == 2
            assert client.d2_429_retries == 1

            v2 = await client.select_best_idle("pick block", cands, overlay_rgb=np.zeros((8, 8, 3), dtype=np.uint8), timeout_s=5.0)
            assert v2.choice == "cand_1" and not v2.timed_out
            assert attempts["n"] == 4
            assert client.d2_429_retries == 2
        finally:
            await client.close()

    asyncio.run(_run())

import pytest as _pytest_v361


@_pytest_v361.fixture(autouse=True)
def _disable_v361_smart_k1_for_legacy_2msg_tests(monkeypatch):
    """Legacy v3.0-v3.3 unit tests use synthetic 2-message [system, user] fixtures to test K>1 racing."""
    monkeypatch.setenv("RTC_V361_SMART_K1", "0")
    monkeypatch.setenv("RTC_V373_TURN1_DEEP_ANCHOR", "0")
