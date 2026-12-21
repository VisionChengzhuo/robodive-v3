"""RoboDive v3 unit tests: AgenticRtcGateway, Decision2Client, LoadAdmissionController."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
import numpy as np

from hexashell.runtime.episode import TOOLS as NATIVE_TOOLS
from hexashell.runtime.llm import Gateway, Reply
from robodive_v3.admission import LEVEL_FREE, LEVEL_LOADED, LEVEL_SATURATED, LoadAdmissionController
from robodive_v3.decision2 import Decision2Client, Decision2Config, SelectionVerdict
from robodive_v3.gateway import (
    AgenticRtcGateway,
    _analyze_python_code,
    _extract_history_bindings,
    classify_reply,
)


class _DelayedSSE(httpx.AsyncByteStream):
    def __init__(self, chunks: List[str], *, delay_s: float = 0.0) -> None:
        self._chunks = [c.encode("utf-8") for c in chunks]
        self._delay_s = delay_s

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        for c in self._chunks:
            yield c
            await asyncio.sleep(0)


def _sse_tool(name: str, args: Dict[str, Any], *, reasoning: str = "", comp_tok: int = 30) -> List[str]:
    out: List[str] = []
    if reasoning:
        out.append(f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'reasoning_content': reasoning}}]})}\n\n")
    out.append(
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'call_1', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}}]})}\n\n"
    )
    out.append(
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 120, 'completion_tokens': comp_tok}})}\n\n"
    )
    out.append("data: [DONE]\n\n")
    return out


def _sse_text(text: str) -> List[str]:
    return [
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': text}}]})}\n\n",
        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 100, 'completion_tokens': 12}})}\n\n",
        "data: [DONE]\n\n",
    ]


def _msgs() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a robot controller."},
        {"role": "user", "content": "# Task card\n\npick the bowl and place it on the plate"},
    ]


def test_v3_k1_exact_baseline_body_parity(monkeypatch) -> None:
    base_gw = Gateway("http://mock:18400/v1", "sk-secret", "sensenova-roborosi-27b", reasoning_effort="medium")
    v3_gw = AgenticRtcGateway("http://mock:18400/v1", "sk-secret", "sensenova-roborosi-27b", reasoning_effort="medium", k=1)
    try:
        assert v3_gw.body(_msgs(), NATIVE_TOOLS) == base_gw.body(_msgs(), NATIVE_TOOLS)
        fake = Reply("", [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": '{"code":"x=1"}'}}], "tool_calls", {"prompt": 100, "completion": 20})
        monkeypatch.setattr(Gateway, "ask", lambda self, m, t, *, deadline, stop=lambda: False, tool_choice="auto": fake)
        assert v3_gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0) is fake
        assert v3_gw.telemetry()["native_rtc_turns"] == 1
    finally:
        base_gw.close()
        v3_gw.close()


def test_v3_perception_order_stat_trims_slow_tail_and_writes_clean_telemetry(tmp_path: Path) -> None:
    secret = "sk-DO-NOT-LEAK-V3-SECRET"
    idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        i = idx
        idx += 1
        if i == 0:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("python", {"code": "find('shallow')"}, reasoning="short", comp_tok=15), delay_s=0.01))
        if i == 1:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("python", {"code": "find('verified_bowl')"}, reasoning="Carefully verified target location across both RGB views.", comp_tok=110), delay_s=0.04))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("python", {"code": "find('slow_tail')"}), delay_s=3.0))

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        secret,
        "sensenova-roborosi-27b",
        k=4,
        perception_order=2,
        perception_wait_s=4.0,
        fallback_strategy="median_reas",
        result_dir=tmp_path,
        async_transport=httpx.MockTransport(handler),
    )
    t0 = time.monotonic()
    r = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
    elapsed = time.monotonic() - t0
    gw.close()

    assert elapsed < 0.8
    assert "verified_bowl" in r.calls[0]["function"]["arguments"]
    raw = (tmp_path / "native_rtc_telemetry.json").read_text(encoding="utf-8")
    assert secret not in raw
    tel = json.loads(raw)
    assert tel["perception_fast_returns"] == 1
    assert tel["cancels_sent"] == 2


def test_v3_syntax_no_tool_and_finish_consensus_guard() -> None:
    # Mixed [python, finish] -> "finish"
    mixed = Reply("", [{"id": "1", "type": "function", "function": {"name": "python", "arguments": '{"code":"x=1"}'}}, {"id": "2", "type": "function", "function": {"name": "finish", "arguments": '{"status":"done","summary":"ok"}'}}], "tool_calls", {})
    assert classify_reply(mixed).kind == "finish"

    idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        i = idx
        idx += 1
        if i == 0:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("finish", {"status": "done", "summary": "premature"}), delay_s=0.01))
        if i == 1:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("python", {"code": "def broken(:"}), delay_s=0.02))
        if i == 2:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_text("no tool here"), delay_s=0.03))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("python", {"code": "s = robot.state()"}), delay_s=0.06))

    gw = AgenticRtcGateway("http://ep0:18400/v1", "dummy", "sensenova-roborosi-27b", k=4, perception_order=1, terminal_consensus_window_s=2.0, async_transport=httpx.MockTransport(handler))
    try:
        r = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
        assert r.calls[0]["function"]["name"] == "python"
        tel = gw.telemetry()
        assert tel["syntax_rejected"] == 1
        assert tel["no_tool_rejected"] == 1
        assert tel["finish_deferred"] == 1
        assert tel["finish_overruled"] == 1
    finally:
        gw.close()


def test_v3_ast_history_3d_coords_angles_dual_arm_and_ik_prescreen() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "# Task card"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "t1 = measure(a)"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "center: [0.11, 0.22, 0.33]"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "t2 = measure(b)"})}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "center: [0.44, 0.55, 0.66]"},
    ]
    env = _extract_history_bindings(msgs)
    assert env["t1"] == (0.11, 0.22, 0.33) and env["t2"] == (0.44, 0.55, 0.66)

    code = 'if True:\n    above = [t2[0], t2[1], t2[2] + 0.10]\n    robot.goto("left", above, pitch=80, yaw=20, roll=5)\n'
    ok, has_act, targets, ang, arm = _analyze_python_code(code, history_env=env)
    assert ok and has_act and len(targets) == 1
    assert np.allclose(targets[0], (0.44, 0.55, 0.76))
    assert ang == (80.0, 20.0, 5.0) and arm == "left"

    # IK pre-screen: unreachable C0 rejected, reachable C2 promoted ahead of unchecked C1
    idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        i = idx
        idx += 1
        c = (
            _sse_tool("python", {"code": "robot.goto([1.9, 0.8, 0.2])"})
            if i == 0
            else (_sse_tool("python", {"code": "robot.gripper(0.0)"}) if i == 1 else _sse_tool("python", {"code": 'robot.goto("left", [0.45, 0.15, 0.18], pitch=85, yaw=15, roll=0)'}))
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(c, delay_s=0.01 * (i + 1)))

    seen_arms: List[Optional[str]] = []

    def ik_check(xyz, angles, arm=None):
        seen_arms.append(arm)
        return {"ok": xyz[0] < 1.0, "err_mm": 0.2 if xyz[0] < 1.0 else 90.0, "reason": "ok"}

    gw = AgenticRtcGateway("http://ep0:18400/v1", "dummy", "sensenova-roborosi-27b", k=3, action_m=3, action_harvest_s=1.0, ik_check_fn=ik_check, ik_prescreen_enabled=True, async_transport=httpx.MockTransport(handler))
    try:
        r = gw.ask(msgs, NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
        assert "0.45" in r.calls[0]["function"]["arguments"]
        assert "left" in seen_arms
        assert gw.telemetry()["ik_rejected_unreachable"] == 1
        assert gw.telemetry()["ik_promoted_reachable"] == 1
    finally:
        gw.close()


def test_v3_4_consecutive_real_decision2_turns_all_ok_and_loop_change_safe() -> None:
    """4 consecutive ask() turns against real Decision2Client(MockTransport) -> 4/4 OK, 0 errors, plus loop-change safety."""
    d2_calls = 0

    def d2_handler(req: httpx.Request) -> httpx.Response:
        nonlocal d2_calls
        d2_calls += 1
        return httpx.Response(200, json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.18, "cand_1": 0.82}}}})

    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(d2_handler),
    )

    s2_idx = 0

    def s2_handler(req: httpx.Request) -> httpx.Response:
        nonlocal s2_idx
        i = s2_idx % 2
        s2_idx += 1
        code = "robot.goto([0.50, 0.10, 0.20])" if i == 0 else "robot.goto([0.62, 0.22, 0.18])"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("python", {"code": code}), delay_s=0.01 * (i + 1)))

    def overlay_fn(_meta):
        return {
            "primary": np.zeros((16, 16, 3), dtype=np.uint8),
            "wrist": np.zeros((16, 16, 3), dtype=np.uint8),
            "_overlay_meta": {"projected_primary": True, "projected_wrist": True, "raw_only": False},
        }

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=2.0,
        idle_margin=0.10,
        idle_min_prob=0.38,
        bok_timeout_s=5.0,
        decision2_client=d2,
        render_overlay_fn=overlay_fn,
        async_transport=httpx.MockTransport(s2_handler),
    )
    try:
        for _ in range(4):
            r = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
            assert "0.62" in r.calls[0]["function"]["arguments"]
        tel = gw.telemetry()
        assert d2_calls == 4
        assert tel["action_bok_calls"] == 4
        assert tel["action_bok_ok"] == 4
        assert tel["action_bok_errors"] == 0
        assert tel["action_bok_overruled_fastest"] == 4
        assert tel["overlay_projected_primary_count"] == 4
        assert tel["overlay_projected_wrist_count"] == 4
        assert tel["overlay_raw_only_count"] == 0
    finally:
        gw.close()

    # Also verify Decision2Client survives two separate asyncio.run() loops cleanly!
    d2_loop = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(d2_handler),
    )
    v1 = asyncio.run(d2_loop.select_best_idle("task", [{"code": "a"}, {"code": "b"}], overlay_rgb=np.zeros((8, 8, 3), dtype=np.uint8)))
    v2 = asyncio.run(d2_loop.select_best_idle("task", [{"code": "a"}, {"code": "b"}], overlay_rgb=np.zeros((8, 8, 3), dtype=np.uint8)))
    assert not v1.timed_out and not v2.timed_out
    asyncio.run(d2_loop.close())


def test_v3_load_admission_degrades_free_loaded_saturated() -> None:
    state = {"wait": 0.0}

    async def fake_fetch(url: str) -> str:
        return f"vllm:num_requests_running 3.0\nvllm:num_requests_waiting {state['wait']}\n"

    adm = LoadAdmissionController(["http://ep0:18400/v1/chat/completions"], fetch_fn=fake_fetch)
    asyncio.run(adm.poll_once())
    assert adm.level == LEVEL_FREE and adm.target_k() == 5
    state["wait"] = 2.0
    asyncio.run(adm.poll_once())
    assert adm.level == LEVEL_LOADED and adm.target_k() == 2
    state["wait"] = 5.0
    asyncio.run(adm.poll_once())
    assert adm.level == LEVEL_SATURATED and adm.target_k() == 1


def test_v3_bug_fixes_color_legend_filter_unreachable_c1_arm_meta_and_missing_waiting() -> None:
    """Regression tests for BUG-V3-1 (color legend), BUG-V3-2 (filter unreachable C1 + arm in overlay_meta), BUG-V3-3 (missing waiting -> K=2)."""
    from robodive_v3.decision2 import build_selection_payload

    # BUG-V3-1: Exact color legend alignment with vision_ik._CANDIDATE_COLORS
    payload = build_selection_payload("pick bowl", [{"code": "a"}, {"code": "b"}], overlay_rgb=np.zeros((8, 8, 3), dtype=np.uint8))
    assert "C0=green, C1=orange, C2=magenta, C3=yellow" in payload["input"][0]["text"]
    assert set(payload.keys()) == {"model", "input", "questions"}
    assert payload["input"][1]["type"] == "image"
    assert payload["input"][1]["mime_type"] == "image/jpeg"
    assert payload["input"][1]["resolution"] == "high"
    assert payload["questions"]["select_idle"]["type"] == "choice"

    # BUG-V3-2: Reachable C0 + unreachable C1 -> unreachable C1 MUST be filtered out before BoK!
    seen_meta: List[Any] = []
    idx = 0

    def s2_handler(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        i = idx
        idx += 1
        code = 'robot.goto("left", [0.45, 0.15, 0.18])' if i == 0 else 'robot.goto("left", [1.95, 0.90, 0.20])'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("python", {"code": code}), delay_s=0.01 * (i + 1)))

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=1.0,
        ik_check_fn=lambda xyz, ang, arm=None: {"ok": xyz[0] < 1.0, "err_mm": 0.1, "reason": "ok"},
        ik_prescreen_enabled=True,
        render_overlay_fn=lambda m: seen_meta.append(m) or {"primary": np.zeros((8, 8, 3), dtype=np.uint8)},
        async_transport=httpx.MockTransport(s2_handler),
    )
    try:
        r = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
        assert "0.45" in r.calls[0]["function"]["arguments"]
        assert gw.telemetry()["ik_rejected_unreachable"] == 1
    finally:
        gw.close()

    # BUG-V3-3: Missing `waiting` metric must NOT assume waiting=0 (falls back to K=2)
    async def fetch_only_running(url: str) -> str:
        return "vllm:num_requests_running 2.0\n"

    adm = LoadAdmissionController(["http://ep0:18400/v1/chat/completions"], fetch_fn=fetch_only_running)
    asyncio.run(adm.poll_once())
    assert adm.target_k() == 2


def test_v3_1_unified_harvest_prevents_fast_look_from_starving_slow_goto_after_consec_perc() -> None:
    """v3.1 (#824): After 2 consecutive perception turns, 3 fast look() must NOT cancel 2 slower goto(); IK + BoK picks best goto()."""
    d2 = Decision2Client(
        Decision2Config(url="http://mock-d2/v1/decisions", backend="decision2", timeout_s=5.0),
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"answers": {"select_idle": {"probabilities": {"cand_0": 0.20, "cand_1": 0.80}}}})
        ),
    )

    turn_num = 0
    racer_in_turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal racer_in_turn
        i = racer_in_turn
        racer_in_turn += 1
        if turn_num < 2:
            # Turns 1 & 2: pure perception turns (fast-return at perception_order=2)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_DelayedSSE(_sse_tool("python", {"code": "robot.look()"}), delay_s=0.01 * (i + 1)),
            )
        # Turn 3 (consec_perception_turns == 2 -> action_priority_active!):
        # 3 fast look() at 0.01–0.03s vs 2 slightly slower goto() at 0.08–0.10s
        if i < 3:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_DelayedSSE(_sse_tool("python", {"code": "robot.look()"}), delay_s=0.01 * (i + 1)),
            )
        code = "robot.goto([0.50, 0.10, 0.20])" if i == 3 else "robot.goto([0.62, 0.22, 0.18])"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSE(_sse_tool("python", {"code": code}), delay_s=0.08 + 0.02 * (i - 3)),
        )

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=5,
        action_m=3,
        action_harvest_s=2.0,
        perception_order=2,
        action_priority_after_perc=2,
        idle_margin=0.10,
        idle_min_prob=0.38,
        ik_check_fn=lambda xyz, ang, arm=None: {"ok": True, "err_mm": 0.2, "reason": "ok"},
        ik_prescreen_enabled=True,
        decision2_client=d2,
        render_overlay_fn=lambda _m: {
            "primary": np.zeros((16, 16, 3), dtype=np.uint8),
            "_overlay_meta": {"projected_primary": True, "projected_wrist": False, "raw_only": False},
        },
        async_transport=httpx.MockTransport(handler),
    )
    try:
        # Turns 1 & 2: perception
        for t in range(2):
            turn_num = t
            racer_in_turn = 0
            r_p = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
            assert "look()" in r_p.calls[0]["function"]["arguments"]

        # Turn 3: fast look() MUST NOT starve slower goto(); Decision2 BoK selects cand_1 (0.62)!
        turn_num = 2
        racer_in_turn = 0
        r_a = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
        assert "0.62" in r_a.calls[0]["function"]["arguments"]

        tel = gw.telemetry()
        assert tel["perception_turns"] == 2
        assert tel["action_turns"] == 1
        assert tel["consec_perc_max"] == 2
        assert tel["action_priority_triggered"] == 1
        assert tel["action_bok_ok"] == 1
        assert tel["action_bok_overruled_fastest"] == 1
        assert tel["ik_check_calls"] == 2
    finally:
        gw.close()


def test_v3_1_trailing_finish_cannot_overrule_existing_perception_and_finish_does_not_inflate_consec_perc() -> None:
    """BUG-V3.1-1 & BUG-V3.1-2: K=2, perception_order=2, Racer 1=perception, Racer 2=finish -> perception MUST win."""
    idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        i = idx
        idx += 1
        if i == 0:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("python", {"code": "robot.look()"}), delay_s=0.01))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_DelayedSSE(_sse_tool("finish", {"status": "done", "summary": "premature"}), delay_s=0.05))

    gw = AgenticRtcGateway(
        "http://ep0:18400/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        perception_order=2,
        action_priority_after_perc=2,
        async_transport=httpx.MockTransport(handler),
    )
    try:
        r = gw.ask(_msgs(), NATIVE_TOOLS, deadline=time.monotonic() + 30.0)
        assert r.calls[0]["function"]["name"] == "python"
        assert "look()" in r.calls[0]["function"]["arguments"]
        tel = gw.telemetry()
        assert tel["finish_overruled"] == 1
        assert tel["perception_turns"] == 1
        assert tel["consec_perc_max"] == 1
    finally:
        gw.close()

import pytest as _pytest_v361


@_pytest_v361.fixture(autouse=True)
def _disable_v361_smart_k1_for_legacy_2msg_tests(monkeypatch):
    """Legacy v3.0-v3.3 unit tests use synthetic 2-message [system, user] fixtures to test K>1 racing."""
    monkeypatch.setenv("RTC_V361_SMART_K1", "0")
    monkeypatch.setenv("RTC_V373_TURN1_DEEP_ANCHOR", "0")
