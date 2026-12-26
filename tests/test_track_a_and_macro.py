"""CAG offline unit tests:
Track A Pareto levers (`RTC_TURN1_WAIT_S`, `RTC_TURN1_REQUIRE_HIGH`,
`RTC_BOK_FAST_IF_HIGH_S`, `RTC_FAST_PERC_ESCALATE_WAIT`) cleanly ported onto
Route 2 (`b3f72a9`, Watchdog-Guarded Safe Macro-Chunk V2) with ZERO `cag_pool.py` churn.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional

import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_pool import CAGConfig, classify_safe_macro_chunk
from robodive_v3.gateway import AgenticRtcGateway, _ClassifiedReply, classify_reply


def _make_python_reply(code: str, *, reasoning: str = "", req_id: str = "c0", seconds: float = 0.05) -> Reply:
    reas_tok = max(1, len(reasoning) // 4) if reasoning else 0
    return Reply(
        text="",
        calls=[
            {
                "id": f"call_{req_id}",
                "type": "function",
                "function": {"name": "python", "arguments": json.dumps({"code": code})},
            }
        ],
        finish_reason="tool_calls",
        usage={"prompt": 100, "completion": 30 + reas_tok, "reasoning": reas_tok},
        reasoning=(reasoning or None),
        seconds=seconds,
    )


def test_w86a_turn1_wait_and_require_high(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track A #1: `RTC_TURN1_WAIT_S` + `RTC_TURN1_REQUIRE_HIGH` decouples Turn-1 Deep-CoT from fast `PERC_WAIT_S`,
    and extends via `bok_deep_grace_s` when `high` arrives slightly after `turn1_wait_s`."""
    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    msgs = [{"role": "user", "content": "start task"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        perception_order=2,
        perception_wait_s=0.03,
        fast_perc_enabled=True,
        turn1_deep_anchor=True,
        turn1_wait_s=0.35,
        turn1_require_high=True,
    )
    assert gw.telemetry()["turn1_wait_s"] == 0.35
    assert gw.telemetry()["turn1_require_high"] is True

    async def _fake_stream_one(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        if tier == "high":
            await asyncio.sleep(0.14)
            rep = _make_python_reply("robot.look('head')", reasoning="deep plan " * 40, req_id=f"h_{idx}", seconds=0.14)
        else:
            await asyncio.sleep(0.01)
            rep = _make_python_reply("robot.look('head')", reasoning="short", req_id=f"l_{idx}", seconds=0.01)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx,
                endpoint_url=ep,
                reply=rep,
                kind=cls_r.kind,
                code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz),
                angles_deg=cls_r.angles_deg,
                arm=cls_r.arm,
                arrived_at=time.monotonic(),
                event={"seconds": rep.seconds, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _fake_stream_one)
    t0 = time.monotonic()
    rep1 = gw._run_on_persistent_loop(
        gw._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt1 = time.monotonic() - t0
    assert dt1 >= 0.12, f"Turn 1 should wait for high tier (0.14s), got {dt1:.3f}s"
    assert (rep1.usage or {}).get("reasoning", 0) >= 80
    gw.close()

    # Grace rescue past turn1_wait_s=0.06s via bok_deep_grace_s=0.25s
    gw_t1 = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        perception_order=2,
        perception_wait_s=0.03,
        turn1_deep_anchor=True,
        turn1_wait_s=0.06,
        bok_deep_grace_s=0.25,
        turn1_require_high=True,
    )
    t1 = time.monotonic()
    rep_t1 = gw_t1._run_on_persistent_loop(
        gw_t1._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt_t1 = time.monotonic() - t1
    assert dt_t1 >= 0.12, f"Turn-1 require_high should rescue high (0.14s) during deep grace, got {dt_t1:.3f}s"
    assert (rep_t1.usage or {}).get("reasoning", 0) >= 80
    gw_t1.close()


def test_w86a_perc_order1_escalation_and_default_off_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track A #2: `RTC_FAST_PERC_ESCALATE_WAIT=1` fixes escalated `PERC_ORDER=1` waiting;
    default-OFF (`fast_perc_enabled=False` or `fast_perc_escalate_wait=False`) preserves `bf007c3` parity."""
    monkeypatch.setenv("RTC_V38_FAST_PERC_WAIT_S", "0.02")
    msgs = [{"role": "user", "content": "find target"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    async def _fake_stream_one(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        if idx == 0:
            await asyncio.sleep(0.01)
            rep = _make_python_reply("robot.look('head')", reasoning="shallow", req_id="p0", seconds=0.01)
        else:
            await asyncio.sleep(0.10)
            rep = _make_python_reply("robot.look('head')", reasoning="deep escalated reasoning " * 25, req_id="p1", seconds=0.10)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx,
                endpoint_url=ep,
                reply=rep,
                kind=cls_r.kind,
                code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz),
                angles_deg=cls_r.angles_deg,
                arm=cls_r.arm,
                arrived_at=time.monotonic(),
                event={"seconds": rep.seconds, "effort_tier": "medium"},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _fake_stream_one)

    # Opt-in ON: waits for deeper 2nd candidate
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=2,
        action_m=2,
        perception_order=1,
        perception_wait_s=0.22,
        fast_perc_enabled=True,
        fast_perc_allow_deep_streak=False,
        fast_perc_escalate_wait=True,
        turn1_deep_anchor=False,
    )
    gw._native_rtc_turns = 4
    gw._consec_perception_turns = 3
    t0 = time.monotonic()
    rep = gw._run_on_persistent_loop(
        gw._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt = time.monotonic() - t0
    assert dt >= 0.09, f"Escalated PERC_ORDER=1 should wait for 2nd deeper racer (0.10s), got {dt:.3f}s"
    assert (rep.usage or {}).get("reasoning", 0) >= 80
    gw.close()

    # Default-OFF: fast_perc_enabled=False + PERC_ORDER=1 exits immediately on 1st perc
    gw_off = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=2,
        action_m=2,
        perception_order=1,
        perception_wait_s=0.35,
        fast_perc_enabled=False,
        turn1_deep_anchor=False,
    )
    gw_off._native_rtc_turns = 3
    t1 = time.monotonic()
    gw_off._run_on_persistent_loop(
        gw_off._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    assert (time.monotonic() - t1) < 0.08, "Default-OFF PERC_ORDER=1 must exit immediately on 1st perc!"
    gw_off.close()


def test_w86a_fast_if_high_asymmetric_ik_solo_and_shallow_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track A #3: `RTC_BOK_FAST_IF_HIGH_S` exits early on reachable `high` (including solo `high`),
    refuses early exit when `high` is absent or IK-unreachable, and respects deep grace past 2s shallow-cancel."""
    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    msgs = [{"role": "user", "content": "move arm"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    # (A) Early high (0.02s) + low (0.01s) while medium takes 0.45s -> exits at ~0.07s!
    gw_fast = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.50,
        bok_deep_grace_s=0.25,
        bok_fast_if_high_s=0.07,
        turn1_deep_anchor=False,
    )
    gw_fast._native_rtc_turns = 2

    async def _stream_early_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        delay = 0.01 if tier == "low" else (0.02 if tier == "high" else 0.45)
        await asyncio.sleep(delay)
        rep = _make_python_reply(f"robot.goto('left', (0.2, 0.1, 0.{80 + idx}))", reasoning="r " * 20, req_id=f"a{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_early_high)
    t0 = time.monotonic()
    gw_fast._run_on_persistent_loop(
        gw_fast._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    assert (time.monotonic() - t0) < 0.25
    assert gw_fast.telemetry()["bok_fast_if_high_exits"] == 1
    gw_fast.close()

    # (B) IK-unreachable high must NOT trigger fast-high early exit, and IK runs strictly once per candidate!
    ik_calls: List[float] = []

    def _ik_fn(xyz, angles=None, arm=None):
        ik_calls.append(float(xyz[2]))
        return {"ok": False, "err_mm": 99.0} if xyz[2] > 0.95 else {"ok": True, "err_mm": 0.5}

    gw_ik = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.35,
        bok_deep_grace_s=0.10,
        bok_fast_if_high_s=0.06,
        turn1_deep_anchor=False,
        ik_check_fn=_ik_fn,
        ik_prescreen_enabled=True,
    )
    gw_ik._native_rtc_turns = 2

    async def _stream_unreach_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        delay, z = (0.02, 0.99) if tier == "high" else ((0.01, 0.80) if tier == "low" else (0.22, 0.81))
        await asyncio.sleep(delay)
        rep = _make_python_reply(f"robot.goto('left', (0.2, 0.1, {z}))", reasoning="r " * 20, req_id=f"u{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_unreach_high)
    t1 = time.monotonic()
    gw_ik._run_on_persistent_loop(
        gw_ik._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    assert (time.monotonic() - t1) >= 0.20, "Unreachable IK high must NOT trigger fast-high early exit"
    assert gw_ik.telemetry()["bok_fast_if_high_exits"] == 0
    assert ik_calls.count(0.99) == 1, f"High candidate IK must be checked strictly once, got {ik_calls}"
    gw_ik.close()

    # (C) Solo IK-reachable high triggers fast-if-high early exit even when action_m=3!
    gw_solo = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.50,
        bok_deep_grace_s=0.20,
        bok_fast_if_high_s=0.06,
        turn1_deep_anchor=False,
        ik_check_fn=lambda xyz, ang, arm=None: {"ok": True},
        ik_prescreen_enabled=True,
    )
    gw_solo._native_rtc_turns = 2

    async def _stream_solo_high(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        delay = 0.01 if tier == "high" else 0.45
        await asyncio.sleep(delay)
        rep = _make_python_reply("robot.goto('left', (0.25, 0.10, 0.85))", reasoning="deep " * 20, req_id=f"sh{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_solo_high)
    t2 = time.monotonic()
    gw_solo._run_on_persistent_loop(
        gw_solo._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    assert (time.monotonic() - t2) < 0.22
    assert gw_solo.telemetry()["bok_fast_if_high_exits"] == 1
    gw_solo.close()

    # (D) Default-OFF `_run_ik_prescreen` preserves `bf007c3` 2-arg fallback on internal TypeError
    calls_def: List[int] = []

    def _ik_raises_te(xyz, ang, arm=None):
        calls_def.append(1 if arm is not None else 2)
        if arm is not None:
            raise TypeError("internal arm check error")
        return {"ok": True}

    gw_def = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        ik_check_fn=_ik_raises_te,
        ik_prescreen_enabled=True,
        bok_fast_if_high_s=0.0,
    )
    rep_def = _make_python_reply("robot.goto('left', (0.2, 0.1, 0.85))", req_id="def1")
    cls_def = classify_reply(rep_def)
    cr_def = _ClassifiedReply(
        racer_idx=0, endpoint_url="http://127.0.0.1:18700/v1", reply=rep_def, kind=cls_def.kind, code=cls_def.code,
        targets_xyz=list(cls_def.targets_xyz), angles_deg=cls_def.angles_deg, arm=cls_def.arm,
        arrived_at=time.monotonic(), event={},
    )
    gw_def._run_ik_prescreen([cr_def])
    assert cr_def.ik_result == {"ok": True} and calls_def == [1, 2]
    gw_def.close()


def test_w86a_track_a_and_safe_macro_v2_synergy_and_config_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """CAG core integration: Track A (`RTC_BOK_FAST_IF_HIGH_S`) composes seamlessly with
    Route 2 (`RTC_SAFE_MACRO_CHUNK_V2=1`) Visual BoK tiebreak, while default-OFF `RTC_SAFE_MACRO_CHUNK_V2=0`
    runs pure Track A with zero Safe Macro V2 side effects."""
    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    msgs = [{"role": "user", "content": "pick up mug"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    macro_code = (
        "robot.goto('left', (0.25, 0.10, 0.85))\n"
        "g = robot.gripper('left', 'close')\n"
        "if g.holding:\n"
        "    robot.goto('left', by=(0, 0, 0.10))"
    )
    atomic_code = "robot.goto('left', (0.25, 0.10, 0.85))"
    assert classify_safe_macro_chunk(macro_code) == (True, 3)
    assert classify_safe_macro_chunk(atomic_code) == (False, 1)

    from types import SimpleNamespace
    import numpy as np

    class _FakeD2:
        config = SimpleNamespace(backend="local_vllm")

        async def select_best_idle(self, task_desc, d2_cands, **kwargs):
            # Below-margin visual tie: cand_0 (atomic, 0.48) vs cand_1 (high safe macro, 0.52)
            # Margin = 0.04 < idle_margin (0.15) -> sel_opt=None -> Safe Macro V2 tiebreak rescues cand_1!
            return SimpleNamespace(
                choice="cand_1",
                confidence=0.52,
                probs={"cand_0": 0.48, "cand_1": 0.52},
                timed_out=False,
            )

    monkeypatch.setenv("RTC_SAFE_MACRO_CHUNK_V2", "1")
    monkeypatch.setenv("RTC_SAFE_MACRO_CHUNK_TIEBREAK_MARGIN", "0.08")
    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.50,
        bok_deep_grace_s=0.20,
        bok_fast_if_high_s=0.07,
        turn1_deep_anchor=False,
        fallback_strategy="fastest",
        idle_margin=0.15,
        idle_min_prob=0.35,
        decision2_client=_FakeD2(),
        render_overlay_fn=lambda cands: np.zeros((32, 32, 3), dtype=np.uint8),
        ik_check_fn=lambda xyz, ang, arm=None: {"ok": True},
        ik_prescreen_enabled=True,
    )
    gw._native_rtc_turns = 2

    async def _stream_macro_and_atomic(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        if tier == "high":
            delay, code, reas = 0.02, macro_code, "deep macro plan " * 25
        elif tier == "low":
            delay, code, reas = 0.01, atomic_code, "short"
        else:
            delay, code, reas = 0.45, atomic_code, "slow medium"
        await asyncio.sleep(delay)
        rep = _make_python_reply(code, reasoning=reas, req_id=f"sm{idx}", seconds=delay)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": delay, "effort_tier": tier},
            ),
            None,
        )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_macro_and_atomic)
    t0 = time.monotonic()
    rep = gw._run_on_persistent_loop(
        gw._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt = time.monotonic() - t0
    assert dt < 0.25, f"Fast-high + Safe Macro V2 should exit early (<0.25s), got {dt:.3f}s"
    assert classify_reply(rep).code == macro_code
    tel = gw.telemetry()
    assert tel["bok_fast_if_high_exits"] == 1
    assert tel["bok_safe_macro_tiebreak_wins"] == 1
    gw.close()

    # Pure Track A (default RTC_SAFE_MACRO_CHUNK_V2=0) + clamping/bool rejection checks
    monkeypatch.delenv("RTC_SAFE_MACRO_CHUNK_V2", raising=False)
    assert CAGConfig().safe_macro_chunk_v2 is False
    gw_pure = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        turn1_wait_s=99.0,
        bok_fast_if_high_s=True,  # bool must be ignored -> falls back to env (0.0)
    )
    tel_pure = gw_pure.telemetry()
    assert tel_pure["turn1_wait_s"] == 15.0
    assert tel_pure["bok_fast_if_high_s"] == 0.0
    assert tel_pure["turn1_require_high"] is False
    gw_pure.close()


def test_w86a_r2_strict_ik_error_excluded_and_empty_pool_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    """safety regression (spec guard): In strict Track A mode, IK exceptions (`RuntimeError`) mark candidates
    ineligible (`ok=False, reason='ik_error'`) and exclude them from Decision2 selection & speculative merge,
    and an empty eligible pool never restores failed candidates or raises `IndexError`."""
    from types import SimpleNamespace
    import numpy as np

    monkeypatch.setenv("RTC_BOK_MULTI_EFFORT", "1")
    msgs = [{"role": "user", "content": "move arm"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    # (1) High candidate raises RuntimeError during IK -> excluded from Decision2; only healthy low candidate executes!
    d2_seen: List[int] = []

    class _TrackingD2:
        config = SimpleNamespace(backend="local_vllm")

        async def select_best_idle(self, task_desc, d2_cands, **kwargs):
            d2_seen.append(len(d2_cands))
            return SimpleNamespace(choice="cand_0", confidence=0.9, probs={"cand_0": 0.9, "cand_1": 0.1}, timed_out=False)

    def _ik_err_on_bad_z(xyz, ang=None, arm=None):
        if xyz[2] > 0.90:
            raise RuntimeError("ik solver crashed")
        return {"ok": True}

    gw = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.25,
        bok_deep_grace_s=0.05,
        bok_fast_if_high_s=0.05,
        turn1_deep_anchor=False,
        decision2_client=_TrackingD2(),
        render_overlay_fn=lambda cands: np.zeros((32, 32, 3), dtype=np.uint8),
        ik_check_fn=_ik_err_on_bad_z,
        ik_prescreen_enabled=True,
    )
    gw._native_rtc_turns = 2

    async def _stream_err_and_ok(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        tier = str(kwargs.get("effort_tier") or "")
        z = 0.95 if tier == "high" else 0.80
        await asyncio.sleep(0.01)
        rep = _make_python_reply(f"robot.goto('left', (0.2, 0.1, {z}))", reasoning="r " * 20, req_id=f"e{idx}", seconds=0.01)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": 0.01, "effort_tier": tier},
            ),
            None,
        )

    # Also include an IK-errored speculative head-start candidate -> MUST be excluded before Decision2!
    hs_bad_rep = _make_python_reply("robot.goto('left', (0.2, 0.1, 0.96))", reasoning="hs", req_id="hs_bad")
    hs_bad_cls = classify_reply(hs_bad_rep)
    hs_bad = _ClassifiedReply(
        racer_idx=9, endpoint_url="http://127.0.0.1:18700/v1", reply=hs_bad_rep, kind=hs_bad_cls.kind, code=hs_bad_cls.code,
        targets_xyz=list(hs_bad_cls.targets_xyz), angles_deg=hs_bad_cls.angles_deg, arm=hs_bad_cls.arm,
        arrived_at=time.monotonic(), event={"effort_tier": "low"},
    )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_err_and_ok)
    rep_ok = gw._run_on_persistent_loop(
        gw._ask_parallel_async(
            msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto",
            head_start_actions=[hs_bad],
        )
    )
    assert "0.8" in classify_reply(rep_ok).code, "Only healthy candidate (z=0.80) may be chosen!"
    assert d2_seen == [], f"Decision2 must NOT be invoked with IK-errored candidates, saw {d2_seen}"
    assert hs_bad.ik_result is not None and hs_bad.ik_result.get("ok") is False
    gw.close()

    # (2) ALL live candidates raise RuntimeError in IK -> strict prescreen returns [] (no restoration!),
    # speculative head-start is NOT merged, and arbitration falls back cleanly without IndexError!
    fallback_calls: List[int] = []
    fb_rep = _make_python_reply("robot.look('head')", reasoning="fallback", req_id="fb0")

    def _fake_super_ask(self, *args, **kwargs):
        fallback_calls.append(1)
        return fb_rep

    gw_all = AgenticRtcGateway(
        "http://127.0.0.1:18700/v1",
        "EMPTY",
        "dummy-model",
        k=3,
        action_m=3,
        action_harvest_s=0.15,
        bok_deep_grace_s=0.05,
        bok_fast_if_high_s=0.05,
        turn1_deep_anchor=False,
        ik_check_fn=lambda xyz, ang=None, arm=None: (_ for _ in ()).throw(RuntimeError("all ik fail")),
        ik_prescreen_enabled=True,
    )
    gw_all._native_rtc_turns = 2

    async def _stream_all_fail(self, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        await asyncio.sleep(0.01)
        rep = _make_python_reply(f"robot.goto('left', (0.2, 0.1, 0.9{idx}))", reasoning="r", req_id=f"af{idx}", seconds=0.01)
        cls_r = classify_reply(rep)
        return (
            "ok",
            _ClassifiedReply(
                racer_idx=idx, endpoint_url=ep, reply=rep, kind=cls_r.kind, code=cls_r.code,
                targets_xyz=list(cls_r.targets_xyz), angles_deg=cls_r.angles_deg, arm=cls_r.arm,
                arrived_at=time.monotonic(), event={"seconds": 0.01, "effort_tier": str(kwargs.get("effort_tier") or "")},
            ),
            None,
        )

    hs_ok_rep = _make_python_reply("robot.gripper('left', 'close')", reasoning="hs_grip", req_id="hs_g")
    hs_ok_cls = classify_reply(hs_ok_rep)
    hs_ok = _ClassifiedReply(
        racer_idx=8, endpoint_url="http://127.0.0.1:18700/v1", reply=hs_ok_rep, kind=hs_ok_cls.kind, code=hs_ok_cls.code,
        targets_xyz=list(hs_ok_cls.targets_xyz), angles_deg=hs_ok_cls.angles_deg, arm=hs_ok_cls.arm,
        arrived_at=time.monotonic(), event={"effort_tier": "low"},
    )

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _stream_all_fail)
    from hexashell.runtime.llm import Gateway as _BaseGateway
    monkeypatch.setattr(_BaseGateway, "ask", _fake_super_ask)
    rep_fb = gw_all._run_on_persistent_loop(
        gw_all._ask_parallel_async(
            msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto",
            head_start_actions=[hs_ok],
        )
    )
    assert rep_fb is fb_rep and fallback_calls == [1], "All-IK-errored strict race must fall back cleanly to super().ask() without executing failed cands or speculative hs alone!"
    # Also verify non-xyz candidate (gripper) still survives strict prescreen cleanly
    grip_surv = gw_all._run_ik_prescreen([hs_ok], strict_w86_ik=True)
    assert grip_surv == [hs_ok]

    # (3) safety regression (spec guard): If `super.ask` fallback itself returns an IK-failing action
    # under strict Track A mode, it MUST be blocked (never executed!) and replaced with a non-action Reply!
    fb_bad_action = _make_python_reply("robot.goto('left', (0.2, 0.1, 0.99))", reasoning="bad fb", req_id="fb_bad")
    monkeypatch.setattr(_BaseGateway, "ask", lambda self, *a, **kw: fb_bad_action)
    prev_act_turns = gw_all.telemetry()["action_turns"]
    prev_ik_rej = gw_all.telemetry()["ik_rejected_unreachable"]
    rep_blocked = gw_all._run_on_persistent_loop(
        gw_all._ask_parallel_async(
            msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto"
        )
    )
    assert rep_blocked.calls == [], "Unreachable/IK-errored fallback action MUST be blocked (zero tool calls)!"
    assert "strict_ik_rejected" in rep_blocked.text
    assert gw_all.telemetry()["action_turns"] == prev_act_turns
    assert gw_all.telemetry()["ik_rejected_unreachable"] > prev_ik_rej
    gw_all.close()

