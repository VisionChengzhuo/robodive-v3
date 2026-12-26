"""Depth-2 unchoke & visual release verify regression tests:
- Unchoke Promoted Depth-2 (`CAG_DEPTH2_EXEMPT_STALE_CAP`, `CAG_DEPTH2_MAX_CONSEC`),
  `parent_not_committed` safe status token, & `single_arm_topology` auto-default.
- Visual-S1-Verified Post-Carry Release (`CAG_ALLOW_VISUAL_RELEASE_VERIFY`) with
  strict `>=5cm` clean-carry physics, dual-arm isolation, `>=0.88 / >=0.55` S1 thresholds,
  4-way pool parity, and ZERO Pre-Arrival S1 shortcut.
- Follow-Up Perception Fast-Track (`BOK_PERC_FAST_TRACK`) `K_perc=2` (1xLow+1xMed)
  with clean Action-BoK fallback & zero double-counting, plus `CAG_PAUSE_ON_PERC_STREAK`.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_engine import (
    CAGCandidate,
    CAGConfig,
    CAGEngine,
    CandidatePool,
    LiveObsSnapshot,
)
from robodive_v3.cag_pool import (
    _extract_pure_release_arms_for_visual_verify,
    _sanitize_status_reason,
)
from robodive_v3.contingency import extract_structured_actions
from robodive_v3.gateway import AgenticRtcGateway
from robodive_v3.runner import resolve_single_arm_topology


def _rgb(val: int = 120) -> np.ndarray:
    return np.full((32, 32, 3), val, dtype=np.uint8)


def _mk_reply(code: str, *, tool_name: str = "python", text: str = "") -> Reply:
    calls = [{"id": "c1", "type": "function", "function": {"name": tool_name, "arguments": json.dumps({"code": code})}}]
    return Reply(text=text, calls=calls, finish_reason="tool_calls", usage={"prompt_tokens": 100, "completion_tokens": 20})


def _mk_cand(
    req_id: str,
    now: float,
    *,
    code: str,
    branch_type: str = "depth2_chained",
    obs_epoch: int = 10,
    hard_epoch: int = 5,
    motion_seq: int = 2,
    turn_seq: int = 6,
    tcp_at_spawn: Optional[Tuple[float, float, float]] = (0.40, 0.05, 0.25),
    arms_tcp_at_spawn: Optional[Dict[str, Tuple[float, float, float]]] = None,
    holding_at_spawn: Optional[bool] = False,
    arms_holding_at_spawn: Optional[Dict[str, Optional[bool]]] = None,
    parent_req_id: str = "parent_1",
) -> CAGCandidate:
    return CAGCandidate(
        req_id=req_id,
        slot_id=0,
        model="sensenova-roborosi-27b",
        endpoint="http://ep0:18500/v1",
        branch_type=branch_type,
        scenario_label="nominal",
        obs_epoch=obs_epoch,
        hard_epoch=hard_epoch,
        motion_seq=motion_seq,
        turn_seq=turn_seq,
        spawn_ts=now - 0.5,
        first_tok_ts=now - 0.3,
        done_ts=now - 0.05,
        obs_ts=now - 0.5,
        rgb_ts=now - 0.5,
        expected_tcp=tcp_at_spawn,
        tcp_at_spawn=tcp_at_spawn,
        arms_tcp_at_spawn=arms_tcp_at_spawn,
        holding_at_spawn=holding_at_spawn,
        arms_holding_at_spawn=arms_holding_at_spawn,
        trigger="next step",
        code=code,
        reply=_mk_reply(code),
        kind="action",
        actions=extract_structured_actions(code),
        parent_req_id=(parent_req_id if branch_type == "depth2_chained" else ""),
    )


class _StubD2Client:
    """Deterministic stub Decision2 S1 client returning controlled `(choice, confidence, margin, probs)`."""

    def __init__(self, *, choice: str = "opt_a", conf: float = 0.92, margin: float = 0.70) -> None:
        self.choice = choice
        self.conf = conf
        self.margin = margin
        self.calls: List[Dict[str, Any]] = []

    async def select_contingency(
        self,
        task_description: str = "",
        active_summary: str = "",
        options: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Any:
        opts = list(options or [])
        self.calls.append({"task": task_description, "options": opts, "kwargs": dict(kwargs)})
        keys = [f"opt_{chr(ord('a') + i)}" for i in range(len(opts))]
        pick = self.choice.lower()
        if pick != "none_replan" and pick not in keys and keys:
            pick = keys[0]
        probs: Dict[str, float] = {}
        rem = max(0.0, 1.0 - self.conf)
        other_keys = [k for k in (keys + ["none_replan"]) if k != pick]
        if other_keys:
            second = max(0.0, self.conf - self.margin)
            second = min(second, rem)
            probs[pick] = self.conf
            probs[other_keys[0]] = second
            leftover = max(0.0, rem - second)
            for ok in other_keys[1:]:
                probs[ok] = leftover / max(1, len(other_keys) - 1)
        else:
            probs[pick] = 1.0

        class _Verdict:
            pass

        v = _Verdict()
        v.choice = pick
        v.confidence = self.conf
        v.margin = self.margin
        v.probs = probs
        v.latency_ms = 12.0
        v.backend = "stub_s1"
        v.raw_text = pick
        return v


def _ik_ok(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return {"ok": True, "reachable": True}


def _run_coro(coro: Any, timeout_s: Optional[float] = None) -> Any:
    return asyncio.run(coro)


def _init_turn_ctx(
    eng: CAGEngine,
    *,
    active_code: str,
    turn_seq: int = 2,
    tcp_xyz: Optional[Tuple[float, float, float]] = (0.30, 0.00, 0.25),
    arms_tcp: Optional[Dict[str, Tuple[float, float, float]]] = None,
    holding: Optional[bool] = False,
    arms_holding: Optional[Dict[str, Optional[bool]]] = None,
    motion_seq: int = 1,
    is_in_motion: bool = False,
) -> LiveObsSnapshot:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "python",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
            },
        }
    ]
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Task: test"}]}]
    eng.scheduler.publish_live_obs(
        primary_rgb=_rgb(100),
        wrist_rgb=_rgb(110),
        tcp_xyz=tcp_xyz,
        arms_tcp=arms_tcp,
        holding=holding,
        arms_holding=arms_holding,
        motion_seq=motion_seq,
        is_in_motion=is_in_motion,
    )
    snap = eng.scheduler.update_conversation_context(
        msgs,
        tools,
        turn_seq=turn_seq,
        active_code=active_code,
        active_actions=extract_structured_actions(active_code),
        committed=True,
    )
    assert snap is not None
    return snap


def _admit_d2(pool: CandidatePool, cand: CAGCandidate) -> bool:
    base_kw, _reason = pool._prepare_admit_entry(cand, allow_depth2_promotion=True)
    if base_kw is None:
        return False
    with pool._lock:
        ins_n, _rej_n, _ev = pool._commit_prepared_entries_locked([base_kw])
    return ins_n == 1


def _sse_tool_response(code: str, *, delay_s: float = 0.0, tool_name: str = "python", valid_json: bool = True) -> httpx.Response:
    args_str = json.dumps({"code": code}) if valid_json else "{bad_json"

    async def _gen():
        try:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
        except asyncio.CancelledError:
            return
        chunk = {
            "id": "chatcmpl-test",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": tool_name, "arguments": args_str},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        }
        end_chunk = {
            "id": "chatcmpl-test",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 15},
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
        yield f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            async for b in _gen():
                yield b

    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream())


# ==============================================================================
# 1. Default-OFF Parity & Config Ordering
# ==============================================================================


def test_d2_vrv_defaults_all_off_and_config_order(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in (
        "CAG_DEPTH2_EXEMPT_STALE_CAP",
        "CAG_DEPTH2_MAX_CONSEC",
        "CAG_ALLOW_VISUAL_RELEASE_VERIFY",
        "BOK_PERC_FAST_TRACK",
        "BOK_PERC_FAST_TRACK_MIN_STREAK",
        "CAG_PAUSE_ON_PERC_STREAK",
        "CAG_SINGLE_ARM_TOPOLOGY",
    ):
        monkeypatch.delenv(k, raising=False)

    cfg = CAGConfig.from_env()
    assert cfg.depth2_exempt_stale_cap is False
    assert cfg.depth2_max_consec == 2
    assert cfg.allow_visual_release_verify is False
    assert cfg.pause_on_perc_streak is False
    assert cfg.single_arm_topology is False

    # Preserve test_w86b_safe_macro_chunk.py trailing field order invariant!
    fnames = [f.name for f in dataclasses.fields(CAGConfig)]
    assert fnames[-2:] == ["safe_macro_chunk_v2", "safe_macro_chunk_tiebreak_margin"]

    # Clamping bounds [1, 8]
    assert CAGConfig(depth2_max_consec=0).depth2_max_consec == 1
    assert CAGConfig(depth2_max_consec=99).depth2_max_consec == 8

    # Safe telemetry status token
    assert _sanitize_status_reason("parent_not_committed") == "parent_not_committed"


# ==============================================================================
# 2. Single-Arm Auto-Default & Depth-2 Stale-Cap Exemption
# ==============================================================================


def test_d2_vrv_single_arm_topology_auto_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAG_SINGLE_ARM_TOPOLOGY", raising=False)
    assert resolve_single_arm_topology(two_hands=False) is True
    assert resolve_single_arm_topology(two_hands=True) is False
    assert resolve_single_arm_topology(two_hands=False, env_val="   ") is True
    assert resolve_single_arm_topology(two_hands=False, env_val="0") is False
    assert resolve_single_arm_topology(two_hands=True, env_val="1") is True

    gw_auto = AgenticRtcGateway(
        "http://ep0:18500/v1",
        "dummy",
        "sensenova-roborosi-27b",
        cag_enabled=True,
        cag_single_arm_topology_default=True,
    )
    try:
        assert gw_auto.cag_engine is not None
        assert gw_auto.cag_engine.config.single_arm_topology is True
    finally:
        gw_auto.close()

    monkeypatch.setenv("CAG_SINGLE_ARM_TOPOLOGY", "0")
    gw_override = AgenticRtcGateway(
        "http://ep0:18500/v1",
        "dummy",
        "sensenova-roborosi-27b",
        cag_enabled=True,
        cag_single_arm_topology_default=True,
    )
    try:
        assert gw_override.cag_engine is not None
        assert gw_override.cag_engine.config.single_arm_topology is False
    finally:
        gw_override.close()


def test_d2_vrv_depth2_stale_cap_exemption_4way_and_consec_cap() -> None:
    d2_stub = _StubD2Client(choice="opt_a", conf=0.93, margin=0.75)
    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        depth2_exempt_stale_cap=True,
        depth2_max_consec=2,
        max_stale_consec=1,
        single_arm_topology=True,
        ttl_s=30.0,
        max_obs_age_s=30.0,
    )
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        decision2_client=d2_stub,
        run_coro_fn=_run_coro,
        ik_check_fn=_ik_ok,
    )
    try:
        # Publish settled observation with active turn context
        snap = _init_turn_ctx(
            eng,
            active_code="robot.goto([0.30, 0.00, 0.25])",
            turn_seq=2,
            tcp_xyz=(0.30, 0.00, 0.25),
            holding=False,
            motion_seq=2,
            is_in_motion=False,
        )
        now = time.monotonic()

        # Round 1: Non-D2 stale `fast_nominal` consumes the stale cap (`_stale_consec` becomes 1)
        fn1 = _mk_cand(
            "fn_1",
            now,
            code="robot.goto([0.36, 0.00, 0.25])",
            branch_type="fast_nominal",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            tcp_at_spawn=(0.30, 0.00, 0.25),
            holding_at_spawn=False,
        )
        assert eng.pool.admit(fn1)[0]
        r1 = eng.consumer.select_or_join(
            turn_seq=snap.turn_seq,
            active_code="robot.goto([0.30, 0.00, 0.25])",
            active_actions=extract_structured_actions("robot.goto([0.30, 0.00, 0.25])"),
        )
        assert r1.hit is True
        assert eng.consumer.allowed_candidate_modes()[1] is False  # allow_stale == False!
        assert eng.consumer.allowed_depth2_stale_exempt() is True

        # Advance turn context & TCP >= 2cm (just like a real committed turn!)
        snap = _init_turn_ctx(
            eng,
            active_code="robot.goto([0.36, 0.00, 0.25])",
            turn_seq=3,
            tcp_xyz=(0.36, 0.00, 0.25),
            holding=False,
            motion_seq=3,
            is_in_motion=False,
        )
        now = time.monotonic()

        # Add BOTH a non-D2 fast_nominal AND a promoted depth2_chained candidate!
        fn2 = _mk_cand(
            "fn_blocked",
            now,
            code="robot.goto([0.42, 0.00, 0.25])",
            branch_type="fast_nominal",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            tcp_at_spawn=(0.36, 0.00, 0.25),
            holding_at_spawn=False,
        )
        d2_1 = _mk_cand(
            "d2_hit_1",
            now,
            code="robot.goto([0.44, 0.00, 0.25])",
            branch_type="depth2_chained",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            tcp_at_spawn=(0.36, 0.00, 0.25),
            holding_at_spawn=False,
        )
        assert eng.pool.admit(fn2)[0]
        assert _admit_d2(eng.pool, d2_1)

        # 4-way check: count_healthy_ready reports ready_depth2==1; select_eligible picks ONLY d2_hit_1 (fn_blocked excluded!)
        chr_out = eng.pool.count_healthy_ready(snap)
        assert chr_out["ready_depth2"] == 1
        cands, _ = eng.pool.select_eligible(
            snap, ik_check_fn=_ik_ok, allow_fresh=False, allow_stale_contingency=False, allow_depth2_stale_exempt=True
        )
        assert [c.req_id for c in cands] == ["d2_hit_1"]
        # Direct consume() parity: fn_blocked MUST be rejected under allow_stale_contingency=False!
        assert eng.pool.consume(
            "fn_blocked",
            expected_hard_epoch=snap.hard_epoch,
            allow_stale_contingency=False,
            allow_depth2_stale_exempt=True,
        ) is None

        # Round 2: d2_hit_1 SUCCEEDS past stale cap!
        r2 = eng.consumer.select_or_join(
            turn_seq=snap.turn_seq,
            active_code="robot.goto([0.36, 0.00, 0.25])",
            active_actions=extract_structured_actions("robot.goto([0.36, 0.00, 0.25])"),
        )
        assert r2.hit is True and r2.chosen is not None and r2.chosen.req_id == "d2_hit_1"
        assert eng.consumer.stats()["d2_stale_cap_exempted"] == 1

        # Round 3: 2nd consecutive D2 hit SUCCEEDS (`depth2_max_consec=2`)
        snap = _init_turn_ctx(
            eng,
            active_code="robot.goto([0.44, 0.00, 0.25])",
            turn_seq=4,
            tcp_xyz=(0.44, 0.00, 0.25),
            holding=False,
            motion_seq=4,
            is_in_motion=False,
        )
        now = time.monotonic()
        d2_2 = _mk_cand(
            "d2_hit_2",
            now,
            code="robot.goto([0.52, 0.00, 0.25])",
            branch_type="depth2_chained",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            tcp_at_spawn=(0.44, 0.00, 0.25),
            holding_at_spawn=False,
        )
        assert _admit_d2(eng.pool, d2_2)
        r3 = eng.consumer.select_or_join(
            turn_seq=snap.turn_seq,
            active_code="robot.goto([0.44, 0.00, 0.25])",
            active_actions=extract_structured_actions("robot.goto([0.44, 0.00, 0.25])"),
        )
        assert r3.hit is True and r3.chosen is not None and r3.chosen.req_id == "d2_hit_2"
        assert eng.consumer.stats()["d2_stale_cap_exempted"] == 2
        assert eng.consumer.allowed_depth2_stale_exempt() is False  # Reached depth2_max_consec=2!

        # Round 4: 3rd consecutive D2 MUST be blocked by depth2_max_consec cap!
        snap = _init_turn_ctx(
            eng,
            active_code="robot.goto([0.52, 0.00, 0.25])",
            turn_seq=5,
            tcp_xyz=(0.52, 0.00, 0.25),
            holding=False,
            motion_seq=5,
            is_in_motion=False,
        )
        d2_3 = _mk_cand(
            "d2_blocked_cap",
            time.monotonic(),
            code="robot.goto([0.60, 0.00, 0.25])",
            branch_type="depth2_chained",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            tcp_at_spawn=(0.52, 0.00, 0.25),
            holding_at_spawn=False,
        )
        assert _admit_d2(eng.pool, d2_3)
        # Force fresh cap exhausted too so we verify consec_cap triggers when d2 cap is hit
        eng.consumer._fresh_consec = cfg.max_fresh_consec
        r4 = eng.consumer.select_or_join(
            turn_seq=snap.turn_seq,
            active_code="robot.goto([0.52, 0.00, 0.25])",
            active_actions=extract_structured_actions("robot.goto([0.52, 0.00, 0.25])"),
        )
        assert r4.hit is False and r4.decision == "consec_cap"

        # Verify reset_consec resets _d2_consec
        eng.consumer.reset_consec()
        assert eng.consumer.allowed_depth2_stale_exempt() is True
    finally:
        eng.close()


def test_d2_vrv_depth2_stale_cap_off_preserves_baseline_parity() -> None:
    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, depth2_exempt_stale_cap=False, single_arm_topology=True, ttl_s=30.0, max_obs_age_s=30.0)
    eng = CAGEngine(cfg=cfg, endpoints=["http://ep0:18500/v1"], api_key="dummy", model="sensenova-roborosi-27b")
    try:
        snap = _init_turn_ctx(eng, active_code="robot.goto([0.30, 0.0, 0.25])", turn_seq=2, tcp_xyz=(0.30, 0.0, 0.25), holding=False, motion_seq=1, is_in_motion=False)
        d2_c = _mk_cand("d2_off", time.monotonic(), code="robot.goto([0.40, 0.0, 0.25])", obs_epoch=snap.obs_epoch, hard_epoch=snap.hard_epoch, motion_seq=snap.motion_seq, turn_seq=snap.turn_seq, tcp_at_spawn=(0.30, 0.0, 0.25))
        assert _admit_d2(eng.pool, d2_c)
        assert eng.consumer.allowed_depth2_stale_exempt() is False
        cands, _ = eng.pool.select_eligible(snap, ik_check_fn=_ik_ok, allow_fresh=False, allow_stale_contingency=False, allow_depth2_stale_exempt=True)
        assert cands == []
        assert eng.pool.consume("d2_off", expected_hard_epoch=snap.hard_epoch, allow_stale_contingency=False, allow_depth2_stale_exempt=True) is None
    finally:
        eng.close()


# ==============================================================================
# 3. Visual-S1-Verified Post-Carry Release
# ==============================================================================


def test_d2_vrv_pure_release_ast_detector() -> None:
    assert _extract_pure_release_arms_for_visual_verify("robot.gripper('open')", single_arm_topology=True) == (True, frozenset({"__single_arm__"}))
    assert _extract_pure_release_arms_for_visual_verify("robot.open_gripper()", single_arm_topology=True) == (True, frozenset({"__single_arm__"}))
    assert _extract_pure_release_arms_for_visual_verify("robot.gripper('open')", single_arm_topology=False) == (False, frozenset())
    assert _extract_pure_release_arms_for_visual_verify("robot.gripper('left', 'open')", single_arm_topology=False) == (True, frozenset({"left"}))
    assert _extract_pure_release_arms_for_visual_verify("robot.open_gripper('right')", single_arm_topology=False) == (True, frozenset({"right"}))
    # Pre-open goto / combined goto(grip='open') / close MUST be rejected; post-open upward retract allowed (still IK + S1 gated)!
    assert _extract_pure_release_arms_for_visual_verify("robot.goto([0.4, 0.0, 0.2], grip='open')", single_arm_topology=True) == (False, frozenset())
    assert _extract_pure_release_arms_for_visual_verify("robot.goto([0.4, 0.0, 0.3])\nrobot.gripper('open')", single_arm_topology=True) == (False, frozenset())
    assert _extract_pure_release_arms_for_visual_verify("robot.gripper('open')\nrobot.goto([0.4, 0.0, 0.3], grip='close')", single_arm_topology=True) == (False, frozenset())
    assert _extract_pure_release_arms_for_visual_verify("robot.gripper('open')\nrobot.goto([0.4, 0.0, 0.3])", single_arm_topology=True) == (True, frozenset({"__single_arm__"}))
    assert _extract_pure_release_arms_for_visual_verify("robot.gripper('close')", single_arm_topology=True) == (False, frozenset())


def test_d2_vrv_visual_release_verify_single_arm_clean_carry_lifecycle() -> None:
    d2_low = _StubD2Client(choice="opt_a", conf=0.84, margin=0.60)  # Below 0.88/0.55!
    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        allow_visual_release_verify=True,
        single_arm_topology=True,
        ttl_s=30.0,
        max_obs_age_s=30.0,
    )
    eng = CAGEngine(cfg=cfg, endpoints=["http://ep0:18500/v1"], api_key="dummy", model="sensenova-roborosi-27b", decision2_client=d2_low, run_coro_fn=_run_coro, ik_check_fn=_ik_ok)
    try:
        # 1. Commit carry turn context & start carry motion at (0.30, 0.0, 0.25) while holding=True
        _init_turn_ctx(
            eng,
            active_code="robot.goto([0.42, 0.0, 0.25], grip='close')",
            turn_seq=2,
            tcp_xyz=(0.30, 0.00, 0.25),
            holding=True,
            motion_seq=1,
            is_in_motion=False,
        )
        s0 = eng.scheduler.publish_live_obs(
            primary_rgb=_rgb(100),
            tcp_xyz=(0.30, 0.00, 0.25),
            holding=True,
            motion_seq=2,
            is_in_motion=True,
        )
        # 2. Settle >= 5cm away at (0.42, 0.00, 0.25) with LIBERO holding_after=None (still holding!)
        s1 = eng.scheduler.publish_live_obs(
            primary_rgb=_rgb(110),
            tcp_xyz=(0.42, 0.00, 0.25),
            holding=None,  # LIBERO goto(grip='close') preserves prev.holding=True
            motion_seq=2,
            is_in_motion=False,
        )
        eng.scheduler.record_motion_outcome(
            motion_seq=2,
            duration_s=1.2,
            exec_status="ok",
            reached=True,
            blocked=False,
            origin_hard_epoch=s0.hard_epoch,
            post_holding=None,
        )
        snap = eng.scheduler.latest_snapshot()
        assert snap.prev_carry_clean_scalar is True

        # Admit pure-release candidate
        rel_c = _mk_cand(
            "rel_single_1",
            time.monotonic(),
            code="robot.gripper('open')",
            branch_type="depth2_chained",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            tcp_at_spawn=(0.42, 0.00, 0.25),
            holding_at_spawn=True,
        )
        assert _admit_d2(eng.pool, rel_c)

        # Pre-Arrival S1 MUST NEVER select visual-release-verify candidates!
        pre_cands, _ = eng.pool.select_eligible(snap, for_pre_arrival_s1=True)
        assert pre_cands == []

        # count_healthy_ready & normal select_eligible BOTH admit and tag requires_visual_release_verify=True!
        assert eng.pool.count_healthy_ready(snap)["ready_total"] == 1
        cands, _ = eng.pool.select_eligible(snap)
        assert len(cands) == 1 and cands[0].requires_visual_release_verify is True
        assert eng.pool.stats()["visual_release_verify_admitted"] >= 1

        # consume() WITHOUT visual_release_verified_by_s1=True MUST fail closed!
        assert eng.pool.consume(
            "rel_single_1",
            expected_hard_epoch=snap.hard_epoch,
            live_holding=True,
            check_holding=True,
            visual_release_verified_by_s1=False,
            live_snap_for_vrv=snap,
        ) is None

        # S1 conf=0.84 (< 0.88) MUST reject with low_conf and increment visual_release_verify_rejected!
        r_low = eng.consumer.select_or_join(
            turn_seq=snap.turn_seq,
            active_code="robot.goto([0.42, 0.0, 0.25], grip='close')",
            active_actions=extract_structured_actions("robot.goto([0.42, 0.0, 0.25], grip='close')"),
        )
        assert r_low.hit is False and r_low.decision == "low_conf"
        assert eng.consumer.stats()["visual_release_verify_rejected"] == 1

        # Raise S1 confidence to 0.92 / margin 0.70 -> ACCEPTED!
        d2_low.conf = 0.92
        d2_low.margin = 0.70
        r_hi = eng.consumer.select_or_join(
            turn_seq=snap.turn_seq,
            active_code="robot.goto([0.42, 0.0, 0.25], grip='close')",
            active_actions=extract_structured_actions("robot.goto([0.42, 0.0, 0.25], grip='close')"),
        )
        assert r_hi.hit is True and r_hi.chosen is not None and r_hi.chosen.req_id == "rel_single_1"
        assert eng.consumer.stats()["visual_release_verify_accepted"] == 1
    finally:
        eng.close()


def test_d2_vrv_visual_release_verify_dual_arm_isolation_and_resets() -> None:
    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        allow_visual_release_verify=True,
        single_arm_topology=False,
        ttl_s=30.0,
        max_obs_age_s=30.0,
    )
    eng = CAGEngine(cfg=cfg, endpoints=["http://ep0:18500/v1"], api_key="dummy", model="sensenova-roborosi-27b")
    try:
        # Both arms holding; ONLY left arm moves >= 5cm (0.10m), right moves 0cm!
        _init_turn_ctx(
            eng,
            active_code="robot.goto('left', (-0.20, -0.35, 1.00), grip='close')",
            turn_seq=2,
            tcp_xyz=None,
            arms_tcp={"left": (-0.30, -0.35, 1.00), "right": (0.30, -0.35, 1.00)},
            holding=True,
            arms_holding={"left": True, "right": True},
            motion_seq=1,
            is_in_motion=False,
        )
        s0 = eng.scheduler.publish_live_obs(
            primary_rgb=_rgb(100),
            arms_tcp={"left": (-0.30, -0.35, 1.00), "right": (0.30, -0.35, 1.00)},
            holding=True,
            arms_holding={"left": True, "right": True},
            motion_seq=2,
            is_in_motion=True,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_rgb(110),
            arms_tcp={"left": (-0.20, -0.35, 1.00), "right": (0.30, -0.35, 1.00)},
            holding=True,
            arms_holding={"left": True, "right": True},
            motion_seq=2,
            is_in_motion=False,
        )
        eng.scheduler.record_motion_outcome(
            motion_seq=2,
            duration_s=1.0,
            exec_status="ok",
            reached=True,
            blocked=False,
            origin_hard_epoch=s0.hard_epoch,
            post_arms_holding={"left": True, "right": True},
            arm="left",
        )
        snap = eng.scheduler.latest_snapshot()
        assert snap.prev_carry_clean_arms == frozenset({"left"})
        assert snap.prev_carry_clean_scalar is False

        now = time.monotonic()
        c_left = _mk_cand("rel_l", now, code="robot.gripper('left', 'open')", obs_epoch=snap.obs_epoch, hard_epoch=snap.hard_epoch, motion_seq=snap.motion_seq, turn_seq=snap.turn_seq, arms_tcp_at_spawn=snap.arms_tcp, holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": True})
        c_right = _mk_cand("rel_r", now, code="robot.gripper('right', 'open')", obs_epoch=snap.obs_epoch, hard_epoch=snap.hard_epoch, motion_seq=snap.motion_seq, turn_seq=snap.turn_seq, arms_tcp_at_spawn=snap.arms_tcp, holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": True})
        c_unqual = _mk_cand("rel_u", now, code="robot.gripper('open')", obs_epoch=snap.obs_epoch, hard_epoch=snap.hard_epoch, motion_seq=snap.motion_seq, turn_seq=snap.turn_seq, arms_tcp_at_spawn=snap.arms_tcp, holding_at_spawn=True, arms_holding_at_spawn={"left": True, "right": True})
        for c in (c_left, c_right, c_unqual):
            assert _admit_d2(eng.pool, c)

        cands, _ = eng.pool.select_eligible(snap)
        assert [c.req_id for c in cands] == ["rel_l"]
        assert cands[0].requires_visual_release_verify is True

        # Soft perception invalidation MUST clear carry immediately!
        eng.scheduler.invalidate_perception_soft("look_turn")
        snap_after_perc = eng.scheduler.latest_snapshot()
        assert snap_after_perc.prev_carry_clean_arms == frozenset()

        # Short (< 5cm) move MUST NOT authorize carry!
        s_short = eng.scheduler.publish_live_obs(
            primary_rgb=_rgb(100),
            arms_tcp={"left": (-0.20, -0.35, 1.00), "right": (0.30, -0.35, 1.00)},
            holding=True,
            arms_holding={"left": True, "right": True},
            motion_seq=3,
            is_in_motion=True,
        )
        eng.scheduler.publish_live_obs(
            primary_rgb=_rgb(110),
            arms_tcp={"left": (-0.18, -0.35, 1.00), "right": (0.30, -0.35, 1.00)},  # only 2cm!
            holding=True,
            arms_holding={"left": True, "right": True},
            motion_seq=3,
            is_in_motion=False,
        )
        eng.scheduler.record_motion_outcome(
            motion_seq=3,
            duration_s=0.5,
            exec_status="ok",
            reached=True,
            blocked=False,
            origin_hard_epoch=s_short.hard_epoch,
            post_arms_holding={"left": True, "right": True},
            arm="left",
        )
        assert eng.scheduler.latest_snapshot().prev_carry_clean_arms == frozenset()
    finally:
        eng.close()


# ==============================================================================
# 4. BOK_PERC_FAST_TRACK & CAG_PAUSE_ON_PERC_STREAK
# ==============================================================================


def test_d2_vrv_bok_perc_fast_track_hit_fallback_and_invariants() -> None:
    # Case 1: Pure perception fast-track HIT (K_perc=2: 1xLow + 1xMed, ZERO xhigh!)
    seen_efforts: List[Tuple[str, bool]] = []

    async def perc_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        ctk = body.get("chat_template_kwargs") or {}
        eff = str(body.get("reasoning_effort") or "none")
        seen_efforts.append((eff, bool(ctk.get("enable_thinking", True))))
        delay = 0.02 if len(seen_efforts) == 1 else 0.30
        return _sse_tool_response("find('bowl')", delay_s=delay)

    gw = AgenticRtcGateway(
        "http://ep0:18500/v1",
        "dummy",
        "sensenova-roborosi-27b",
        endpoints=["http://ep0:18500/v1", "http://ep1:18500/v1"],
        k=5,
        smart_k1_enabled=False,
        bok_perc_fast_track=True,
        bok_perc_fast_track_min_streak=1,
        cag_enabled=False,
        async_transport=httpx.MockTransport(perc_handler),
    )
    try:
        # Simulate after Turn-1 perception (`_native_rtc_turns=1`, `_consec_perception_turns=1`)
        gw._native_rtc_turns = 1
        gw._consec_perception_turns = 1
        msgs = [
            {"role": "user", "content": "pick up the bowl"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t0", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "look()"})}}]},
            {"role": "tool", "tool_call_id": "t0", "content": "ok"},
        ]
        reply = gw.ask(msgs, tools=[{"type": "function", "function": {"name": "python"}}], deadline=time.monotonic() + 10.0, stop=lambda: False)
        assert reply.calls and json.loads(reply.calls[0]["function"]["arguments"])["code"] == "find('bowl')"
        assert len(seen_efforts) == 2
        assert all(eff != "xhigh" for eff, _ in seen_efforts)
        assert gw._native_rtc_turns == 2  # Exactly +1!
        assert gw._consec_perception_turns == 2  # Exactly +1!
        assert gw.telemetry()["bok_perc_fast_track_hits"] == 1
        assert gw.telemetry()["bok_perc_fast_track_fallbacks"] == 0

        # Invariant: prev_kind == "to_world" MUST NOT trigger fast-track!
        seen_efforts.clear()
        msgs_tw = [
            {"role": "user", "content": "pick up the bowl"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "to_world(100, 120)"})}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "(0.3, 0.1, 0.2)"},
        ]
        gw.ask(msgs_tw, tools=[{"type": "function", "function": {"name": "python"}}], deadline=time.monotonic() + 10.0, stop=lambda: False)
        assert len(seen_efforts) == 5  # Full K=5 BoK!
        assert gw.telemetry()["bok_perc_fast_track_hits"] == 1
    finally:
        gw.close()

    # Case 2: Fast-track sees ACTION -> cancels sibling, falls back to full K=5 BoK, ZERO double-increment!
    call_count = 0

    async def act_fallback_handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return _sse_tool_response("robot.goto([0.40, 0.05, 0.22])", delay_s=0.01)

    gw2 = AgenticRtcGateway(
        "http://ep0:18500/v1",
        "dummy",
        "sensenova-roborosi-27b",
        endpoints=["http://ep0:18500/v1"],
        k=3,
        smart_k1_enabled=False,
        bok_perc_fast_track=True,
        bok_perc_fast_track_min_streak=1,
        cag_enabled=False,
        async_transport=httpx.MockTransport(act_fallback_handler),
    )
    try:
        gw2._native_rtc_turns = 1
        gw2._consec_perception_turns = 1
        msgs = [
            {"role": "user", "content": "pick up the bowl"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t0", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "look()"})}}]},
            {"role": "tool", "tool_call_id": "t0", "content": "ok"},
        ]
        rep = gw2.ask(msgs, tools=[{"type": "function", "function": {"name": "python"}}], deadline=time.monotonic() + 10.0, stop=lambda: False)
        assert rep.calls and "robot.goto" in str(rep.calls[0])
        assert call_count == 5  # 2 fast-track + 3 full Action BoK!
        assert gw2._native_rtc_turns == 2  # ZERO double-increment!
        assert gw2._consec_perception_turns == 0  # Reset cleanly on action commit!
        assert gw2.telemetry()["bok_perc_fast_track_hits"] == 0
        assert gw2.telemetry()["bok_perc_fast_track_fallbacks"] == 1
    finally:
        gw2.close()

    # Case 3: Turn-1 Anchor (`_native_rtc_turns == 0, prev_kind == "start"`) MUST NEVER trigger fast-track!
    t1_calls = 0

    async def t1_handler(req: httpx.Request) -> httpx.Response:
        nonlocal t1_calls
        t1_calls += 1
        return _sse_tool_response("find('bowl')", delay_s=0.01)

    gw3 = AgenticRtcGateway(
        "http://ep0:18500/v1",
        "dummy",
        "sensenova-roborosi-27b",
        endpoints=["http://ep0:18500/v1"],
        k=3,
        smart_k1_enabled=False,
        turn1_deep_anchor=True,
        bok_perc_fast_track=True,
        bok_perc_fast_track_min_streak=1,
        cag_enabled=False,
        async_transport=httpx.MockTransport(t1_handler),
    )
    try:
        gw3.ask([{"role": "user", "content": "start task"}], tools=[{"type": "function", "function": {"name": "python"}}], deadline=time.monotonic() + 10.0, stop=lambda: False)
        assert t1_calls == 3  # Full Turn-1 Anchor (K=3), NOT fast-track!
        assert gw3.telemetry()["bok_perc_fast_track_hits"] == 0
        assert gw3.telemetry()["bok_perc_fast_track_fallbacks"] == 0
    finally:
        gw3.close()


def test_d2_vrv_cag_pause_on_perc_streak_preserves_pool_and_resumes() -> None:
    cfg = CAGConfig(enabled=True, pause_on_perc_streak=True, ttl_s=30.0, max_obs_age_s=30.0)
    eng = CAGEngine(cfg=cfg, endpoints=["http://ep0:18500/v1"], api_key="dummy", model="sensenova-roborosi-27b")
    try:
        snap = eng.scheduler.publish_live_obs(primary_rgb=_rgb(), tcp_xyz=(0.30, 0.0, 0.25), holding=False, motion_seq=1, is_in_motion=False)
        c1 = _mk_cand("keep_valid", time.monotonic(), code="robot.goto([0.40, 0.0, 0.25])", branch_type="live_fresh_fast", obs_epoch=snap.obs_epoch, hard_epoch=snap.hard_epoch, motion_seq=snap.motion_seq, turn_seq=snap.turn_seq, tcp_at_spawn=(0.30, 0.0, 0.25))
        assert eng.pool.admit(c1)[0]

        eng.scheduler.set_perc_streak_paused(True)
        assert eng.scheduler._perc_streak_paused is True
        assert eng.scheduler.stats()["cag_perc_streak_paused"] == 1
        # Must NOT flush already-valid pool entries!
        assert eng.pool.size() == 1

        # Action commit resumes immediately
        eng.scheduler.set_perc_streak_paused(False)
        assert eng.scheduler._perc_streak_paused is False
        assert eng.pool.size() == 1
    finally:
        eng.close()


def test_d2_vrv_should_prelaunch_early_live_s2_counts_ready_depth2_when_exempt() -> None:
    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        depth2_exempt_stale_cap=True,
        depth2_max_consec=2,
        max_stale_consec=1,
        single_arm_topology=True,
        ttl_s=30.0,
        max_obs_age_s=30.0,
    )
    eng = CAGEngine(cfg=cfg, endpoints=["http://ep0:18500/v1"], api_key="dummy", model="sensenova-roborosi-27b")
    try:
        eng.scheduler.arm()
        snap = _init_turn_ctx(eng, active_code="robot.goto([0.30, 0.0, 0.25])", turn_seq=2, tcp_xyz=(0.30, 0.0, 0.25), holding=False, motion_seq=1, is_in_motion=False)
        d2_c = _mk_cand("d2_prel", time.monotonic(), code="robot.goto([0.40, 0.0, 0.25])", obs_epoch=snap.obs_epoch, hard_epoch=snap.hard_epoch, motion_seq=snap.motion_seq, turn_seq=snap.turn_seq, tcp_at_spawn=(0.30, 0.0, 0.25))
        assert _admit_d2(eng.pool, d2_c)
        # Exhaust normal stale cap so ONLY Depth-2 exemption makes pool ready!
        eng.consumer._stale_consec = 1
        meta = eng.predict_likely_miss_detail(eta_rem_s=1.5)
        assert meta["likely_miss"] is False  # Healthy promoted D2 is ready -> do NOT wastefully launch early live S2!
        assert meta["ready_total"] >= 1
    finally:
        eng.close()


def test_d2_vrv_visual_release_verify_non_clean_and_holding_drop_veto() -> None:
    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        allow_visual_release_verify=True,
        single_arm_topology=True,
        ttl_s=30.0,
        max_obs_age_s=30.0,
    )
    eng = CAGEngine(cfg=cfg, endpoints=["http://ep0:18500/v1"], api_key="dummy", model="sensenova-roborosi-27b")
    try:
        # Case A: blocked=True MUST NOT authorize carry
        s0 = eng.scheduler.publish_live_obs(primary_rgb=_rgb(), tcp_xyz=(0.30, 0.0, 0.25), holding=True, motion_seq=1, is_in_motion=True)
        eng.scheduler.publish_live_obs(primary_rgb=_rgb(), tcp_xyz=(0.45, 0.0, 0.25), holding=True, motion_seq=1, is_in_motion=False)
        eng.scheduler.record_motion_outcome(motion_seq=1, duration_s=1.0, exec_status="ok", reached=True, blocked=True, origin_hard_epoch=s0.hard_epoch)
        assert eng.scheduler.latest_snapshot().prev_carry_clean_scalar is False

        # Case B: partial_move MUST NOT authorize carry
        s1 = eng.scheduler.publish_live_obs(primary_rgb=_rgb(), tcp_xyz=(0.30, 0.0, 0.25), holding=True, motion_seq=2, is_in_motion=True)
        eng.scheduler.publish_live_obs(primary_rgb=_rgb(), tcp_xyz=(0.45, 0.0, 0.25), holding=True, motion_seq=2, is_in_motion=False)
        eng.scheduler.record_motion_outcome(motion_seq=2, duration_s=1.0, exec_status="partial_move", reached=True, blocked=False, origin_hard_epoch=s1.hard_epoch)
        assert eng.scheduler.latest_snapshot().prev_carry_clean_scalar is False

        # Case C: clean carry THEN holding drops to False -> carry cleared!
        s2 = eng.scheduler.publish_live_obs(primary_rgb=_rgb(), tcp_xyz=(0.30, 0.0, 0.25), holding=True, motion_seq=3, is_in_motion=True)
        eng.scheduler.publish_live_obs(primary_rgb=_rgb(), tcp_xyz=(0.45, 0.0, 0.25), holding=True, motion_seq=3, is_in_motion=False)
        eng.scheduler.record_motion_outcome(motion_seq=3, duration_s=1.0, exec_status="ok", reached=True, blocked=False, origin_hard_epoch=s2.hard_epoch)
        assert eng.scheduler.latest_snapshot().prev_carry_clean_scalar is True
        eng.scheduler.publish_live_obs(primary_rgb=_rgb(), tcp_xyz=(0.45, 0.0, 0.25), holding=False, motion_seq=3, is_in_motion=False)
        assert eng.scheduler.latest_snapshot().prev_carry_clean_scalar is False
    finally:
        eng.close()


def test_d2_vrv_gateway_sync_cag_pause_on_perc_streak_e2e() -> None:
    mode = {"reply": "find('cup')"}

    async def handler(req: httpx.Request) -> httpx.Response:
        return _sse_tool_response(mode["reply"], delay_s=0.01)

    gw = AgenticRtcGateway(
        "http://ep0:18500/v1",
        "dummy",
        "sensenova-roborosi-27b",
        endpoints=["http://ep0:18500/v1"],
        k=2,
        smart_k1_enabled=False,
        bok_perc_fast_track=True,
        bok_perc_fast_track_min_streak=1,
        cag_enabled=True,
        cag_pause_on_perc_streak=True,
        async_transport=httpx.MockTransport(handler),
    )
    try:
        assert gw.cag_engine is not None
        gw._native_rtc_turns = 1
        gw._consec_perception_turns = 1
        msgs = [
            {"role": "user", "content": "pick up cup"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t0", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "look()"})}}]},
            {"role": "tool", "tool_call_id": "t0", "content": "ok"},
        ]
        gw.ask(msgs, tools=[{"type": "function", "function": {"name": "python"}}], deadline=time.monotonic() + 10.0, stop=lambda: False)
        assert gw.cag_engine.scheduler._perc_streak_paused is True
        assert gw.telemetry()["cag_perc_streak_paused"] >= 1

        # Now return an action -> pauses cleared immediately!
        mode["reply"] = "robot.goto([0.40, 0.05, 0.22])"
        gw.ask(msgs, tools=[{"type": "function", "function": {"name": "python"}}], deadline=time.monotonic() + 10.0, stop=lambda: False)
        assert gw.cag_engine.scheduler._perc_streak_paused is False
    finally:
        gw.close()


# ---------------------------------------------------------------------------
# Depth-2/VRV hardening: Seal VRV `reusable_candidates` bypass + `RTC_CAG_EARLY_LIVE_S2` default False
# ---------------------------------------------------------------------------


def _setup_vrv_engine(d2_client: Any, *, drop_rgb: bool = False) -> Tuple[CAGEngine, LiveObsSnapshot]:
    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        allow_visual_release_verify=True,
        single_arm_topology=True,
        ttl_s=30.0,
        max_obs_age_s=30.0,
        replan_join_wait_s=0.0,
    )
    eng = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18500/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        decision2_client=d2_client,
        run_coro_fn=_run_coro,
        ik_check_fn=_ik_ok,
    )
    _init_turn_ctx(
        eng,
        active_code="robot.goto([0.42, 0.0, 0.25], grip='close')",
        turn_seq=2,
        tcp_xyz=(0.30, 0.00, 0.25),
        holding=True,
        motion_seq=1,
        is_in_motion=False,
    )
    s0 = eng.scheduler.publish_live_obs(
        primary_rgb=_rgb(100),
        tcp_xyz=(0.30, 0.00, 0.25),
        holding=True,
        motion_seq=2,
        is_in_motion=True,
    )
    eng.scheduler.publish_live_obs(
        primary_rgb=_rgb(110),
        tcp_xyz=(0.42, 0.00, 0.25),
        holding=None,
        motion_seq=2,
        is_in_motion=False,
    )
    eng.scheduler.record_motion_outcome(
        motion_seq=2,
        duration_s=1.2,
        exec_status="ok",
        reached=True,
        blocked=False,
        origin_hard_epoch=s0.hard_epoch,
        post_holding=None,
    )
    snap = eng.scheduler.latest_snapshot()
    assert snap.prev_carry_clean_scalar is True

    now = time.monotonic()
    rel_c = _mk_cand(
        "vrv_rel_1",
        now,
        code="robot.gripper('open')",
        branch_type="depth2_chained",
        obs_epoch=snap.obs_epoch,
        hard_epoch=snap.hard_epoch,
        motion_seq=snap.motion_seq,
        turn_seq=snap.turn_seq,
        tcp_at_spawn=(0.42, 0.00, 0.25),
        holding_at_spawn=True,
    )
    go_c = _mk_cand(
        "norm_go_1",
        now,
        code="robot.goto([0.45, 0.02, 0.25])",
        branch_type="live_fresh_fast",
        obs_epoch=snap.obs_epoch,
        hard_epoch=snap.hard_epoch,
        motion_seq=snap.motion_seq,
        turn_seq=snap.turn_seq,
        tcp_at_spawn=(0.42, 0.00, 0.25),
        holding_at_spawn=True,
    )
    assert _admit_d2(eng.pool, rel_c)
    assert _admit_d2(eng.pool, go_c)

    if drop_rgb:
        with eng.scheduler._state_lock:
            cur = eng.scheduler._live_snap
            eng.scheduler._live_snap = dataclasses.replace(
                cur,
                primary_rgb=None,
                wrist_rgb=None,
                left_wrist_rgb=None,
                rgb_ts=0.0,
                primary_rgb_ts=0.0,
                wrist_rgb_ts=0.0,
                left_wrist_rgb_ts=0.0,
            )
            snap = eng.scheduler._live_snap
    return eng, snap


def test_vrv_seal_vrv_never_leaks_into_reusable_candidates() -> None:
    """All select_or_join() miss paths (`low_conf`, `no_s1_client`, `no_rgb_images`,
    `s1_error`, `deadline_expired`, `none_replan`) must strip `requires_visual_release_verify=True`
    candidates from `reusable_candidates` while preserving normal non-VRV candidates."""
    from robodive_v3.cag_engine import _filter_reusable_non_vrv

    # 0. Helper unit check
    now = time.monotonic()
    c_vrv = _mk_cand("vrv_h", now, code="robot.gripper('open')", branch_type="live_fresh_fast")
    c_vrv.requires_visual_release_verify = True
    c_ok = _mk_cand("norm_h", now, code="robot.goto([0.45, 0.02, 0.25])", branch_type="live_fresh_fast")
    c_ok.requires_visual_release_verify = False
    assert [c.req_id for c in _filter_reusable_non_vrv([c_vrv, c_ok])] == ["norm_h"]

    # 1. low_conf (S1 chooses VRV candidate below 0.88/0.55 OR low conf on any opt) -> VRV stripped, normal candidate preserved
    eng, snap = _setup_vrv_engine(_StubD2Client(choice="opt_b", conf=0.80, margin=0.45))
    try:
        # Confirm both candidates are eligible and vrv_rel_1 is tagged VRV=True
        elig, _ = eng.pool.select_eligible(snap, ik_check_fn=_ik_ok)
        assert len(elig) == 2
        vrv_ids = [c.req_id for c in elig if getattr(c, "requires_visual_release_verify", False)]
        assert vrv_ids == ["vrv_rel_1"]
        res_lc = eng.consumer.select_or_join(turn_seq=snap.turn_seq, deadline=time.monotonic() + 10.0)
        assert res_lc.hit is False and res_lc.decision == "low_conf"
        assert eng.consumer.stats()["visual_release_verify_rejected"] == 1
        assert all(not getattr(c, "requires_visual_release_verify", False) for c in res_lc.reusable_candidates)
        assert [c.req_id for c in res_lc.reusable_candidates] == ["norm_go_1"]
    finally:
        eng.close()

    # 2. no_s1_client -> VRV stripped
    eng, snap = _setup_vrv_engine(None)
    try:
        res_nc = eng.consumer.select_or_join(turn_seq=snap.turn_seq, deadline=time.monotonic() + 10.0)
        assert res_nc.hit is False and res_nc.decision == "no_s1_client"
        assert [c.req_id for c in res_nc.reusable_candidates] == ["norm_go_1"]
    finally:
        eng.close()

    # 3. no_rgb_images -> VRV stripped
    eng, snap = _setup_vrv_engine(_StubD2Client(choice="opt_a", conf=0.95, margin=0.80), drop_rgb=True)
    try:
        res_nr = eng.consumer.select_or_join(turn_seq=snap.turn_seq, deadline=time.monotonic() + 10.0)
        assert res_nr.hit is False and res_nr.decision == "no_rgb_images"
        assert [c.req_id for c in res_nr.reusable_candidates] == ["norm_go_1"]
    finally:
        eng.close()

    # 4. deadline_expired -> VRV stripped
    eng, snap = _setup_vrv_engine(_StubD2Client(choice="opt_a", conf=0.95, margin=0.80))
    try:
        res_dl = eng.consumer.select_or_join(turn_seq=snap.turn_seq, deadline=time.monotonic() + 0.1)
        assert res_dl.hit is False and res_dl.decision == "deadline_expired"
        assert [c.req_id for c in res_dl.reusable_candidates] == ["norm_go_1"]
    finally:
        eng.close()

    # 5. s1_error -> VRV stripped
    class _ErrD2:
        backend_name = "mock"

        async def select_contingency(self, *a: Any, **kw: Any) -> Any:
            raise RuntimeError("boom")

    eng, snap = _setup_vrv_engine(_ErrD2())
    try:
        res_er = eng.consumer.select_or_join(turn_seq=snap.turn_seq, deadline=time.monotonic() + 10.0)
        assert res_er.hit is False and res_er.decision == "s1_error"
        assert [c.req_id for c in res_er.reusable_candidates] == ["norm_go_1"]
    finally:
        eng.close()

    # 6. none_replan -> VRV stripped
    eng, snap = _setup_vrv_engine(_StubD2Client(choice="none_replan", conf=0.90, margin=0.80))
    try:
        res_rp = eng.consumer.select_or_join(turn_seq=snap.turn_seq, deadline=time.monotonic() + 10.0)
        assert res_rp.hit is False and res_rp.decision == "replan"
        assert all(not getattr(c, "requires_visual_release_verify", False) for c in res_rp.reusable_candidates)
    finally:
        eng.close()


def test_vrv_seal_gateway_defense_in_depth_blocks_vrv_headstart() -> None:
    """Even if a mock/external CAG engine returns a `requires_visual_release_verify=True`
    candidate inside `res.reusable_candidates`, `gateway._try_cag_turn()` MUST never promote
    it into Live Action BoK `hs_list`."""
    from robodive_v3.cag_pool import CAGSelectionResult

    now = time.monotonic()
    c_vrv = _mk_cand("vrv_inj", now, code="robot.gripper('open')", branch_type="live_fresh_fast", obs_epoch=5, hard_epoch=1, turn_seq=2)
    c_vrv.requires_visual_release_verify = True
    c_ok = _mk_cand("norm_ok", now, code="robot.goto([0.35, 0.05, 0.22])", branch_type="live_fresh_fast", obs_epoch=5, hard_epoch=1, turn_seq=2)
    c_ok.requires_visual_release_verify = False

    snap = LiveObsSnapshot(
        obs_epoch=5,
        hard_epoch=1,
        turn_seq=1,
        motion_seq=2,
        committed_seq=1,
        obs_ts=now,
        rgb_ts=now,
        primary_rgb_ts=now,
        primary_rgb=_rgb(110),
        tcp_xyz=(0.30, 0.05, 0.22),
        holding=True,
        is_in_motion=False,
    )

    class _MockSched:
        def latest_snapshot(self) -> LiveObsSnapshot:
            return snap

        def current_ownership_triplet(self) -> Tuple[int, int, int]:
            return (1, 1, 0)

    class _MockConsumer:
        def select_or_join(self, **kw: Any) -> CAGSelectionResult:
            return CAGSelectionResult(
                hit=False,
                decision="low_conf",
                reusable_candidates=[c_vrv, c_ok],
            )

    class _MockCAG:
        enabled = True
        scheduler = _MockSched()
        consumer = _MockConsumer()

        def _cand_turn_provenance_ok(self, cand: Any, expected_tseq: int) -> bool:
            return True

        def drop_depth2(self, *a: Any, **kw: Any) -> None:
            pass

    gw = AgenticRtcGateway(
        "http://ep0:18500/v1",
        "dummy",
        "sensenova-roborosi-27b",
        endpoints=["http://ep0:18500/v1"],
        k=2,
        cag_enabled=True,
        cag_engine=_MockCAG(),
    )
    try:
        gw._native_rtc_turns = 1
        gw._committed_context_delivered = True
        gw._turn_seq = 1
        gw._turn_epoch = 1
        msgs = [
            {"role": "user", "content": "place the cup"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t0", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.goto([0.30, 0.05, 0.22])"})}}]},
            {"role": "tool", "tool_call_id": "t0", "content": "Move: at (0.300, 0.050, 0.220) pitch 90 yaw 0 roll 0  ±1 mm 0°  10 steps  [510 steps left]\n— step 10 of 520 · reply 2 of 40"},
        ]
        reply, _code, _src, hs_list = gw._try_consume_cag(
            msgs,
            deadline=time.monotonic() + 5.0,
            stop=lambda: False,
        )
        assert reply is None
        assert len(hs_list) == 1
        assert "goto" in hs_list[0].code
        assert "gripper" not in hs_list[0].code
    finally:
        gw.close()


def test_vrv_seal_early_live_s2_defaults_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure `RTC_CAG_EARLY_LIVE_S2` strictly defaults to False when unset."""
    monkeypatch.delenv("RTC_CAG_EARLY_LIVE_S2", raising=False)
    gw = AgenticRtcGateway(
        "http://ep0:18500/v1",
        "dummy",
        "sensenova-roborosi-27b",
        endpoints=["http://ep0:18500/v1"],
        k=2,
        cag_enabled=False,
    )
    try:
        assert gw._early_live_s2_enabled is False
    finally:
        gw.close()
