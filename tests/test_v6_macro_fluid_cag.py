"""Wave-6 Track B unit tests: Preemptible Macro-Chunking, Multi-Effort CAG Slots,
Mid-Motion Fresh-RGB Dispatch, and Wave-6 Telemetry (`cag_pool.py` + `cag_engine.py` + `runner.py`)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import numpy as np
import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_engine import (
    CAGEngine,
    ContinuousS2Scheduler,
    _build_bg_effort_mix_slots,
    _derive_slot_effort_tier,
)
from robodive_v3.cag_pool import (
    CAGConfig,
    CAGCandidate,
    CAGTimelineLogger,
    CandidatePool,
    MACRO_CHUNK_LIBERO_GUIDANCE,
    _sanitize_effort_tier,
)
from robodive_v3.decision2 import SelectionVerdict
from robodive_v3.runner import local_vllm_parity_context


def _make_tools() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "python",
                "description": "Execute python cell",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            },
        }
    ]


def _make_conv() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a robot controller."},
        {"role": "user", "content": "Complete the manipulation goal."},
    ]


def _make_cand(
    req_id: str,
    code: str,
    *,
    hard_epoch: int = 1,
    obs_epoch: int = 2,
    motion_seq: int = 1,
    branch_type: str = "live_fresh_fast",
    effort_tier: str = "medium",
    mid_motion_dispatched: bool = True,
) -> CAGCandidate:
    now = time.monotonic()
    tc = {"id": f"tc_{req_id}", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
    rep = Reply(text="", calls=[tc], finish_reason="tool_calls", usage={})
    return CAGCandidate(
        req_id=req_id,
        slot_id=1,
        model="sensenova-roborosi-27b",
        endpoint="http://127.0.0.1:18400/v1",
        branch_type=branch_type,
        scenario_label="live_fresh_mid_motion_med",
        obs_epoch=obs_epoch,
        hard_epoch=hard_epoch,
        motion_seq=motion_seq,
        turn_seq=1,
        spawn_ts=now - 0.5,
        first_tok_ts=now - 0.3,
        done_ts=now,
        obs_ts=now - 0.2,
        expected_tcp=(0.1, 0.2, 0.3),
        tcp_at_spawn=(0.1, 0.2, 0.3),
        holding_at_spawn=False,
        arms_holding_at_spawn=None,
        trigger="target aligned",
        code=code,
        reply=rep,
        kind="action",
        rgb_ts=now - 0.2,
        effort_tier=effort_tier,
        mid_motion_dispatched=mid_motion_dispatched,
    )


def test_w6_config_defaults_and_strict_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    # All Wave-6 Track B flags MUST default OFF for strict backward compatibility!
    for k in (
        "CAG_MACRO_CHUNK_LIBERO",
        "CAG_BG_EFFORT_MIX",
        "CAG_BG_EFFORT_LOW_MAX_TOKENS",
        "CAG_BG_EFFORT_MED_MAX_TOKENS",
        "CAG_MID_MOTION_DISPATCH_S",
        "CAG_MID_MOTION_DISPATCH_FRAC",
    ):
        monkeypatch.delenv(k, raising=False)
    cfg_def = CAGConfig.from_env()
    assert cfg_def.macro_chunk_libero is False
    assert cfg_def.bg_effort_mix_enabled is False
    assert cfg_def.mid_motion_dispatch_s == 0.0
    assert cfg_def.mid_motion_dispatch_frac == 0.45

    # Out-of-range / NaN / bool values clamp cleanly
    cfg_bad = CAGConfig(
        bg_effort_low_max_tokens=True,  # type: ignore[arg-type]
        bg_effort_med_max_tokens=99999,
        mid_motion_dispatch_s=float("nan"),
        mid_motion_dispatch_frac=5.0,
    )
    assert cfg_bad.bg_effort_low_max_tokens == 256
    assert cfg_bad.bg_effort_med_max_tokens == 2048
    assert cfg_bad.mid_motion_dispatch_s == 0.0
    assert cfg_bad.mid_motion_dispatch_frac == 0.85

    # Closed effort-tier sanitizer rejects untrusted strings
    assert _sanitize_effort_tier("MEDIUM") == "medium"
    assert _sanitize_effort_tier("evil_tier") == ""
    assert _sanitize_effort_tier(123) == ""


def test_w6_bg_effort_mix_slots_diverse_intensities_and_roles() -> None:
    cfg = CAGConfig(
        enabled=True,
        concurrency=5,
        bg_effort_mix_enabled=True,
        bg_effort_low_max_tokens=224,
        bg_effort_med_max_tokens=640,
        mid_motion_dispatch_s=1.2,
    )
    slots = _build_bg_effort_mix_slots(cfg)
    assert len(slots) == 5
    tiers = [_derive_slot_effort_tier(s) for s in slots]
    assert "low" in tiers and "medium" in tiers
    # Slot 0: fast low-effort nominal (immediate); Slot 1: medium-effort mid-motion fresh RGB;
    # Slot 2: low-effort misalignment clearance; Slot 3: low-effort mid-motion fresh RGB; Slot 4: medium recovery
    assert slots[0].branch_type == "contingency_nominal" and not slots[0].enable_thinking and slots[0].max_tokens == 224
    assert slots[1].branch_type == "live_fresh_fast" and slots[1].enable_thinking and slots[1].max_tokens == 640 and slots[1].mid_motion_only
    assert slots[2].branch_type == "contingency_misalign" and not slots[2].enable_thinking
    assert slots[3].branch_type == "live_fresh_fast" and not slots[3].enable_thinking and slots[3].mid_motion_only
    assert slots[4].branch_type == "contingency_recovery" and slots[4].enable_thinking


def test_w6_mid_motion_fresh_rgb_dispatch_gating_and_adaptive_delay() -> None:
    cfg = CAGConfig(
        enabled=True,
        concurrency=4,
        bg_effort_mix_enabled=True,
        rolling_live_fresh=False,
        mid_motion_dispatch_s=1.5,
        mid_motion_dispatch_frac=0.50,
    )
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(
        cfg,
        pool,
        tl,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
    )
    try:
        # Publish motion start (hard_epoch=0, motion_seq=1, is_in_motion=True)
        sched.update_conversation_context(
            _make_conv(),
            _make_tools(),
            task_description="Test macro",
            turn_seq=1,
            active_code="robot.goto((0.1, 0.2, 0.3))\nrobot.gripper('close')\nrobot.goto((0.1, 0.2, 0.45))",
            committed=True,
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        snap = sched.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        t_start = sched._active_motion_start_ts
        assert t_start > 0.0

        # At t_start + 0.2s (< 1.5s cold-start delay): fresh-RGB slots (1, 3) MUST be deferred!
        picked_early = [sched._pick_next_slot(snap, now_mono=t_start + 0.2) for _ in range(4)]
        early_ids = {sl.slot_id for sl in picked_early if sl is not None}
        assert early_ids == {0, 2}  # ONLY non-fresh nominal & misalign slots fire early!

        # At t_start + 1.6s WITHOUT a new mid-motion RGB frame: STILL blocked (ENG-P1-02)!
        picked_no_new_rgb = [sched._pick_next_slot(snap, now_mono=t_start + 1.6) for _ in range(4)]
        assert {sl.slot_id for sl in picked_no_new_rgb if sl is not None} == {0, 2}

        # Publish genuinely NEW mid-motion RGB frame captured strictly after motion start (t_start + 1.55s) -> unlocks (1, 3)!
        snap_mid = sched.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True, obs_ts=t_start + 1.55
        )
        picked_mid = [sched._pick_next_slot(snap_mid, now_mono=t_start + 1.6) for _ in range(6)]
        mid_ids = {sl.slot_id for sl in picked_mid if sl is not None}
        assert 1 in mid_ids and 3 in mid_ids

        # Once a mid-motion slot is marked dispatched for (0, 1), it does NOT re-spam!
        with sched._state_lock:
            sched._mid_motion_dispatched_slots.add(1)
            ok1, _ = sched._slot_mid_motion_status_locked(sched._slots[1], snap_mid, t_start + 1.8)
            assert ok1 is False

        # Adaptive delay scales down to frac * p50 when >=3 short motions are recorded!
        for d in (1.2, 1.4, 1.6):
            sched.record_motion_outcome(
                motion_seq=1,
                duration_s=d,
                exec_status="ok",
                reached=True,
                blocked=False,
                origin_hard_epoch=snap.hard_epoch,
            )
        with sched._state_lock:
            # p50 = 1.4s -> 0.50 * 1.4 = 0.70s < base 1.5s!
            assert abs(sched._compute_mid_motion_delay_s_locked() - 0.70) < 1e-6

        # Verify scheduler telemetry fields
        st = sched.stats()
        assert st["macro_primitives_per_turn"] == 3.0
        assert st["motion_dur_p50"] == 1.4
        assert st["bg_cancel_waste_rate"] == 0.0
    finally:
        sched.close()


def test_w6_pool_and_consumer_effort_tier_and_mid_motion_hit_telemetry() -> None:
    cfg = CAGConfig(
        enabled=True,
        concurrency=4,
        bg_effort_mix_enabled=True,
        mid_motion_dispatch_s=1.0,
        live_fresh_min_prob=0.70,
        live_fresh_min_margin=0.20,
    )

    class _MockS1:
        config = SimpleNamespace(backend="local_vllm")

        async def select_contingency(self, task: str, active: str, options: Any, **kwargs: Any) -> SelectionVerdict:
            opt_id = f"opt_{str(options[0]['option_id']).strip().lower()}"
            return SelectionVerdict(
                choice=opt_id,
                probs={opt_id: 0.92, "none_replan": 0.08},
                confidence=0.92,
                latency_ms=80.0,
            )

    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
        decision2_client=_MockS1(),
        ik_check_fn=lambda *a, **k: {"ok": True},
    )
    try:
        eng.scheduler.update_conversation_context(
            _make_conv(),
            _make_tools(),
            task_description="Test hit telemetry",
            turn_seq=1,
            active_code="robot.goto((0.1, 0.2, 0.3))\nrobot.goto((0.1, 0.2, 0.2))",
            committed=True,
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        snap = eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=False)
        eng.scheduler.arm()
        cand = _make_cand(
            "cag-0001-s1",
            "# TRIGGER: aligned\nrobot.goto((0.25, 0.35, 0.40))",
            hard_epoch=snap.hard_epoch,
            obs_epoch=snap.obs_epoch,
            motion_seq=snap.motion_seq,
            branch_type="live_fresh_fast",
            effort_tier="medium",
            mid_motion_dispatched=True,
        )
        ok, reason = eng.pool.admit(cand, allowed_tool_names={"python"})
        assert ok is True, reason

        res = eng.consumer.select_or_join(turn_seq=2, active_code="robot.goto((0.1, 0.2, 0.3))")
        assert res.hit is True
        tel = eng.telemetry()
        assert tel["cag_bg_effort_tier_hits"] == {"low": 0, "medium": 1, "high": 0}
        assert tel["mid_motion_fresh_hits"] == 1
        assert tel["macro_primitives_per_turn"] == 2.0
        assert tel["cag_bg_effort_mix_enabled"] is True
        assert tel["cag_mid_motion_dispatch_s"] == 1.0
    finally:
        eng.close()


def test_w6_macro_chunk_libero_prompt_default_off_and_opt_in() -> None:
    import hexashell.runtime.episode as _ep_mod

    settings = SimpleNamespace(
        model="sensenova-roborosi-27b",
        api_base="http://127.0.0.1:18400/v1",
    )
    # Default (macro_chunk_prompt=False): MUST NOT inject MACRO_CHUNK_LIBERO_GUIDANCE (preserves baseline parity!)
    with local_vllm_parity_context(settings, macro_chunk_prompt=False):
        p_base = _ep_mod.cards.system_prompt("liberopro2")
        assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() not in p_base

    # Opt-in (macro_chunk_prompt=True): injects task-agnostic macro-motion chaining guidance cleanly!
    with local_vllm_parity_context(settings, macro_chunk_prompt=True):
        p_macro = _ep_mod.cards.system_prompt("liberopro2")
        assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() in p_macro


def test_w6_bg_effort_mix_http_payloads_and_mid_motion_admitted() -> None:
    seen_payloads: List[Dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        idx = len(seen_payloads)
        code = f"# TRIGGER: step {idx}\nrobot.goto((0.1{idx}, 0.20, 0.30))"
        args_json = json.dumps({"code": code})
        chunks = [
            f'data: {json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": f"tc_{idx}", "type": "function", "function": {"name": "python", "arguments": args_json}}]}, "finish_reason": None}]})}\n\n',
            f'data: {json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}})}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(chunks).encode("utf-8"),
        )

    cfg = CAGConfig(
        enabled=True,
        concurrency=4,
        stagger_s=0.05,
        bg_effort_mix_enabled=True,
        bg_effort_low_max_tokens=224,
        bg_effort_med_max_tokens=640,
        mid_motion_dispatch_s=0.08,
        macro_chunk_libero=True,
    )
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
        async_transport=httpx.MockTransport(_handler),
    )
    try:
        eng.scheduler.update_conversation_context(
            _make_conv(),
            _make_tools(),
            task_description="Macro move",
            turn_seq=1,
            active_code="robot.goto((0.1, 0.2, 0.3))\nrobot.gripper('close')",
            committed=True,
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        eng.scheduler.arm()
        time.sleep(0.10)
        # Publish genuinely new mid-motion RGB frame after motion start so ENG-P1-02 unlocks mid-motion slots!
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.11, 0.20, 0.30), holding=False, motion_seq=1, is_in_motion=True)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            tel = eng.telemetry()
            if tel["cag_admitted_total"] >= 4 and tel["mid_motion_fresh_admitted"] >= 2:
                break
            time.sleep(0.05)
        tel = eng.telemetry()
        assert tel["cag_admitted_total"] >= 3
        assert tel["mid_motion_fresh_spawned"] >= 1
        assert tel["mid_motion_fresh_admitted"] >= 1
        assert tel["cag_macro_chunk_libero"] is True
        # Verify BOTH low-effort (enable_thinking=False, max_tokens=224) AND medium-effort (reasoning_effort="low", max_tokens=640) payloads were sent!
        low_reqs = [p for p in seen_payloads if p.get("max_tokens") == 224 and p.get("chat_template_kwargs", {}).get("enable_thinking") is False]
        med_reqs = [p for p in seen_payloads if p.get("max_tokens") == 640 and p.get("reasoning_effort") == "low"]
        assert len(low_reqs) >= 1
        assert len(med_reqs) >= 1
    finally:
        eng.close()


def test_w6_eng_p1_01_02_03_and_run_p1_01_closures() -> None:
    import threading
    import hexashell.runtime.episode as _ep_mod

    # 1) ENG-P1-01 + ENG-P1-02 + ENG-P1-03
    cfg = CAGConfig(
        enabled=True,
        concurrency=4,
        bg_effort_mix_enabled=True,
        rolling_live_fresh=True,  # ENG-P1-03: dedup MUST still hold even when rolling_live_fresh=True!
        mid_motion_dispatch_s=0.5,
        max_obs_age_s=2.0,
    )
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(
        cfg,
        pool,
        tl,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
    )
    try:
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        # Pre-motion RGB published BEFORE motion starts (is_in_motion=False)
        snap_idle = sched.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=False)
        with sched._state_lock:
            # ENG-P1-01: mid_motion_only slot (slot 1) MUST NOT dispatch when is_in_motion=False!
            ok_idle, mid_idle = sched._slot_mid_motion_status_locked(sched._slots[1], snap_idle, time.monotonic() + 5.0)
            assert (ok_idle, mid_idle) == (False, False)

        # Start motion WITHOUT publishing a new RGB frame -> latest_rgb_mono_ts < active_motion_start_ts!
        time.sleep(0.01)
        snap_stale_rgb = sched.publish_live_obs(tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=2, is_in_motion=True)
        t_start = sched._active_motion_start_ts
        with sched._state_lock:
            # ENG-P1-02: Stale pre-motion RGB MUST be rejected even after delay elapsed!
            ok_stale, mid_stale = sched._slot_mid_motion_status_locked(sched._slots[1], snap_stale_rgb, t_start + 0.8)
            assert (ok_stale, mid_stale) == (False, False)

        # Publish a fresh in-motion RGB frame captured strictly after motion start -> unlocks within max_obs_age_s!
        snap_fresh = sched.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=2, is_in_motion=True, obs_ts=t_start + 0.6
        )
        with sched._state_lock:
            ok_fresh, mid_fresh = sched._slot_mid_motion_status_locked(sched._slots[1], snap_fresh, t_start + 0.8)
            assert (ok_fresh, mid_fresh) == (True, True)
            # Past max_obs_age_s -> rejected
            ok_old, mid_old = sched._slot_mid_motion_status_locked(sched._slots[1], snap_fresh, t_start + 5.0)
            assert (ok_old, mid_old) == (False, False)
            # ENG-P1-03: Once slot 1 is marked dispatched for (hard_epoch, motion_seq=2), rejected even with rolling_live_fresh=True!
            sched._mid_motion_dispatched_slots.add(1)
            ok_dup, mid_dup = sched._slot_mid_motion_status_locked(sched._slots[1], snap_fresh, t_start + 0.9)
            assert (ok_dup, mid_dup) == (False, False)
    finally:
        sched.close()

    # 2) RUN-P1-01: Nested + concurrent thread isolation of macro_chunk_prompt via ContextVar + refcounted patch
    settings = SimpleNamespace(model="sensenova-roborosi-27b", api_base="http://127.0.0.1:18400/v1")
    orig_sp = _ep_mod.cards.system_prompt
    results: Dict[str, bool] = {}
    barrier = threading.Barrier(2)

    def _run_thread(name: str, use_macro: bool) -> None:
        with local_vllm_parity_context(settings, macro_chunk_prompt=use_macro):
            barrier.wait(timeout=5.0)
            prompt = _ep_mod.cards.system_prompt("liberopro2")
            results[name] = MACRO_CHUNK_LIBERO_GUIDANCE.strip() in prompt
            barrier.wait(timeout=5.0)

    t1 = threading.Thread(target=_run_thread, args=("v3_macro", True))
    t2 = threading.Thread(target=_run_thread, args=("baseline", False))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert results == {"v3_macro": True, "baseline": False}
    assert _ep_mod.cards.system_prompt is orig_sp

    # Out-of-order manual exits (A=True -> B=False -> C=True; exit B first -> C stays True!) + non-local cloud masking!
    cm_a = local_vllm_parity_context(settings, macro_chunk_prompt=True)
    cm_b = local_vllm_parity_context(settings, macro_chunk_prompt=False)
    cm_c = local_vllm_parity_context(settings, macro_chunk_prompt=True)
    cm_a.__enter__()
    cm_b.__enter__()
    assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() not in _ep_mod.cards.system_prompt("liberopro2")
    cm_c.__enter__()
    assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() in _ep_mod.cards.system_prompt("liberopro2")
    cm_b.__exit__(None, None, None)  # out-of-order exit of B MUST NOT clobber C!
    assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() in _ep_mod.cards.system_prompt("liberopro2")
    # Non-local cloud settings inside local macro context MUST mask inherited macro guidance!
    cloud_settings = SimpleNamespace(model="gpt-4o", api_base="https://api.openai.com/v1")
    with local_vllm_parity_context(cloud_settings, macro_chunk_prompt=True):
        assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() not in _ep_mod.cards.system_prompt("liberopro2")
    assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() in _ep_mod.cards.system_prompt("liberopro2")
    cm_c.__exit__(None, None, None)
    assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() in _ep_mod.cards.system_prompt("liberopro2")
    cm_a.__exit__(None, None, None)
    assert _ep_mod.cards.system_prompt is orig_sp

    # Nested: outer True -> inner False MUST NOT inherit macro guidance; outer restored after inner exits!
    with local_vllm_parity_context(settings, macro_chunk_prompt=True):
        assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() in _ep_mod.cards.system_prompt("liberopro2")
        with local_vllm_parity_context(settings, macro_chunk_prompt=False):
            assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() not in _ep_mod.cards.system_prompt("liberopro2")
        assert MACRO_CHUNK_LIBERO_GUIDANCE.strip() in _ep_mod.cards.system_prompt("liberopro2")
    assert _ep_mod.cards.system_prompt is orig_sp


def test_w61_macro_cell_multi_primitive_mid_motion_fresh_dispatch_and_turn_reset() -> None:
    """Wave-6.1 regression: atomic LIBERO macro-cell (P1 -> fresh RGB #1 -> P2 -> fresh RGB #2 -> P3)
    preserves `(hard_epoch, turn_seq)` mid-motion window across inter-primitive boundaries & `motion_seq` increments,
    unlocking fresh mid-macro dispatch on P2 while keeping ENG-P1-01/02/03 strict and resetting cleanly on new turn."""
    cfg = CAGConfig(
        enabled=True,
        concurrency=4,
        bg_effort_mix_enabled=True,
        rolling_live_fresh=True,
        mid_motion_dispatch_s=0.5,
        max_obs_age_s=2.0,
    )
    tl = CAGTimelineLogger()
    pool = CandidatePool(cfg, tl)
    sched = ContinuousS2Scheduler(
        cfg,
        pool,
        tl,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
    )
    try:
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        # Turn 1 committed 3-primitive macro-cell
        sched.update_conversation_context(
            _make_conv(),
            _make_tools(),
            task_description="Pick and place",
            turn_seq=1,
            active_code="robot.goto((0.1, 0.2, 0.3))\nrobot.gripper('close')\nrobot.goto((0.1, 0.2, 0.45))",
            committed=True,
        )
        # Pre-motion idle: ENG-P1-01 blocks mid_motion_only slots (1, 3)
        snap_pre = sched.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=0, is_in_motion=False)
        with sched._state_lock:
            assert sched._slot_mid_motion_status_locked(sched._slots[1], snap_pre, time.monotonic() + 2.0) == (False, False)
            assert sched._slot_mid_motion_status_locked(sched._slots[3], snap_pre, time.monotonic() + 2.0) == (False, False)

        # Primitive 1 starts (motion_seq=1, is_in_motion=True)
        snap_p1_start = sched.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        t_p1 = sched._active_motion_start_ts
        t_rgb0 = sched._motion_start_rgb_ts
        assert t_p1 > 0.0 and t_rgb0 > 0.0
        # During atomic P1 (no new RGB frame yet) AND on delayed pre-motion RGB (obs_ts < t_p1): ENG-P1-02 blocks slots 1 & 3!
        with sched._state_lock:
            assert sched._slot_mid_motion_status_locked(sched._slots[1], snap_p1_start, t_p1 + 0.7) == (False, False)
        snap_delayed_pre = sched.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True, obs_ts=t_p1 - 0.005
        )
        with sched._state_lock:
            assert sched._slot_mid_motion_status_locked(sched._slots[1], snap_delayed_pre, t_p1 + 0.7) == (False, False)

        # Primitive 1 ends (is_in_motion=False, fresh post-P1 RGB #1 at t_p1 + 0.6s)
        snap_p1_end = sched.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.25), holding=False, motion_seq=1, is_in_motion=False, obs_ts=t_p1 + 0.6
        )
        with sched._state_lock:
            # ENG-P1-01: STILL blocked during inter-primitive `is_in_motion=False`, yet window stays intact!
            assert sched._active_motion_start_ts == t_p1
            assert sched._motion_start_rgb_ts == t_rgb0
            assert sched._slot_mid_motion_status_locked(sched._slots[1], snap_p1_end, t_p1 + 0.61) == (False, False)

        # Primitive 2 starts (motion_seq=2, is_in_motion=True, fresh RGB #1 at t_p1 + 0.62s > t_rgb0)
        snap_p2_start = sched.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.25), holding=False, motion_seq=2, is_in_motion=True, obs_ts=t_p1 + 0.62
        )
        with sched._state_lock:
            # Window MUST NOT reset on motion_seq=2 within the same turn!
            assert sched._active_motion_start_ts == t_p1
            assert sched._motion_start_rgb_ts == t_rgb0
            assert sched._slot_mid_motion_status_locked(sched._slots[1], snap_p2_start, t_p1 + 0.65) == (True, True)
            assert sched._slot_mid_motion_status_locked(sched._slots[3], snap_p2_start, t_p1 + 0.65) == (True, True)
            # Mark slots 1 & 3 dispatched for (hard_epoch=0, turn_seq=1)
            sched._mid_motion_dispatched_slots.update({1, 3})

        # Primitive 3 starts (motion_seq=3, is_in_motion=True, fresh RGB #2): ENG-P1-03 1x per-turn dedup holds!
        snap_p3_start = sched.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.45), holding=True, motion_seq=3, is_in_motion=True, obs_ts=t_p1 + 1.1
        )
        with sched._state_lock:
            assert sched._slot_mid_motion_status_locked(sched._slots[1], snap_p3_start, t_p1 + 1.15) == (False, False)
            assert sched._slot_mid_motion_status_locked(sched._slots[3], snap_p3_start, t_p1 + 1.15) == (False, False)

        # Turn 2 commits: mid-motion window MUST reset cleanly!
        sched.update_conversation_context(
            _make_conv(),
            _make_tools(),
            task_description="Pick and place",
            turn_seq=2,
            active_code="robot.goto((0.3, 0.2, 0.45))\nrobot.gripper('open')",
            committed=True,
        )
        with sched._state_lock:
            assert sched._active_motion_start_ts == 0.0
            assert sched._mid_motion_dispatched_slots == set()
            assert sched._mid_motion_dispatched_key == (0, 2)

        # Turn 2 Primitive 1 starts -> blocked; Turn 2 Primitive 2 starts with fresh RGB -> unlocks again!
        snap_t2_p1 = sched.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.45), holding=True, motion_seq=4, is_in_motion=True)
        t_t2 = sched._active_motion_start_ts
        with sched._state_lock:
            assert sched._slot_mid_motion_status_locked(sched._slots[1], snap_t2_p1, t_t2 + 0.7) == (False, False)
        sched.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.3, 0.2, 0.45), holding=True, motion_seq=4, is_in_motion=False, obs_ts=t_t2 + 0.6)
        snap_t2_p2 = sched.publish_live_obs(
            primary_rgb=rgb, tcp_xyz=(0.3, 0.2, 0.45), holding=True, motion_seq=5, is_in_motion=True, obs_ts=t_t2 + 0.62
        )
        with sched._state_lock:
            assert sched._slot_mid_motion_status_locked(sched._slots[1], snap_t2_p2, t_t2 + 0.65) == (True, True)

        # Non-action perception turn also resets mid-motion window cleanly!
        sched.update_conversation_context(
            _make_conv(),
            _make_tools(),
            task_description="Pick and place",
            turn_seq=3,
            active_code="look()",
            committed=True,
        )
        with sched._state_lock:
            assert sched._active_motion_start_ts == 0.0
            assert sched._mid_motion_dispatched_slots == set()
    finally:
        sched.close()


def test_w61_macro_cell_live_scheduler_spawns_exact_once_per_turn_on_p2_and_not_p3() -> None:
    """End-to-end async scheduler test simulating exact atomic LIBERO 3-primitive macro-cell cadence
    (P1 start -> P1 end -> P2 start -> P2 end -> P3 start): verifies both mid-motion fresh slots (1 & 3)
    spawn & admit exactly once (2 total, never 0 and never re-spammed on P3)."""
    seen_payloads: List[Dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        idx = len(seen_payloads)
        code = f"# TRIGGER: macro next {idx}\nrobot.goto((0.2{idx % 9}, 0.25, 0.35))"
        args_json = json.dumps({"code": code})
        chunks = [
            f'data: {json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": f"tc_w61_{idx}", "type": "function", "function": {"name": "python", "arguments": args_json}}]}, "finish_reason": None}]})}\n\n',
            f'data: {json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}})}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="".join(chunks).encode("utf-8"))

    cfg = CAGConfig(
        enabled=True,
        concurrency=4,
        stagger_s=0.04,
        bg_effort_mix_enabled=True,
        bg_effort_low_max_tokens=224,
        bg_effort_med_max_tokens=640,
        mid_motion_dispatch_s=0.08,
        macro_chunk_libero=True,
        rolling_live_fresh=True,
    )
    eng = CAGEngine(
        cfg,
        endpoints=["http://127.0.0.1:18400/v1"],
        model="sensenova-roborosi-27b",
        api_key="EMPTY",
        async_transport=httpx.MockTransport(_handler),
    )
    try:
        eng.scheduler.update_conversation_context(
            _make_conv(),
            _make_tools(),
            task_description="Macro pick",
            turn_seq=1,
            active_code="robot.goto((0.1, 0.2, 0.3))\nrobot.gripper('close')\nrobot.goto((0.1, 0.2, 0.45))",
            committed=True,
        )
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        # P1 start (atomic, no mid-P1 frames)
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.3), holding=False, motion_seq=1, is_in_motion=True)
        eng.scheduler.arm()
        time.sleep(0.10)
        assert eng.telemetry()["mid_motion_fresh_spawned"] == 0

        # P1 end (is_in_motion=False, fresh RGB #1) -> P2 start (motion_seq=2, is_in_motion=True, fresh RGB #1)
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.22), holding=False, motion_seq=1, is_in_motion=False)
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.22), holding=False, motion_seq=2, is_in_motion=True)
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            tel = eng.telemetry()
            if tel["mid_motion_fresh_spawned"] >= 2 and tel["mid_motion_fresh_admitted"] >= 2:
                break
            time.sleep(0.03)
        tel_p2 = eng.telemetry()
        assert tel_p2["mid_motion_fresh_spawned"] == 2
        assert tel_p2["mid_motion_fresh_admitted"] == 2

        # P2 end -> P3 start (motion_seq=3, is_in_motion=True, fresh RGB #2): MUST NOT re-spam mid-motion slots!
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.22), holding=True, motion_seq=2, is_in_motion=False)
        eng.scheduler.publish_live_obs(primary_rgb=rgb, tcp_xyz=(0.1, 0.2, 0.45), holding=True, motion_seq=3, is_in_motion=True)
        time.sleep(0.18)
        tel_p3 = eng.telemetry()
        assert tel_p3["mid_motion_fresh_spawned"] == 2
    finally:
        eng.close()
