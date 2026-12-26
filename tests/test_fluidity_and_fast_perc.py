"""regression tests:
1. Fail-closed AST planned-release handoff (`CAG_ALLOW_PLANNED_RELEASE_HANDOFF=1`, default 0)
2. Preserve CAG across pure trailing `look` on motion cells (`CAG_PRESERVE_TRAILING_LOOK=1`, default 0)
3. Deep-streak fast perception (`RTC_FAST_PERC_ALLOW_DEEP_STREAK=1`, default 0)
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional

import pytest

from hexashell.runtime.llm import Reply
from robodive_v3.cag_pool import (
    CAGConfig,
    CAGCandidate,
    CAGTimelineLogger,
    CandidatePool,
    LiveObsSnapshot,
    _derive_expected_holding,
    _extract_planned_release_arms_from_ast,
)
from robodive_v3.contingency import extract_structured_actions
from robodive_v3.gateway import AgenticRtcGateway


def _make_release_cand(
    req_id: str,
    *,
    branch_type: str = "live_fresh_fast",
    turn_seq: int = 4,
    hard_epoch: int = 1,
    holding_at_spawn: bool = True,
    arms_holding_at_spawn: Optional[Dict[str, bool]] = None,
    expected_holding: Optional[bool] = False,
    expected_arms_holding: Optional[Dict[str, bool]] = None,
) -> CAGCandidate:
    now = time.monotonic()
    code = "robot.goto('left', (-0.35, 0.15, 0.92), pitch=90, yaw=0, grip='open')"
    rep = Reply(
        text="",
        calls=[
            {
                "id": f"call_{req_id}",
                "type": "function",
                "function": {"name": "python", "arguments": json.dumps({"code": code})},
            }
        ],
        finish_reason="tool_calls",
        usage={"prompt": 100, "completion": 20},
        seconds=0.3,
    )
    return CAGCandidate(
        req_id=req_id,
        slot_id=0,
        model="dummy",
        endpoint="http://127.0.0.1:18700/v1/chat/completions",
        branch_type=branch_type,
        scenario_label=branch_type,
        obs_epoch=10,
        hard_epoch=hard_epoch,
        motion_seq=5,
        turn_seq=turn_seq,
        spawn_ts=now - 0.5,
        first_tok_ts=now - 0.3,
        done_ts=now - 0.1,
        obs_ts=now - 0.2,
        rgb_ts=now - 0.2,
        expected_tcp=(-0.25, -0.10, 0.90),
        tcp_at_spawn=(-0.20, -0.10, 0.90),
        arms_tcp_at_spawn={"left": (-0.20, -0.10, 0.90), "right": (0.20, -0.10, 0.90)},
        active_target_tcp=(-0.20, -0.10, 0.90),
        active_arms_target_tcp={"left": (-0.20, -0.10, 0.90)},
        holding_at_spawn=holding_at_spawn,
        arms_holding_at_spawn=(
            dict(arms_holding_at_spawn)
            if arms_holding_at_spawn is not None
            else {"left": True, "right": False}
        ),
        expected_holding=expected_holding,
        expected_arms_holding=(
            dict(expected_arms_holding) if expected_arms_holding is not None else {"left": False, "right": False}
        ),
        trigger="object placed cleanly",
        code=code,
        reply=rep,
        kind="action",
        actions=list(extract_structured_actions(code)),
        ik_verified=True,
        effort_tier="low",
    )


def _make_snap(
    *,
    active_code: str,
    holding: bool,
    arms_holding: Dict[str, bool],
    turn_seq: int = 4,
    hard_epoch: int = 1,
) -> LiveObsSnapshot:
    now = time.monotonic()
    return LiveObsSnapshot(
        obs_epoch=12,
        hard_epoch=hard_epoch,
        motion_seq=5,
        turn_seq=turn_seq,
        is_in_motion=False,
        obs_ts=now,
        rgb_ts=now,
        tcp_xyz=(-0.20, -0.10, 0.90),
        arms_tcp={"left": (-0.20, -0.10, 0.90), "right": (0.20, -0.10, 0.90)},
        holding=holding,
        arms_holding=dict(arms_holding),
        active_code=active_code,
        active_actions=tuple(extract_structured_actions(active_code)),
    )


def test_w85_ast_planned_release_fail_closed_cases() -> None:
    """AST analyzer MUST authorize explicit unconditional `gripper(arm, 'open')` and fail closed on every hazard."""
    # Valid planned release + retract
    valid_left = (
        "robot.gripper('left', 'open')\n"
        "robot.goto('left', (-0.13, -0.06, 0.90), pitch=90, yaw=0, grip='open')\n"
        "robot.look('head')\n"
    )
    assert _extract_planned_release_arms_from_ast(valid_left) == frozenset({"left"})

    # Valid keyword form, both arms, and bound local assignment
    assert _extract_planned_release_arms_from_ast("robot.gripper('open', arm='right')") == frozenset({"right"})
    assert _extract_planned_release_arms_from_ast("robot.gripper('both', 'open')") == frozenset({"left", "right"})
    assert _extract_planned_release_arms_from_ast(
        "p = (-0.1, 0.2, 0.9)\nq = p\nprint(q)\nrobot.gripper('left', 'open')"
    ) == frozenset({"left"})

    # Fail-closed hazard matrix
    hazards = [
        # open then close on same arm
        "robot.gripper('left', 'open')\nrobot.gripper('left', 'close')",
        # open then goto(..., grip='close')
        "robot.gripper('left', 'open')\nrobot.goto('left', (-0.1, -0.1, 0.8), grip='close')",
        # close then open
        "robot.gripper('left', 'close')\nrobot.gripper('left', 'open')",
        # approach goto(grip='open') without explicit gripper('open')
        "robot.goto('left', (-0.1, -0.1, 0.8), grip='open')",
        # dynamic / unknown arm or cmd expression
        "robot.gripper(arm_var, 'open')",
        "robot.gripper('left', cmd_var)",
        "robot.gripper('center', 'open')",
        "robot.gripper('open')",
        "robot.gripper(*args)",
        # conditional / loop / try / bool-op release
        "if cond:\n    robot.gripper('left', 'open')",
        "for a in ('left',):\n    robot.gripper('left', 'open')",
        "cond and robot.gripper('left', 'open')",
        # opaque both wrapper or meta-eval
        "robot.gripper('left', 'open')\nrobot.both(left=('gripper', 'close'))",
        "getattr(robot, 'gripper')('left', 'open')",
        # mixed release + grasp on opposite arm
        "robot.gripper('left', 'open')\nrobot.gripper('right', 'close')",
        # safety guard strict positive-grammar hazards:
        "g = gripper\nrobot.gripper('left', 'open')\ng('left', 'close')",
        "r = robot\nrobot.gripper('left', 'open')\nr.gripper('left', 'close')",
        "robot.gripper('left', 'open')\n[gripper][0]('left', 'close')",
        "fake.gripper('left', 'open')",
        "False == True == robot.gripper('left', 'open')",
        "robot.gripper('left', 'open')\nassert False",
        "robot.gripper('left', 'open')\nif True:\n    raise RuntimeError()",
        "(x := robot.gripper('left', 'open'))",
        "robot.gripper(arm='left', cmd='open', action='close')",
        "robot.goto('left', (-0.1, -0.1, 0.8), grip='open', open=False)",
        "(" * 40 + "'left'" + ")" * 40,
        "robot.gripper('left', 'open')\n" + ("# pad\n" * 6000),
        # safety guard strict case/compile/goto/byte-limit hazards:
        "robot.Gripper('left', 'open')",
        "ROBOT.gripper('left', 'open')",
        "Gripper('left', 'open')",
        "x = 1 / 0\nrobot.gripper('left', 'open')",
        "x = 1 + 'bad'\nrobot.gripper('left', 'open')",
        "__debug__ = False\nrobot.gripper('left', 'open')",
        "__foo__ = 1\nrobot.gripper('left', 'open')",
        "robot.gripper('left', 'open')\nrobot.goto('left', (-0.1, -0.1, 0.9), bogus_kw=1)",
        "robot.gripper('left', 'open')\nrobot.goto(arm_var, (-0.1, -0.1, 0.9), arm='left')",
        "robot.gripper('left', 'open')\n" + ("# 你好" * 5000),
        # safety guard hazards (unhashable sets/dicts, print kwargs, 1-arg goto + xyz):
        "s = {[]}\nrobot.gripper('left', 'open')",
        "d = {[]: 1}\nrobot.gripper('left', 'open')",
        "print('hi', end=1)\nrobot.gripper('left', 'open')",
        "robot.gripper('left', 'open')\nrobot.goto([0.1, 0.2, 0.9], arm='left', xyz=[0.3, 0.4, 0.9])",
        "robot.gripper('left', 'open')\nrobot.goto('invalid_arm', xyz=[0.1, 0.2, 0.9])",
        # safety guard hazards (unbound names raising NameError before release):
        "x = undefined_var\nrobot.gripper('left', 'open')",
        "x = x\nrobot.gripper('left', 'open')",
        "print(undefined_var)\nrobot.gripper('left', 'open')",
        # syntax error / empty
        "robot.gripper('left', 'open'",
        "",
    ]
    for code in hazards:
        assert _extract_planned_release_arms_from_ast(code) is None, f"Should fail closed on: {code!r}"


def test_w85_planned_release_handoff_default_off_and_opt_in_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lever 1: Default OFF is bit-identical to CAG; opt-in ON authorizes ONLY explicitly
    opened arms on `contingency_nominal`/`live_fresh_fast` while rejecting every unexpected drop."""
    monkeypatch.delenv("CAG_ALLOW_PLANNED_RELEASE_HANDOFF", raising=False)
    rel_code = (
        "robot.gripper('left', 'open')\n"
        "robot.goto('left', (-0.20, -0.10, 0.90), pitch=90, yaw=0, grip='open')\n"
    )
    rel_acts = extract_structured_actions(rel_code)
    spawn_arms = {"left": True, "right": False}

    # 1) Default OFF -> bit-identical to CAG (returns (None, None) & evicts holding_flipped)
    assert CAGConfig.from_env().allow_planned_release_handoff is False
    assert _derive_expected_holding(
        rel_acts, spawn_arms, holding_at_spawn=True, branch_type="live_fresh_fast"
    ) == (None, None)

    ik_ok = lambda target_xyz, angles_deg=None, arm=None: {"ok": True}
    pool_off = CandidatePool(CAGConfig(enabled=True, allow_planned_release_handoff=False), CAGTimelineLogger())
    cand_off = _make_release_cand("r_off", branch_type="live_fresh_fast")
    assert pool_off.admit(cand_off)[0] is True
    snap_after_rel = _make_snap(active_code=rel_code, holding=False, arms_holding={"left": False, "right": False})
    surv_off, _ = pool_off.select_eligible(snap_after_rel, ik_check_fn=ik_ok, active_code=rel_code, active_actions=rel_acts)
    assert surv_off == []

    # 2) Opt-in ON -> authorizes planned release on left arm (contingency_nominal & live_fresh_fast)
    monkeypatch.setenv("CAG_ALLOW_PLANNED_RELEASE_HANDOFF", "1")
    cfg_on = CAGConfig.from_env()
    assert cfg_on.allow_planned_release_handoff is True
    for bt in ("live_fresh_fast", "contingency_nominal"):
        exp_h, exp_arms = _derive_expected_holding(
            rel_acts, spawn_arms, holding_at_spawn=True, branch_type=bt, active_code=rel_code
        )
        assert exp_h is False and exp_arms == {"left": False, "right": False}

        pool = CandidatePool(cfg_on, CAGTimelineLogger())
        cand = _make_release_cand(f"r_{bt}", branch_type=bt, expected_holding=exp_h, expected_arms_holding=exp_arms)
        assert pool.admit(cand)[0] is True
        assert pool.count_healthy_ready(snap_after_rel)["ready_total"] == 1
        surv, _ = pool.select_eligible(snap_after_rel, ik_check_fn=ik_ok, active_code=rel_code, active_actions=rel_acts)
        assert len(surv) == 1 and surv[0].req_id == f"r_{bt}"
        popped = pool.consume(
            f"r_{bt}",
            expected_hard_epoch=1,
            expected_obs_epoch=12,
            current_turn_seq=4,
            current_motion_seq=5,
            live_in_motion=False,
            live_tcp=(-0.20, -0.10, 0.90),
            live_arms_tcp={"left": (-0.20, -0.10, 0.90), "right": (0.20, -0.10, 0.90)},
            check_holding=True,
            live_holding=False,
            live_arms_holding={"left": False, "right": False},
            active_code=rel_code,
        )
        assert popped is not None and popped.req_id == f"r_{bt}"

    # 3) Non-eligible branches (grasp_fail, deep_subgoal_next, misalign) MUST remain strictly rejected!
    for bad_bt in ("contingency_grasp_fail", "deep_subgoal_next", "contingency_misalign"):
        assert _derive_expected_holding(
            rel_acts, spawn_arms, holding_at_spawn=True, branch_type=bad_bt, active_code=rel_code
        ) == (None, None)

    # 4) Both arms holding, left releases, right stays holding -> PASSES when right stays True, EVICTS if right drops!
    both_spawn = {"left": True, "right": True}
    exp_h_both, exp_arms_both = _derive_expected_holding(
        rel_acts, both_spawn, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=rel_code
    )
    assert exp_h_both is True and exp_arms_both == {"left": False, "right": True}
    pool_b = CandidatePool(cfg_on, CAGTimelineLogger())
    c_both = _make_release_cand(
        "r_both",
        branch_type="live_fresh_fast",
        arms_holding_at_spawn=both_spawn,
        expected_holding=True,
        expected_arms_holding={"left": False, "right": True},
    )
    assert pool_b.admit(c_both)[0] is True
    # Right stays holding -> PASS
    snap_right_ok = _make_snap(active_code=rel_code, holding=True, arms_holding={"left": False, "right": True})
    assert len(pool_b.select_eligible(snap_right_ok, ik_check_fn=ik_ok, active_code=rel_code, active_actions=rel_acts)[0]) == 1
    # Right unexpectedly dropped -> STRICT EVICT!
    snap_right_drop = _make_snap(active_code=rel_code, holding=False, arms_holding={"left": False, "right": False})
    assert pool_b.select_eligible(snap_right_drop, ik_check_fn=ik_ok, active_code=rel_code, active_actions=rel_acts)[0] == []

    # 5) Wrong arm opened (`right` opened while `left` dropped) -> STRICT EVICT!
    wrong_arm_code = "robot.gripper('right', 'open')"
    pool_w = CandidatePool(cfg_on, CAGTimelineLogger())
    assert pool_w.admit(_make_release_cand("r_wrong", branch_type="live_fresh_fast"))[0] is True
    snap_wrong = _make_snap(active_code=wrong_arm_code, holding=False, arms_holding={"left": False, "right": False})
    assert pool_w.select_eligible(snap_wrong, ik_check_fn=ik_ok, active_code=wrong_arm_code)[0] == []

    # 6) Release failed (left arm STILL holding=True after gripper('left', 'open')) -> STRICT EVICT!
    pool_f = CandidatePool(cfg_on, CAGTimelineLogger())
    assert pool_f.admit(_make_release_cand("r_fail_rel", branch_type="live_fresh_fast"))[0] is True
    snap_still_held = _make_snap(active_code=rel_code, holding=True, arms_holding={"left": True, "right": False})
    assert pool_f.select_eligible(snap_still_held, ik_check_fn=ik_ok, active_code=rel_code)[0] == []

    # 7) Cross-turn candidate MUST NOT borrow next turn's planned-release authorization!
    pool_xt = CandidatePool(cfg_on, CAGTimelineLogger())
    assert pool_xt.admit(_make_release_cand("r_stale_turn", branch_type="live_fresh_fast", turn_seq=3))[0] is True
    assert pool_xt.select_eligible(snap_after_rel, ik_check_fn=ik_ok, active_code=rel_code)[0] == []

    # 8) safety guard: consume MUST reject missing expected_hard_epoch or current_turn_seq on planned release!
    pool_p03 = CandidatePool(cfg_on, CAGTimelineLogger())
    assert pool_p03.admit(_make_release_cand("r_p03_a", branch_type="live_fresh_fast"))[0] is True
    assert pool_p03.consume(
        "r_p03_a",
        expected_hard_epoch=None,
        current_turn_seq=4,
        check_holding=True,
        live_holding=False,
        live_arms_holding={"left": False, "right": False},
        active_code=rel_code,
    ) is None
    assert pool_p03.admit(_make_release_cand("r_p03_b", branch_type="live_fresh_fast"))[0] is True
    assert pool_p03.consume(
        "r_p03_b",
        expected_hard_epoch=1,
        current_turn_seq=None,
        check_holding=True,
        live_holding=False,
        live_arms_holding={"left": False, "right": False},
        active_code=rel_code,
    ) is None

    # 9) safety guard: Incomplete dual-arm telemetry MUST strictly fail closed in _holding_flipped!
    bad_cand_missing_right = _make_release_cand(
        "r_p04",
        branch_type="live_fresh_fast",
        arms_holding_at_spawn={"left": True},
        expected_holding=False,
        expected_arms_holding={"left": False},
    )
    assert CandidatePool._holding_flipped(
        bad_cand_missing_right,
        False,
        {"left": False, "right": False},
        planned_release_arms=frozenset({"left"}),
    ) is True

    # 10) safety guard: _derive_expected_holding MUST reject missing active_code when opt-in planned release is ON!
    assert _derive_expected_holding(
        rel_acts, spawn_arms, holding_at_spawn=True, branch_type="live_fresh_fast", active_code=None
    ) == (None, None)

    # 11) safety guard: Non-str subclass / invalid active_code MUST fail closed without falling back to snapshot!
    class _StrSub(str):
        pass

    pool_p14 = CandidatePool(cfg_on, CAGTimelineLogger())
    assert pool_p14.admit(_make_release_cand("r_p14", branch_type="live_fresh_fast"))[0] is True
    assert pool_p14.select_eligible(
        snap_after_rel, ik_check_fn=ik_ok, active_code=_StrSub(rel_code)
    )[0] == []
    assert pool_p14.admit(_make_release_cand("r_p14_c", branch_type="live_fresh_fast"))[0] is True
    assert pool_p14.consume(
        "r_p14_c",
        expected_hard_epoch=1,
        current_turn_seq=4,
        check_holding=True,
        live_holding=False,
        live_arms_holding={"left": False, "right": False},
        active_code=_StrSub(rel_code),
    ) is None


def test_w85_preserve_trailing_look_flag_and_fail_closed_guards() -> None:
    """Lever 2: `CAG_PRESERVE_TRAILING_LOOK=1` preserves CAG ONLY on motion cells with pure
    trailing `[picture attached: ... (crop|grid|marks)]`, failing closed on errors, 3D coords, and pure perc."""
    motion_plus_crop = [
        {"role": "assistant", "content": ""},
        {
            "role": "tool",
            "content": (
                "Grip left: open 1.00 (gap ~8.9 cm)  4 steps  [747 steps left]\n"
                "Move left: at (-0.200, -0.130, 0.939) pitch 90 yaw 0 roll 0  ±1 mm 0°  8 steps (line)\n"
                "[picture attached: head (crop)]\n"
            ),
        },
    ]
    # Default OFF -> returns "perception" (bit-identical to CAG)
    assert AgenticRtcGateway._classify_trailing_tool_status(
        motion_plus_crop, allow_partial_move=True, preserve_trailing_look=False
    ) == "perception"
    # Opt-in ON -> returns "" (preserves CAG!)
    assert AgenticRtcGateway._classify_trailing_tool_status(
        motion_plus_crop, allow_partial_move=True, preserve_trailing_look=True
    ) == ""

    # Pure perception look(crop) with NO motion line -> STILL "perception"!
    pure_look_crop = [
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "[picture attached: head (crop)]\n"},
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        pure_look_crop, allow_partial_move=True, preserve_trailing_look=True
    ) == "perception"

    # Motion + look(crop) + measure/find 3D coords -> STILL "perception"!
    motion_plus_measure = [
        {"role": "assistant", "content": ""},
        {
            "role": "tool",
            "content": (
                "Move left: at (-0.200, -0.130, 0.939)\n"
                "Spot (red block): center=(-0.10, 0.05, 0.78)\n"
                "[picture attached: head (crop)]\n"
            ),
        },
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        motion_plus_measure, allow_partial_move=True, preserve_trailing_look=True
    ) == "perception"

    # Motion + look(crop) + error -> STILL "error"!
    motion_plus_err = [
        {"role": "assistant", "content": ""},
        {
            "role": "tool",
            "content": (
                "Move left: at (-0.200, -0.130, 0.939)\n"
                "[picture attached: head (crop)]\n"
                "RuntimeError: collision\n"
            ),
        },
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        motion_plus_err, allow_partial_move=True, preserve_trailing_look=True
    ) == "error"

    # Motion + non-picture stdout containing "(crop)" or extra text inside bracket -> STILL "perception"!
    motion_plus_custom_crop = [
        {"role": "assistant", "content": ""},
        {
            "role": "tool",
            "content": (
                "Move left: at (-0.200, -0.130, 0.939)\n"
                "[picture attached: head (crop) extra_coord=0.42]\n"
            ),
        },
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        motion_plus_custom_crop, allow_partial_move=True, preserve_trailing_look=True
    ) == "perception"

    # safety guard: Motion + custom numeric stdout + trailing [picture attached: head (crop)] -> MUST reject ("perception")!
    motion_plus_numeric_stdout = [
        {"role": "assistant", "content": ""},
        {
            "role": "tool",
            "content": (
                "Move left: at (-0.200, -0.130, 0.939)\n"
                "(0.123, -0.456, 0.789)\n"
                "[picture attached: head (crop)]\n"
            ),
        },
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        motion_plus_numeric_stdout, allow_partial_move=True, preserve_trailing_look=True
    ) == "perception"

    # safety guard: Blocked move + trailing [picture attached: wrist (grid)] with allow_partial_move=True -> MUST reject!
    blocked_plus_grid = [
        {"role": "assistant", "content": ""},
        {
            "role": "tool",
            "content": (
                "Move left: BLOCKED at (-0.200, -0.130, 0.939)\n"
                "[picture attached: wrist (grid)]\n"
            ),
        },
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        blocked_plus_grid, allow_partial_move=True, preserve_trailing_look=True
    ) == "perception"

    # safety guard: Plain [picture attached: agentview, wrist, side by side] WITHOUT preceding motion -> MUST reject!
    plain_pic_no_motion = [
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "[picture attached: agentview, wrist, side by side]\n"},
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        plain_pic_no_motion, allow_partial_move=True, preserve_trailing_look=True
    ) == "perception"

    # safety guard: Motion BEFORE plain [picture attached: agentview, wrist, side by side] -> PASSES ("")!
    motion_then_plain_pic = [
        {"role": "assistant", "content": ""},
        {
            "role": "tool",
            "content": (
                "Move left: at (-0.200, -0.130, 0.939) pitch 90 yaw 0 roll 0  ±1 mm 0°  8 steps (line)\n"
                "[picture attached: agentview, wrist, side by side]\n"
            ),
        },
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        motion_then_plain_pic, allow_partial_move=True, preserve_trailing_look=True
    ) == ""

    # safety guard: Malformed motion headers, JSON failure, embedded pic tag & motion-after-pic MUST reject!
    r3_rejects = [
        "Move: 42\n[picture attached: head (crop)]\n",
        "Move:\n[picture attached: head]\n",
        "Move: FAILED\n[picture attached: head]\n",
        'Move: {"ok": false}\n[picture attached: head]\n',
        "Move left: at (-0.2, -0.1, 0.9) [picture attached: head]\n",
        "Move left: at (-0.2, -0.1, 0.9)\n[picture attached: head]\nMove left: at (-0.2, -0.1, 0.9)\n",
        "Move left: at (-0.2, -0.1, 0.9)\n[picture attached : wrist]\n",
        "Move left: at (-0.2, -0.1, 0.9)\n[picture_attached: wrist]\n",
        "Move left: at (-0.2, -0.1, 0.9)\n[pictureattached: wrist]\n",
    ]
    for bad_out in r3_rejects:
        msgs_bad = [{"role": "assistant", "content": ""}, {"role": "tool", "content": bad_out}]
        assert AgenticRtcGateway._classify_trailing_tool_status(
            msgs_bad, allow_partial_move=True, preserve_trailing_look=True
        ) == "perception", f"Should reject malformed trailing look output: {bad_out!r}"

    # safety guard: Valid `Move: at (1, 2, 3), blocked=False` + trailing picture MUST pass!
    msgs_blocked_false = [
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "Move left: at (-0.2, -0.1, 0.9), blocked=False\n[picture attached: head (crop)]\n"},
    ]
    assert AgenticRtcGateway._classify_trailing_tool_status(
        msgs_blocked_false, allow_partial_move=True, preserve_trailing_look=True
    ) == ""


def test_w85_fast_perc_allow_deep_streak_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lever 3: `RTC_FAST_PERC_ALLOW_DEEP_STREAK=1` keeps fast_perc active on consec>=3
    read-only perception turns (returns immediately when perc_wait=0), while default 0 stays CAG-identical."""
    monkeypatch.delenv("RTC_FAST_PERC_ALLOW_DEEP_STREAK", raising=False)
    monkeypatch.setenv("RTC_V38_FAST_PERC", "1")
    monkeypatch.setenv("RTC_V38_FAST_PERC_ORDER", "1")
    monkeypatch.setenv("RTC_V38_FAST_PERC_WAIT_S", "0.0")
    monkeypatch.setenv("RTC_V33_PERC_WAIT_S", "0.0")
    monkeypatch.setenv("RTC_V33_PERC_ORDER", "2")
    monkeypatch.setenv("RTC_V3_PERC_FAST_ORDER", "1")

    gw_off = AgenticRtcGateway(
        base_url="http://127.0.0.1:18700/v1",
        api_key="EMPTY",
        model="dummy",
        k=2,
        action_m=2,
        perception_order=2,
        perception_wait_s=0.0,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
    )
    gw_on = AgenticRtcGateway(
        base_url="http://127.0.0.1:18700/v1",
        api_key="EMPTY",
        model="dummy",
        k=2,
        action_m=2,
        perception_order=2,
        perception_wait_s=0.0,
        smart_k1_enabled=False,
        turn1_deep_anchor=False,
        fast_perc_allow_deep_streak=True,
    )
    assert gw_off._fast_perc_allow_deep_streak is False
    assert gw_on._fast_perc_allow_deep_streak is True

    # Simulate deep perception streak (consec=3) with 1 fast perception racer + 1 slow racer
    for gw in (gw_off, gw_on):
        gw._native_rtc_turns = 5
        gw._consec_perception_turns = 3
        gw._perception_wait_s = 0.25

    async def _fake_stream_one(self_gw, client, idx, ep, payload, timeout_s, stop, history_env, **kwargs):
        from robodive_v3.gateway import _ClassifiedReply, classify_reply

        if idx == 1:
            await asyncio.sleep(0.20)
        else:
            await asyncio.sleep(0.01)
        rep = Reply(
            text="",
            calls=[
                {
                    "id": f"c_{idx}",
                    "type": "function",
                    "function": {"name": "python", "arguments": json.dumps({"code": "robot.look('head')"})},
                }
            ],
            finish_reason="tool_calls",
            usage={"prompt": 50, "completion": 10},
            seconds=0.01 if idx == 0 else 0.20,
        )
        cls_r = classify_reply(rep)
        return ("ok", _ClassifiedReply(
            racer_idx=idx,
            endpoint_url=ep,
            reply=rep,
            kind=cls_r.kind,
            code=cls_r.code,
            targets_xyz=list(cls_r.targets_xyz),
            angles_deg=cls_r.angles_deg,
            arm=cls_r.arm,
            arrived_at=time.monotonic(),
            event={"seconds": rep.seconds, "effort_tier": "low"},
        ), None)

    monkeypatch.setattr(AgenticRtcGateway, "_stream_one", _fake_stream_one)
    msgs = [{"role": "user", "content": "look at the table"}]
    tools = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

    t0 = time.monotonic()
    gw_off._run_on_persistent_loop(
        gw_off._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt_off = time.monotonic() - t0

    t1 = time.monotonic()
    gw_on._run_on_persistent_loop(
        gw_on._ask_parallel_async(msgs, tools, {"messages": msgs, "tools": tools}, time.monotonic() + 5.0, lambda: False, "auto")
    )
    dt_on = time.monotonic() - t1

    # Default OFF waits for slow 2nd perception racer (~0.20s); Opt-in ON returns immediately on 1st (~0.01s)!
    assert dt_off >= 0.16, f"Expected default OFF to wait for 2nd perc racer on consec=3, got {dt_off:.3f}s"
    assert dt_on < 0.10, f"Expected opt-in ON to fast-return on consec=3, got {dt_on:.3f}s"
