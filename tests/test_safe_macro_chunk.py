"""CAG (Route 2: Watchdog-Guarded Safe Macro-Chunk V2) offline unit tests:
1. Default-OFF backward parity (`RTC_SAFE_MACRO_CHUNK_V2=0`).
2. Deterministic bounded AST classifier `classify_safe_macro_chunk(code)` positive & fail-closed negative guards.
3. Static prefix-cache-friendly prompt injection (`local_vllm_parity_context` + `gateway.body` dedup) &
   BG CAG fast-slot `max_tokens >= 256` floor.
4. Live BoK S1 accuracy-preserving safe-macro tiebreak (`_select_action_safe_macro_tiebreak`).
5. CAG S1 accuracy-preserving safe-macro tiebreak & strictly post-commit telemetry (`cag_safe_macro_tiebreak_wins`).
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import fields as dataclass_fields
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from robodive_v3.cag_engine import (
    CAGCandidate,
    CAGConfig,
    CAGEngine,
    SlotSpec,
    _InFlightRecord,
    _build_bg_effort_mix_slots,
)
from robodive_v3.cag_pool import (
    MACRO_CHUNK_GUIDANCE,
    SAFE_MACRO_CHUNK_V2_GUIDANCE,
    Reply,
    classify_safe_macro_chunk,
    extract_structured_actions,
    safe_macro_first_action_compatible,
)
from robodive_v3.gateway import (
    AgenticRtcGateway,
    _select_action_safe_macro_tiebreak,
    _select_action_unbiased,
)
from robodive_v3.runner import local_vllm_parity_context


def test_w86b_default_off_parity_and_config_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default-OFF (`RTC_SAFE_MACRO_CHUNK_V2` unset) preserves 100% bf007c3 parity; invalid margin clamps cleanly."""
    monkeypatch.delenv("RTC_SAFE_MACRO_CHUNK_V2", raising=False)
    monkeypatch.delenv("RTC_SAFE_MACRO_CHUNK_TIEBREAK_MARGIN", raising=False)
    cfg_off = CAGConfig.from_env()
    assert cfg_off.safe_macro_chunk_v2 is False
    assert cfg_off.safe_macro_chunk_tiebreak_margin == 0.0

    # Even if margin explicitly passed with V2=False, post_init forces margin=0.0
    cfg_forced = CAGConfig(safe_macro_chunk_v2=False, safe_macro_chunk_tiebreak_margin=0.15)
    assert cfg_forced.safe_macro_chunk_tiebreak_margin == 0.0

    # V2=1 defaults tiebreak margin to 0.08; NaN/Inf/out-of-range clamp cleanly to [0.0, 0.25]
    monkeypatch.setenv("RTC_SAFE_MACRO_CHUNK_V2", "1")
    cfg_on = CAGConfig.from_env()
    assert cfg_on.safe_macro_chunk_v2 is True
    assert abs(cfg_on.safe_macro_chunk_tiebreak_margin - 0.08) < 1e-9

    monkeypatch.setenv("RTC_SAFE_MACRO_CHUNK_TIEBREAK_MARGIN", "nan")
    cfg_nan = CAGConfig.from_env()
    assert abs(cfg_nan.safe_macro_chunk_tiebreak_margin - 0.08) < 1e-9

    monkeypatch.setenv("RTC_SAFE_MACRO_CHUNK_TIEBREAK_MARGIN", "0.99")
    cfg_hi = CAGConfig.from_env()
    assert abs(cfg_hi.safe_macro_chunk_tiebreak_margin - 0.25) < 1e-9

    # safety guard: Huge int tiebreak_margin (10**400) does not raise OverflowError -> falls back cleanly to 0.08!
    cfg_huge = CAGConfig(safe_macro_chunk_v2=True, safe_macro_chunk_tiebreak_margin=10**400)
    assert abs(cfg_huge.safe_macro_chunk_tiebreak_margin - 0.08) < 1e-9

    # guard: New fields appended at VERY END of CAGConfig for strict positional constructor compat!
    cfg_field_names = [f.name for f in dataclass_fields(CAGConfig)]
    assert cfg_field_names[-2:] == ["safe_macro_chunk_v2", "safe_macro_chunk_tiebreak_margin"]

    # BG fast-slot max_tokens floor: 64 when OFF, >=256 when V2=True
    slots_off = _build_bg_effort_mix_slots(CAGConfig(bg_effort_low_max_tokens=128, safe_macro_chunk_v2=False))
    slots_on = _build_bg_effort_mix_slots(CAGConfig(bg_effort_low_max_tokens=128, safe_macro_chunk_v2=True))
    assert any(s.max_tokens == 128 for s in slots_off)
    assert all(s.max_tokens >= 256 for s in slots_on)


def test_w86b_classify_safe_macro_chunk_positive_and_fail_closed() -> None:
    """AST classifier strictly accepts safe guarded 2-4 prim blocks, tags clean 1-prim as (False, 1),
    and fails closed (False, 0) on >=5 prims, post-contact chaining, unguarded post-grasp, perception, or tricks."""
    # Positive: guarded 4-primitive grasp + lift (clean goto + gripper, no embedded grip= on goto)
    grasp_4 = (
        "robot.goto('left', (-0.28, -0.13, 0.90), pitch=90, yaw=0)\n"
        "robot.goto('left', (-0.28, -0.13, 0.78), pitch=90, yaw=0)\n"
        "g = robot.gripper('left', 'close'); print(g)\n"
        "if g.holding:\n"
        "    robot.goto('left', by=(0, 0, 0.10))\n"
    )
    assert classify_safe_macro_chunk(grasp_4) == (True, 4)

    # Positive: 3-primitive lift -> transit -> pre_place guarded with `if m.ok:`
    transit_3 = (
        "m = robot.goto('right', (0.30, -0.20, 1.00), pitch=60, yaw=0)\n"
        "if m.ok:\n"
        "    m = robot.goto('right', (0.05, -0.20, 1.00), pitch=60, yaw=0)\n"
        "    if m.ok:\n"
        "        robot.goto('right', (-0.12, -0.25, 0.96), pitch=60, yaw=0)\n"
        "robot.look('head')\n"
    )
    assert classify_safe_macro_chunk(transit_3) == (True, 3)

    # Positive: 3-primitive place + release (ending at gripper open, no motion after)
    place_3 = (
        "robot.goto('left', (-0.27, 0.04, 0.90), pitch=90, yaw=90)\n"
        "robot.goto('left', (-0.27, 0.04, 0.80), pitch=90, yaw=90)\n"
        "robot.gripper('left', 'open')\n"
    )
    assert classify_safe_macro_chunk(place_3) == (True, 3)

    # Positive: state-guarded retreat after gripper open
    state_guard = (
        "robot.goto('left', (-0.27, 0.04, 0.80), pitch=90, yaw=90)\n"
        "robot.gripper('left', 'open')\n"
        "if not robot.state().left.holding:\n"
        "    robot.goto('left', by=(0, 0, 0.10))\n"
    )
    assert classify_safe_macro_chunk(state_guard) == (True, 3)

    # Clean 1-primitive micro-move -> (False, 1) (eligible for tiebreak)
    assert classify_safe_macro_chunk("robot.goto('left', (0.1, 0.2, 0.9))") == (False, 1)
    # dry_run does not count as physical primitive
    assert classify_safe_macro_chunk(
        "print(robot.goto('left', (0.1, 0.2, 0.9), dry_run=True))\nrobot.goto('left', (0.1, 0.2, 0.9))"
    ) == (False, 1)

    # Single contact=True move -> (False, 0) so tiebreak NEVER overrides deliberate contact move
    assert classify_safe_macro_chunk("robot.goto('right', (0.1, -0.2, 0.8), contact=True)") == (False, 0)

    # Fail-closed rejections -> (False, 0):
    # 1. >=5 primitives
    five_m = "\n".join([f"robot.goto('left', (0.1, 0.2, {0.8 + 0.02 * i:.2f}))" for i in range(5)])
    assert classify_safe_macro_chunk(five_m) == (False, 0)
    # 2. Chaining past contact=True or dynamic contact=flag
    assert classify_safe_macro_chunk(
        "robot.goto('right', (0.1, -0.2, 0.8), contact=True)\nrobot.goto('right', (0.2, -0.2, 0.8))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('right', (0.1, -0.2, 0.8), contact=flag)\nrobot.goto('right', (0.2, -0.2, 0.8))"
    ) == (False, 0)
    # 3. Unguarded motion after gripper close/open
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\ng = robot.gripper('left', 'close')\nrobot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\nrobot.gripper('left', 'open')\nrobot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    # 4. guard fail-closed bypasses rejected!
    # Short-circuit `True or g.holding` & negated conjunction `not (False and g.holding)` & arbitrary Compare rejected!
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\ng = robot.gripper('left', 'close')\nif True or g.holding:\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\ng = robot.gripper('left', 'close')\nif not (False and g.holding):\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\ng = robot.gripper('left', 'close')\nif g.holding == False:\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\ng = robot.gripper('left', 'close')\nif not g.holding:\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    # guard: ast.NamedExpr walrus rejected!
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\ng = robot.gripper('left', 'close')\nif (g := prev_g).holding:\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    # guard: Terminal contact=True or dynamic contact in 2-move macro rejected!
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.9))\nrobot.goto('left', (0.1, 0.2, 0.8), contact=True)"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.9))\nrobot.goto('left', (0.1, 0.2, 0.8), contact=flag)"
    ) == (False, 0)
    # guard: Generic arm-state object truthiness & wrong-arm holding rejected; exact matching arm holding accepted!
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\nrobot.gripper('left', 'close')\nif robot.state().right:\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\nrobot.gripper('left', 'close')\nif robot.state().right.holding:\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\nrobot.gripper('left', 'close')\nif robot.state().left.holding:\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (True, 3)
    # guard: Motion inside BoolOp / IfExp / Compare rejected!
    assert classify_safe_macro_chunk("robot.home()\nTrue or robot.home()") == (False, 0)
    assert classify_safe_macro_chunk("robot.home()\nrobot.home() if cond else None") == (False, 0)
    # safety guard: Dict key/value alternating evaluation order catches unguarded motion after gripper!
    assert classify_safe_macro_chunk("x = {0: robot.gripper('close'), (robot.home(), 1)[1]: 0}") == (False, 0)
    # safety guard: Bare motion names as callbacks / pure builtin kwargs rejected!
    assert classify_safe_macro_chunk("robot.home()\nmin(['close'], key=gripper)") == (False, 0)
    assert classify_safe_macro_chunk("robot.home()\nf = goto") == (False, 0)
    # safety guard + safety guard: Statically constant conditionals & constant subexpressions inside `and` guards rejected!
    assert classify_safe_macro_chunk("robot.home()\nif False:\n    robot.home()") == (False, 0)
    assert classify_safe_macro_chunk("robot.home()\nif 1 - 1:\n    robot.home()") == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\ng = robot.gripper('left', 'close')\nif g.holding and (1 == 2):\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    # safety guard: Short-circuit prefix preserved on conjunction `else:` split (`if not g.holding and not g.ok: pass else: robot.goto(...)` rejected)!
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'close')\nif not g.holding and not g.ok:\n    pass\nelse:\n    robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    # safety guard: Literal-rooted & local non-result/unknown attribute accesses (`(1).missing`, `x=1; x.missing`, `m.missing`) rejected!
    assert classify_safe_macro_chunk("c = (1).missing\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x = 1\nc = x.missing\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("m = robot.goto('left', (0.1, 0.2, 0.9))\nc = m.missing\nrobot.home('left')") == (False, 0)
    # safety guard + guard: Local attr subscript/unpack rejected (`x=1; x.real[0]`, `a,b=x.real`), external REPL attr allowed (`res.xyz[0]`, `x,y,z=res.xyz`), `ast.Compare` forbidden (`1 in 2`, `None < 1`)!
    assert classify_safe_macro_chunk("x = 1\nc = x.real[0]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x = 1\na, b = x.real\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("c = 1 in 2\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("c = None < 1\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x, y, z = res.xyz\nv = res.xyz[0]\nrobot.home('left')\nrobot.home('right')") == (True, 2)
    # safety guard + guard + guard: Locally assigned unknown-seq unpack/subscript, chained multi-target assign, & `ast.IfExp` rejected!
    assert classify_safe_macro_chunk("pair = (1, 2)\nx, y = pair\nc = x[0]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x, y = x = ('abc', 'b')\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x = [1] if True else [2]\nc = x[1]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    # safety guard + guard: Path-local `seq_lens` subscript bounds & destructuring unpack validation!
    assert classify_safe_macro_chunk("coords = (0.1,)\nz = coords[2]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("s = ''\nc = s[0]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("flag = True\nc = flag[0]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("n = len('abc')\nc = n[0]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x, y = (1, 2, 3)\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x, y = 123\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x, (y, z) = (1, (2, 3))\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x, y, z = (0.1, 0.2, 0.9)\nrobot.goto('left', (x, y, z + 0.05))\nrobot.home('left')") == (True, 2)
    assert classify_safe_macro_chunk("x, y, z = pos\nrobot.goto('left', (0.1, 0.2, 0.9))\nrobot.home('left')") == (True, 2)
    # safety guard + guard: `not g.ok and g.holding` / `not g.ok and not g.holding` rejected; `(1, 2)[2]` & `x = 1; x[0]` rejected; valid `(0.1, 0.2, 0.9)[2]` accepted!
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'close')\nif not g.ok and g.holding:\n    robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'open')\nif not g.ok and not g.holding:\n    robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    assert classify_safe_macro_chunk("z = (1, 2)[2]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x = 1\nz = x[0]\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = (0.1, 0.2, 0.9)[2]\nrobot.home('left')\nrobot.home('right')") == (True, 2)
    # safety guard + guard + guard: `if g.ok and g.open:` on `close` rejected; `~1.0` / `-'invalid'` rejected; `yaw=1e309` / `yaw=100000000` / `1j` rejected!
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'close')\nif g.ok and g.open:\n    robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    assert classify_safe_macro_chunk("z = ~1.0\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = -'invalid'\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("robot.goto('left', (0.1, 0.2, 0.9), yaw=1e309)\nrobot.home('left')") == (False, 0)
    assert classify_safe_macro_chunk("robot.goto('left', (0.1, 0.2, 0.9), yaw=100000000)\nrobot.home('left')") == (False, 0)
    assert classify_safe_macro_chunk("z = 1j\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    # safety guard + guard + guard: `len` excluded from numeric exprs; path-local `const_nums` rejects `x=10000; x*10000` & `x=-1; math.sqrt(x)`; native int/float preserved!
    assert classify_safe_macro_chunk("z = len('abc') * 10000 * 10000\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = math.sqrt(-len('a'))\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x = 10000\nz = x * 10000\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x = -1\nz = math.sqrt(x)\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = math.atan2(-0, -1)\nrobot.goto('left', (0.1, 0.2, 0.9))\nrobot.home('left')") == (True, 2)
    # safety guard + guard: Compound constant overflow `(1000*1000)*1000`, chained `1/1e-6/1e-6`, deep BinOp, and `math.sqrt(-1)` rejected!
    assert classify_safe_macro_chunk("z = (1000 * 1000) * 1000\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = 1 / 1e-6 / 1e-6\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = math.sqrt(-1)\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = math.sqrt(1 - 2)\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("x = 0.1\nz = ((((x + 0.1) + 0.1) + 0.1) + 0.1) + 0.1\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = math.sqrt(0.25) + 0.1\nrobot.goto('left', (0.1, 0.2, z))\nrobot.home('left')") == (True, 2)
    # safety guard: Division by zero, tiny-divisor overflow (`1 / 1e-320`), `1 / (1 - 1)`, and `10000 * 10000` rejected; valid `0.2 / 2.0` accepted!
    assert classify_safe_macro_chunk("z = 1 / 0\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = 1 / 1e-320\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = 1 / (1 - 1)\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = 10000 * 10000\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = 0.2 / 2.0\nrobot.goto('left', (0.1, 0.2, z))\nrobot.home('left')") == (True, 2)
    # safety guard + guard:
    # Reassigning `g` to the authorized next motion passes (`if g.holding: g = robot.goto(...)`)!
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'close')\nif g.holding:\n    g = robot.goto('left', by=(0, 0, 0.10))"
    ) == (True, 2)
    # Rebinding unresolved pending grip var `g = 0` after negative evidence rejected!
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'close')\nif not g.holding:\n    g = 0\n    if robot.state().left.holding:\n        robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    # Dynamic arm with negative arm state evidence (`not robot.state.left.holding`) rejected even with `g.ok`!
    assert classify_safe_macro_chunk(
        "arm = 'left'\ng = robot.gripper(arm, 'close')\nif g.ok:\n    if not robot.state().left.holding:\n        robot.goto(arm, by=(0, 0, 0.10))"
    ) == (False, 0)
    # safety guard + guard + guard:
    # Nested `if g.ok: if not g.holding:` rejected (provenance preserved until next motion)!
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'close')\nif g.ok:\n    if not g.holding:\n        robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    # Continuation after dynamic/unknown gripper command rejected!
    assert classify_safe_macro_chunk(
        "cmd = 'close'\ng = robot.gripper('left', cmd)\nif g.ok:\n    robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    # Exact `math.*` arities enforced (`math.sqrt(4, 2)` / `math.atan2(1)` rejected; `math.sqrt(4)` / `math.atan2(1, 2)` accepted)!
    assert classify_safe_macro_chunk("z = math.sqrt(4, 2)\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = math.atan2(1)\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = math.sqrt(0.25)\na = math.atan2(0.1, 0.2)\nrobot.goto('left', (0.1, 0.2, z))\nrobot.home('left')") == (True, 2)
    # safety guard + guard + guard:
    # `round` precision DoS rejected; normal `round(x, 3)` accepted!
    assert classify_safe_macro_chunk("robot.home('left')\nx = round(1.5, 100000000)\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("z = round(0.78123, 3)\nrobot.goto('left', (0.1, 0.2, z))\nrobot.goto('left', (0.1, 0.2, 0.78))") == (True, 2)
    # Shadowing builtins & non-numeric arg to `abs("a")` rejected!
    assert classify_safe_macro_chunk("robot.home('left')\nx = abs('a') * 1000\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("abs = 1\nrobot.home('left')\nrobot.home('right')") == (False, 0)
    # Explicit negative holding takes precedence over generic `g.ok` on BOTH `close` and `open`!
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'close')\nif g.ok and not g.holding:\n    robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'open')\nif g.ok and g.holding:\n    robot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    # safety guard + guard + guard + guard:
    # Nested container reference-wrapping DoS rejected!
    assert classify_safe_macro_chunk("robot.home('left')\na = [0]\na = [a, a]\nprint(a)\nrobot.home('right')") == (False, 0)
    # Exponential integer self-multiplication DoS (`x = x * x`) rejected!
    assert classify_safe_macro_chunk("robot.home('left')\nx = 1000\nx = x * x\nrobot.home('right')") == (False, 0)
    # Dynamic `arm` with static `'close'` cmd + `if g.holding:` accepted (matches SAFE_MACRO_CHUNK_V2_GUIDANCE)!
    assert classify_safe_macro_chunk(
        "arm = 'left'\ng = robot.gripper(arm, 'close')\nif g.holding:\n    robot.goto(arm, by=(0, 0, 0.10))"
    ) == (True, 2)
    # Dynamic `arm` MUST NOT allow `robot.state.holding` to discharge grip guard!
    assert classify_safe_macro_chunk(
        "arm = 'left'\nrobot.gripper(arm, 'close')\nif robot.state().holding:\n    robot.goto(arm, by=(0, 0, 0.10))"
    ) == (False, 0)
    # Symmetric `else:` discharge (`if not g.holding: pass else: robot.goto(...)`) accepted!
    assert classify_safe_macro_chunk(
        "g = robot.gripper('left', 'close')\nif not g.holding:\n    pass\nelse:\n    robot.goto('left', by=(0, 0, 0.10))"
    ) == (True, 2)
    # safety guard + guard: f-string DoS `f'{0:10000000000}'` rejected; valid self-updating numeric `z = 0.05; z = z + 0.05` accepted!
    assert classify_safe_macro_chunk("robot.home('left')\ns = f'{0:10000000000}'\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk(
        "z = 0.78\nz = z + 0.10\nrobot.goto('left', (0.1, 0.2, z))\nrobot.goto('left', (0.1, 0.2, 0.78))"
    ) == (True, 2)
    # safety guard + guard: Multi-atom `else:` contradiction rejected; DoS `BinOp` (`**`, `<<`, list/str mult) rejected!
    assert classify_safe_macro_chunk(
        "m = robot.goto('left', (0.1, 0.2, 0.9))\nif m.ok and m.reached:\n    pass\nelse:\n    if m.ok and m.reached:\n        robot.home('right')"
    ) == (False, 0)
    assert classify_safe_macro_chunk("robot.home('left')\nx = [0] * (10 ** 10)\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("robot.home('left')\nx = [0]\ny = x * 10000\nrobot.home('right')") == (False, 0)
    assert classify_safe_macro_chunk("robot.home('left')\ny = min([0], [1]) * 10000\nrobot.home('right')") == (False, 0)
    # safety guard: Contradictory guards (`if m.ok and not m.ok:` / nested contradicting `if`) rejected!
    assert classify_safe_macro_chunk(
        "m = robot.goto('left', (0.1, 0.2, 0.9))\nif m.ok and not m.ok:\n    robot.home('left')"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "m = robot.goto('left', (0.1, 0.2, 0.9))\nif m.ok:\n    if not m.ok:\n        robot.home('left')"
    ) == (False, 0)
    # safety guard: AST goto translation mode (`has_by`) & literal xyz cross-check rejects mismatched metadata!
    assert safe_macro_first_action_compatible(
        "robot.goto('left', (0.1, 0.2, 0.9))",
        [{"fn": "goto", "arm": "left", "target_xyz": [0.1, 0.2, 0.9]}],
        "robot.goto('left', (0.5, 0.5, 0.5))\nrobot.home('left')",
        [{"fn": "goto", "arm": "left", "target_xyz": [0.1, 0.2, 0.9]}, {"fn": "home"}],
    ) is False
    assert safe_macro_first_action_compatible(
        "robot.goto('left', (0.1, 0.2, 0.9))",
        [{"fn": "goto", "arm": "left", "target_xyz": [0.1, 0.2, 0.9]}],
        "robot.goto('left', by=(0.1, 0.2, 0.9))\nrobot.home('left')",
        [{"fn": "goto", "arm": "left", "target_xyz": [0.1, 0.2, 0.9]}, {"fn": "home"}],
    ) is False
    # safety guard: Embedded grip kwargs (`grip=`/`open=`/`release=`) on goto rejected!
    assert classify_safe_macro_chunk(
        "robot.goto('left', by=(0, 0, 0), grip='open')\nrobot.goto('left', by=(0, 0, 0.10))"
    ) == (False, 0)
    # safety guard: Bare assigned Name in `if` test rejected (`proceed = False; if proceed:`)!
    assert classify_safe_macro_chunk("robot.home('left')\nproceed = False\nif proceed:\n    robot.home('left')") == (False, 0)
    # safety guard: AST grip_cmd cross-check rejects mismatched `open` vs `close` even with spoofed metadata!
    assert safe_macro_first_action_compatible(
        "robot.gripper('left', 'close')", [{"fn": "gripper", "arm": "left", "grip_cmd": "close"}],
        "robot.gripper('left', 'open')\nrobot.home('left')", [{"fn": "gripper", "arm": "left", "grip_cmd": "close"}, {"fn": "home"}],
    ) is False
    # safety guard + guard: Subscript `(False,)[0]` in `if` test & duplicate kwargs (`compile` check) rejected!
    assert classify_safe_macro_chunk("robot.home()\nif (False,)[0]:\n    robot.home()") == (False, 0)
    assert classify_safe_macro_chunk("robot.goto('left', (0.1, 0.2, 0.9), contact=False, contact=False)\nrobot.home()") == (False, 0)
    # safety guard: AST-extracted arm rejects `robot.home('left')` vs `robot.home('right')` even when metadata omits arm!
    assert safe_macro_first_action_compatible(
        "robot.home('left')", [{"fn": "home"}],
        "robot.home('right')\nrobot.home('right')", [{"fn": "home"}, {"fn": "home"}],
    ) is False
    # safety guard: Huge integer literals / overflow coordinates fail-closed cleanly without OverflowError!
    huge_code = f"robot.goto('left', (0.1, 0.2, 0.9), pitch={10**400})"
    assert safe_macro_first_action_compatible(
        huge_code, [{"fn": "goto", "arm": "left", "target_xyz": [10**400, 0.0, 0.0]}],
        "robot.goto('left', (0.1, 0.2, 0.9))", [{"fn": "goto", "arm": "left", "target_xyz": [0.1, 0.2, 0.9]}],
    ) is False
    # 5. Reassigned grip variable rejected!
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\ng = robot.gripper('left', 'close')\ng = len([1])\nif g.holding:\n    robot.goto('left', by=(0, 0, 0.1))"
    ) == (False, 0)
    # 6. Perception / grid=True / robot.things / loops / aliased robot method / non-str / oversized
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\nrobot.goto('left', (0.1, 0.2, 0.9))\nrobot.find('head', 'cup')"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "robot.goto('left', (0.1, 0.2, 0.8))\nrobot.goto('left', (0.1, 0.2, 0.9))\nrobot.look('head', grid=True)"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "for z in [0.8, 0.9]:\n    robot.goto('left', (0.1, 0.2, z))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(
        "f = robot.goto\nf('left', (0.1, 0.2, 0.8))\nf('left', (0.1, 0.2, 0.9))"
    ) == (False, 0)
    assert classify_safe_macro_chunk(None) == (False, 0)
    assert classify_safe_macro_chunk("robot.goto('left',(0,0,0))\n" * 400) == (False, 0)


def test_w86b_static_prompt_context_and_gateway_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Static `SAFE_MACRO_CHUNK_V2_GUIDANCE` injects cleanly in `local_vllm_parity_context` and
    `AgenticRtcGateway.body` deduplicates strictly against actual outgoing `system` message content;
    BG slot payload enforces V2 guidance & >=256 floor."""
    import hexashell.runtime.episode as _ep_mod  # type: ignore[import]
    import hexashell.runtime.llm as _llm  # type: ignore[import]

    # Verify static system-prompt injection inside local_vllm_parity_context and clean restore on exit
    settings = SimpleNamespace(model="sensenova-roborosi-27b", api_base="http://127.0.0.1:18600/v1")
    monkeypatch.setattr(_ep_mod.cards, "system_prompt", lambda *a, **kw: "BASE_SYS")
    assert "Watchdog-Guarded Safe Macro-Motion Chaining" not in _ep_mod.cards.system_prompt()
    with local_vllm_parity_context(settings, safe_macro_v2_prompt=True):
        sys_txt = _ep_mod.cards.system_prompt()
        assert SAFE_MACRO_CHUNK_V2_GUIDANCE.strip() in sys_txt
    assert _ep_mod.cards.system_prompt() == "BASE_SYS"

    # safety guard: Content-authoritative deduplication in AgenticRtcGateway.body (independent of ContextVar!)
    monkeypatch.setattr(_llm.Gateway, "body", lambda self, messages, tools, tool_choice="auto": {"messages": list(messages), "max_tokens": 1024})
    gw = AgenticRtcGateway.__new__(AgenticRtcGateway)
    gw._thread_local = threading.local()
    gw._max_tokens_cap = 4096
    gw._k = 2
    gw._cag_engine = SimpleNamespace(enabled=True, config=CAGConfig(enabled=True, safe_macro_chunk_v2=True))
    dummy_tools = [{"type": "function", "function": {"name": "python", "parameters": {"type": "object"}}}]

    # When system message ALREADY contains SAFE_MACRO_CHUNK_V2_GUIDANCE (str OR split across list text blocks) -> DO NOT duplicate!
    out_dedup = gw.body(
        [{"role": "system", "content": "BASE\n" + SAFE_MACRO_CHUNK_V2_GUIDANCE.strip()}, {"role": "user", "content": "pick"}],
        dummy_tools,
    )
    assert out_dedup["messages"][-1]["content"] == "pick"

    g_txt = SAFE_MACRO_CHUNK_V2_GUIDANCE.strip()
    mid = len(g_txt) // 2
    out_dedup_list = gw.body(
        [
            {"role": "system", "content": [{"type": "text", "text": "BASE\n" + g_txt[:mid]}, {"type": "text", "text": g_txt[mid:]}]},
            {"role": "user", "content": "pick"},
        ],
        dummy_tools,
    )
    assert out_dedup_list["messages"][-1]["content"] == "pick"

    # When system message LACKS SAFE_MACRO_CHUNK_V2_GUIDANCE -> append to tail user message!
    out_app = gw.body([{"role": "system", "content": "BASE"}, {"role": "user", "content": "pick"}], dummy_tools)
    assert SAFE_MACRO_CHUNK_V2_GUIDANCE.strip() in str(out_app["messages"][-1]["content"])

    # BG CAG scheduler payload enforces SAFE_MACRO_CHUNK_V2_GUIDANCE and >=256 max_tokens floor
    cfg = CAGConfig(enabled=True, bg_max_tokens=128, safe_macro_chunk_v2=True)
    eng = CAGEngine(cfg, endpoints=["http://127.0.0.1:18600/v1"], model="m", api_key="EMPTY")
    sched = eng.scheduler
    sched.update_conversation_context(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "pick"}],
        [{"type": "function", "function": {"name": "python", "parameters": {"type": "object"}}}],
        task_description="pick",
        turn_seq=1,
        active_code="robot.goto('left', (0.0, 0.0, 1.0))",
        active_summary="goto",
        committed=True,
    )
    snap = sched.publish_live_obs(
        primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        tcp_xyz=(0.1, 0.2, 0.9),
        holding=False,
        motion_seq=1,
    )
    fast_slot = SlotSpec(
        slot_id=0,
        branch_type="contingency_nominal",
        enable_thinking=False,
        reasoning_effort=None,
        max_tokens=128,
        scenario_label="nom",
        scenario_prompt="next step",
    )
    msgs, _, _ = sched._build_slot_messages_with_rgb_ts(snap, fast_slot)
    joined = str(msgs)
    assert "Watchdog-Guarded Safe Macro-Motion Chaining" in joined
    assert MACRO_CHUNK_GUIDANCE not in joined

    # Check payload max_tokens floor >= 256
    captured_payload: List[Dict[str, Any]] = []

    class _FakeResp:
        status_code = 200
        headers: Dict[str, str] = {"content-type": "text/event-stream"}
        def raise_for_status(self) -> None:
            return None
        async def aiter_raw(self):
            yield b"data: [DONE]\n\n"
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, *, json: Dict[str, Any], headers: Dict[str, str], timeout: Any):
            captured_payload.append(json)
            return _FakeResp()

    rec = _InFlightRecord(
        req_id="r0",
        slot_id=0,
        branch_type="contingency_nominal",
        obs_epoch=snap.obs_epoch,
        hard_epoch=snap.hard_epoch,
        spawn_ts=time.monotonic(),
        turn_seq=snap.turn_seq,
    )
    asyncio.run(
        sched._stream_slot_http(
            _FakeClient(), rec, fast_slot, snap, "http://127.0.0.1:18600/v1", "m", "EMPTY", "python"
        )
    )
    assert captured_payload and captured_payload[0]["max_tokens"] >= 256


def test_w86b_bok_safe_macro_tiebreak_accuracy_preserving() -> None:
    """Live BoK tiebreak promotes verified safe 2-4 prim macro over tied 1-prim stub, never compromises accuracy."""
    c_micro = SimpleNamespace(code="robot.goto('left', (0.1, 0.2, 0.9))")
    c_macro = SimpleNamespace(
        code=(
            "robot.goto('left', (0.1, 0.2, 0.9))\n"
            "robot.goto('left', (0.1, 0.2, 0.8))\n"
            "g = robot.gripper('left', 'close')\n"
            "if g.holding:\n"
            "    robot.goto('left', by=(0, 0, 0.10))\n"
        )
    )
    c_unsafe = SimpleNamespace(
        code="robot.goto('left', (0.1, 0.2, 0.8), contact=True)\nrobot.goto('left', (0.1, 0.2, 0.9))"
    )

    # Case A: True S1 tie (`sel_opt=None`, 0.51 vs 0.47, gap 0.04 <= 0.08, 0.47 >= idle_min_prob=0.45) -> promotes safe macro!
    v_tie = SimpleNamespace(choice="cand_0", probs={"cand_0": 0.51, "cand_1": 0.47, "none_replan": 0.02}, timed_out=False)
    sel_opt, _ = _select_action_unbiased(v_tie, 2, idle_margin=0.08, idle_min_prob=0.45)
    assert sel_opt is None
    tb = _select_action_safe_macro_tiebreak(v_tie, [c_micro, c_macro], sel_opt, idle_min_prob=0.45, tiebreak_margin=0.08)
    assert tb == (1, True)

    # Case B (guard): Decisive S1 winner (`sel_opt=0`, 0.53 vs 0.46, idle_margin=0.05) -> NEVER overrides!
    v_close = SimpleNamespace(choice="cand_0", probs={"cand_0": 0.53, "cand_1": 0.46, "none_replan": 0.01}, timed_out=False)
    sel_opt2, _ = _select_action_unbiased(v_close, 2, idle_margin=0.05, idle_min_prob=0.45)
    assert sel_opt2 == 0
    assert _select_action_safe_macro_tiebreak(v_close, [c_micro, c_macro], sel_opt2, idle_min_prob=0.45, tiebreak_margin=0.08) is None

    # Case B2 (guard): Below-margin tie where alt macro is below `idle_min_prob` (0.47 < 0.50) -> NEVER promotes!
    assert _select_action_safe_macro_tiebreak(v_tie, [c_micro, c_macro], None, idle_min_prob=0.50, tiebreak_margin=0.08) is None

    # Case B3 (guard): Exact 0.50/0.50 tie with choice='cand_1' on [c_macro, c_micro] -> index-independent promotion of cand_0!
    v_exact = SimpleNamespace(choice="cand_1", probs={"cand_0": 0.50, "cand_1": 0.50}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(v_exact, [c_macro, c_micro], None, idle_min_prob=0.45, tiebreak_margin=0.08) == (0, False)

    # Case C: Wide accuracy gap (0.65 vs 0.34, gap 0.31 > 0.08) -> NEVER overrides S1!
    v_wide = SimpleNamespace(choice="cand_0", probs={"cand_0": 0.65, "cand_1": 0.34, "none_replan": 0.01}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(v_wide, [c_micro, c_macro], 0, idle_min_prob=0.45, tiebreak_margin=0.08) is None

    # Case D: Unsafe macro (chained contact=True) -> NEVER promoted!
    assert _select_action_safe_macro_tiebreak(v_tie, [c_micro, c_unsafe], None, idle_min_prob=0.45, tiebreak_margin=0.08) is None

    # Case E: High none_replan (0.30 >= 0.25) -> NEVER promoted!
    v_none = SimpleNamespace(choice="cand_0", probs={"cand_0": 0.36, "cand_1": 0.34, "none_replan": 0.30}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(v_none, [c_micro, c_macro], None, idle_min_prob=0.35, tiebreak_margin=0.08) is None

    # Case F (safety guard): Symmetry rescue at cand_0 — index-independent, returns (0, False) matching (1, True) at cand_1!
    assert _select_action_safe_macro_tiebreak(v_tie, [c_macro, c_micro], None, idle_min_prob=0.45, tiebreak_margin=0.08) == (0, False)

    # Case G: Symmetry rescue — safe macro is cand_1 (0.51) tied with cand_0 micro (0.47), sel_opt=None -> rescues cand_1!
    v_sym = SimpleNamespace(choice="cand_1", probs={"cand_0": 0.47, "cand_1": 0.51, "none_replan": 0.02}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(v_sym, [c_micro, c_macro], None, idle_min_prob=0.45, tiebreak_margin=0.08) == (1, True)

    # Case H: Malformed unnormalized prob sum (>1.0) -> fail-closed None!
    v_bad = SimpleNamespace(choice="cand_0", probs={"cand_0": 0.60, "cand_1": 0.55, "none_replan": 0.01}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(v_bad, [c_micro, c_macro], None, idle_min_prob=0.45, tiebreak_margin=0.08) is None

    # Case I (safety guard): 3-way exact tie (0.33/0.33/0.33) in Case B evaluates ALL tied runner-ups (index-independent)!
    v_3way = SimpleNamespace(choice="cand_1", probs={"cand_0": 0.3333, "cand_1": 0.3334, "cand_2": 0.3333}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(v_3way, [c_unsafe, c_macro, c_micro], None, idle_min_prob=0.30, tiebreak_margin=0.08) == (1, True)

    # Case J (safety guard): `none_replan` is unique argmax (0.24 > 0.20) -> MUST return None!
    v_nr_argmax = SimpleNamespace(
        choice="cand_0",
        probs={"cand_0": 0.20, "cand_1": 0.20, "cand_2": 0.18, "cand_3": 0.18, "none_replan": 0.24},
        timed_out=False,
    )
    assert _select_action_safe_macro_tiebreak(
        v_nr_argmax, [c_micro, c_macro, c_unsafe, c_unsafe], None, idle_min_prob=0.15, tiebreak_margin=0.08
    ) is None

    # Case K (safety guard + guard): Alt macro (0.23) < none_replan (0.24) even when best_idx (0.25) > none_replan -> None!
    v_alt_below_nr = SimpleNamespace(
        choice="cand_0",
        probs={"cand_0": 0.25, "cand_1": 0.23, "cand_2": 0.14, "cand_3": 0.14, "none_replan": 0.24},
        timed_out=False,
    )
    assert _select_action_safe_macro_tiebreak(
        v_alt_below_nr, [c_micro, c_macro, c_unsafe, c_unsafe], None, idle_min_prob=0.20, tiebreak_margin=0.08
    ) is None
    v_huge_p = SimpleNamespace(choice="cand_0", probs={"cand_0": 10**400, "cand_1": 0.5}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(
        v_huge_p, [c_micro, c_macro], None, idle_min_prob=0.20, tiebreak_margin=10**400
    ) is None

    # Case L (safety guard + guard): p_best < eff_p_none by 5e-10 rejected; 2 equal-prob equal-length macros in Case A abstain!
    v_sub_nr = SimpleNamespace(
        choice="cand_1",
        probs={"cand_0": 0.2399999995, "cand_1": 0.2399999995, "cand_2": 0.280000001 - 0.04, "none_replan": 0.24},
        timed_out=False,
    )
    assert _select_action_safe_macro_tiebreak(
        v_sub_nr, [c_micro, c_macro, c_unsafe], None, idle_min_prob=0.20, tiebreak_margin=0.08
    ) is None
    c_macro_b = SimpleNamespace(
        code=(
            "robot.goto('left', (0.1, 0.2, 0.92))\n"
            "robot.goto('left', (0.1, 0.2, 0.80))\n"
            "g = robot.gripper('left', 'close')\n"
            "if g.holding:\n"
            "    robot.goto('left', by=(0, 0, 0.12))\n"
        )
    )
    v_2macros = SimpleNamespace(
        choice="cand_0",
        probs={"cand_0": 0.34, "cand_1": 0.33, "cand_2": 0.33},
        timed_out=False,
    )
    assert _select_action_safe_macro_tiebreak(
        v_2macros, [c_micro, c_macro, c_macro_b], None, idle_min_prob=0.30, tiebreak_margin=0.08
    ) is None

    # safety guard: Macro within 1e-9 of provisional winner `win_p` (even outside max_mp - 1e-9) abstains!
    c_macro_3a = SimpleNamespace(code="robot.goto('left', (0.1, 0.2, 0.9))\nrobot.goto('left', (0.1, 0.2, 0.8))\nrobot.gripper('left', 'open')")
    c_macro_3b = SimpleNamespace(code="robot.goto('left', (0.1, 0.2, 0.92))\nrobot.goto('left', (0.1, 0.2, 0.8))\nrobot.gripper('left', 'open')")
    v_win_eps = SimpleNamespace(
        choice="cand_0",
        probs={"cand_0": 0.28, "cand_1": 0.2400000009, "cand_2": 0.24, "cand_3": 0.2399999991},
        timed_out=False,
    )
    assert _select_action_safe_macro_tiebreak(
        v_win_eps, [c_micro, c_macro, c_macro_3a, c_macro_3b], None, idle_min_prob=0.20, tiebreak_margin=0.08
    ) is None

    # safety guard: Non-canonical keys (`"CAND_1"`, `"cand_01"`) fail closed -> None (1-to-1 caller telemetry parity)!
    v_noncanon_case = SimpleNamespace(choice="cand_0", probs={"cand_0": 0.51, "CAND_1": 0.47, "none_replan": 0.02}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(v_noncanon_case, [c_micro, c_macro], None, idle_min_prob=0.45, tiebreak_margin=0.08) is None
    v_noncanon_zero = SimpleNamespace(choice="cand_0", probs={"cand_0": 0.51, "cand_01": 0.47, "none_replan": 0.02}, timed_out=False)
    assert _select_action_safe_macro_tiebreak(v_noncanon_zero, [c_micro, c_macro], None, idle_min_prob=0.45, tiebreak_margin=0.08) is None


def test_w86b_cag_s1_safe_macro_tiebreak_and_post_commit_telemetry() -> None:
    """CAG S1 tiebreak rescues tied 1-prim + safe-macro candidates (combined mass >= req_prob, low none_replan),
    commits the safe macro, and increments `cag_safe_macro_tiebreak_wins` ONLY after atomic_consume succeeds."""
    code_micro = "robot.goto('left', (0.10, 0.20, 0.90))"
    code_macro = (
        "robot.goto('left', (0.10, 0.20, 0.90))\n"
        "robot.goto('left', (0.10, 0.20, 0.80))\n"
        "g = robot.gripper('left', 'close')\n"
        "if g.holding:\n"
        "    robot.goto('left', by=(0, 0, 0.10))\n"
    )

    def _make_reply(code: str, req_id: str) -> Reply:
        tc = {
            "id": f"{req_id}_tc0",
            "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": code})},
        }
        return Reply(
            text="",
            calls=[tc],
            finish_reason="tool_calls",
            usage={"prompt": 120, "completion": 30, "reasoning": 0},
        )

    def _run_case(
        *,
        v2_on: bool,
        probs: Dict[str, float],
        alt_code: str,
        invalidate_mid_s1: bool = False,
        omit_none_replan: bool = False,
    ) -> Any:
        cfg = CAGConfig(
            enabled=True,
            safe_macro_chunk_v2=v2_on,
            safe_macro_chunk_tiebreak_margin=0.08 if v2_on else 0.0,
            min_prob=0.70,
            min_margin=0.30,
        )
        eng = CAGEngine(
            cfg,
            endpoints=["http://127.0.0.1:18600/v1"],
            model="m",
            api_key="EMPTY",
            ik_check_fn=lambda *_a, **_k: {"reachable": True},
        )
        eng.scheduler.update_conversation_context(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "pick"}],
            [{"type": "function", "function": {"name": "python", "parameters": {"type": "object"}}}],
            task_description="pick",
            turn_seq=2,
            active_code="robot.goto('left', (0.00, 0.00, 1.00))",
            active_summary="goto",
            committed=True,
        )
        snap = eng.scheduler.publish_live_obs(
            primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
            tcp_xyz=(0.00, 0.00, 1.00),
            arms_tcp={"left": (0.00, 0.00, 1.00)},
            holding=False,
            arms_holding={"left": False},
            motion_seq=1,
        )
        now = time.monotonic()
        c0 = CAGCandidate(
            req_id="cag-micro",
            slot_id=0,
            model="m",
            endpoint="http://127.0.0.1:18600/v1",
            branch_type="contingency_nominal",
            scenario_label="nom",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            spawn_ts=now - 1.0,
            first_tok_ts=now - 0.5,
            done_ts=now - 0.1,
            obs_ts=snap.obs_ts,
            rgb_ts=snap.rgb_ts,
            expected_tcp=None,
            tcp_at_spawn=(0.00, 0.00, 1.00),
            arms_tcp_at_spawn={"left": (0.00, 0.00, 1.00)},
            holding_at_spawn=False,
            arms_holding_at_spawn={"left": False},
            trigger="",
            code=code_micro,
            reply=_make_reply(code_micro, "cag-micro"),
            kind="action",
            actions=list(extract_structured_actions(code_micro)),
            prompt_tokens=120,
            completion_tokens=30,
            reasoning_tokens=0,
        )
        c1 = CAGCandidate(
            req_id="cag-macro",
            slot_id=1,
            model="m",
            endpoint="http://127.0.0.1:18600/v1",
            branch_type="live_fresh_fast",
            scenario_label="fresh",
            obs_epoch=snap.obs_epoch,
            hard_epoch=snap.hard_epoch,
            motion_seq=snap.motion_seq,
            turn_seq=snap.turn_seq,
            spawn_ts=now - 0.8,
            first_tok_ts=now - 0.4,
            done_ts=now - 0.05,
            obs_ts=snap.obs_ts,
            rgb_ts=snap.rgb_ts,
            expected_tcp=None,
            tcp_at_spawn=(0.00, 0.00, 1.00),
            arms_tcp_at_spawn={"left": (0.00, 0.00, 1.00)},
            holding_at_spawn=False,
            arms_holding_at_spawn={"left": False},
            trigger="",
            code=alt_code,
            reply=_make_reply(alt_code, "cag-macro"),
            kind="action",
            actions=list(extract_structured_actions(alt_code)),
            prompt_tokens=120,
            completion_tokens=45,
            reasoning_tokens=20,
        )
        ok0, r0 = eng.pool.admit(c0)
        ok1, r1 = eng.pool.admit(c1)
        assert ok0 and ok1, f"admit failed: {(ok0, r0)} {(ok1, r1)}"

        class _FakeD2:
            config = SimpleNamespace(backend="local_vllm")
            def select_contingency(self, task_desc, active_sum, options, **kw):
                if invalidate_mid_s1:
                    eng.scheduler.invalidate_hard("mid_s1_race")
                # Map keys to match micro ("nom") vs macro ("fresh") regardless of pool ordering!
                key_micro = next(o["option_key"] for o in options if o["scenario_label"] == "nom")
                key_macro = next(o["option_key"] for o in options if o["scenario_label"] == "fresh")
                remapped = {
                    key_micro: probs["micro"],
                    key_macro: probs["macro"],
                }
                if not omit_none_replan:
                    remapped["none_replan"] = probs.get("none_replan", 0.0)
                top_k = key_micro if probs["micro"] >= probs["macro"] else key_macro
                top_p = max(probs["micro"], probs["macro"])
                return SimpleNamespace(choice=top_k, confidence=top_p, probs=remapped, timed_out=False)

        eng.consumer._d2 = _FakeD2()
        res = eng.consumer.select_or_join(turn_seq=2, active_code=snap.active_code)
        tel = eng.telemetry()
        return res, tel

    # 1a. V2=True + tied micro (0.51) vs safe macro (0.47), low none_replan (0.02) -> promotes macro & commits!
    res_hit, tel_hit = _run_case(v2_on=True, probs={"micro": 0.51, "macro": 0.47, "none_replan": 0.02}, alt_code=code_macro)
    assert res_hit.hit is True
    assert res_hit.chosen is not None and res_hit.chosen.req_id == "cag-macro"
    assert tel_hit["cag_safe_macro_chunk_v2"] is True
    assert tel_hit["cag_safe_macro_tiebreak_wins"] == 1

    # 1b. Symmetry rescue: V2=True + safe macro (0.51) top-1 tied with micro (0.47) -> rescues macro & commits!
    res_sym, tel_sym = _run_case(v2_on=True, probs={"micro": 0.47, "macro": 0.51, "none_replan": 0.02}, alt_code=code_macro)
    assert res_sym.hit is True
    assert res_sym.chosen is not None and res_sym.chosen.req_id == "cag-macro"
    assert tel_sym["cag_safe_macro_tiebreak_wins"] == 1

    # 2. V2=False -> default-OFF parity: rejects tied 0.51 vs 0.47 as low_conf, 0 tiebreak wins!
    res_off, tel_off = _run_case(v2_on=False, probs={"micro": 0.51, "macro": 0.47, "none_replan": 0.02}, alt_code=code_macro)
    assert res_off.hit is False
    assert tel_off["cag_safe_macro_tiebreak_wins"] == 0

    # 3. High none_replan (0.30) -> NEVER rescues!
    res_nr, tel_nr = _run_case(v2_on=True, probs={"micro": 0.36, "macro": 0.34, "none_replan": 0.30}, alt_code=code_macro)
    assert res_nr.hit is False
    assert tel_nr["cag_safe_macro_tiebreak_wins"] == 0

    # 4. Unsafe alt candidate (chained contact=True) -> NEVER promotes!
    unsafe_code = "robot.goto('left', (0.10, 0.20, 0.80), contact=True)\nrobot.goto('left', (0.10, 0.20, 0.90))"
    res_un, tel_un = _run_case(v2_on=True, probs={"micro": 0.51, "macro": 0.47, "none_replan": 0.02}, alt_code=unsafe_code)
    assert res_un.hit is False
    assert tel_un["cag_safe_macro_tiebreak_wins"] == 0

    # 5. Mid-S1 invalidation causes atomic_consume to fail -> MUST NOT increment tiebreak_wins!
    res_st, tel_st = _run_case(
        v2_on=True, probs={"micro": 0.51, "macro": 0.47, "none_replan": 0.02}, alt_code=code_macro, invalidate_mid_s1=True
    )
    assert res_st.hit is False
    assert tel_st["cag_safe_macro_tiebreak_wins"] == 0

    # 6. guard: Incomplete probs (missing none_replan or sum != 1.0) -> MUST NOT pool/promote!
    res_inc, tel_inc = _run_case(
        v2_on=True, probs={"micro": 0.45, "macro": 0.43}, alt_code=code_macro, omit_none_replan=True
    )
    assert res_inc.hit is False
    assert tel_inc["cag_safe_macro_tiebreak_wins"] == 0

    # 7. guard: Semantically unrelated first action (different target xyz) -> MUST NOT pool probabilities!
    unrelated_macro = (
        "robot.goto('left', (-0.30, 0.40, 0.85))\n"
        "robot.goto('left', (-0.30, 0.40, 0.75))\n"
        "g = robot.gripper('left', 'close')\n"
        "if g.holding:\n"
        "    robot.goto('left', by=(0, 0, 0.10))\n"
    )
    res_diff, tel_diff = _run_case(
        v2_on=True, probs={"micro": 0.51, "macro": 0.47, "none_replan": 0.02}, alt_code=unrelated_macro
    )
    assert res_diff.hit is False
    assert tel_diff["cag_safe_macro_tiebreak_wins"] == 0
