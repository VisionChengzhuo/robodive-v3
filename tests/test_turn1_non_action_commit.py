"""End-to-end regression tests for CAG Turn-1 / non-action live-commit under
`CAG_DEPTH2_CHAIN=1` / `CAG_ALLOW_PLANNED_RELEASE_HANDOFF=1` (dual-arm Gate-2 fix)."""

from __future__ import annotations

import json
import time

import httpx
import pytest

from hexashell.runtime.llm import GatewayError
from robodive_v3.cag_engine import CAGEngine
from robodive_v3.cag_pool import CAGConfig
from robodive_v3.gateway import AgenticRtcGateway


def _sse_python_call(code: str, call_id: str = "call_1") -> httpx.Response:
    c1 = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "python", "arguments": json.dumps({"code": code})},
                        }
                    ]
                },
                "finish_reason": None,
            }
        ]
    }
    c2 = {
        "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 24},
    }
    body = f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n".encode("utf-8")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
        },
    }
]


def test_w86_turn1_perception_to_action_to_finish_e2e_safeperc() -> None:
    """Exact dual-arm reproducer: Turn-1 `robot.look` -> Turn-2 `robot.find` -> Turn-3 `robot.goto`
    -> Turn-4 `robot.finish` MUST commit cleanly with `depth2_chain_enabled=True, dual_speed_enabled=False`."""
    scripted = [
        "robot.look()",
        'robot.find("bottle")',
        "robot.goto([0.40, 0.0, 0.20])",
        "robot.finish()",
    ]
    step = {"i": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        code = scripted[min(step["i"], len(scripted) - 1)]
        return _sse_python_call(code, call_id=f"call_{step['i']}")

    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        allow_planned_release_handoff=True,
        dual_speed_enabled=False,
    )
    cag = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18600/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        async_transport=httpx.MockTransport(handler),
    )
    gw = AgenticRtcGateway(
        "http://ep0:18600/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=0.15,
        cag_engine=cag,
        async_transport=httpx.MockTransport(handler),
    )
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Task: sort bottles"}]}]
    try:
        # Turn 1: perception (robot.look)
        r1 = gw.ask(msgs, _TOOLS, deadline=time.monotonic() + 10.0)
        assert "robot.look()" in str(r1.calls)
        assert gw._turn_seq == 1
        assert cag.scheduler.is_context_invalidated is True
        assert cag._cell_idx == 1
        assert cag._last_turn_seq == 1

        # Turn 2: consecutive perception (robot.find)
        step["i"] = 1
        r2 = gw.ask(msgs, _TOOLS, deadline=time.monotonic() + 10.0)
        assert "robot.find" in str(r2.calls)
        assert gw._turn_seq == 2
        assert cag.scheduler.is_context_invalidated is True
        assert cag._cell_idx == 2

        # Turn 3: physical action -> clears _context_invalidated & arms CAG scheduler!
        step["i"] = 2
        r3 = gw.ask(msgs, _TOOLS, deadline=time.monotonic() + 10.0)
        assert "robot.goto" in str(r3.calls)
        assert gw._turn_seq == 3
        assert cag.scheduler.is_context_invalidated is False
        assert cag.scheduler.armed is True
        assert cag._cell_idx == 3

        # Turn 4: terminal finish non-action cell
        step["i"] = 3
        r4 = gw.ask(msgs, _TOOLS, deadline=time.monotonic() + 10.0)
        assert "robot.finish()" in str(r4.calls)
        assert gw._turn_seq == 4
        assert cag.scheduler.is_context_invalidated is True
        assert cag._cell_idx == 4
    finally:
        cag.close()
        gw.close()


def test_w86_non_action_commit_after_hard_invalidate_dual_speed() -> None:
    """Under `dual_speed_enabled=True, deep_max_turn_age=2`, a non-action turn right after
    `invalidate_hard` preserves `_context_invalidated=True` and MUST still commit cleanly."""
    def handler(_req: httpx.Request) -> httpx.Response:
        return _sse_python_call("robot.look()")

    cfg = CAGConfig(
        enabled=True,
        depth2_chain_enabled=True,
        dual_speed_enabled=True,
        deep_max_turn_age=2,
    )
    cag = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18600/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        async_transport=httpx.MockTransport(handler),
    )
    gw = AgenticRtcGateway(
        "http://ep0:18600/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=0.15,
        cag_engine=cag,
        async_transport=httpx.MockTransport(handler),
    )
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Task: recover"}]}]
    try:
        cag.scheduler.invalidate_hard("repl_error")
        assert cag.scheduler.is_context_invalidated is True
        r1 = gw.ask(msgs, _TOOLS, deadline=time.monotonic() + 10.0)
        assert "robot.look()" in str(r1.calls)
        assert gw._turn_seq == 1
        assert cag.scheduler.is_context_invalidated is True
        assert cag._cell_idx == 1
    finally:
        cag.close()
        gw.close()


def test_w86_finalize_still_fails_closed_on_hard_invalidate_or_action_invalidation() -> None:
    """Fail-closed invariants MUST stay strict:
    1) External `invalidate_hard` between context update and finalize on a non-action turn raises superseded.
    2) Unexpected `_context_invalidated=True` on an action turn raises superseded even without hard_epoch bump.
    3) Cleared `active_code` on a non-action turn with `_context_invalidated=True` raises superseded."""
    def handler(_req: httpx.Request) -> httpx.Response:
        return _sse_python_call("robot.look()")

    cfg = CAGConfig(enabled=True, depth2_chain_enabled=True, dual_speed_enabled=False)
    cag = CAGEngine(
        cfg=cfg,
        endpoints=["http://ep0:18600/v1"],
        api_key="dummy",
        model="sensenova-roborosi-27b",
        async_transport=httpx.MockTransport(handler),
    )
    gw = AgenticRtcGateway(
        "http://ep0:18600/v1",
        "dummy",
        "sensenova-roborosi-27b",
        k=2,
        action_m=2,
        action_harvest_s=0.15,
        cag_engine=cag,
        async_transport=httpx.MockTransport(handler),
    )
    try:
        snap = cag.scheduler.update_conversation_context(
            (),
            (),
            turn_seq=1,
            active_code="robot.look()",
            committed=True,
        )
        assert snap is not None
        owned = (snap.hard_epoch, snap.turn_seq, snap.committed_seq)

        # Case 1: Concurrent invalidate_hard bumps hard_epoch & clears active_code -> MUST fail closed!
        cag.scheduler.invalidate_hard("external_abort")
        with pytest.raises(GatewayError, match="stale live turn invalidated before commit"):
            gw._finalize_live_turn_atomic(
                1, (), (), claim_epoch=gw._turn_epoch, owned_cag=owned, active_code="robot.look()"
            )

        # Case 2: Action cell with unexpected _context_invalidated=True (no hard_epoch bump) -> MUST fail closed!
        snap2 = cag.scheduler.update_conversation_context(
            (),
            (),
            turn_seq=2,
            active_code="robot.goto([0.4, 0.0, 0.2])",
            committed=True,
        )
        assert snap2 is not None
        assert cag.scheduler.is_context_invalidated is False
        cag.scheduler._context_invalidated = True
        with pytest.raises(GatewayError, match="stale live turn invalidated before commit"):
            gw._finalize_live_turn_atomic(
                2,
                (),
                (),
                claim_epoch=gw._turn_epoch,
                owned_cag=(snap2.hard_epoch, snap2.turn_seq, snap2.committed_seq),
                active_code="robot.goto([0.4, 0.0, 0.2])",
            )

        # Case 3: Non-action cell whose snapshot active_code was cleared -> MUST fail closed!
        snap3 = cag.scheduler.update_conversation_context(
            (),
            (),
            turn_seq=3,
            active_code="robot.look()",
            committed=True,
        )
        assert snap3 is not None
        cag.scheduler._live_snap = type(snap3)(**{**snap3.__dict__, "active_code": ""})
        with pytest.raises(GatewayError, match="stale live turn invalidated before commit"):
            gw._finalize_live_turn_atomic(
                3,
                (),
                (),
                claim_epoch=gw._turn_epoch,
                owned_cag=(snap3.hard_epoch, snap3.turn_seq, snap3.committed_seq),
                active_code="robot.look()",
            )
    finally:
        cag.close()
        gw.close()
