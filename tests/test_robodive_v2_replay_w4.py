import os
"""Wave-4 0-Token Real-Astra Replay & Speedup Regression Suite (<2s CPU).

Replays real GPT-6.2-Astra code cells recorded across LIBERO-Pro 2.0 (`l2_astra_lp2_48_sync`)
and RoboDojo (`l2_astra_rd_34_sync`, including multi-line `def`/`for` + `;` mixed cells from
`play_Xylophone`, `pack_objects_into_box`, and `arrange_largest_number`), plus verifies all
Wave-4 speedup mechanisms:
1. Zero `SyntaxError` across arbitrary streaming chunk boundaries & 1-char streaming on real cells.
2. Point-prompt `robot.find('agentview', at=(334, 300))` live speculative SAM 3 prefetch hits.
3. Mid-stream early cancel of read-only K=2 standbys (`code_has_leading_look_without_motion`).
4. Micro-hop skip (`<12cm` non-holding pre-grasp hops) & RoboDojo `both()` K=2 FK extraction.
5. Symmetric warm-pool `--sim-socket` plumbing on `robodive_v2.integrated` CLI.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import threading
import time
from typing import Any, List

import pytest

from robodive_v2.duplex.contracts import DuplexConfig, PrefetchRequest
from robodive_v2.duplex.engine import DuplexDispatchInterceptor, DuplexEpisodeRunner
from robodive_v2.duplex.stream_ast import (
    IncrementalASTStreamSplitter,
    code_has_leading_look_without_motion,
    decode_point_query,
    encode_point_query,
    estimate_cell_goto_travel_m,
    estimate_cell_terminal_fk,
)
from robodive_v2.duplex.streaming_gateway import StreamingGatewayAdapter
from robodive_v2.integrated import IntegratedConfig, RoboDiveV2Runtime, build_arg_parser


_REAL_ASTRA_MIXED_CELLS = [
    # LIBERO-Pro 2.0 single-line semicolon cells with point-prompt find & measure
    "bm=robot.find('agentview',at=(334,300))[0]; pm=robot.find('agentview',at=(390,365))[0]; print(bm,pm); b=robot.measure(bm); p=robot.measure(pm)",
    "b=robot.measure(('agentview',(384,300))); p=robot.measure(('agentview',(395,368))); print(b); print(p); robot.look('all',tile=True)",
    # LIBERO-Pro 2.0 multi-line compound + semicolon mix
    "x,y,_=book.center\nm=robot.goto((x,y,.084),pitch=90,yaw=book.grip_yaw); print(m)\nif m.ok:\n g=robot.gripper('close');print(g)\n if g.holding:\n  print(robot.goto((x,y,.27)))\nrobot.look('all',tile=True)",
    # RoboDojo `arrange_largest_number` & `pack_objects_into_box` def + for + semicolon mix
    "import cv2\npix={8:(131,260),5:(436,249),3:(287,282),0:(473,262)}\nthings={}\nfor d,p in pix.items():\n try:\n  things[d]=robot.measure(('head',p)); print(d,things[d])\n except Exception as e: print(d,e)\nrobot.look('head')",
    "L,R='left','right'\ndef go(a,x,y,z,yaw=0,**kw):\n m=robot.goto(a,(x,y,z),pitch=90,yaw=yaw,**kw);print(m);return m\nm8=go(L,-.389,-.15,.88,25,grip=.76); print(m8)\nrobot.look('left_wrist')",
    "padxy=[(-.1275,-.075),(-.0425,-.075)]\ndef place(a,i,yaw=0):\n x,y=padxy[i]; m=go(a,x,y,.839,yaw); print(m)\nplace(R,1,0); robot.home(R); robot.look('head')",
    # RoboDojo bimanual `both()` cell
    "res=robot.both(left={'xyz':(-0.22,-0.12,0.88),'pitch':90}, right={'xyz':(0.24,-0.10,0.88),'pitch':90}, together=True); print(res); robot.look('head')",
]


def test_replay_real_astra_cells_zero_syntax_error_all_chunkings() -> None:
    """Replay real LIBERO & RoboDojo Astra cells (plus live disk traces if present) with 0 SyntaxErrors."""
    cells = list(_REAL_ASTRA_MIXED_CELLS)

    # Also sample up to 60 real cells directly from frozen permanent baselines on disk (0 tokens!)
    for base_dir in (
        Path(os.environ.get("ROBODIVE_REPLAY_LP2_DIR", "/nonexistent/replay_lp2")),
        Path(os.environ.get("ROBODIVE_REPLAY_RD_DIR", "/nonexistent/replay_rd")),
    ):
        if not base_dir.is_dir():
            continue
        sampled = 0
        for cp in sorted(base_dir.glob("*/cells.jsonl")):
            for line in cp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    code = json.loads(line).get("code") or ""
                except Exception:
                    continue
                if not code.strip():
                    continue
                try:
                    ast.parse(code, "<orig>", "exec")
                except SyntaxError:
                    continue  # skip model's own syntax mistakes in original baseline
                cells.append(code)
                sampled += 1
                if sampled >= 30:
                    break
            if sampled >= 30:
                break

    assert len(cells) >= len(_REAL_ASTRA_MIXED_CELLS)

    for idx, src in enumerate(cells):
        # Test 1: split right after every `;` (worst-case leading-space boundary)
        sp = IncrementalASTStreamSplitter()
        emitted: List[str] = []
        buf = ""
        for ch in src:
            buf += ch
            if ch in (";", "\n"):
                stmts, _ = sp.feed(buf)
                emitted.extend(s.code for s in stmts)
                buf = ""
        if buf:
            stmts, _ = sp.feed(buf)
            emitted.extend(s.code for s in stmts)
        emitted.extend(s.code for s in sp.finalize())
        assert emitted, f"cell #{idx} produced zero statements"
        for st in emitted:
            ast.parse(st, f"<semi_{idx}>", "exec")

        # Test 2: fixed 7-char arbitrary SSE delta chunks
        sp7 = IncrementalASTStreamSplitter()
        emitted7: List[str] = []
        for i in range(0, len(src), 7):
            stmts, _ = sp7.feed(src[i : i + 7])
            emitted7.extend(s.code for s in stmts)
        emitted7.extend(s.code for s in sp7.finalize())
        assert emitted7
        for st in emitted7:
            ast.parse(st, f"<chunk7_{idx}>", "exec")


def test_wave4_find_point_prompt_prefetch_hit() -> None:
    """Wave-4: `robot.find('agentview', at=(334, 300))` prefetched mid-stream and hit at dispatch."""
    sp = IncrementalASTStreamSplitter()
    _, intents = sp.feed("bm=robot.find('agentview', at=(334, 300))[0]; pm=robot.find('wrist', at=(210, 145))[0]")
    assert len(intents) == 2
    assert intents[0].op_kind == "find" and decode_point_query(intents[0].query) == ("agentview", (334, 300))
    assert intents[1].op_kind == "find" and decode_point_query(intents[1].query) == ("wrist", (210, 145))

    rt = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    rt.runner.tracker.start_episode()
    lock = threading.RLock()
    find_calls: List[Any] = []

    def _raw(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "find":
            time.sleep(0.02)
            find_calls.append((args, kwargs))
            return [{"mask_id": 1, "at": kwargs.get("at")}]
        return {}

    rt.perc_bridge.bind_dispatch(_raw, lock)
    pt_q = encode_point_query("agentview", 334, 300)
    rt.perc_bridge.prefetch_perception(
        PrefetchRequest(request_id="fp1", query=pt_q, op_kind="find", cam="agentview", frame_id=1, mono_ts=time.monotonic())
    )
    time.sleep(0.06)
    inter = DuplexDispatchInterceptor(
        _raw,
        config=rt.duplex_cfg,
        safety=rt.runner.safety,
        tracker=rt.runner.tracker,
        sys1_perception=rt.perc_bridge,
        dispatch_lock=lock,
    )
    out = inter.dispatch("find", ("agentview",), {"at": (334, 300)})
    assert out[0]["mask_id"] == 1
    assert find_calls == [(("agentview",), {"at": (334, 300)})]  # Only 1 actual SAM 3 call (prefetch hit!)
    bd = rt.runner.tracker.finalize()
    assert bd.prefetch_hits == 1 and bd.prefetch_saved_s >= 0.015
    rt.close()


def test_wave4_k2_early_readonly_cancel_microhop_and_robodojo_both_fk() -> None:
    """Wave-4: mid-stream K=2 read-only cancel, <12cm pre-grasp hop distance, and RoboDojo both() FK."""
    # 1) Mid-stream read-only K=2 detector cancels before [DONE]
    assert code_has_leading_look_without_motion("print(robot.state()); robot.look('all'") is True
    assert code_has_leading_look_without_motion("print(robot.goto((0.7,0.1,0.1))); robot.look('all'") is False
    assert code_has_leading_look_without_motion("place(R, 1, 0); robot.look('right_wrist'") is False

    # Verify live StreamingGatewayAdapter cancels mid-stream as soon as leading look appears!
    cancel_ev = threading.Event()
    chunks_sent = [0]

    def _sse_factory(_body: dict):
        deltas = [
            '{"code": "print(robot.state()); ',
            "robot.look('all', ",
            'tile=True)"}',
        ]
        for i, d in enumerate(deltas):
            chunks_sent[0] += 1
            yield json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "c_k2", "type": "function", "function": {"name": "python", "arguments": d}}
                                ]
                            },
                        }
                    ]
                }
            )
            if i == 1:
                time.sleep(0.05)

    adapter = StreamingGatewayAdapter(
        config=DuplexConfig(mode="robodive_v2", stream_cancel_mode="logical_drain"),
        stream_factory=_sse_factory,
    )
    from robodive_v2.duplex.stream_ast import IncrementalJsonCodeExtractor

    ex = IncrementalJsonCodeExtractor("code")

    def _on_d(_i: int, tname: str, ad: str, _ts: float) -> None:
        if tname == "python":
            ex.feed(ad)
            if code_has_leading_look_without_motion(ex.full_code):
                cancel_ev.set()

    rep = adapter.ask_streaming([], [], deadline=time.monotonic() + 5.0, on_tool_arg_delta=_on_d, cancel_event=cancel_ev)
    assert rep.cancelled is True

    # 2) Travel distance estimation skips negative-EV <12cm pre-grasp hops
    d_short = estimate_cell_goto_travel_m("robot.goto((0.616, 0.292, 0.061)); robot.look('all')", (0.611, 0.236, 0.087))
    assert d_short is not None and d_short < 0.12
    d_long = estimate_cell_goto_travel_m("robot.goto((0.750, 0.158, 0.102)); robot.look('all')", (0.597, 0.155, 0.086))
    assert d_long is not None and d_long >= 0.12

    # 3) RoboDojo `both()` FK extraction for K=2
    fk_b = DuplexEpisodeRunner._estimate_target_fk(
        "both",
        (),
        {"left": {"xyz": (-0.22, -0.12, 0.88)}, "right": {"xyz": (0.24, -0.10, 0.88)}, "together": True},
    )
    assert fk_b["at"] == (0.24, -0.10, 0.88)
    tfk_b = estimate_cell_terminal_fk(
        "robot.both(left={'xyz':(-0.22,-0.12,0.88)}, right={'xyz':(0.24,-0.10,0.88)}); robot.look('head')",
        {},
    )
    assert tfk_b["at"] == (0.24, -0.10, 0.88)

    # 4) Symmetric warm-pool `--sim-socket` CLI argument verified
    ns = build_arg_parser().parse_args(
        ["--bench", "liberopro2", "--task", "libero_spatial_t0_base", "--seed", "152", "--out", "/tmp/o", "--sim-socket", "/tmp/lp2.sock"]
    )
    assert ns.sim_socket == "/tmp/lp2.sock"

    # 5) `estimate_cell_goto_travel_m` handles RoboDojo `both()` cleanly
    d_both = estimate_cell_goto_travel_m(
        "robot.both(left={'xyz':(-0.22,-0.12,0.88)}, right={'xyz':(0.24,-0.10,0.88)})",
        (0.0, -0.10, 0.88),
    )
    assert d_both is not None and abs(d_both - 0.24) < 1e-6


def test_wave4_never_launches_or_swaps_k2_on_measure_or_zero_motion_turn1(tmp_path: Path) -> None:
    """V-W4-1 regression: Turn 1 pure `measure(); measure(); look()` MUST launch 0 K=2 standbys and swap 0."""
    import numpy as np
    from hexashell.runtime.episode import Settings
    from hexashell.runtime.session import Session

    class _Turn1MeasureSession(Session):
        bench = "liberopro2"

        def __init__(self) -> None:
            self.info = {"task_name": "libero_spatial_t0_base", "eval_seed": 152}
            self.errors: List[str] = []
            self._over = False
            self._step = 0

        @property
        def over(self) -> bool:
            return self._over

        def open(self, rec) -> None:
            pass

        def close(self) -> None:
            pass

        def tools_text(self) -> str:
            return "robot.measure(q), robot.look()"

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "measure":
                return {"id": 1, "found": True, "center": (0.60, 0.20, 0.03)}
            if name == "look":
                self._over = True
                return None
            if name == "state":
                return {"at": (0.25, 0.0, 0.35), "angles": (90.0, 0.0, 0.0), "holding": False}
            return {}

        def card(self, settings) -> tuple[str, dict]:
            return "# Task card\nPick up the bowl.\n", {"task": "libero_spatial_t0_base"}

        def start_pictures(self) -> list[tuple[str, np.ndarray]]:
            return [("agentview", np.zeros((32, 32, 3), dtype=np.uint8))]

        @property
        def step(self) -> int:
            return self._step

        @property
        def step_limit(self) -> int:
            return 200

        @property
        def instruction(self) -> str:
            return "pick up the bowl"

        def over_text(self) -> str:
            return "Episode complete."

    script = tmp_path / "t1_measure.py"
    script.write_text(
        "b=robot.measure(('agentview',(384,300))); p=robot.measure(('agentview',(395,368))); robot.look('all')\n",
        encoding="utf-8",
    )
    rt = RoboDiveV2Runtime(
        IntegratedConfig(
            benchmark="liberopro2",
            mode="robodive_v2",
            clock_mode="official_stepped",
            reasoning_effort="high",
            eval_tier_tag="L0_REPLAY_MOCK",
        )
    )
    settings = Settings(
        model="gpt-6.2-astra",
        reasoning_effort="high",
        script=str(script),
        stream=False,
        depth=False,
        skills=False,
    )
    bd = rt.run_episode(_Turn1MeasureSession(), settings, tmp_path / "out")
    assert bd.k2_standby_launches == 0
    assert bd.k2_zero_wait_swaps == 0
    assert bd.overlap_saved_s == 0.0


def test_wave4b_k2_irreversible_release_ban_and_prompt_profiles(tmp_path: Path) -> None:
    """Verify #180/#181/#189 Wave-4B guards: K=2 bans irreversible release, 3-arm prompts strictly compliant."""
    import re
    import threading
    from robodive_v2.duplex.contracts import DryRunReport
    from robodive_v2.duplex.double_buffer import DoubleBufferCoordinator, StandbyCandidate
    from robodive_v2.duplex.engine import (
        ROBODIVE_V2_PROMPT_ARM_A,
        ROBODIVE_V2_PROMPT_ARM_B,
        ROBODIVE_V2_PROMPT_W5B_SWEET,
        ROBODIVE_V2_PROMPT_W5_LIGHT,
        ROBODIVE_V2_TWO_HANDS_API_NOTE,
        build_robodive_v2_harness_addendum,
    )
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.responses_gateway import ResponsesApiGateway
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
    from robodive_v2.duplex.stream_ast import (
        code_has_irreversible_release,
        code_has_partial_irreversible_release,
    )
    from robodive_v2.duplex.streaming_gateway import StreamingReply

    # 1) AST + partial irreversible release detection
    assert code_has_irreversible_release("robot.goto((0.5, 0.2, 0.1)); robot.gripper('open')") is True
    assert code_has_irreversible_release("robot.gripper('left', 'open')") is True
    assert code_has_irreversible_release("robot.gripper(1.0)") is True
    assert code_has_irreversible_release("robot.goto((0.5, 0.2, 0.1), grip='open')") is True
    assert code_has_irreversible_release("robot.both(left=dict(grip='open'), right=dict(by=(0,0,0.1)))") is True
    assert code_has_irreversible_release("robot.goto((0.5, 0.2, 0.1)); robot.gripper('close')") is False
    assert code_has_irreversible_release("robot.both(left=dict(xyz=(0.1,0.2,0.8)), right=dict(grip='close'))") is False
    assert code_has_partial_irreversible_release("robot.goto((0.5, 0.2, 0.1)); robot.gripper('open") is False
    assert code_has_partial_irreversible_release("robot.goto((0.5, 0.2, 0.1)); robot.gripper('open')") is True
    assert code_has_partial_irreversible_release("robot.both(left=dict(grip='open'") is True

    # 2) DoubleBufferCoordinator rejects K=2 standby containing irreversible release (both worker & swap)
    cfg = DuplexConfig(mode="robodive_v2")
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()
    db = DoubleBufferCoordinator(cfg, safety, tracker)
    try:
        bad_code = "robot.goto((0.50, 0.20, 0.12)); robot.gripper('open')"
        dummy_rep = StreamingReply(
            text="",
            calls=[{"id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": bad_code})}}],
            finish_reason="tool_calls",
            usage={"prompt": 10, "completion": 5, "cached": 0, "reasoning": 0},
        )
        ok_launch, _ = db.spawn_standby(
            planner_fn=lambda _m, _fk, _fb, _ev: (bad_code, dummy_rep, []),
            messages_snapshot=[{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
            predicted_start_fk={"at": (0.40, 0.10, 0.20)},
            remaining_est_s=2.0,
            progress_frac=0.3,
        )
        assert ok_launch is True
        dec = db.await_and_validate_swap({"at": (0.40, 0.10, 0.20)}, cell_ok=True)
        assert dec.accepted is False

        # Direct swap-time guard test (defense-in-depth)
        db._standby = StandbyCandidate(
            generation=safety.generation,
            code=bad_code,
            reply=dummy_rep,
            dry_run=DryRunReport(ok=True, est_duration_s=1.0, predicted_end_fk={"at": (0.50, 0.20, 0.12)}, provenance="pure_rgb_fk"),
            plan_started_mono=0.1,
            plan_ready_mono=0.2,
            predicted_start_fk={"at": (0.40, 0.10, 0.20)},
        )
        dec2 = db.await_and_validate_swap({"at": (0.40, 0.10, 0.20)}, cell_ok=True)
        assert dec2.accepted is False and dec2.reason == "k2_irreversible_release_blocked"
    finally:
        db.close()

    # 3) Prompt addenda strictly obey all 5 verifier redlines (#179/#183)
    forbidden_words = [
        "libero", "robodojo", "robotwin", "urai",
        "d01", "d02", "d03", "d05", "d07", "d08", "d09", "d10", "d11", "d16", "s15", "s18",
        "bowl", "plate", "mug", "drawer", "basket", "cloth", "book", "caddy",
        "cheese", "box", "doll", "cup", "bottle", "stove", "microwave", "cabinet",
    ]
    for name, txt in (
        ("w5b_sweet", ROBODIVE_V2_PROMPT_W5B_SWEET),
        ("w5_light", ROBODIVE_V2_PROMPT_W5_LIGHT),
        ("arm_a", ROBODIVE_V2_PROMPT_ARM_A),
        ("arm_b", ROBODIVE_V2_PROMPT_ARM_B),
        ("two_hands", ROBODIVE_V2_TWO_HANDS_API_NOTE),
    ):
        low = txt.lower()
        for fw in forbidden_words:
            assert re.search(rf"\b{re.escape(fw)}\b", low) is None, f"Forbidden word {fw!r} in {name}"

    assert build_robodive_v2_harness_addendum(prompt_profile="off", enable_compound_cell_prompt=True, two_hands=True) == ""
    assert build_robodive_v2_harness_addendum(prompt_profile="arm_a", enable_compound_cell_prompt=False, two_hands=True) == ""
    a_single = build_robodive_v2_harness_addendum(prompt_profile="w5_safe", enable_compound_cell_prompt=True, two_hands=False)
    b_dual = build_robodive_v2_harness_addendum(prompt_profile="w5_fast", enable_compound_cell_prompt=True, two_hands=True)
    assert "robot.both(" not in a_single
    assert "robot.both(" in b_dual
    assert "Turn 1" in b_dual
    # Regression for #200 Bug #1 & #220/#225: never teach `target.ok` or all-or-nothing `len(t.views) >= 2`;
    # teach exact `t.found`, `Move-First`, and `dry_run=True`!
    assert "target.ok" not in a_single and "target.ok" not in b_dual
    assert "len(t.views) >= 2" not in a_single and "len(t.views) >= 2" not in b_dual
    assert "t.found" in a_single and "dry_run=True" in a_single
    assert "t.found" in b_dual and "dry_run=True" in b_dual

    # 4) sync_baseline NEVER mutates system prompt; robodive_v2 appends statically once
    class _FakeConv:
        def __init__(self, sys_txt: str) -> None:
            self.messages = [{"role": "system", "content": sys_txt}, {"role": "user", "content": "hi"}]

    class _FakeRec:
        def __init__(self, d: Path) -> None:
            self.dir = d
            self.events: List[Dict[str, Any]] = []

        def event(self, ev: Dict[str, Any]) -> None:
            self.events.append(ev)

    class _FakeEp:
        def __init__(self, d: Path, two_hands: bool) -> None:
            self.conv = _FakeConv("BASE_SYS")
            self.rec = _FakeRec(d)
            self.s = type("S", (), {"two_hands": two_hands})()
            self.session = type("Sess", (), {"proxy": "both_proxy" if two_hands else "proxy"})()

    ep_sync = _FakeEp(tmp_path, two_hands=True)
    DuplexEpisodeRunner(DuplexConfig(mode="sync_baseline", prompt_profile="w4b_fast"))._maybe_append_streaming_harness_note(ep_sync)
    assert ep_sync.conv.messages[0]["content"] == "BASE_SYS"

    ep_v2 = _FakeEp(tmp_path, two_hands=True)
    DuplexEpisodeRunner(DuplexConfig(mode="robodive_v2", prompt_profile="w4b_fast"))._maybe_append_streaming_harness_note(ep_v2)
    assert ep_v2.conv.messages[0]["content"].startswith("BASE_SYS")
    assert "robot.both(" in ep_v2.conv.messages[0]["content"]
    assert any(e.get("kind") == "robodive_v2_harness_note" for e in ep_v2.rec.events)

    # 5) ResponsesApiGateway optional prompt_cache_key (OFF by default, only when explicitly enabled) + K=2 partial stdout
    gw_no_key = ResponsesApiGateway("https://example.invalid/v1", "k", "gpt-6.2-astra")
    gw_with_key = ResponsesApiGateway("https://example.invalid/v1", "k", "gpt-6.2-astra", prompt_cache_key="robodive-ep-123")
    try:
        b0 = gw_no_key.body([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], [])
        b1 = gw_with_key.body([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], [])
        assert "prompt_cache_key" not in b0
        assert b1.get("prompt_cache_key") == "robodive-ep-123"
    finally:
        gw_no_key.close()
        gw_with_key.close()

    from robodive_v2.duplex.engine import build_k2_standby_messages_snapshot
    from robodive_v2.duplex.stream_ast import count_non_dry_run_gotos
    from robodive_v2.integrated import config_from_args

    assert count_non_dry_run_gotos("robot.goto((0,0,0), dry_run=True); robot.goto(p1); robot.goto(p2)") == 2
    snap = build_k2_standby_messages_snapshot(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        inflight_call_id="c1",
        inflight_code="a=robot.measure('x'); print(a); robot.goto(a.center)",
        motion_name="goto",
        pred_fk={"at": (0.5, 0.2, 0.1)},
        partial_stdout="Thing#1 center (0.500, 0.200, 0.030)",
    )
    assert "Thing#1 center (0.500, 0.200, 0.030)" in snap[-1]["content"]

    ns_safe = build_arg_parser().parse_args(
        ["--bench", "liberopro2", "--task", "t", "--seed", "1", "--out", "/tmp/o", "--prompt-profile", "w4b_safe"]
    )
    ns_fast = build_arg_parser().parse_args(
        ["--bench", "liberopro2", "--task", "t", "--seed", "1", "--out", "/tmp/o", "--prompt-profile", "w4b_fast"]
    )
    assert config_from_args(ns_safe).to_duplex_config().enable_prompt_cache_key is False
    assert config_from_args(ns_fast).to_duplex_config().prompt_profile == "w4b_fast"


def test_wave5_doppio_frame_hub_bimanual_fk_arrival_gate_and_reasoning_replay(tmp_path: Path) -> None:
    """Verify all Wave-5 (#214/#221/#223/#224) fixes: Turn-2+ prefetch, hot_swap K=2 cancel,
    bimanual matching-arm FK, Arrival Consistency Gate, HysteresisVisionWindow, and symmetric reasoning replay.
    """
    from robodive_v2.duplex.contracts import DisturbanceEvent, DryRunReport
    from robodive_v2.duplex.double_buffer import DoubleBufferCoordinator, StandbyCandidate, _fk_within_tolerance
    from robodive_v2.duplex.engine import DuplexEpisodeRunner, LatestFrameHub
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.responses_gateway import ResponsesApiGateway
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
    from robodive_v2.duplex.stream_ast import count_non_dry_run_gotos
    from robodive_v2.duplex.streaming_gateway import StreamingReply
    from robodive_v2.perception.thing_cache import PrefetchRequest as PercReq, SpeculativePerceptionPrefetcher

    # 1) LatestFrameHub keeps Turn-2+ speculative SAM 3 prefetches alive after motion invalidation!
    hub = LatestFrameHub()
    pf = SpeculativePerceptionPrefetcher(worker_fn=lambda r: ({"ok": r.query}, 0.01))
    try:
        assert hub.current_seq() == 1
        assert pf.prefetch_perception(PercReq(req_id="t1", query="obj_a", op_kind="measure", frame_id=hub.current_seq(), mono_ts=time.monotonic())) is True
        end_fid = hub.advance_after_motion(sim_step=30, generation=1)
        pf.invalidate_before(end_fid + 1)
        assert end_fid == 1 and hub.current_seq() == 2
        # Turn-2 prefetch MUST NOT be silently dropped (was frame_id=0 < 2 before Wave-5!)
        assert pf.prefetch_perception(PercReq(req_id="t2", query="obj_b", op_kind="measure", frame_id=hub.current_seq(), mono_ts=time.monotonic())) is True
        res_t2 = pf.consume_prefetched("obj_b", min_frame_id=2, op_kind="measure", timeout_s=1.0)
        assert res_t2 == ({"ok": "obj_b"}, 0.01)
    finally:
        pf.close()

    # 2) Wrapper-aware `count_non_dry_run_gotos` catches `def go(p): return robot.goto(p); go(p1); go(p2)`
    wrap_code = "def go(p):\n    return robot.goto(p)\ngo(p1)\ngo(p2)\n"
    assert count_non_dry_run_gotos(wrap_code) == 2

    # 3) Bimanual matching-arm FK check compares right-to-right (NOT right-to-left!)
    pred_r = {"at": (0.24, -0.10, 0.88), "arm": "right"}
    act_both = {
        "at": (-0.22, -0.12, 0.88),  # default picked left arm
        "arm": "left",
        "arms": {
            "left": {"at": (-0.22, -0.12, 0.88)},
            "right": {"at": (0.242, -0.101, 0.881)},
        },
    }
    ok_b, why_b = _fk_within_tolerance(pred_r, act_both, pos_tol_m=0.035, rot_tol_deg=15.0)
    assert ok_b is True, why_b

    # 4) Arrival Consistency Gate accepts `approx_compound` cells without brittle FK drift rejection,
    #    while `hot_swap` disturbance cancels inflight K=2 and propagates generation!
    cfg = DuplexConfig(mode="robodive_v2")
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()
    db = DoubleBufferCoordinator(cfg, safety, tracker)
    try:
        good_code = "robot.goto((0.50, 0.20, 0.25))"
        rep = StreamingReply(
            text="",
            calls=[{"id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": good_code})}}],
            finish_reason="tool_calls",
            usage={"prompt": 10, "completion": 5, "cached": 0, "reasoning": 0},
        )
        db._standby = StandbyCandidate(
            generation=safety.generation,
            code=good_code,
            reply=rep,
            dry_run=DryRunReport(ok=True, est_duration_s=1.0, predicted_end_fk={"at": (0.5, 0.2, 0.25)}, provenance="pure_rgb_fk"),
            plan_started_mono=0.1,
            plan_ready_mono=0.2,
            predicted_start_fk={"at": (0.10, 0.10, 0.10), "approx_compound": True},
        )
        # Wave-9e Codex #3 P0-1: even `approx_compound` MUST NEVER bypass large 43cm FK drift!
        dec = db.await_and_validate_swap(
            {"at": (0.50, 0.20, 0.25)}, cell_ok=True, arrival_consistency_ok=True
        )
        assert dec.accepted is False and "fk_pos_drift" in dec.reason
        # Matching pose within tolerance commits cleanly
        db._standby = StandbyCandidate(
            generation=safety.generation,
            code=good_code,
            reply=rep,
            dry_run=DryRunReport(ok=True, est_duration_s=1.0, predicted_end_fk={"at": (0.5, 0.2, 0.25)}, provenance="pure_rgb_fk"),
            plan_started_mono=0.3,
            plan_ready_mono=0.4,
            predicted_start_fk={"at": (0.50, 0.20, 0.25), "approx_compound": True},
        )
        dec2 = db.await_and_validate_swap(
            {"at": (0.505, 0.201, 0.249)}, cell_ok=True, arrival_consistency_ok=True
        )
        assert dec2.accepted is True and dec2.reason == "committed"
    finally:
        db.close()

    # hot_swap invalidates K=2 and bumps generation
    gen_seen: List[int] = []

    class _FakeHook:
        def on_generation_change(self, g: int, turn_id=None) -> None:
            gen_seen.append(g)

    runner = DuplexEpisodeRunner(DuplexConfig(mode="robodive_v2"), live_sys1_hook=_FakeHook())
    try:
        g0 = runner.safety.generation
        ev = DisturbanceEvent(
            event_id=1, generation=g0, frame_id=1, mono_ts=1.0,
            kind="target_moved", displacement_m=0.05, confidence=0.95,
        )
        rcpt = runner.handle_disturbance(ev)
        assert rcpt.action_taken == "hot_swap"
        assert runner.safety.generation > g0
        assert gen_seen and gen_seen[-1] == runner.safety.generation
    finally:
        runner.double_buffer.close()

    # 5) HysteresisVisionWindow is OFF by default (V-W5-5 #241: preserves symmetric 90->60 window),
    #    and when explicitly enabled applies ONLY in robodive_v2 (14->4 single-arm, 36->16 dual-arm)
    class _ConvStub:
        def __init__(self) -> None:
            self.images_max = 90
            self.images_low = 60

    class _RecStub:
        def event(self, _e) -> None:
            pass

    ep_def = type("Ep", (), {"conv": _ConvStub(), "s": type("S", (), {"two_hands": False})(), "session": type("Sess", (), {"proxy": "proxy"})(), "rec": _RecStub()})()
    DuplexEpisodeRunner(DuplexConfig(mode="robodive_v2"))._maybe_apply_hysteresis_vision_window(ep_def)
    assert ep_def.conv.images_max == 90 and ep_def.conv.images_low == 60

    ep_s = type("Ep", (), {"conv": _ConvStub(), "s": type("S", (), {"two_hands": False})(), "session": type("Sess", (), {"proxy": "proxy"})(), "rec": _RecStub()})()
    DuplexEpisodeRunner(DuplexConfig(mode="sync_baseline", enable_hysteresis_vision_window=True))._maybe_apply_hysteresis_vision_window(ep_s)
    assert ep_s.conv.images_max == 90 and ep_s.conv.images_low == 60

    ep_1 = type("Ep", (), {"conv": _ConvStub(), "s": type("S", (), {"two_hands": False})(), "session": type("Sess", (), {"proxy": "proxy"})(), "rec": _RecStub()})()
    DuplexEpisodeRunner(DuplexConfig(mode="robodive_v2", enable_hysteresis_vision_window=True))._maybe_apply_hysteresis_vision_window(ep_1)
    assert ep_1.conv.images_max == 14 and ep_1.conv.images_low == 4

    ep_2 = type("Ep", (), {"conv": _ConvStub(), "s": type("S", (), {"two_hands": True})(), "session": type("Sess", (), {"proxy": "both_proxy"})(), "rec": _RecStub()})()
    DuplexEpisodeRunner(DuplexConfig(mode="robodive_v2", enable_hysteresis_vision_window=True))._maybe_apply_hysteresis_vision_window(ep_2)
    assert ep_2.conv.images_max == 36 and ep_2.conv.images_low == 16

    # 6) Symmetric `--preserve-reasoning-output`: OFF by default, includes reasoning.encrypted_content & replays output when ON
    gw_off = ResponsesApiGateway("https://example.invalid/v1", "k", "gpt-6.2-astra", preserve_reasoning_output=False)
    gw_on = ResponsesApiGateway("https://example.invalid/v1", "k", "gpt-6.2-astra", preserve_reasoning_output=True)
    try:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": "{\"code\":\"x=1\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        b_off = gw_off.body(msgs, [])
        assert "include" not in b_off
        gw_on.record_assistant_output(
            0,
            [
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "ENC_BLOB"},
                {"type": "function_call", "call_id": "c1", "name": "python", "arguments": "{\"code\":\"x=1\"}"},
            ],
        )
        b_on = gw_on.body(msgs, [])
        assert b_on.get("include") == ["reasoning.encrypted_content"]
        assert any(it.get("type") == "reasoning" and it.get("encrypted_content") == "ENC_BLOB" for it in b_on["input"])
    finally:
        gw_off.close()
        gw_on.close()


def test_wave6_duplex_interrupt_tail_soft_hold_and_invalidate_all() -> None:
    """Verify Wave-6 (#263/#264) duplex_core upgrades: explicit interrupt tail marker,
    1-2 frame soft-freeze `hold(may_act=False)` / `release_hold()`, and `invalidate_all()`.
    """
    import threading
    from robodive_v2.duplex.double_buffer import DoubleBufferCoordinator
    from robodive_v2.duplex.engine import StatementExecOutcome, StreamedCellExecutor
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.safety_boundary import (
        ExecutedStatementLedger,
        ExecutedStatementRecord,
        SafetyBoundaryController,
    )

    # 1) Explicit interrupt tail marker in ExecutedStatementLedger
    ledger = ExecutedStatementLedger(cell_id=7)
    ledger.record(ExecutedStatementRecord(index=1, code="m = robot.goto((0.5, 0.2, 0.2))", status="executed"))
    ledger.record(ExecutedStatementRecord(index=2, code="g = robot.gripper('close')", status="preempted", error="target_moved"))
    ledger.record(ExecutedStatementRecord(index=3, code="robot.goto((0.5, 0.2, 0.3))", status="skipped_after_preempt"))
    txt = ledger.format_for_system2()
    assert "(interrupted after 1/3 statements; remaining NOT executed)" in txt

    # 2) Soft-freeze `hold(may_act=False)` pauses next AST statement cleanly without aborting
    cfg = DuplexConfig(mode="robodive_v2")
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()
    ran_times: List[float] = []

    def _run_stmt(code: str) -> StatementExecOutcome:
        ran_times.append(time.monotonic())
        return StatementExecOutcome(output=f"ran:{code.strip()}\n")

    ex = StreamedCellExecutor(
        cell_id=1,
        run_statement=_run_stmt,
        config=cfg,
        safety=safety,
        tracker=tracker,
    )
    ex.hold(may_act=False)
    ex.start()
    t0 = time.monotonic()
    ex.on_arg_delta('{"code": "x = 1\\ny = 2"}')
    time.sleep(0.05)
    assert len(ran_times) == 0, "Statement should remain soft-frozen while hold(may_act=False)"
    ex.release_hold()
    out, led = ex.finish_stream(time.monotonic())
    assert len(ran_times) == 2
    assert ran_times[0] - t0 >= 0.045
    assert led.executed_count == 2 and led.interrupted_reason is None

    # 3) `invalidate_all()` alias works cleanly
    db = DoubleBufferCoordinator(cfg, safety, tracker)
    try:
        g0 = safety.generation
        db.invalidate_all("action_failed_in_cell")
        assert safety.generation == g0 + 1
    finally:
        db.close()


def test_wave6b_adaptive_effort_router_and_dual_protocol_override() -> None:
    """Verify rev 439 AdaptiveEffortRouter guardrails, downward-only ceiling, dual-protocol
    (`/v1/responses` + `/v1/chat/completions`) thread-safe effort override, `w6b_gold` prompt,
    and CLI/XPL master switch (`--adaptive-effort off` / `sync_baseline` lock).
    """
    from robodive_v2.duplex.effort_router import (
        AdaptiveEffortRouter,
        EffortRoutingContext,
        clamp_effort_downward,
    )
    from robodive_v2.duplex.engine import (
        ROBODIVE_V2_PROMPT_W6B_GOLD,
        build_robodive_v2_harness_addendum,
    )
    from robodive_v2.duplex.streaming_gateway import StreamingGatewayAdapter
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config
    from robodive_v2.integrated import IntegratedConfig, build_arg_parser, config_from_args

    # 1) Downward-only clamp never escalates above ceiling
    assert clamp_effort_downward("xhigh", ceiling="high") == "high"
    assert clamp_effort_downward("medium", ceiling="high") == "medium"
    assert clamp_effort_downward("low", ceiling="xhigh") == "low"

    # 2) Fixed mode strictly locks every call (including K=2) to base_effort
    r_fixed = AdaptiveEffortRouter(mode="fixed", base_effort="high")
    assert r_fixed.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=3)).effort == "high"
    assert r_fixed.select_effort(EffortRoutingContext(turn_index=2, is_k2_standby=True)).effort == "high"

    # 3) adaptive_safe: K=2 floors at medium on xhigh (ER-10 #364, no 3-tier cliff) and low on high;
    # Turn 1 / unmeasured(<2) / all anomalies / urgency / verify_finish -> full ceiling
    r_safe = AdaptiveEffortRouter(mode="adaptive_safe", base_effort="xhigh", periodic_full_check_interval=3)
    assert r_safe.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=3)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, is_k2_standby=True)).effort == "medium"
    r_safe_h = AdaptiveEffortRouter(mode="adaptive_safe", base_effort="high", periodic_full_check_interval=3)
    assert r_safe_h.select_effort(EffortRoutingContext(turn_index=1, is_k2_standby=True)).effort == "low"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=1)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=2, prev_had_error=True)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=2, prev_disturbance=True)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=2, prev_grasp_empty=True)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=2, prev_motion_not_clean=True)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=2, prev_had_contact_zoom=True)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=2, prev_had_unlocalized_or_rough=True)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=2, low_budget_urgency=True)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=1, measured_thing_count=2, verify_finish_escalation=True)).effort == "xhigh"
    # Wave-11d (#843/#844): anomaly/disturbance/error/empty-grasp/verify_finish locks episode in LOCKED_BASE until reset_episode()
    assert r_safe.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=False)).effort == "xhigh"
    r_safe.reset_episode()

    # Clean localized turns downshift to medium and trigger periodic full-effort check after interval;
    # Wave-8c P1-6: holding lock decoupled to arm capability (`not is_bimanual`) rather than effort tier!
    assert r_safe_h.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=True, is_bimanual=False)).effort == "high"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=True, is_bimanual=False)).effort == "xhigh"
    assert r_safe.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=True, is_bimanual=True)).effort == "medium"
    clean_ctx = EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=False)
    for _ in range(3):
        dec = r_safe.select_effort(clean_ctx)
        assert dec.effort == "medium" and not dec.escalated
        r_safe.record_call(dec.effort, is_k2_standby=False, escalated=dec.escalated, latency_s=2.1)
    dec_periodic = r_safe.select_effort(clean_ctx)
    assert dec_periodic.effort == "xhigh" and dec_periodic.escalated and dec_periodic.reason == "periodic_full_effort_check"
    r_safe.record_call(dec_periodic.effort, is_k2_standby=False, escalated=True, latency_s=6.0)
    r_safe.record_call("low", is_k2_standby=True, escalated=False, latency_s=1.2)
    r_safe.record_verify_finish_intercept()
    tel = r_safe.telemetry_dict()
    assert tel["effort_call_counts"] == {"low": 1, "medium": 3, "xhigh": 1}
    assert abs(sum(tel["effort_ratios"].values()) - 1.0) < 1e-3
    assert tel["effort_latency_mean_s"]["low"] == 1.2
    assert tel["verify_finish_intercepts"] == 1

    # 4) adaptive_fast routes clean localized turns to low, and locks sticky LOCKED_BASE after first anomaly (#843/#844)
    r_fast = AdaptiveEffortRouter(mode="adaptive_fast", base_effort="high")
    # Turn 1 normal explore stays high WITHOUT locking LOCKED_BASE
    assert r_fast.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=0)).effort == "high"
    assert r_fast.select_effort(clean_ctx).effort == "low"
    # First BLOCKED / disturbance / hard_anomaly / grasp_empty / error / instruction_change locks LOCKED_BASE
    for trigger_name, trig_kwargs in (
        ("prev_motion_not_clean", {"prev_motion_not_clean": True}),
        ("prev_hard_anomaly", {"prev_hard_anomaly": True}),
        ("prev_disturbance", {"prev_disturbance": True}),
        ("prev_grasp_empty", {"prev_grasp_empty": True}),
        ("prev_had_error", {"prev_had_error": True}),
        ("prev_instruction_changed", {"prev_instruction_changed": True}),
        ("verify_finish_escalation", {"verify_finish_escalation": True}),
    ):
        rf = AdaptiveEffortRouter(mode="adaptive_fast", base_effort="high")
        assert rf.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=0)).effort == "high"
        assert rf.select_effort(clean_ctx).effort == "low", f"{trigger_name}: clean turn before anomaly should be low"
        dec_trig = rf.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, **trig_kwargs))
        assert dec_trig.effort == "high" and dec_trig.escalated, f"{trigger_name}: trigger turn must be high"
        # Next turn after clean look() / retract MUST remain locked at high (no snap-back to low!)
        dec_after = rf.select_effort(EffortRoutingContext(turn_index=3, measured_thing_count=2, holding_now=False))
        assert dec_after.effort == "high" and dec_after.reason == "locked_base_for_episode", f"{trigger_name}: must stay locked"
        assert rf.telemetry_dict()["final_phase"] == "locked_base"
        # K=2 standby also respects LOCKED_BASE
        assert rf.select_effort(EffortRoutingContext(turn_index=4, is_k2_standby=True)).effort == "high"
        # reset_episode() restores clean routing
        rf.reset_episode()
        assert rf.select_effort(clean_ctx).effort == "low"

    # 5) StreamingGatewayAdapter thread-safe effort override on BOTH Chat Completions & Responses payloads
    seen_bodies: List[Dict[str, Any]] = []

    def _fake_stream(body: Dict[str, Any]):
        seen_bodies.append(dict(body))
        return [
            json.dumps({"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}),
            "[DONE]",
        ]

    cfg_high = DuplexConfig(mode="robodive_v2", pinned_reasoning_effort="high")
    adapter = StreamingGatewayAdapter(None, config=cfg_high, stream_factory=_fake_stream)
    rep_low = adapter.ask_streaming([], [], deadline=time.monotonic() + 5.0, reasoning_effort_override="low")
    assert rep_low.reasoning_effort == "low"
    assert seen_bodies[-1].get("reasoning_effort") == "low"
    # Downward clamp: requesting xhigh under high ceiling clamps to high!
    rep_clamp = adapter.ask_streaming([], [], deadline=time.monotonic() + 5.0, reasoning_effort_override="xhigh")
    assert rep_clamp.reasoning_effort == "high"
    assert seen_bodies[-1].get("reasoning_effort") == "high"

    # Verify Responses API body dict mutation-free override
    resp_body: Dict[str, Any] = {"model": "gpt-6.2-astra", "input": [], "reasoning": {"effort": "high"}}
    StreamingGatewayAdapter._apply_effort_to_body(resp_body, "low")
    assert resp_body["reasoning"] == {"effort": "low"}
    chat_body: Dict[str, Any] = {"model": "gpt-6.2-astra-tag", "messages": [], "reasoning_effort": "high"}
    StreamingGatewayAdapter._apply_effort_to_body(chat_body, "medium")
    assert chat_body["reasoning_effort"] == "medium"

    # 6) w6b_gold prompt addendum: unobstructed wrist guard, zero t.ok / task/object leakage
    add = build_robodive_v2_harness_addendum(prompt_profile="w6b_gold", enable_compound_cell_prompt=True, two_hands=False)
    assert add == ROBODIVE_V2_PROMPT_W6B_GOLD
    assert "unobstructed wrist view" in add
    for forbidden in ("book", "caddy", "bowl", "drawer", "libero", "robodojo", "target.ok", "t.ok` without"):
        assert forbidden not in add.lower()

    # 7) CLI master switch (--adaptive-effort off / --effort-routing adaptive_safe) & sync_baseline lock
    ap = build_arg_parser()
    a_off = config_from_args(ap.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--adaptive-effort", "off", "--prompt-profile", "w6b_gold"]))
    assert a_off.effort_routing_mode == "fixed" and a_off.prompt_profile == "w6b_gold"
    a_sync = config_from_args(ap.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--mode", "sync_baseline", "--effort-routing", "adaptive_fast"]))
    assert a_sync.to_duplex_config().effort_routing_mode == "fixed"
    assert a_sync.metadata_dict()["switches"]["effort_routing_mode"] == "fixed"

    # 8) RoboDojo XPL config loader
    rd_cfg = build_robodojo_integrated_config({"robodive_effort_routing_mode": "adaptive_safe", "robodive_prompt_profile": "w6b_gold"})
    assert rd_cfg.effort_routing_mode == "adaptive_safe" and rd_cfg.prompt_profile == "w6b_gold"


def test_wave7_effort_v2_k2_gate_stuck_detector_and_gateway_hardening() -> None:
    """Verify all Wave-7 duplex_core upgrades:
    1) Surgical `classify_stdout_unlocalized` (ignores benign <20mm `⚠`, catches >=20mm / not found / rough).
    2) `adaptive_v2_safe` OnlineLatencyWindow break-even gate (LIBERO stays high; RoboDojo enters medium)
       + short-code turn-inflation breaker + K=2 overlap & consecutive-reject circuit breaker.
    3) `EmbodiedStuckDetector` (repeated failure at 2cm pose, A-B oscillation, resume watermark, 0 tax on clean).
    4) `ResponsesApiGateway.strip_corrupted_reasoning_from_error` + `x-litellm-session-id` sticky header.
    5) `validate_k2_draft_ast`, `_compact_cell_error`, `_format_compact_post_motion_state`, and anchored `hold()`.
    """
    from robodive_v2.duplex.effort_router import (
        AdaptiveEffortRouter,
        EffortRoutingContext,
        OnlineLatencyWindow,
        classify_stdout_unlocalized,
    )
    from robodive_v2.duplex.engine import (
        _compact_cell_error,
        _format_compact_post_motion_state,
    )
    from robodive_v2.duplex.responses_gateway import ResponsesApiGateway
    from robodive_v2.duplex.stream_ast import validate_k2_draft_ast
    from robodive_v2.duplex.stuck_detector import EmbodiedStuckDetector

    # 1) Surgical stdout unlocalized classifier (eliminates benign single-view / <20mm `⚠` false escalations)
    assert classify_stdout_unlocalized("Thing(center=(0.1,0.2,0.3), views=1 ⚠ 12mm)") is False
    assert classify_stdout_unlocalized("Thing(center=(0.1,0.2,0.3) ⚠ 24mm ray mismatch)") is True
    assert classify_stdout_unlocalized("Thing(not found)") is True
    assert classify_stdout_unlocalized("Move(BLOCKED)") is True

    # 2) adaptive_v2_safe OnlineLatencyWindow break-even + K=2 true-overlap & consecutive-reject gate
    lw = OnlineLatencyWindow(maxlen=16)
    for _ in range(4):
        lw.observe("high", 4.6)
        lw.observe("medium", 4.0)  # gain=0.6s < 1.2s -> LIBERO auto-stays high!
        lw.observe("xhigh", 12.0)  # gain=8.0s >= 1.2s -> RoboDojo enters monotonic medium!
        lw.observe("low", 2.8)

    r_lp2 = AdaptiveEffortRouter(mode="adaptive_v2_safe", base_effort="high", latency_window=lw)
    clean_ctx = EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=False, prev_code_len=240, prev_motion_calls=2)
    assert r_lp2.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=True)).reason == "holding_precision_base"
    dec_lp2 = r_lp2.select_effort(clean_ctx)
    assert dec_lp2.effort == "high" and "insufficient_latency_gain" in dec_lp2.reason

    # K=2 overlap gate rejects 2.0s short hops (< 2.8+0.5=3.3s), accepts 6.0s long moves, trips after 2 rejects
    ok_short, _, why_short = r_lp2.should_spawn_k2(2.0, holding_now=False, stream_done=True)
    assert not ok_short and "k2_skip_no_overlap" in why_short
    ok_hold, _, why_hold = r_lp2.should_spawn_k2(8.0, holding_now=True, stream_done=False)
    assert not ok_hold and why_hold == "k2_skip_holding_midstream"
    ok_long, k2_e, _ = r_lp2.should_spawn_k2(6.0, holding_now=False, stream_done=True)
    assert ok_long and k2_e == "low"
    r_lp2.record_k2_outcome(accepted=False)
    r_lp2.record_k2_outcome(accepted=False)
    ok_trip, _, why_trip = r_lp2.should_spawn_k2(10.0, holding_now=False, stream_done=True)
    assert not ok_trip and why_trip == "k2_skip_consecutive_rejects"

    # RoboDojo xhigh enters monotonic CRUISE_DOWN(medium) cleanly & K=2 floors at medium (no 3-tier low cliff!)
    r_rd = AdaptiveEffortRouter(mode="adaptive_v2_safe", base_effort="xhigh", latency_window=lw)
    ok_rd_k2, rd_k2_e, _ = r_rd.should_spawn_k2(10.0, holding_now=False, stream_done=True)
    assert ok_rd_k2 and rd_k2_e == "medium"
    r_rd.record_call("xhigh", latency_s=12.0)
    dec_rd1 = r_rd.select_effort(clean_ctx)
    assert dec_rd1.effort == "medium" and dec_rd1.reason == "enter_cruise_medium"
    r_rd.record_call("medium", latency_s=4.0)
    # Turn-inflation breaker: 2 consecutive shrunk 1-motion turns lock back to xhigh
    shrunk_ctx = EffortRoutingContext(turn_index=3, measured_thing_count=2, prev_code_len=60, prev_motion_calls=1)
    assert r_rd.select_effort(shrunk_ctx).effort == "medium"  # streak=1
    dec_brk = r_rd.select_effort(shrunk_ctx)  # streak=2 -> trip!
    assert dec_brk.effort == "xhigh" and dec_brk.reason == "turn_inflation_breaker"

    # 3) EmbodiedStuckDetector: zero overhead on clean; catches repeated blocked at 2cm pose & A-B oscillation
    sd = EmbodiedStuckDetector(repeat_failure_nudge=2)
    v_clean = sd.observe(turn_idx=1, call_names=("goto",), fk_after={"at": (0.1, 0.2, 0.3), "holding": False}, had_motion=True, had_error=False, hard_anomaly=False, grasp_empty=False, no_effect=False, not_executed=False)
    assert not v_clean.is_stuck and v_clean.notice == ""
    sd.observe(turn_idx=2, call_names=("goto",), fk_after={"at": (0.10, 0.20, 0.30), "holding": False}, had_motion=True, had_error=False, hard_anomaly=True, grasp_empty=False, no_effect=False, not_executed=False)
    v_rep = sd.observe(turn_idx=3, call_names=("goto",), fk_after={"at": (0.104, 0.198, 0.302), "holding": False}, had_motion=True, had_error=False, hard_anomaly=True, grasp_empty=False, no_effect=False, not_executed=False)
    assert v_rep.is_stuck and v_rep.pattern == "repeated_failure_at_pose" and "[loop_notice]" in v_rep.notice
    sd.mark_resumed()
    # A-B-A-B oscillation
    sd.observe(turn_idx=4, call_names=("goto",), fk_after={"at": (0.10, 0.20, 0.30)}, had_motion=True, had_error=False, hard_anomaly=True, grasp_empty=False, no_effect=False, not_executed=False)
    sd.observe(turn_idx=5, call_names=("goto",), fk_after={"at": (0.20, 0.20, 0.30)}, had_motion=True, had_error=False, hard_anomaly=False, grasp_empty=False, no_effect=False, not_executed=False)
    sd.observe(turn_idx=6, call_names=("goto",), fk_after={"at": (0.10, 0.20, 0.30)}, had_motion=True, had_error=False, hard_anomaly=True, grasp_empty=False, no_effect=False, not_executed=False)
    v_ab = sd.observe(turn_idx=7, call_names=("goto",), fk_after={"at": (0.20, 0.20, 0.30)}, had_motion=True, had_error=False, hard_anomaly=False, grasp_empty=False, no_effect=False, not_executed=False)
    assert v_ab.is_stuck and v_ab.pattern == "ab_oscillation" and "[loop_notice]" in v_ab.notice

    # 4) ResponsesApiGateway corrupted encrypted_content stripper + sticky session header
    gw = ResponsesApiGateway("http://127.0.0.1:9", "k", "gpt-6.2-astra", prompt_cache_key="sess-42", preserve_reasoning_output=True)
    try:
        assert gw._http.headers.get("x-litellm-session-id") == "sess-42"
        gw.record_assistant_output(0, [{"type": "reasoning", "id": "rs_bad99", "encrypted_content": "ENC"}, {"type": "function_call", "call_id": "c1", "name": "python", "arguments": "{}"}])
        removed = gw.strip_corrupted_reasoning_from_error("400 invalid_encrypted_content for item rs_bad99")
        assert removed == 1
        assert len(gw._preserved_outputs[0]) == 1 and gw._preserved_outputs[0][0]["type"] == "function_call"
    finally:
        gw.close()

    # 5) K=2 draft AST sanity check, compact error & post-motion state footer
    assert validate_k2_draft_ast("m = robot.goto((0.1, 0.2, 0.3))")[0] is True
    assert validate_k2_draft_ast("t = robot.measure('box')\nif t.ok: robot.goto(t.center)")[0] is False
    assert validate_k2_draft_ast("robot.goto((float('nan'), 0.2, 0.3))")[0] is False
    tb = 'Traceback (most recent call last):\n  File "/repo/hexashell/runtime/kernel.py", line 42, in run\n    exec(code)\n  File "<cell>", line 2, in <module>\n    x = 1 / 0\nZeroDivisionError: division by zero'
    compact = _compact_cell_error(tb)
    assert "/hexashell/" not in compact and "ZeroDivisionError" in compact
    assert "holding=True" in _format_compact_post_motion_state({"at": (0.1, -0.2, 0.3), "holding": True})


def test_wave7b_codex_p0_bug_fixes() -> None:
    """Verify all 4 Codex P0 duplex_core bug fixes (#379):
    Bug 1: `extract_cell_motion_ops` + fail-closed `Sys0ToDuplexBridge.dry_run_cell` on empty/opaque K=2 ops.
    Bug 2: `_measured_targets` `center_xyz` field + live tracked world position in 3D drift check.
    Bug 3: Runtime `k2_block_irreversible_release` guard catching hidden helper-wrapped `gripper('open')` & `both(grip='open')`.
    Bug 4: `RealtimeHoldStillTicker` `is_busy` stays alive across motion & continues ticking during K=2 tail waits.
    """
    import pytest
    from robodive_v2.duplex.engine import DuplexDispatchInterceptor, RealtimeHoldStillTicker
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
    from robodive_v2.duplex.stream_ast import extract_cell_motion_ops
    from robodive_v2.integrated import IntegratedConfig, RoboDiveV2Runtime

    # Bug 1: real literal op extraction + fail-closed dry_run_cell on unparseable K=2 ops
    ops = extract_cell_motion_ops(
        "robot.goto((0.1, -0.2, 0.3), dry_run=True)\n"
        "robot.goto((0.2, 0.0, 0.25))\n"
        "robot.both(left=dict(xyz=(0.1, 0.2, 0.8)), right={'by': (0.0, 0.0, -0.05)})\n"
    )
    assert len(ops) == 3
    assert ops[0]["xyz"] == (0.2, 0.0, 0.25)
    assert ops[1]["arm"] == "left" and ops[1]["xyz"] == (0.1, 0.2, 0.8)
    assert ops[2]["arm"] == "right" and ops[2]["by"] == (0.0, 0.0, -0.05)
    assert extract_cell_motion_ops("my_helper_fn(target)") == []

    rt = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    try:
        rep_fail = rt.sys0_bridge.dry_run_cell([{"code": "my_helper()"}], {"at": (0.2, 0.0, 0.3)}, {"provenance": "pure_rgb_fk"})
        assert rep_fail.ok is False and rep_fail.reason_code == "unparseable_k2_ops"
        rep_empty = rt.sys0_bridge.dry_run_cell([], {"at": (0.2, 0.0, 0.3)}, {"provenance": "pure_rgb_fk"})
        assert rep_empty.ok is False and rep_empty.reason_code == "unparseable_k2_ops"
    finally:
        rt.close()

    # Bug 3: Runtime K=2 irreversible release guard catches helper-wrapped gripper('open') & both(grip='open')
    cfg = DuplexConfig(mode="robodive_v2")
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()
    called: List[str] = []

    def _raw_disp(name: str, args: tuple, kwargs: dict):
        called.append(name)
        return "ok"

    ic = DuplexDispatchInterceptor(_raw_disp, config=cfg, safety=safety, tracker=tracker)
    ic.k2_block_irreversible_release = True
    with pytest.raises(RuntimeError, match="irreversible"):
        ic.dispatch("gripper", ("open",), {})
    with pytest.raises(RuntimeError, match="irreversible"):
        ic.dispatch("gripper", (1.0,), {})
    with pytest.raises(RuntimeError, match="irreversible"):
        ic.dispatch("both", (), {"left": {"grip": "open"}})
    assert called == []
    # Safe close/goto still allowed during K=2
    assert ic.dispatch("gripper", ("close",), {}) == "ok"
    assert called == ["gripper"]
    ic.k2_block_irreversible_release = False
    assert ic.dispatch("gripper", ("open",), {}) == "ok"

    # Bug 4: Unified 20 Hz ticker survives `is_busy=True` motion phases and resumes ticking on wait!
    busy = [True]
    ticks = [0]
    tk = RealtimeHoldStillTicker(
        lambda: ticks.__setitem__(0, ticks[0] + 1),
        hz=100.0,
        stop_cond=lambda: False,
        is_busy=lambda: busy[0],
    )
    tk.start()
    try:
        time.sleep(0.04)
        assert ticks[0] == 0, "Must NOT tick while is_busy() is True"
        busy[0] = False
        time.sleep(0.06)
        assert ticks[0] >= 2, f"Expected ticker to resume ticking after is_busy cleared, got {ticks[0]}"
    finally:
        tk.stop()


def test_wave8_phase2_opt_in_ablation_switches() -> None:
    """Verify Phase-2 opt-in switches (`--motion-mode v3` per V-Ruling #349, `w8_fast`) default OFF
    and are strictly ignored in `sync_baseline`.
    """
    from robodive_v2.duplex.engine import ROBODIVE_V2_PROMPT_W8_FAST, build_robodive_v2_harness_addendum
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config
    from robodive_v2.integrated import build_arg_parser, config_from_args

    ap = build_arg_parser()
    # Default off
    a_def = config_from_args(ap.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x"]))
    assert a_def.robodojo_motion_profile is None
    # Opt-in v3 in robodive_v2, strictly ignored in sync_baseline
    a_v3 = config_from_args(ap.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--motion-mode", "v3", "--prompt-profile", "w8_fast"]))
    assert a_v3.robodojo_motion_profile == "v3" and a_v3.prompt_profile == "w8_fast"
    a_sync = config_from_args(ap.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--mode", "sync_baseline", "--motion-mode", "v3"]))
    assert a_sync.robodojo_motion_profile is None
    assert a_sync.metadata_dict()["switches"]["robodojo_motion_profile"] is None

    rd_v3 = build_robodojo_integrated_config({"robodive_motion_mode": "v3", "robodive_prompt_profile": "w8_fast"})
    assert rd_v3.robodojo_motion_profile == "v3" and rd_v3.prompt_profile == "w8_fast"
    rd_sync = build_robodojo_integrated_config({"robodive_mode": "sync_baseline", "robodive_motion_mode": "v3"})
    assert rd_sync.robodojo_motion_profile is None

    add = build_robodive_v2_harness_addendum(prompt_profile="w8_fast", enable_compound_cell_prompt=True, two_hands=False)
    assert add == ROBODIVE_V2_PROMPT_W8_FAST
    for forbidden in ("book", "caddy", "bowl", "drawer", "libero", "robodojo", "target.ok"):
        assert forbidden not in add.lower()

    # Phase-2 `--late-turn-frac`, `--enable-checkpoint-tracker`, `--checkpoint-tracker-url`,
    # `--enable-carry-receptacle-tracking`: default OFF/0.50, strictly ignored in sync_baseline,
    # and cleanly wired into `LiveSimSys1Hook` & `RoboDiveV2Runtime` in `robodive_v2`.
    from robodive_v2.integrated import RoboDiveV2Runtime

    assert a_def.effort_late_turn_frac == 0.50
    assert a_def.enable_checkpoint_mask_tracker is False
    assert a_def.checkpoint_tracker_url is None
    assert a_def.enable_carry_receptacle_tracking is False

    a_p2 = config_from_args(
        ap.parse_args(
            [
                "--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x",
                "--late-turn-frac", "0.80",
                "--enable-checkpoint-tracker",
                "--checkpoint-tracker-url", "http://127.0.0.1:18771",
                "--enable-carry-receptacle-tracking",
            ]
        )
    )
    assert a_p2.effort_late_turn_frac == 0.80
    assert a_p2.to_duplex_config().effort_late_turn_frac == 0.80
    assert a_p2.enable_checkpoint_mask_tracker is True
    assert a_p2.checkpoint_tracker_url == "http://127.0.0.1:18771"
    assert a_p2.enable_carry_receptacle_tracking is True

    rt_p2 = RoboDiveV2Runtime(a_p2)
    try:
        assert rt_p2.live_sys1_hook.enable_checkpoint_mask_tracker is True
        assert rt_p2.live_sys1_hook.enable_carry_receptacle_tracking is True
        assert rt_p2.live_sys1_hook.checkpoint_tracker is not None
        assert rt_p2.live_sys1_hook.checkpoint_tracker.base_url == "http://127.0.0.1:18771"
        assert rt_p2.live_sys1_hook.checkpoint_tracker.timeout_s >= 1.5
        assert rt_p2.live_sys0_hook.cfg.enable_pre_open_chase is True
    finally:
        rt_p2.close()

    rt_def = RoboDiveV2Runtime(a_def)
    try:
        assert rt_def.live_sys0_hook.cfg.enable_pre_open_chase is False
    finally:
        rt_def.close()

    a_p2_sync = config_from_args(
        ap.parse_args(
            [
                "--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x",
                "--mode", "sync_baseline",
                "--enable-checkpoint-tracker",
                "--checkpoint-tracker-url", "http://127.0.0.1:18771",
                "--enable-carry-receptacle-tracking",
            ]
        )
    )
    rt_sync = RoboDiveV2Runtime(a_p2_sync)
    try:
        assert rt_sync.live_sys1_hook.enable_checkpoint_mask_tracker is False
        assert rt_sync.live_sys1_hook.enable_carry_receptacle_tracking is False
        assert rt_sync.live_sys1_hook.checkpoint_tracker is None
        assert rt_sync.live_sys0_hook.cfg.enable_pre_open_chase is False
        sw = a_p2_sync.metadata_dict()["switches"]
        assert sw["checkpoint_mask_tracker"] is False and sw["carry_receptacle_tracking"] is False
    finally:
        rt_sync.close()

    rd_ltf = build_robodojo_integrated_config({"robodive_late_turn_frac": "0.80"})
    assert rd_ltf.effort_late_turn_frac == 0.80

    # Wave-8 Fix-1..4 (#456/#458):
    # 1) Merged sys0@e369dd0 keeps overhead_blocked OFF and reactive-only pull ramp <= 350 steps
    assert rt_p2.live_sys0_hook.cfg.enable_overhead_blocked_guard is False
    assert rt_p2.live_sys0_hook.cfg.compliant_pull_reactive_only_step_limit == 350
    # 2) Both w6b_gold and w8_fast explicitly guard `dest.found and not dest.warning` (Codex P1-6)
    from robodive_v2.duplex.engine import DuplexEpisodeRunner, ROBODIVE_V2_PROMPT_W6B_GOLD
    assert "dest.found and not dest.warning" in ROBODIVE_V2_PROMPT_W6B_GOLD
    assert "dest.found and not dest.warning" in ROBODIVE_V2_PROMPT_W8_FAST
    # 3) Reactive HTTP 413 recovery: ZERO premature trimming on normal turns (bytes_max stays 10 MiB),
    #    and when 413 actually fires, trims relative to live_counts()[1] so oldest unpinned images drop cleanly!
    class _ByteConv:
        def __init__(self, live_bytes: int = 2_100_000) -> None:
            self.bytes_max = 10_000_000
            self._live_bytes = live_bytes
            self.trimmed = 0
        def live_counts(self):
            return (12, self._live_bytes)
        def wire(self):
            return [{"role": "user", "content": "x" * max(100, self._live_bytes // 1000)}]
        def trim(self):
            if self._live_bytes > self.bytes_max:
                self.trimmed += 4
                self._live_bytes = int(self.bytes_max * 0.7)
                return [2, 3, 4, 5]
            return []
    ep_413 = type("Ep", (), {"conv": _ByteConv(2_100_000)})()
    dropped = DuplexEpisodeRunner._recover_from_413_payload_too_large(ep_413)
    assert dropped == 4
    assert ep_413.conv.bytes_max == int(2_100_000 * 0.75)
    assert ep_413.conv._live_bytes < 1_500_000
    # 4) Arm-capability decoupled holding unlock (Codex P1-6): is_bimanual=True unlocks medium + midstream K=2;
    #    is_bimanual=False locks holding_precision_base regardless of base_effort!
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext, OnlineLatencyWindow
    lw8 = OnlineLatencyWindow(maxlen=8)
    for _ in range(3):
        lw8.observe("xhigh", 13.0)
        lw8.observe("medium", 5.5)
    r_xh = AdaptiveEffortRouter(mode="adaptive_v2_safe", base_effort="xhigh", latency_window=lw8)
    assert r_xh.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=True, is_bimanual=False)).effort == "xhigh"
    assert r_xh.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=True, is_bimanual=True)).effort == "medium"
    ok_xh_k2, eff_xh_k2, _ = r_xh.should_spawn_k2(12.0, holding_now=True, stream_done=False, is_bimanual=True)
    assert ok_xh_k2 and eff_xh_k2 == "medium"
    ok_1arm_k2, _, why_1arm_k2 = r_xh.should_spawn_k2(12.0, holding_now=True, stream_done=False, is_bimanual=False)
    assert not ok_1arm_k2 and why_1arm_k2 == "k2_skip_holding_midstream"

    # Wave-8b Fix-A (#482/#483): PureVarSnapshotTracker + read-only variable/vector K=2 op resolution
    # (strictly fail-closed on unknown vars / arbitrary function calls!)
    from robodive_v2.duplex.stream_ast import PureVarSnapshotTracker, extract_cell_motion_ops
    vt = PureVarSnapshotTracker()
    vt.update_from_code(
        "t = robot.measure('handle')\n"
        "xy = (-0.25, 0.10)\n"
        "z = 0.84\n"
        "p_left = (*xy, z + 0.04)\n",
        measured_targets={"a1": {"query": "handle", "center_xyz": (0.12, -0.08, 0.80)}},
    )
    ops_var = extract_cell_motion_ops(
        "p_above = (t.center[0], t.center[1], t.center[2] + 0.10)\n"
        "robot.goto('left', p_left)\n"
        "robot.both(left=dict(xyz=p_above), right={'by': (0.0, 0.0, -0.05)})\n",
        env_snapshot=vt.snapshot(),
    )
    assert len(ops_var) == 3
    assert ops_var[0]["arm"] == "left" and abs(ops_var[0]["xyz"][2] - 0.88) < 1e-6
    assert ops_var[1]["arm"] == "left" and abs(ops_var[1]["xyz"][2] - 0.90) < 1e-6
    assert ops_var[2]["arm"] == "right" and ops_var[2]["by"] == (0.0, 0.0, -0.05)
    # Strictly fail-closed on arbitrary function call or unknown variable!
    assert extract_cell_motion_ops("robot.goto('left', mystery_fn(p_left))", env_snapshot=vt.snapshot()) == []
    assert extract_cell_motion_ops("robot.goto('left', unknown_var)", env_snapshot=vt.snapshot()) == []

    # Wave-8b Fix-B (#482/#483): xhigh long-episode backoff_stage decays after 2 clean cruise turns
    # and raises permanent lock threshold to 6 (does NOT lock after 3 sporadic bumps!).
    clean_xh = EffortRoutingContext(turn_index=3, measured_thing_count=2, holding_now=True, is_bimanual=True)
    bump_xh = EffortRoutingContext(turn_index=4, measured_thing_count=2, prev_hard_anomaly=True, is_bimanual=True)
    for _ in range(4):
        assert r_xh.select_effort(bump_xh).effort == "xhigh"
        # Wait out cooldown + re-enter cruise + 2 clean cruise turns to decay backoff_stage!
        for _ in range(8):
            r_xh.select_effort(clean_xh)
    assert r_xh.select_effort(clean_xh).effort == "medium"


def test_wave8c_codex_p0_store_laptop_numpy_413_and_tracker_config() -> None:
    """Verify ALL Wave-8c Codex P0/P1 fixes (#497):
    1) P0-1 (`store_laptop` negative regression): foreground helper `gripper('right','open')` + `home()`
       immediately invalidates standby (`foreground_runtime_release`), `approx_compound` rejects holding
       state change (`right:True->False`), AND `k2_block_irreversible_release` blocks `goto(..., grip='open')`!
    2) P1-1: `robot.both(left=dict(by=np.array([0.12, 0., 0.])))` never crashes on ndarray truthiness and
       computes matching per-arm travel without cross-arm mixing.
    3) P0-5: `StreamingGatewayAdapter` raises typed 413 immediately without repeating request in fallback.
    4) P1-3: `RoboDiveV2Runtime` rejects inconsistent tracker switches without `--checkpoint-tracker-url`.
    """
    import numpy as np
    import pytest
    from robodive_v2.duplex.contracts import DryRunReport
    from robodive_v2.duplex.double_buffer import DoubleBufferCoordinator, StandbyCandidate
    from robodive_v2.duplex.engine import DuplexDispatchInterceptor, DuplexEpisodeRunner
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
    from robodive_v2.duplex.streaming_gateway import StreamingGatewayAdapter, StreamingReply
    from robodive_v2.integrated import IntegratedConfig, RoboDiveV2Runtime

    # 1) P0-1: store_laptop helper-release invalidation + approx_compound holding check + goto(grip='open') block
    cfg = DuplexConfig(mode="robodive_v2")
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()
    db = DoubleBufferCoordinator(cfg, safety, tracker)
    try:
        muts: List[Tuple[str, str]] = []
        ic = DuplexDispatchInterceptor(
            lambda n, a, kw: "ok",
            config=cfg,
            safety=safety,
            tracker=tracker,
            on_runtime_state_mutation=lambda k, arm: (muts.append((k, arm)), db.invalidate_all(f"foreground_runtime_{k}")),
        )
        # Runtime block on embedded `goto('right', ..., grip='open')` during K=2!
        ic.k2_block_irreversible_release = True
        with pytest.raises(RuntimeError, match="irreversible"):
            ic.dispatch("goto", ("right", (0.20, -0.10, 0.91)), {"grip": "open"})
        with pytest.raises(RuntimeError, match="irreversible"):
            ic.dispatch("goto", ("right", (0.20, -0.10, 0.91)), {"grip": 0.9})
        ic.k2_block_irreversible_release = False

        # Replicate store_laptop sequence: standby was planned while right arm held object #1,
        # then foreground helper executes `gripper('right', 'open')` + `home()`.
        rep = StreamingReply(text="", calls=[], finish_reason="tool_calls", usage={})
        db._standby = StandbyCandidate(
            generation=safety.generation,
            code="robot.goto('right', (0.253, -0.177, 0.85))",
            reply=rep,
            dry_run=DryRunReport(ok=True, est_duration_s=2.0, predicted_end_fk={}, provenance="pure_rgb_fk"),
            plan_started_mono=1.0,
            plan_ready_mono=2.0,
            predicted_start_fk={
                "approx_compound": True,
                "holding": True,
                "arms": {"left": {"holding": False}, "right": {"holding": True}},
            },
        )
        # Foreground helper calls open + home -> standby MUST be invalidated immediately!
        ic.dispatch("gripper", ("right", "open"), {})
        ic.dispatch("home", (), {})
        assert ic.saw_runtime_release_in_cell is True and ic.saw_runtime_home_in_cell is True
        assert ("release", "right") in muts and ("home", "all") in muts
        assert db.has_standby_or_inflight is False

        # Even if a standby somehow survived, approx_compound MUST STILL reject holding state change!
        db._standby = StandbyCandidate(
            generation=safety.generation,
            code="robot.goto('right', (0.253, -0.177, 0.85))",
            reply=rep,
            dry_run=DryRunReport(ok=True, est_duration_s=2.0, predicted_end_fk={}, provenance="pure_rgb_fk"),
            plan_started_mono=3.0,
            plan_ready_mono=4.0,
            predicted_start_fk={
                "approx_compound": True,
                "holding": True,
                "arms": {"left": {"holding": False}, "right": {"holding": True}},
            },
        )
        dec = db.await_and_validate_swap(
            {"holding": False, "arms": {"left": {"holding": False}, "right": {"holding": False}}},
            cell_ok=True,
            arrival_consistency_ok=True,
        )
        assert dec.accepted is False and "holding_state_changed" in dec.reason
    finally:
        db.close()

    # 2) P1-1: NumPy array in `both(left=dict(by=np.array(...)))` computes matching-arm distance cleanly
    runner = DuplexEpisodeRunner(cfg)
    try:
        captured: List[Dict[str, Any]] = []
        ic2 = DuplexDispatchInterceptor(lambda n, a, kw: "ok", config=cfg, safety=runner.safety, tracker=runner.tracker)
        runner._on_async_cruise_inner(
            "both",
            (),
            {"left": {"by": np.array([0.12, 0.0, 0.0])}},
            ep=type("Ep", (), {"conv": object()})(),
            inflight_ctx={"code": "robot.both(left=dict(by=v))", "consecutive_k2_swaps": 0},
            interceptor=ic2,
            get_current_fk=lambda: {
                "holding": False,
                "arms": {"left": {"at": (-0.25, 0.0, 0.85)}, "right": {"at": (0.25, 0.0, 0.85)}},
            },
            k2_blocked_by_code=lambda _c: False,
            is_non_idempotent_contact_impulse=lambda *_a: False,
            launch_k2_if_clear=lambda _n, _a, kw, _fk: captured.append(kw),
        )
        assert len(captured) == 1
        # 0.12m * 25.0 s/m = 3.0s (NOT 0.50m cross-arm!)
        assert abs(float(captured[0]["_est_duration_s"]) - 3.0) < 1e-6
    finally:
        runner.double_buffer.close()

    # 3) P0-5: StreamingGatewayAdapter raises typed 413 immediately WITHOUT calling fallback_gateway.ask()
    from hexashell.runtime.llm import GatewayError
    fallback_called = [0]

    class _Resp413:
        status_code = 413
        headers = {"content-type": "application/json"}
        def read(self) -> bytes:
            return b'{"error":{"code":"request_body_too_large"}}'

    class _Ctx413:
        def __enter__(self):
            return _Resp413()
        def __exit__(self, *a):
            return False

    class _FakeGw413:
        url = "http://127.0.0.1:9/v1/chat/completions"
        stream = True
        reasoning_effort = "high"
        request_timeout_s = 30.0
        class _http:
            @staticmethod
            def stream(*a, **kw):
                return _Ctx413()
        def body(self, msgs, tools, tc=None):
            return {"model": "gpt-6.2-astra", "messages": msgs}
        def ask(self, *a, **kw):
            fallback_called[0] += 1
            raise AssertionError("fallback ask() MUST NOT be called on HTTP 413!")

    ad = StreamingGatewayAdapter(_FakeGw413(), config=cfg)
    with pytest.raises(GatewayError, match="413"):
        ad.ask_streaming([], [], deadline=time.monotonic() + 5.0)
    assert fallback_called[0] == 0

    # 4) P1-3: RoboDiveV2Runtime rejects tracker switch without URL
    with pytest.raises(ValueError, match="checkpoint-tracker-url"):
        RoboDiveV2Runtime(
            IntegratedConfig(
                benchmark="liberopro2",
                mode="robodive_v2",
                enable_checkpoint_mask_tracker=True,
                checkpoint_tracker_url=None,
            )
        )

    # 5) Wave-8d: `adaptive_med_escalate` (clean medium -> 2-turn base_effort recovery on anomaly, never low)
    #    and `w8d_concise` prompt (zero forbidden task/object words, inline dry_run, no look-only turns)
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext
    from robodive_v2.duplex.engine import ROBODIVE_V2_PROMPT_W8D_CONCISE, build_robodive_v2_harness_addendum
    from robodive_v2.integrated import build_arg_parser, config_from_args

    rm = AdaptiveEffortRouter(mode="adaptive_med_escalate", base_effort="high")
    assert rm.select_effort(EffortRoutingContext(turn_index=0)).effort == "medium"
    assert rm.select_effort(EffortRoutingContext(turn_index=1, prev_hard_anomaly=True)).effort == "high"
    assert rm.select_effort(EffortRoutingContext(turn_index=2)).effort == "high"  # hold 1
    assert rm.select_effort(EffortRoutingContext(turn_index=3)).effort == "high"  # hold 2
    assert rm.select_effort(EffortRoutingContext(turn_index=4)).effort == "medium"  # resumed clean!

    add_c = build_robodive_v2_harness_addendum(prompt_profile="w8d_concise", enable_compound_cell_prompt=True, two_hands=False)
    assert add_c == ROBODIVE_V2_PROMPT_W8D_CONCISE
    for forbidden in ("book", "caddy", "bowl", "drawer", "libero", "robodojo", "target.ok"):
        assert forbidden not in add_c.lower()
    ap = build_arg_parser()
    ns_d = config_from_args(
        ap.parse_args(
            ["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--prompt-profile", "w8d_concise", "--adaptive-effort", "adaptive_med_escalate"]
        )
    )
    assert ns_d.prompt_profile == "w8d_concise" and ns_d.effort_routing_mode == "adaptive_med_escalate"

    # Wave-8g: `w8d_rd_concise` prompt profile (#572/#573) — strictly general, zero task/object/benchmark names,
    # opt-in default OFF and ignored in sync_baseline.
    from robodive_v2.duplex.engine import ROBODIVE_V2_PROMPT_W8D_RD_CONCISE
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config

    add_rd = build_robodive_v2_harness_addendum(prompt_profile="w8d_rd_concise", enable_compound_cell_prompt=True, two_hands=True)
    assert ROBODIVE_V2_PROMPT_W8D_RD_CONCISE in add_rd and "robot.both(" in add_rd
    for forbidden in ("book", "caddy", "bowl", "drawer", "libero", "robodojo", "screw", "xylophone", "charger", "laptop", "target.ok"):
        assert forbidden not in ROBODIVE_V2_PROMPT_W8D_RD_CONCISE.lower()
    rd_g = build_robodojo_integrated_config({"robodive_prompt_profile": "w8d_rd_concise"})
    assert rd_g.prompt_profile == "w8d_rd_concise"
    assert rd_g.to_duplex_config().enable_k2_double_buffer is False  # Wave-9 RoboDojo K=2 default OFF
    rd_g_sync = build_robodojo_integrated_config({"robodive_mode": "sync_baseline", "robodive_prompt_profile": "w8d_rd_concise"})
    assert rd_g_sync.to_duplex_config().prompt_profile == "off"


def test_wave9_codex2_hardening_all_p0_p1() -> None:
    """Wave-9 Codex Audit #2 regression tests covering P0-A, P0-2, P0-1(A/B/C), P0-5, P1-2,
    effort_router LOCKED_BASE stickiness, sequential extract_cell_motion_ops, and compaction safety.
    """
    from types import SimpleNamespace
    from robodive_v2.duplex.contracts import DuplexConfig, PreemptReceipt
    from robodive_v2.duplex.double_buffer import (
        DoubleBufferCoordinator,
        StandbyCandidate,
        _fk_within_tolerance,
    )
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext, RouterPhase
    from robodive_v2.duplex.engine import (
        DuplexDispatchInterceptor,
        DuplexEpisodeRunner,
        ROBODIVE_V2_PROMPT_W9_CONCISE_SAFE,
        ROBODIVE_V2_PROMPT_W9B_CONCISE_FAST,
        ROBODIVE_V2_PROMPT_W9C_TWO_PHASE,
        ROBODIVE_V2_PROMPT_W9G_GOLD_INLINE,
        build_robodive_v2_harness_addendum,
    )
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.responses_gateway import ResponsesApiGateway
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
    from robodive_v2.duplex.stream_ast import code_has_irreversible_release, extract_cell_motion_ops
    from robodive_v2.integrated import IntegratedConfig, RoboDiveV2Runtime, build_arg_parser, config_from_args

    # 0) Wave-9 `w9_concise_safe` prompt profile: zero forbidden task/object/benchmark words
    add_w9 = build_robodive_v2_harness_addendum(
        prompt_profile="w9_concise_safe", enable_compound_cell_prompt=True, two_hands=False
    )
    assert add_w9 == ROBODIVE_V2_PROMPT_W9_CONCISE_SAFE
    for forbidden in ("book", "caddy", "bowl", "basket", "pudding", "drawer", "mug", "libero", "robodojo", "target.ok"):
        assert forbidden not in add_w9.lower()
    ns_w9 = config_from_args(
        build_arg_parser().parse_args(
            ["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--prompt-profile", "w9_concise_safe"]
        )
    )
    assert ns_w9.prompt_profile == "w9_concise_safe" and ns_w9.effective_k2_double_buffer() is False

    # 0b) Wave-9b `w9b_concise_fast` prompt profile (#599): zero forbidden words, explicit `not dest.found` gate
    #     first + inline `d2 = robot.measure(dest)` instead of forced turn-splitting `robot.look()`
    add_w9b = build_robodive_v2_harness_addendum(
        prompt_profile="w9b_concise_fast", enable_compound_cell_prompt=True, two_hands=False
    )
    assert add_w9b == ROBODIVE_V2_PROMPT_W9B_CONCISE_FAST
    assert "not dest.found" in add_w9b and "robot.measure(dest)" in add_w9b
    for forbidden in ("book", "caddy", "bowl", "basket", "pudding", "drawer", "mug", "libero", "robodojo", "target.ok"):
        assert forbidden not in add_w9b.lower()
    ns_w9b = config_from_args(
        build_arg_parser().parse_args(
            ["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--prompt-profile", "w9b_concise_fast"]
        )
    )
    assert ns_w9b.prompt_profile == "w9b_concise_fast" and ns_w9b.effective_k2_double_buffer() is False

    # 0c) Wave-9c `w9c_two_phase` prompt profile (#612): zero forbidden words, Phase-1 stop above dest
    #     with fresh overhead look() + Phase-2 direct single-cell descend->open
    add_w9c = build_robodive_v2_harness_addendum(
        prompt_profile="w9c_two_phase", enable_compound_cell_prompt=True, two_hands=False
    )
    assert add_w9c == ROBODIVE_V2_PROMPT_W9C_TWO_PHASE
    assert "not dest.found" in add_w9c and "Phase 1" in add_w9c and "Phase 2" in add_w9c
    for forbidden in ("book", "caddy", "bowl", "basket", "pudding", "drawer", "mug", "libero", "robodojo", "target.ok"):
        assert forbidden not in add_w9c.lower()
    ns_w9c = config_from_args(
        build_arg_parser().parse_args(
            ["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--prompt-profile", "w9c_two_phase"]
        )
    )
    assert ns_w9c.prompt_profile == "w9c_two_phase" and ns_w9c.effective_k2_double_buffer() is False

    # 0d) Wave-9g `w9g_gold_inline` prompt profile (#672): verbatim `w6b_gold` Rule 1 & 3 + inline dry_run Rule 2,
    #     strictly zero task/object/benchmark words and K2=OFF default
    add_w9g = build_robodive_v2_harness_addendum(
        prompt_profile="w9g_gold_inline", enable_compound_cell_prompt=True, two_hands=False
    )
    assert add_w9g == ROBODIVE_V2_PROMPT_W9G_GOLD_INLINE
    assert "dest.found and not dest.warning" in add_w9g and "dry_run=True).ok" in add_w9g
    for forbidden in ("book", "caddy", "bowl", "basket", "pudding", "drawer", "mug", "libero", "robodojo", "target.ok"):
        assert forbidden not in add_w9g.lower()
    ns_w9g = config_from_args(
        build_arg_parser().parse_args(
            ["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--prompt-profile", "w9g_gold_inline"]
        )
    )
    assert ns_w9g.prompt_profile == "w9g_gold_inline" and ns_w9g.effective_k2_double_buffer() is False

    # 1) P0-A: Move.notes slip detection & unexpected holding: True->False transition (NO .dropped attr!)
    import threading
    cfg = DuplexConfig(enable_k2_double_buffer=True)
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2", clock_mode="official_stepped")
    tracker.start_episode()
    mutations: List[Tuple[str, str]] = []
    fk_state = {"holding": True, "at": (0.2, 0.0, 0.3)}

    def _raw_slip_dispatch(op: str, args: tuple, kwargs: dict):
        if op == "goto":
            fk_state["holding"] = False
            return SimpleNamespace(
                reached=True,
                blocked=False,
                notes=["the fingers closed fully: what they held slipped out - look where it went"],
            )
        return "ok"

    ic = DuplexDispatchInterceptor(
        _raw_slip_dispatch,
        config=cfg,
        safety=safety,
        tracker=tracker,
        get_current_fk=lambda: dict(fk_state),
        on_runtime_state_mutation=lambda kind, arm: mutations.append((kind, arm)),
    )
    ic.dispatch("goto", ((0.3, 0.0, 0.3),), {})
    assert ic.saw_runtime_slip_in_cell is True
    assert ic.last_motion_clean is False
    assert ic.last_turn_hard_anomaly is True
    assert ic.last_slip_abort_reason is not None and "carry_slip_detected" in ic.last_slip_abort_reason
    assert ("slip", "single") in mutations

    # Intentional release (`goto(..., grip='open')`) must NOT falsely fire carry_slip_detected
    ic.reset_cell_flags()
    fk_state["holding"] = True

    def _raw_rel_dispatch(op: str, args: tuple, kwargs: dict):
        fk_state["holding"] = False
        return SimpleNamespace(reached=True, blocked=False, notes=[])

    ic._raw_dispatch = _raw_rel_dispatch
    ic.dispatch("goto", ((0.3, 0.0, 0.3),), {"grip": "open"})
    assert ic.saw_runtime_slip_in_cell is False
    assert ic.saw_runtime_release_in_cell is True

    # Wave-9d (#624/#625): thin-walled grasp (`width_m < 0.012m`) MUST NOT trigger P0-A cell abort,
    # while solid object grasp (`width_m >= 0.012m`) MUST still abort immediately!
    ic.reset_cell_flags()
    fk_state["holding"] = False

    def _raw_thin_dispatch(op: str, args: tuple, kwargs: dict):
        if op == "gripper":
            fk_state["holding"] = True
            return SimpleNamespace(holding=True, width_m=0.008, notes=[])
        if op == "goto":
            fk_state["holding"] = False
            return SimpleNamespace(
                reached=True,
                blocked=False,
                notes=["the fingers closed fully: what they held slipped out - look where it went"],
            )
        return "ok"

    ic._raw_dispatch = _raw_thin_dispatch
    ic.dispatch("gripper", ("close",), {})
    assert ic.last_grasp_width_m_by_arm.get("single") == 0.008
    ic.dispatch("goto", ((0.3, 0.0, 0.3),), {})
    assert ic.saw_runtime_slip_in_cell is False
    assert ic.last_slip_abort_reason is None
    assert ic._slip_blind_block_active is False

    # Solid object (`width_m = 0.045m >= 0.012m`): MUST abort immediately!
    ic.reset_cell_flags()

    def _raw_solid_dispatch(op: str, args: tuple, kwargs: dict):
        if op == "gripper":
            fk_state["holding"] = True
            return SimpleNamespace(holding=True, width_m=0.045, notes=[])
        if op == "goto":
            fk_state["holding"] = False
            return SimpleNamespace(
                reached=True,
                blocked=False,
                notes=["the fingers closed fully: what they held slipped out - look where it went"],
            )
        return "ok"

    ic._raw_dispatch = _raw_solid_dispatch
    ic.dispatch("gripper", ("close",), {})
    ic.dispatch("goto", ((0.3, 0.0, 0.3),), {})
    assert ic.saw_runtime_slip_in_cell is True
    assert ic.last_slip_abort_reason is not None and "carry_slip_detected" in ic.last_slip_abort_reason
    assert ic._slip_blind_block_active is True

    # 2) P0-1 (A): holding-only `arms` dict MUST NOT bypass top-level `at` 30cm mismatch!
    ok_fk, why_fk = _fk_within_tolerance(
        {"at": (0.10, 0.00, 0.20), "holding": True, "arms": {"left": {"holding": True}}},
        {"at": (0.40, 0.00, 0.20), "holding": True, "arms": {"left": {"at": (0.40, 0.00, 0.20), "holding": True}}},
        pos_tol_m=0.05,
        rot_tol_deg=15.0,
    )
    assert ok_fk is False and "fk_pos_drift" in why_fk
    ok_miss, why_miss = _fk_within_tolerance(
        {"at": (0.10, 0.00, 0.20)},
        {"holding": False},
        pos_tol_m=0.05,
        rot_tol_deg=15.0,
    )
    assert ok_miss is False and why_miss == "missing_actual_fk_pos"

    # 3) P0-1 (B): `grip='opened'`, numeric `0.08` (> 0.05), and `arc(..., grip=...)` ALL caught!
    for op_name, args_t, kw_d in (
        ("gripper", ("opened",), {}),
        ("gripper", (0.08,), {}),
        ("goto", ((0.2, 0.0, 0.2),), {"grip": "opened"}),
        ("goto", ((0.2, 0.0, 0.2),), {"grip": 0.08}),
        ("arc", (), {"grip": "open"}),
        ("arc", (), {"grip": 0.10}),
    ):
        has_open, _has_close, _arm = DuplexDispatchInterceptor._classify_runtime_grip_ops(op_name, args_t, kw_d)
        assert has_open is True, f"Missed open for {(op_name, args_t, kw_d)}"
    assert code_has_irreversible_release("robot.gripper('opened')") is True
    assert code_has_irreversible_release("robot.gripper(0.08)") is True
    assert code_has_irreversible_release("robot.arc(via=(0.1,0,0.2), to=(0.2,0,0.2), grip='open')") is True
    assert code_has_irreversible_release("robot.goto((0.2,0,0.2), grip=0.04)") is False

    # 4) Effort Router: `LOCKED_BASE` must NEVER demote back to `BASE_WARM` on a later hard anomaly!
    er = AdaptiveEffortRouter(mode="adaptive_v2_safe", base_effort="xhigh")
    er.select_effort(EffortRoutingContext(turn_index=1, verify_finish_escalation=True))
    assert er._phase == RouterPhase.LOCKED_BASE
    er.select_effort(EffortRoutingContext(turn_index=2, prev_hard_anomaly=True))
    assert er._phase == RouterPhase.LOCKED_BASE

    # 5) Sequential `extract_cell_motion_ops`: reassigned variables evaluate in execution order,
    #    and unresolvable/dynamic motion calls fail closed (`return []`)!
    ops_seq = extract_cell_motion_ops(
        "p = (0.9, 0.0, 0.2)\nrobot.goto(p)\np = (0.4, 0.0, 0.2)\nrobot.goto(p)\n"
    )
    assert len(ops_seq) == 2
    assert ops_seq[0]["xyz"] == (0.9, 0.0, 0.2)
    assert ops_seq[1]["xyz"] == (0.4, 0.0, 0.2)
    assert extract_cell_motion_ops("p = (0.4, 0.0, 0.2)\np = dynamic_fn()\nrobot.goto(p)\n") == []
    assert extract_cell_motion_ops("robot.goto((0.4, 0.0, 0.2))\nrobot.goto(unknown_var)\n") == []

    # 6) P0-2: Production-path `RoboDiveV2Runtime._on_live_preempt` & `_consume_pending_live_receipt`
    #    populate full provenance & reject missing/mismatched arm, anchor_id, episode_uid, or grasp_rev!
    rt = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    try:
        # Arm a synthetic track so has_active_track() and _get_active_anchor_id() are live
        rt.runner.active_session = SimpleNamespace(step=12)
        rt.live_sys1_hook._ckpt_track_meta = {"anchor_id": "target_A", "active": True}
        rt.motion_monitor._target = SimpleNamespace(anchor_id="target_A")
        sig = SimpleNamespace(
            kind="target_moved",
            arm="single",
            frame_id=5,
            sim_step=12,
            generation=rt.runner.safety.generation,
            mono_ts=time.monotonic(),
            anchor_id="target_A",
            displacement_m=0.05,
            delta_xyz_m=(0.05, 0.0, 0.0),
            new_target_xyz=None,
            occluded=False,
            obstacle_aabb_world=None,
            obstacle_provenance="pure_rgb_triangulation",
            confidence=0.95,
        )
        rec = rt._on_live_preempt(sig)
        assert rec is not None and rec.accepted is True
        assert rec.episode_uid == rt.live_sys0_hook._episode_uid and rec.episode_uid != ""
        assert rec.arm == "single" and rec.anchor_id == "target_A"
        assert rec.grasp_rev == 0 and rec.goal_rev == 0 and rec.obs_step == 12
        # Wrong arm rejected fail-closed:
        assert rt._consume_pending_live_receipt(arm="right") is None
        # Re-insert and verify wrong anchor_id rejected fail-closed:
        rt._pending_pre_commit_receipts["single"] = (rec, time.monotonic())
        rt.live_sys1_hook._ckpt_track_meta = {"anchor_id": "target_B", "active": True}
        assert rt._consume_pending_live_receipt(arm="single") is None
        # Matching anchor & arm succeeds:
        rt.live_sys1_hook._ckpt_track_meta = {"anchor_id": "target_A", "active": True}
        rt._pending_pre_commit_receipts["single"] = (rec, time.monotonic())
        popped = rt._consume_pending_live_receipt(arm="single")
        assert popped is not None and popped.anchor_id == "target_A" and popped.episode_uid == rec.episode_uid
        # Empty/unpopulated provenance receipt rejected fail-closed:
        bare = PreemptReceipt(accepted=True, action_taken="hot_swap", deferred_commit_lock=False, preempt_latency_ms=0.2)
        rt._pending_pre_commit_receipts["single"] = (bare, time.monotonic())
        assert rt._consume_pending_live_receipt(arm="single") is None
    finally:
        rt.close()

    # 7) P1-2: DoubleBuffer timeout cancels inflight cancel_ev and records k2_discard waste!
    db = DoubleBufferCoordinator(cfg, safety, tracker)
    try:
        cancel_seen = [False]
        gate_ev = threading.Event()

        def _slow_planner(_msgs, _fk, _fb, cancel_ev):
            gate_ev.wait(timeout=1.0)
            cancel_seen[0] = cancel_ev.is_set()
            return None

        ok_sp, _ = db.spawn_standby(
            planner_fn=_slow_planner,
            messages_snapshot=[{"role": "user", "content": "hi"}],
            predicted_start_fk={"at": (0.2, 0.0, 0.2)},
            remaining_est_s=10.0,
            progress_frac=0.2,
        )
        assert ok_sp is True
        dec_to = db.await_and_validate_swap({"at": (0.2, 0.0, 0.2)}, cell_ok=True, timeout_s=0.05)
        gate_ev.set()
        time.sleep(0.05)
        assert dec_to.accepted is False and dec_to.reason == "standby_wait_timeout_or_error"
        assert cancel_seen[0] is True
        assert tracker.finalize().k2_standby_discards >= 1
    finally:
        db.close()

    # 8) ResponsesApiGateway clears stale `_preserved_outputs` if conversation compacted (shrank)!
    rgw = ResponsesApiGateway(
        base_url="http://127.0.0.1:9/v1",
        api_key="test",
        model="gpt-6.2-astra",
        preserve_reasoning_output=True,
    )
    try:
        rgw.record_assistant_output(0, [{"type": "reasoning", "id": "rs_0", "encrypted_content": "abc"}])
        rgw.record_assistant_output(1, [{"type": "reasoning", "id": "rs_1", "encrypted_content": "def"}])
        rgw.body(
            [
                {"role": "user", "content": "u0"},
                {"role": "assistant", "content": "a0"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
            ],
            [],
        )
        assert len(rgw._preserved_outputs) == 2
        # Simulate compaction shrinking assistant turns from 2 -> 1
        rgw.body([{"role": "user", "content": "summary"}, {"role": "assistant", "content": "a_new"}], [])
        assert len(rgw._preserved_outputs) == 0
    finally:
        rgw.close()

    # 9) P0-5: `_recover_from_413_payload_too_large` verifies actual serialized wire JSON shrunk!
    class _FakeConvNoShrink:
        bytes_max = 4_000_000
        def live_counts(self):
            return (10, 3_000_000)
        def wire(self):
            return [{"role": "user", "content": "x" * 1000}]
        def trim(self):
            return [1]  # pretends it dropped an image, but wire() didn't shrink!

    ep_no_shrink = SimpleNamespace(conv=_FakeConvNoShrink())
    assert DuplexEpisodeRunner._recover_from_413_payload_too_large(ep_no_shrink) == 0

    class _FakeConvShrink:
        bytes_max = 4_000_000
        trimmed = False
        def live_counts(self):
            return (10, 3_000_000)
        def wire(self):
            return [{"role": "user", "content": "x" * (200 if self.trimmed else 2000)}]
        def trim(self):
            self.trimmed = True
            return [1, 2]

    ep_shrink = SimpleNamespace(conv=_FakeConvShrink())
    assert DuplexEpisodeRunner._recover_from_413_payload_too_large(ep_shrink) == 2

    # 10) Wave-9e Codex #3 P0-2 + P0-1 + P0-A regression tests:
    # (a) Valid pending `abort_replan` receipt MUST survive K=2 `invalidate_all()` generation bump!
    rt3 = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    try:
        rt3.runner.active_session = SimpleNamespace(step=20)
        rt3.live_sys1_hook._ckpt_track_meta = {"anchor_id": "target_X", "active": True}
        rt3.motion_monitor._target = SimpleNamespace(anchor_id="target_X")
        sig3 = SimpleNamespace(
            kind="target_moved",
            arm="single",
            frame_id=9,
            sim_step=20,
            generation=rt3.runner.safety.generation,
            mono_ts=time.monotonic(),
            anchor_id="target_X",
            displacement_m=0.14,
            delta_xyz_m=(0.14, 0.0, 0.0),
            new_target_xyz=None,
            occluded=False,
            obstacle_aabb_world=None,
            obstacle_provenance="pure_rgb_triangulation",
            confidence=0.95,
        )
        rec3 = rt3._on_live_preempt(sig3)
        assert rec3 is not None and rec3.accepted is True
        # Simulate K=2 standby invalidation bumping safety.generation before gripper('close')
        rt3.runner.double_buffer.invalidate_all("foreground_runtime_close")
        popped3 = rt3._consume_pending_live_receipt(arm="single")
        assert popped3 is not None and popped3.anchor_id == "target_X" and popped3.episode_uid == rec3.episode_uid
    finally:
        rt3.close()

    # (b) Codex #3 P0-1: subscript mutation `p[0] = 0.9` fails closed (`[]`) & unresolved xyz+by fails closed (`[]`)
    assert extract_cell_motion_ops("p = [0.4, 0.0, 0.2]\np[0] = 0.9\nrobot.goto(p)\n") == []
    assert extract_cell_motion_ops("robot.goto(unknown_xyz, by=(0.0, 0.0, 0.1))\n") == []

    # (c) Codex #3 P0-A: `goto(slip) -> look() -> gripper()` / `home()` MUST STILL block blind motion in same cell!
    from hexashell.kernel.host import CallFailed
    ic._raw_dispatch = _raw_solid_dispatch
    ic.reset_cell_flags()
    ic.dispatch("gripper", ("close",), {})
    ic.dispatch("goto", ((0.3, 0.0, 0.3),), {})
    assert ic._slip_blind_block_active is True
    # Sensing (`look`) is permitted, but MUST NOT clear the intra-cell blind-motion latch!
    ic.dispatch("look", ("all",), {})
    assert ic._slip_blind_block_active is True
    with pytest.raises(CallFailed, match="carry_slip_detected"):
        ic.dispatch("gripper", ("open",), {})
    with pytest.raises(CallFailed, match="carry_slip_detected"):
        ic.dispatch("home", (), {})


def test_wave10_codex4_hardening_all_p0_p1() -> None:
    """Verify all Codex Ultra #4 (`audit_20261218_0725.md`) duplex-core P0/P1 fixes:
    1) P0-A: Incomplete SSE stream (unexpected EOF, `response.incomplete`, deadline expiry)
       MUST mark `reply.completed is False` and `StreamedCellExecutor.finish_stream(..., allow_incomplete_tail=False)`
       MUST NEVER execute an unterminated trailing statement like `robot.gripper('open')`!
    2) P0-5: `ResponsesApiGateway` equal-count history replacement clears stale `_preserved_outputs`
       via assistant message fingerprint + `call_id` matching; `_recover_from_413_payload_too_large`
       fails closed (`0`) when `conv.wire()` is missing or raises during serialization.
    3) P0-D: Per-arm intentional release tracking in `both(left=dict(grip='open'), right=dict(by=...))`
       NEVER masks right-arm holding loss; `_classify_single_grip_val(True)` classifies bool `True` as open.
    4) P1-4: `StreamedCellExecutor.first_step_before` captures exact pre-motion `sim_step` (0 inter-cell gap);
       `RealtimeHoldStillTicker.telemetry_dict()` records `expected_ticks`, `steps_ticked`, `tick_errors`, `pause_count`.
    """
    import json
    from types import SimpleNamespace
    from robodive_v2.duplex.contracts import DuplexConfig
    from robodive_v2.duplex.engine import (
        DuplexDispatchInterceptor,
        DuplexEpisodeRunner,
        RealtimeHoldStillTicker,
        StatementExecOutcome,
        StreamedCellExecutor,
    )
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.responses_gateway import ResponsesApiGateway
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
    from robodive_v2.duplex.streaming_gateway import StreamingGatewayAdapter

    # 1) P0-A: Unexpected EOF, response.incomplete, and deadline expiry NEVER flush trailing incomplete code
    def _chat_delta(arg_piece: str) -> str:
        return json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "python", "arguments": arg_piece},
                                }
                            ]
                        },
                    }
                ]
            }
        )

    # 1a) Unexpected EOF (stream closes mid-JSON without `[DONE]` or `finish_reason`)
    executed_eof: List[str] = []
    cfg = DuplexConfig(mode="robodive_v2")
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()
    ex_eof = StreamedCellExecutor(
        cell_id=1,
        run_statement=lambda code: (
            executed_eof.append(code),
            StatementExecOutcome(output="", error=None, stopped=False, restarted=False, elapsed_s=0.01),
        )[1],
        config=cfg,
        safety=safety,
        tracker=tracker,
    )
    ex_eof.start()
    gw_eof = StreamingGatewayAdapter(
        config=cfg,
        stream_factory=lambda _body: [
            _chat_delta('{"code": "x = 1\\nrobot.gripper(\'open\')'),
        ],
    )
    rep_eof = gw_eof.ask_streaming(
        [{"role": "user", "content": "hi"}],
        [],
        deadline=time.monotonic() + 30.0,
        on_tool_arg_delta=lambda idx, name, delta, _ts: ex_eof.on_arg_delta(delta) if name == "python" and idx == 0 else None,
    )
    assert rep_eof.completed is False and rep_eof.incomplete_reason == "unexpected_eof"
    assert ex_eof.json_extractor.finished is False
    out_eof, _ = ex_eof.finish_stream(time.monotonic(), allow_incomplete_tail=False)
    assert out_eof.error is not None and "IncompleteStreamError" in out_eof.error
    assert not any("gripper" in s for s in executed_eof), f"Unexpected EOF executed trailing gripper: {executed_eof}"

    # 1b) Responses API `response.incomplete` MUST set completed=False
    gw_inc = StreamingGatewayAdapter(
        config=cfg,
        stream_factory=lambda _body: [
            json.dumps({"type": "response.output_item.added", "item": {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "python"}}),
            json.dumps({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '{"code": "robot.gripper(\'open\')'}),
            json.dumps({"type": "response.incomplete", "response": {"status": "incomplete", "output": []}}),
        ],
    )
    rep_inc = gw_inc.ask_streaming([{"role": "user", "content": "hi"}], [], deadline=time.monotonic() + 30.0)
    assert rep_inc.completed is False and rep_inc.incomplete_reason == "response.incomplete"

    # 1c) Deadline expiry mid-stream MUST set completed=False and incomplete_reason="deadline_expired"
    t_fake = [100.0]

    def _advancing_clock() -> float:
        t_fake[0] += 1.0
        return t_fake[0]

    gw_dl = StreamingGatewayAdapter(
        config=cfg,
        clock=_advancing_clock,
        stream_factory=lambda _body: [
            _chat_delta('{"code": "a = 1\\n'),
            _chat_delta("robot.gripper('open')\"}"),
            "[DONE]",
        ],
    )
    rep_dl = gw_dl.ask_streaming([{"role": "user", "content": "hi"}], [], deadline=102.5)
    assert rep_dl.completed is False and rep_dl.incomplete_reason == "deadline_expired"

    # 1d) Clean complete stream marks completed=True and flushes cleanly
    executed_ok: List[str] = []
    ex_ok = StreamedCellExecutor(
        cell_id=2,
        run_statement=lambda code: (
            executed_ok.append(code),
            StatementExecOutcome(output="ok", error=None, stopped=False, restarted=False, elapsed_s=0.01),
        )[1],
        config=cfg,
        safety=safety,
        tracker=tracker,
    )
    ex_ok.start()
    gw_ok = StreamingGatewayAdapter(
        config=cfg,
        stream_factory=lambda _body: [
            _chat_delta('{"code": "a = 1\\nb = 2"}'),
            json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
            "[DONE]",
        ],
    )
    rep_ok = gw_ok.ask_streaming(
        [{"role": "user", "content": "hi"}],
        [],
        deadline=time.monotonic() + 30.0,
        on_tool_arg_delta=lambda idx, name, delta, _ts: ex_ok.on_arg_delta(delta) if name == "python" and idx == 0 else None,
    )
    assert rep_ok.completed is True and rep_ok.incomplete_reason is None
    assert ex_ok.json_extractor.finished is True
    ex_ok.finish_stream(time.monotonic(), allow_incomplete_tail=True)
    assert any("b = 2" in s for s in executed_ok)

    # 2) P0-5: Equal-count history replacement clears stale `_preserved_outputs`; 413 fails closed on wire error
    rgw = ResponsesApiGateway(
        base_url="http://127.0.0.1:9/v1",
        api_key="test",
        model="gpt-6.2-astra",
        preserve_reasoning_output=True,
    )
    try:
        rgw.record_assistant_output(
            0,
            [
                {"type": "reasoning", "id": "rs_old", "encrypted_content": "OLD_SECRET"},
                {"type": "function_call", "call_id": "call_old", "name": "python", "arguments": '{"code": "x=1"}'},
            ],
        )
        # First call with original assistant message (matching call_id) retains preserved output
        body_orig = rgw.body(
            [
                {"role": "user", "content": "u0"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_old", "type": "function", "function": {"name": "python", "arguments": '{"code": "x=1"}'}}],
                },
            ],
            [],
        )
        assert any(it.get("id") == "rs_old" for it in body_orig["input"])
        assert len(rgw._preserved_outputs) == 1
        # Equal-count replacement with DIFFERENT assistant message MUST purge stale preserved reasoning!
        body_rep = rgw.body(
            [
                {"role": "user", "content": "summary"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_new", "type": "function", "function": {"name": "python", "arguments": '{"code": "y=2"}'}}],
                },
            ],
            [],
        )
        assert not any(it.get("id") == "rs_old" for it in body_rep["input"])
        assert len(rgw._preserved_outputs) == 0
    finally:
        rgw.close()

    class _BadWireConv:
        bytes_max = 4_000_000
        def live_counts(self):
            return (10, 3_000_000)
        def wire(self):
            return [{"role": "user", "content": object()}]  # non-JSON-serializable
        def trim(self):
            return [1]

    assert DuplexEpisodeRunner._recover_from_413_payload_too_large(SimpleNamespace(conv=_BadWireConv())) == 0
    assert DuplexEpisodeRunner._recover_from_413_payload_too_large(SimpleNamespace(conv=SimpleNamespace(bytes_max=4_000_000, trim=lambda: [1]))) == 0

    # 3) P0-D: Per-arm intentional release in `both()` + bool `True` open classification
    assert DuplexDispatchInterceptor._classify_single_grip_val(True) == (True, False)
    assert DuplexDispatchInterceptor._classify_single_grip_val(False) == (False, True)
    assert DuplexDispatchInterceptor._classify_single_grip_val("0.85") == (True, False)
    assert DuplexDispatchInterceptor._classify_single_grip_val("0.0") == (False, True)

    fk_state = {
        "arms": {
            "left": {"at": (0.2, 0.2, 0.8), "holding": True, "width": 0.04},
            "right": {"at": (0.2, -0.2, 0.8), "holding": True, "width": 0.04},
        }
    }

    def _raw_both_slip(name: str, args: tuple, kwargs: dict):
        if name == "both":
            # Left intentionally opens; right was NOT commanded to open yet dropped!
            fk_state["arms"]["left"]["holding"] = False
            fk_state["arms"]["right"]["holding"] = False
            return SimpleNamespace(reached=True, blocked=False, dropped=False, notes=[])
        return "ok"

    ic_bi = DuplexDispatchInterceptor(
        _raw_both_slip,
        config=cfg,
        safety=SafetyBoundaryController(cfg),
        tracker=tracker,
        get_current_fk=lambda: {
            "arms": {k: dict(v) for k, v in fk_state["arms"].items()}
        },
    )
    ic_bi.dispatch("both", (), {"left": {"grip": "open"}, "right": {"by": (0.0, 0.0, 0.1)}})
    assert ic_bi.last_slip_abort_reason is not None and "right" in ic_bi.last_slip_abort_reason
    assert ic_bi._slip_blind_block_active is True

    # 4) P1-4: StreamedCellExecutor records pre-motion `first_step_before` + RealtimeHoldStillTicker telemetry
    sim_step_box = [10]

    def _advancing_kernel(code: str) -> StatementExecOutcome:
        sim_step_box[0] += 7
        return StatementExecOutcome(output="moved", error=None, stopped=False, restarted=False, elapsed_s=0.01)

    ex_step = StreamedCellExecutor(
        cell_id=3,
        run_statement=_advancing_kernel,
        config=cfg,
        safety=safety,
        tracker=tracker,
        get_sim_step=lambda: sim_step_box[0],
    )
    ex_step.start()
    ex_step.on_arg_delta('{"code": "robot.goto((0.1, 0.2, 0.3))\\n"}')
    ex_step.finish_stream(time.monotonic(), allow_incomplete_tail=True)
    assert ex_step.initial_sim_step == 10
    assert ex_step.first_step_before == 10
    assert sim_step_box[0] == 17

    err_calls = [0]

    def _flaky_tick():
        err_calls[0] += 1
        if err_calls[0] == 1:
            raise RuntimeError("transient_rpc_blip")

    tk_tel = RealtimeHoldStillTicker(
        _flaky_tick,
        hz=100.0,
        stop_cond=lambda: err_calls[0] >= 4,
    )
    tk_tel.start()
    time.sleep(0.08)
    tk_tel.stop()
    td = tk_tel.telemetry_dict()
    assert td["tick_errors"] == 1
    assert td["steps_ticked"] >= 2
    assert td["expected_ticks"] >= 1
    assert td["last_error"] is not None and "transient_rpc_blip" in td["last_error"]


def test_wave11_codex5_hardening_all_p0_p1() -> None:
    """Verify every Codex Ultra #5 (`audit_20261218_0826.md`) duplex-core & integrated P0/P1 fix:
    1) P0-A: Unterminated `robot.gripper('open')\\nx = 1` NEVER executes open mid-stream on EOF /
       `response.incomplete` / deadline; completion arriving AFTER deadline is rejected; contradicted
       final arguments or duplicate `code` keys never commit deferred release.
    2) P0-5: `ResponsesApiGateway` binds fingerprint at record time (rejects equal-count replacement
       even BEFORE first `body()` call, including same `call_id` with modified arguments); 413 checks
       final `gateway.body()` payload size.
    3) P0-D: Mixed `both(left=dict(grip='open'), right=dict(by=...))` attributes slip mutation to `"right"`
       and a 7 mm left grasp NEVER suppresses hard-stop latch for a dropped 29 mm right grasp.
    4) P0-C: Invalid capture provenance in `RoboDiveV2Runtime._on_live_preempt` fails BEFORE mutating
       Sys0 target or bumping `safety.generation`.
    5) P1-4: `RealtimeHoldStillTicker` reports honest `wall_expected_ticks` & `delivery_ratio_wall`;
       `StreamingGatewayAdapter` emits symmetric `request` logs.
    6) P0-1/P1-1/P1-2/P1-6: Alias mutation `q = p; q[0] = 0.9` fails closed; missing holding arm fails
       closed; nested/ndarray FK respects `commit_lock`; `LOCKED_BASE` keeps K=2 at `base_effort`.
    """
    import json
    from types import SimpleNamespace
    import numpy as np
    from robodive_v2.duplex.contracts import DuplexConfig
    from robodive_v2.duplex.double_buffer import _holding_state_matches
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext, RouterPhase
    from robodive_v2.duplex.engine import (
        DuplexDispatchInterceptor,
        DuplexEpisodeRunner,
        RealtimeHoldStillTicker,
        StatementExecOutcome,
        StreamedCellExecutor,
    )
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.responses_gateway import ResponsesApiGateway
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController, classify_call_safety
    from robodive_v2.duplex.stream_ast import extract_cell_motion_ops
    from robodive_v2.duplex.streaming_gateway import StreamingGatewayAdapter
    from robodive_v2.integrated import IntegratedConfig, RoboDiveV2Runtime

    cfg = DuplexConfig(mode="robodive_v2")
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()

    def _chat_delta(arg_piece: str) -> str:
        return json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "python", "arguments": arg_piece},
                                }
                            ]
                        },
                    }
                ]
            }
        )

    # 1a) P0-A: Unterminated `robot.gripper('open')\nx = 1` on EOF MUST NOT execute open mid-stream!
    executed_mid: List[str] = []
    ex_mid = StreamedCellExecutor(
        cell_id=10,
        run_statement=lambda code: (
            executed_mid.append(code),
            StatementExecOutcome(output="", error=None, stopped=False, restarted=False, elapsed_s=0.01),
        )[1],
        config=cfg,
        safety=safety,
        tracker=tracker,
    )
    ex_mid.start()
    gw_mid = StreamingGatewayAdapter(
        config=cfg,
        stream_factory=lambda _body: [
            _chat_delta('{"code": "a = 1\\nrobot.gripper(\'open\')\\nx = 1'),
        ],
    )
    rep_mid = gw_mid.ask_streaming(
        [{"role": "user", "content": "hi"}],
        [],
        deadline=time.monotonic() + 30.0,
        on_tool_arg_delta=lambda idx, name, delta, _ts: ex_mid.on_arg_delta(delta) if name == "python" and idx == 0 else None,
    )
    assert rep_mid.completed is False
    out_mid, led_mid = ex_mid.finish_stream(time.monotonic(), allow_incomplete_tail=False, stream_complete=False)
    assert out_mid.error is not None and "IncompleteStreamError" in out_mid.error
    assert not any("gripper" in s for s in executed_mid), f"Incomplete stream executed mid-stream open: {executed_mid}"
    assert any(r.status == "skipped_after_preempt" and "gripper" in r.code for r in led_mid.records)

    # 1b) P0-A: Completion arriving AFTER deadline MUST be rejected!
    t_late = [100.0]

    def _late_clock() -> float:
        t_late[0] += 2.0
        return t_late[0]

    gw_late = StreamingGatewayAdapter(
        config=cfg,
        clock=_late_clock,
        stream_factory=lambda _body: [
            _chat_delta('{"code": "robot.gripper(\'open\')"}'),
            "[DONE]",
        ],
    )
    # t0 = 102.0; before chunk 1 clock=104.0 (< 105.0); before chunk 2 ("[DONE]") clock=108.0 (>= 105.0)!
    rep_late = gw_late.ask_streaming([{"role": "user", "content": "hi"}], [], deadline=105.0)
    assert rep_late.completed is False and rep_late.incomplete_reason == "deadline_expired"

    # 1c) P0-A: Contradicted final arguments in `response.function_call_arguments.done` MUST mark incomplete!
    gw_contra = StreamingGatewayAdapter(
        config=cfg,
        stream_factory=lambda _body: [
            json.dumps({"type": "response.output_item.added", "item": {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "python"}}),
            json.dumps({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '{"code": "robot.gripper(\'open\')"}'}),
            json.dumps({"type": "response.function_call_arguments.done", "item_id": "fc_1", "arguments": '{"code": "x = 2"}'}),
            json.dumps({"type": "response.completed", "response": {"status": "completed", "output": []}}),
        ],
    )
    rep_contra = gw_contra.ask_streaming([{"role": "user", "content": "hi"}], [], deadline=time.monotonic() + 30.0)
    assert rep_contra.completed is False and rep_contra.incomplete_reason == "contradicted_final_arguments"

    # 2) P0-5: Equal-count replacement BEFORE first `body()` call (same call_id, modified args!) purges preserved output
    rgw = ResponsesApiGateway(
        base_url="http://127.0.0.1:9/v1",
        api_key="test",
        model="gpt-6.2-astra",
        preserve_reasoning_output=True,
    )
    try:
        rgw.record_assistant_output(
            0,
            [
                {"type": "reasoning", "id": "rs_secret", "encrypted_content": "ENC_1"},
                {"type": "function_call", "call_id": "call_same", "name": "python", "arguments": '{"code": "x=1"}'},
            ],
        )
        # First-ever body() call ALREADY has replaced arguments under the SAME call_id!
        body_mod = rgw.body(
            [
                {"role": "user", "content": "u0"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_same", "type": "function", "function": {"name": "python", "arguments": '{"code": "x=999"}'}}],
                },
            ],
            [],
        )
        assert not any(it.get("id") == "rs_secret" for it in body_mod["input"])
        assert len(rgw._preserved_outputs) == 0
    finally:
        rgw.close()

    # 3) P0-D: 7mm left grasp NEVER suppresses hard-stop latch for dropped 29mm right grasp; mutation attributed to "right"!
    mut_events: List[Tuple[str, str]] = []
    fk_bi = {
        "arms": {
            "left": {"at": (0.2, 0.2, 0.8), "holding": True, "width": 0.007},
            "right": {"at": (0.2, -0.2, 0.8), "holding": True, "width": 0.029},
        }
    }

    def _raw_bi_width(name: str, args: tuple, kwargs: dict):
        if name == "gripper":
            arm = args[0] if args else "single"
            w = 0.007 if arm == "left" else 0.029
            return SimpleNamespace(holding=True, width_m=w)
        if name == "both":
            # Left intentionally opens; right drops its 29mm object!
            fk_bi["arms"]["left"]["holding"] = False
            fk_bi["arms"]["right"]["holding"] = False
            return SimpleNamespace(
                left=SimpleNamespace(reached=True, blocked=False, dropped=False, notes=[]),
                right=SimpleNamespace(reached=True, blocked=False, dropped=False, notes=[]),
            )
        return "ok"

    ic_bi2 = DuplexDispatchInterceptor(
        _raw_bi_width,
        config=cfg,
        safety=SafetyBoundaryController(cfg),
        tracker=tracker,
        get_current_fk=lambda: {"arms": {k: dict(v) for k, v in fk_bi["arms"].items()}},
        on_runtime_state_mutation=lambda kind, arm: mut_events.append((kind, arm)),
    )
    ic_bi2.dispatch("gripper", ("left", "close"), {})
    ic_bi2.dispatch("gripper", ("right", "close"), {})
    mut_events.clear()
    ic_bi2.dispatch("both", (), {"left": {"grip": "open"}, "right": {"by": (0.0, 0.0, 0.1)}})
    assert ("release", "left") in mut_events
    assert ("slip", "right") in mut_events
    assert ("slip", "left") not in mut_events and ("slip", "bimanual") not in mut_events
    assert ic_bi2._slip_blind_block_active is True, "7mm left grasp MUST NOT suppress 29mm right drop hard-stop!"
    assert ic_bi2.last_slip_abort_reason is not None and "right" in ic_bi2.last_slip_abort_reason

    # 4) P0-C: Invalid capture provenance rejected BEFORE mutating Sys0 target or bumping generation!
    rt_c = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    try:
        gen_before = rt_c.runner.safety.generation
        ch = rt_c.sys0_engine.dual_arm.channels["single"]
        tgt_before = tuple(float(v) for v in ch.shared_state._snapshot.target_tcp)
        bad_sig = SimpleNamespace(
            kind="target_moved",
            arm="single",
            frame_id=5,
            sim_step=10,
            generation=999,  # invalid future generation!
            mono_ts=time.monotonic(),
            anchor_id="anchor_A",
            displacement_m=0.08,
            delta_xyz_m=(0.08, 0.0, 0.0),
            new_target_xyz=None,
            occluded=False,
            obstacle_aabb_world=None,
            obstacle_provenance="pure_rgb_triangulation",
            confidence=0.95,
            capture_binding=(rt_c.live_sys0_hook._episode_uid, "single", 0, "anchor_A", 0, 10, 999),
        )
        rec_bad = rt_c._on_live_preempt(bad_sig)
        assert rec_bad is not None and rec_bad.accepted is False
        assert "invalid_capture_provenance" in rec_bad.reason
        assert rt_c.runner.safety.generation == gen_before, "Invalid signal MUST NOT bump generation!"
        assert tuple(float(v) for v in ch.shared_state._snapshot.target_tcp) == tgt_before, "Invalid signal MUST NOT move Sys0 target!"

        # 4b) P0-C (#764-4): Valid pending `abort_replan` receipt MUST survive short (<8cm) carry move
        # clearing `_ckpt_track_meta = None` so 6cm loaded embedded `goto(..., grip='open')` is STILL gated!
        rt_c.runner.active_session = SimpleNamespace(step=12)
        rt_c.live_sys1_hook._ckpt_track_meta = {"anchor_id": "receptacle_R", "active": True}
        good_sig = SimpleNamespace(
            kind="target_moved",
            arm="single",
            frame_id=6,
            sim_step=12,
            generation=rt_c.runner.safety.generation,
            mono_ts=time.monotonic(),
            anchor_id="receptacle_R",
            displacement_m=0.14,
            delta_xyz_m=(0.14, 0.0, 0.0),
            new_target_xyz=None,
            occluded=False,
            obstacle_aabb_world=None,
            obstacle_provenance="pure_rgb_triangulation",
            confidence=0.95,
            capture_binding=(rt_c.live_sys0_hook._episode_uid, "single", 0, "receptacle_R", 0, 12, rt_c.runner.safety.generation),
        )
        rec_good = rt_c._on_live_preempt(good_sig)
        assert rec_good is not None and rec_good.accepted is True
        # Simulate short (<8cm) carry `on_before_dispatch` clearing `_ckpt_track_meta = None`
        rt_c.live_sys1_hook._ckpt_track_meta = None
        rt_c.motion_monitor._target = None
        assert rt_c.live_sys1_hook.has_active_track() is False
        # Receipt MUST STILL be consumed cleanly while `(grasp_rev, goal_rev)` are unchanged!
        popped_6cm = rt_c._consume_pending_live_receipt(arm="single")
        assert popped_6cm is not None and popped_6cm.anchor_id == "receptacle_R"
    finally:
        rt_c.close()

    # 5) P1-4: RealtimeHoldStillTicker reports wall_expected_ticks & delivery_ratio_wall
    tk_w = RealtimeHoldStillTicker(lambda: None, hz=50.0)
    tk_w.start()
    time.sleep(0.06)
    tk_w.stop()
    twd = tk_w.telemetry_dict()
    assert "wall_expected_ticks" in twd and twd["wall_expected_ticks"] >= 1
    assert "unpaused_wait_s" in twd and twd["unpaused_wait_s"] > 0.0
    assert "delivery_ratio_wall" in twd

    # 6) P0-1 / P1-1 / P1-6 cleanups
    # Alias mutation fails closed
    assert extract_cell_motion_ops("p = [0.4, 0.0, 0.2]\nq = p\nq[0] = 0.9\nrobot.goto(p)\n") == []
    # Missing holding arm fails closed
    h_ok, h_why = _holding_state_matches({"arms": {"left": {"holding": True}}}, {"arms": {"right": {"holding": False}}})
    assert h_ok is False and "missing_actual_holding_arm" in h_why
    # Nested arms + np.ndarray FK respects short-motion commit_lock
    nested_fk = {"arms": {"left": {"at": np.array([0.20, 0.10, 0.80])}}}
    assert classify_call_safety("goto", ("left", np.array([0.21, 0.10, 0.80])), {}, current_fk=nested_fk, config=cfg) == "commit_lock"
    # LOCKED_BASE keeps K=2 at base_effort
    er_lb = AdaptiveEffortRouter(mode="adaptive_v2_safe", base_effort="high")
    er_lb._phase = RouterPhase.LOCKED_BASE
    assert er_lb.select_effort(EffortRoutingContext(turn_index=3, is_k2_standby=True)).effort == "high"

    # 7) Wave-11 `w5_light_inline` prompt profile: verbatim w5_light Rule 1/3 + inline dry_run Rule 2, zero #179 forbidden tokens
    from robodive_v2.duplex.engine import ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE, build_robodive_v2_harness_addendum
    from robodive_v2.integrated import build_arg_parser, config_from_args

    ap_w11 = build_arg_parser()
    a_w11 = config_from_args(
        ap_w11.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--prompt-profile", "w5_light_inline"])
    )
    assert a_w11.prompt_profile == "w5_light_inline"
    add_w11 = build_robodive_v2_harness_addendum(
        prompt_profile="w5_light_inline",
        enable_compound_cell_prompt=True,
        two_hands=False,
    )
    assert add_w11 == ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE
    assert "if t.found and dest.found:" in add_w11
    assert "execute at least the safe approach" in add_w11
    assert "when `not dest.found`" in add_w11
    assert "or `dest.warning`" not in add_w11
    assert "not dest.warning" not in add_w11
    assert "NEVER detour empty-handed to the destination" in add_w11
    assert "if robot.goto(p, dry_run=True).ok: robot.goto(p)" in add_w11
    for forbidden in ("book", "caddy", "bowl", "drawer", "libero", "robodojo", "target.ok"):
        assert forbidden not in add_w11.lower()


def test_wave12_bugfix_tiered_lock_and_surgical_unlocalized() -> None:
    """Wave-12 (#885/#886/#896):
    1) Move 25mm hard-fail boundary in DuplexToolInterceptor (`err_mm<=25` mild short vs `>25`/blocked/not-moved hard).
    2) `adaptive_fast_w12`: holding_now strictly HIGH, m<2 strictly HIGH, single mild short 1-turn cooldown,
       2 consecutive mild shorts -> LOCKED_BASE, hard anomaly -> immediate LOCKED_BASE.
    3) `classify_stdout_hard_unlocalized_v2`: fixes `100 mm above the table` & `"through"` false matches,
       separates primary `Thing#1` 1-view (HIGH) vs secondary `Thing#2+` 1-view (exempt when primary is 2-view).
    4) `w5_light_inline` Bucket A (`robot.home()`) & Bucket B (no same-cell close+transit+open) guardrails.
    """
    from types import SimpleNamespace
    from robodive_v2.duplex.contracts import DuplexConfig
    from robodive_v2.duplex.effort_router import (
        AdaptiveEffortRouter,
        EffortRoutingContext,
        classify_stdout_hard_unlocalized_v2,
    )
    from robodive_v2.duplex.engine import (
        ROBODIVE_V2_PROMPT_W5_LIGHT,
        ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE,
        DuplexDispatchInterceptor,
    )
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config
    from robodive_v2.integrated import build_arg_parser, config_from_args

    # 1) DuplexDispatchInterceptor 25mm short_of_target boundary
    def _run_mv(mv_obj):
        ic = DuplexDispatchInterceptor(
            raw_dispatch=lambda name, args, kwargs: mv_obj,
            config=DuplexConfig(mode="robodive_v2"),
            tracker=LatencyBreakdownTracker(),
            safety=SafetyBoundaryController(DuplexConfig(mode="robodive_v2")),
            get_current_fk=lambda: {"holding": False},
        )
        ic.dispatch("goto", ((0.3, 0.0, 0.2),), {})
        return ic.last_motion_clean, ic.last_turn_hard_anomaly

    # Mild <=25mm short of target: moved=True, not blocked/dropped -> motion_clean=False, hard_anomaly=False
    c_mild, h_mild = _run_mv(SimpleNamespace(reached=False, blocked=False, dropped=False, moved=True, ok=False, err_mm=18.0, notes=[]))
    assert (c_mild, h_mild) == (False, False)
    # >25mm short of target -> hard_anomaly=True
    c_big, h_big = _run_mv(SimpleNamespace(reached=False, blocked=False, dropped=False, moved=True, ok=False, err_mm=32.0, notes=[]))
    assert (c_big, h_big) == (False, True)
    # Missing err_mm (fail-closed) -> hard_anomaly=True
    c_none, h_none = _run_mv(SimpleNamespace(reached=False, blocked=False, dropped=False, moved=True, ok=False, notes=[]))
    assert (c_none, h_none) == (False, True)
    # BLOCKED / NOT executed / dropped -> hard_anomaly=True
    assert _run_mv(SimpleNamespace(reached=False, blocked=True, dropped=False, moved=True, ok=False, err_mm=5.0, notes=[])) == (False, True)
    assert _run_mv(SimpleNamespace(reached=False, blocked=False, dropped=False, moved=False, ok=False, err_mm=5.0, notes=[])) == (False, True)
    assert _run_mv(SimpleNamespace(reached=True, blocked=False, dropped=True, moved=True, ok=False, err_mm=2.0, notes=[])) == (False, True)

    # 2) `adaptive_fast_w12`: holding_now strictly HIGH, m<2 strictly HIGH, tiered short lock
    r12 = AdaptiveEffortRouter(mode="adaptive_fast_w12", base_effort="high")
    clean_ctx = EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=False)
    assert r12.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=0)).effort == "high"
    # holding_now MUST STAY HIGH (clean_holding_low permanently banned!)
    d_hold = r12.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=True, is_bimanual=False))
    assert d_hold.effort == "high" and d_hold.reason == "holding_precision_base"
    # m < 2 MUST STAY HIGH
    d_m1 = r12.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=1, holding_now=False))
    assert d_m1.effort == "high" and d_m1.reason == "explore_unmeasured_scene"
    # Single mild short (<=25mm) -> 1-turn high cooldown, does NOT permanently lock!
    d_s1 = r12.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, prev_motion_not_clean=True, prev_hard_anomaly=False))
    assert d_s1.effort == "high" and d_s1.reason == "recover_single_short_cooldown"
    assert r12.telemetry_dict()["final_phase"] != "locked_base"
    # Clean recovery turn resets streak and returns to low!
    d_rec = r12.select_effort(clean_ctx)
    assert d_rec.effort == "low" and d_rec.reason == "clean_localized_low"
    # 2 consecutive mild shorts -> permanent LOCKED_BASE
    assert r12.select_effort(EffortRoutingContext(turn_index=3, measured_thing_count=2, prev_motion_not_clean=True)).reason == "recover_single_short_cooldown"
    d_s2 = r12.select_effort(EffortRoutingContext(turn_index=4, measured_thing_count=2, prev_motion_not_clean=True))
    assert d_s2.effort == "high" and d_s2.reason == "recover_repeated_short_of_target"
    assert r12.telemetry_dict()["final_phase"] == "locked_base"
    assert r12.select_effort(clean_ctx).effort == "high"

    # Hard anomaly immediately locks LOCKED_BASE
    r12_hard = AdaptiveEffortRouter(mode="adaptive_fast_w12", base_effort="high")
    d_ha = r12_hard.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, prev_hard_anomaly=True))
    assert d_ha.effort == "high" and r12_hard.telemetry_dict()["final_phase"] == "locked_base"
    assert r12_hard.select_effort(clean_ctx).effort == "high"

    # V-W12-HOLD (#906): mild short + empty grasp in the same cell MUST immediately lock LOCKED_BASE!
    r12_sg = AdaptiveEffortRouter(mode="adaptive_fast_w12", base_effort="high")
    d_sg = r12_sg.select_effort(
        EffortRoutingContext(
            turn_index=2,
            measured_thing_count=2,
            prev_motion_not_clean=True,
            prev_hard_anomaly=False,
            prev_grasp_empty=True,
        )
    )
    assert d_sg.effort == "high" and d_sg.reason == "recover_empty_grasp"
    assert r12_sg.telemetry_dict()["final_phase"] == "locked_base"
    assert r12_sg.select_effort(clean_ctx).effort == "high"

    # Classic `adaptive_fast` unchanged: single prev_motion_not_clean STILL locks immediately
    r_v1 = AdaptiveEffortRouter(mode="adaptive_fast", base_effort="high")
    r_v1.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, prev_motion_not_clean=True))
    assert r_v1.telemetry_dict()["final_phase"] == "locked_base"

    # 3) `classify_stdout_hard_unlocalized_v2` bug fixes + primary/secondary 1-view split
    # Fixes false match on `100 mm above the table` + `"through"` + secondary Thing#2 1-view (incl. `±37mm`, #924/#930)
    ok_secondary_1view = (
        "Thing#1 'target_a'  center (0.50, 0.10, 0.04)  2 views (agentview, wrist) ±2mm\n"
        "  note: rests on something 100 mm above the table; passed through clearance\n"
        "Thing#2 'target_b'  ⚠ 1 view (agentview) ±37mm: height guessed - take its size as rough"
    )
    assert classify_stdout_hard_unlocalized_v2(ok_secondary_1view) is False
    # Secondary Thing#2 with 2 views and ±25mm MUST STILL stay HIGH!
    bad_secondary_2view_ray = (
        "Thing#1 'target_a'  center (0.50, 0.10, 0.04)  2 views (agentview, wrist) ±2mm\n"
        "Thing#2 'target_b'  center (0.30, -0.10, 0.05)  2 views (agentview, wrist) ±25mm"
    )
    assert classify_stdout_hard_unlocalized_v2(bad_secondary_2view_ray) is True
    # Primary Thing#1 with 1 view ±37mm MUST STILL stay HIGH!
    bad_primary_1view_pm = (
        "Thing#1 'target_a'  ⚠ 1 view (agentview) ±37mm\n"
        "Thing#2 'target_b'  center (0.30, -0.10, 0.05)  2 views (agentview, wrist) ±2mm"
    )
    assert classify_stdout_hard_unlocalized_v2(bad_primary_1view_pm) is True
    # Wave-12c (#948 ER-67): `Spot (` after `Thing#2 (1 view)` MUST NEVER be swallowed into Thing#2!
    bad_spot_after_t2_ray = (
        "Thing#1 'target_a'  center (0.50, 0.10, 0.04)  2 views (agentview, wrist) ±2mm\n"
        "Thing#2 'target_b'  ⚠ 1 view (agentview) ±37mm: height guessed\n"
        "Spot (0.284, -0.204, 0.139) from agentview (132, 170)  rays 52.7 mm apart"
    )
    assert classify_stdout_hard_unlocalized_v2(bad_spot_after_t2_ray) is True
    bad_spot_after_t2_plane = (
        "Thing#1 'target_a'  center (0.50, 0.10, 0.04)  2 views (agentview, wrist) ±2mm\n"
        "Thing#2 'target_b'  ⚠ 1 view (agentview): height guessed\n"
        "Spot (0.284, -0.204, 0.139) on plane z=0.14"
    )
    assert classify_stdout_hard_unlocalized_v2(bad_spot_after_t2_plane) is True
    # Router routes clean Turn 2 with secondary Thing#2 1-view to `low` even if old flag was True
    r12_u = AdaptiveEffortRouter(mode="adaptive_fast_w12", base_effort="high")
    assert r12_u.select_effort(
        EffortRoutingContext(
            turn_index=1,
            measured_thing_count=2,
            holding_now=False,
            prev_had_unlocalized_or_rough=True,
            prev_stdout=ok_secondary_1view,
        )
    ).effort == "low"

    # Primary Thing#1 1-view MUST stay HIGH!
    bad_primary_1view = (
        "Thing#1 'target_a'  ⚠ 1 view (agentview): height guessed\n"
        "Thing#2 'target_b'  center (0.30, -0.10, 0.05)  2 views (agentview, wrist) ±1mm"
    )
    assert classify_stdout_hard_unlocalized_v2(bad_primary_1view) is True
    # Hard tokens & true ray disagreement >=20mm MUST stay HIGH!
    for must_high in (
        "Thing#1 'a'  2 views ±1mm\nThing#2 'b'  NOT FOUND",
        "Thing#1 'a'  2 views ±1mm\nThing#2 'b'  ⚠ partly hidden",
        "Thing#1 'a'  ⚠ the cameras agree only roughly (66%)",
        "Thing#1 'a'  ⚠ mask appears on the robot",
        "Spot (0.4, -0.1, 0.06)  rays 26.0 mm apart  ⚠ the rays pass 26 mm apart",
        "Thing#1 'a'  2 views ±25mm",
        "Spot (0.5, -0.2, 0.0)  1 view  ⚠ 1 view (agentview): height guessed",
    ):
        assert classify_stdout_hard_unlocalized_v2(must_high) is True, f"must escalate: {must_high}"

    # 4) `w5_light_inline` Bucket A & Bucket B (100% restored to 6d95ea6 without T2+ Move-First, zero #179 words)
    assert "This Move-First rule applies on EVERY turn" not in ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE
    assert "robot.to_world" not in ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE
    assert "Never chain `gripper('close')`, transit, and `gripper('open')` in the same cell" in ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE
    assert "prefer a small local lift (`by=(0,0,+0.10)`) or pitch/approach change over `robot.home()`" in ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE
    assert "robot.home()" not in ROBODIVE_V2_PROMPT_W5_LIGHT
    for forbidden in ("book", "caddy", "bowl", "drawer", "basket", "libero", "robodojo", "target.ok"):
        assert forbidden not in ROBODIVE_V2_PROMPT_W5_LIGHT_INLINE.lower()

    # 5) CLI + RoboDojo config + sync_baseline hard lock
    ap = build_arg_parser()
    cfg_w12 = config_from_args(
        ap.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--adaptive-effort", "adaptive_fast_w12"])
    )
    assert cfg_w12.effort_routing_mode == "adaptive_fast_w12"
    cfg_sync = config_from_args(
        ap.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--mode", "sync_baseline", "--adaptive-effort", "adaptive_fast_w12"])
    )
    assert cfg_sync.to_duplex_config().effort_routing_mode == "fixed"
    assert build_robodojo_integrated_config({"robodive_effort_routing_mode": "adaptive_fast_w12"}).effort_routing_mode == "adaptive_fast_w12"


def test_rd_phase2_bimanual_adaptive_med_and_fast_w12() -> None:
    """RoboDojo Phase-2 (#940-3): verify `adaptive_med_w12` (`xhigh->medium`) vs `adaptive_fast_w12` (`xhigh->low`)
    on bimanual (`is_bimanual=True`), preserving sticky LOCKED_BASE, 25mm short cooldown, Thing#2 1-view fix,
    and tightened `w8d_rd_concise` parallel `robot.both(...)` prompt (zero LIBERO profile edits)."""
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext
    from robodive_v2.duplex.engine import ROBODIVE_V2_PROMPT_W8D_RD_CONCISE
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config
    from robodive_v2.integrated import build_arg_parser, config_from_args

    # 1) `adaptive_med_w12` on RoboDojo (`base_effort=xhigh`, `is_bimanual=True`)
    rm = AdaptiveEffortRouter(mode="adaptive_med_w12", base_effort="xhigh")
    assert rm.cruise_effort == "medium"
    assert rm.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=0, is_bimanual=True)).effort == "xhigh"
    bi_clean_free = EffortRoutingContext(turn_index=2, measured_thing_count=2, holding_now=False, is_bimanual=True)
    bi_clean_hold = EffortRoutingContext(turn_index=3, measured_thing_count=2, holding_now=True, is_bimanual=True)
    d_free = rm.select_effort(bi_clean_free)
    d_hold = rm.select_effort(bi_clean_hold)
    assert d_free.effort == "medium" and d_free.reason == "clean_localized_medium"
    assert d_hold.effort == "medium" and d_hold.reason == "clean_localized_medium"
    # Single-arm holding remains strictly locked to ceiling!
    assert rm.select_effort(EffortRoutingContext(turn_index=3, measured_thing_count=2, holding_now=True, is_bimanual=False)).effort == "xhigh"
    # Mild short <=25mm gets 1-turn xhigh cooldown, recovers to medium, 2nd consecutive locks LOCKED_BASE
    assert rm.select_effort(EffortRoutingContext(turn_index=4, measured_thing_count=2, prev_motion_not_clean=True, is_bimanual=True)).reason == "recover_single_short_cooldown"
    assert rm.select_effort(bi_clean_hold).effort == "medium"
    assert rm.select_effort(EffortRoutingContext(turn_index=5, measured_thing_count=2, prev_motion_not_clean=True, is_bimanual=True)).reason == "recover_single_short_cooldown"
    assert rm.select_effort(EffortRoutingContext(turn_index=6, measured_thing_count=2, prev_motion_not_clean=True, is_bimanual=True)).reason == "recover_repeated_short_of_target"
    assert rm.telemetry_dict()["final_phase"] == "locked_base"
    assert rm.select_effort(bi_clean_hold).effort == "xhigh"

    # Empty grasp + mild short in same cell immediately locks LOCKED_BASE
    rm2 = AdaptiveEffortRouter(mode="adaptive_med_w12", base_effort="xhigh")
    d_eg = rm2.select_effort(
        EffortRoutingContext(turn_index=2, measured_thing_count=2, prev_motion_not_clean=True, prev_grasp_empty=True, is_bimanual=True)
    )
    assert d_eg.effort == "xhigh" and d_eg.reason == "recover_empty_grasp"
    assert rm2.telemetry_dict()["final_phase"] == "locked_base"

    # Secondary Thing#2 1-view ±37mm exempted -> medium
    ok_sec = "Thing#1 'a'  2 views ±2mm\nThing#2 'b'  ⚠ 1 view (agentview) ±37mm: height guessed"
    rm3 = AdaptiveEffortRouter(mode="adaptive_med_w12", base_effort="xhigh")
    assert rm3.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, prev_stdout=ok_sec, is_bimanual=True)).effort == "medium"

    # 2) `adaptive_fast_w12` on RoboDojo (`base_effort=xhigh`, `is_bimanual=True`) routes clean bimanual turns to `low`
    rf = AdaptiveEffortRouter(mode="adaptive_fast_w12", base_effort="xhigh")
    assert rf.select_effort(bi_clean_hold).effort == "low"
    assert rf.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=2, prev_hard_anomaly=True, is_bimanual=True)).effort == "xhigh"
    assert rf.select_effort(bi_clean_hold).effort == "xhigh"

    # 3) `w8d_rd_concise` tightened same-cell parallel `robot.both` + local retract, zero #179 forbidden tokens
    assert "combine them into a single `robot.both(left=..., right=...)` call" in ROBODIVE_V2_PROMPT_W8D_RD_CONCISE
    assert "prefer a small local lift (`by=(0,0,+0.10)`)" in ROBODIVE_V2_PROMPT_W8D_RD_CONCISE
    for forbidden in ("laptop", "headphone", "egg", "clothes", "coin", "book", "caddy", "libero", "robodojo", "target.ok"):
        assert forbidden not in ROBODIVE_V2_PROMPT_W8D_RD_CONCISE.lower()

    # 4) CLI + RoboDojo XPL config loader + sync_baseline hard lock
    ap = build_arg_parser()
    cfg_m = config_from_args(
        ap.parse_args(["--bench", "robodojo", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--adaptive-effort", "adaptive_med_w12"])
    )
    assert cfg_m.effort_routing_mode == "adaptive_med_w12"
    cfg_s = config_from_args(
        ap.parse_args(["--bench", "robodojo", "--task", "t0", "--seed", "1", "--out", "/tmp/x", "--mode", "sync_baseline", "--adaptive-effort", "adaptive_med_w12"])
    )
    assert cfg_s.to_duplex_config().effort_routing_mode == "fixed"
    rd_cfg = build_robodojo_integrated_config(
        {"robodive_effort_routing_mode": "adaptive_med_w12", "robodive_prompt_profile": "w8d_rd_concise", "robodive_late_turn_frac": "0.80"}
    )
    assert rd_cfg.effort_routing_mode == "adaptive_med_w12" and rd_cfg.effort_late_turn_frac == 0.80




















