"""Wave-v3.2 wiring & preemption tests: in-motion overlay (A=cyan + C0..C2), PreemptibleSessionProxy switch/early_stop/speed/grip, ops/v3 summarize."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import numpy as np
import pytest

from robodive_v3.runner import PreemptibleSessionProxy
from robodive_v3.vision_ik import (
    build_session_in_motion_overlay_renderer,
    render_in_motion_overlay,
)


def test_v32_in_motion_overlay_draws_active_cyan_and_fresh_candidates() -> None:
    rgb = np.full((64, 64, 3), 40, dtype=np.uint8)
    proj = lambda xyz: (32.0 + float(xyz[0]) * 20.0, 32.0 + float(xyz[1]) * 20.0)
    ov = render_in_motion_overlay(
        rgb,
        proj,
        active_target_xyz=(0.5, 0.2, 0.2),
        candidates=[
            {"candidate_id": "cand_0", "targets_xyz": [[0.5, -0.2, 0.2]]},
            {"candidate_id": "cand_1", "targets_xyz": [[-0.4, 0.3, 0.2]]},
        ],
        start_xyz=(0.0, 0.0, 0.2),
    )
    assert ov is not None
    arr = np.asarray(ov)
    assert arr.shape == (64, 64, 3)
    # Verify cyan active pixels (0, 220, 255) and green C0 pixels (40, 220, 90) were drawn
    assert np.any((arr[:, :, 0] == 0) & (arr[:, :, 1] == 220) & (arr[:, :, 2] == 255))
    assert np.any((arr[:, :, 0] == 40) & (arr[:, :, 1] == 220) & (arr[:, :, 2] == 90))

    class _FakeSession:
        cameras = ["agentview", "wrist"]
        over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=(0.0, 0.0, 0.2))
            if name == "image":
                return rgb
            if name == "to_pixel":
                xyz, cam = args
                return proj(xyz)
            return None

    renderer = build_session_in_motion_overlay_renderer(_FakeSession())
    out = renderer((0.5, 0.2, 0.2), [{"candidate_id": "cand_0", "targets_xyz": [[0.5, -0.2, 0.2]]}])
    assert out is not None
    assert out["_overlay_meta"] == {"projected_primary": True, "projected_wrist": True, "raw_only": False}
    assert "primary" in out and "wrist" in out


def test_v32_preemptible_proxy_chunks_preserves_speed_delays_grip_and_switches() -> None:
    """Verify PreemptibleSessionProxy preserves speed on EVERY chunk, applies grip ONLY on last chunk, and hot-switches target."""
    dispatched: List[Tuple[str, tuple, dict]] = []

    class _MovingSession:
        cameras = ["agentview", "wrist"]
        over = False

        def __init__(self) -> None:
            self.tcp = (0.0, 0.0, 0.2)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            dispatched.append((name, args, dict(kwargs)))
            if name == "state":
                return SimpleNamespace(at=self.tcp)
            if name == "image":
                return np.full((32, 32, 3), 80, dtype=np.uint8)
            if name == "goto":
                if not kwargs.get("dry_run"):
                    wp = args[0]
                    self.tcp = (float(wp[0]), float(wp[1]), float(wp[2]))
                return SimpleNamespace(reached=True, dropped=False, blocked=False, at=self.tcp)
            return None

    eval_calls = {"n": 0}
    lifecycle: List[str] = []

    class _FakeStreamer:
        def publish_obs(self, slot: Any) -> None:
            lifecycle.append("publish")

        def start_motion(self, active_obs_ts: float, active_target_xyz: Any, active_angles: Any = None, arm: Any = None) -> None:
            lifecycle.append("start")

        def stop_motion(self, keep_fresh: bool = True) -> None:
            lifecycle.append("stop")

        def record_micro_chunk(self) -> None:
            lifecycle.append("chunk")

        def evaluate_in_motion(self, active_target_xyz: Any, active_angles: Any, **kw: Any) -> Any:
            eval_calls["n"] += 1
            if eval_calls["n"] == 1:
                # Hot-switch mid-motion to new corrected target (0.24, 0.16, 0.20)
                return SimpleNamespace(action="switch", target_xyz=(0.24, 0.16, 0.20), angles=(85.0, 10.0, 0.0), candidate=None)
            return SimpleNamespace(action="continue_active", target_xyz=None, angles=None, candidate=None)

    sess = _MovingSession()
    streamer = _FakeStreamer()
    proxy = PreemptibleSessionProxy(sess, lambda: streamer, chunk_m=0.08, max_chunks=4)

    # dry_run=True MUST bypass chunking completely!
    proxy.dispatch("goto", ([0.5, 0.0, 0.2],), {"dry_run": True, "speed": 0.05})
    assert len([d for d in dispatched if d[0] == "goto"]) == 1
    assert dispatched[-1][2]["dry_run"] is True
    dispatched.clear()

    # Live long move (0.24m -> 3 chunks) with speed=0.05 and grip=0.0 -> switched after chunk 1 to (0.24, 0.16, 0.20)
    move = proxy.dispatch("goto", ([0.24, 0.0, 0.2],), {"speed": 0.05, "pitch": 90.0, "yaw": 0.0, "roll": 0.0, "grip": 0.0})
    assert move.reached is True
    gotos = [d for d in dispatched if d[0] == "goto"]
    assert len(gotos) >= 3
    # Every chunk preserved speed=0.05
    assert all(g[2].get("speed") == 0.05 for g in gotos)
    # BUG-V3.2-5: superseded trajectory's grip=0.0 MUST be cleared on switch (never drops object on replacement!)
    assert all("grip" not in g[2] for g in gotos)
    # Final TCP arrived at the SWITCHED target (0.24, 0.16, 0.20) with switched pitch=85.0!
    assert abs(sess.tcp[0] - 0.24) < 1e-6 and abs(sess.tcp[1] - 0.16) < 1e-6
    assert gotos[-1][2].get("pitch") == 85.0
    assert lifecycle[0] == "publish" and "start" in lifecycle and lifecycle[-1] == "stop"


def test_v32_preemptible_proxy_early_stop_aborts_immediately() -> None:
    gotos: List[Any] = []

    class _Sess:
        cameras = ["agentview", "wrist"]
        over = False
        tcp = (0.0, 0.0, 0.2)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=self.tcp)
            if name == "image":
                return np.full((32, 32, 3), 80, dtype=np.uint8)
            if name == "goto":
                gotos.append(args[0])
                self.tcp = tuple(args[0])
                return SimpleNamespace(reached=True, dropped=False, blocked=False, at=self.tcp)
            return None

    class _StopStreamer:
        def publish_obs(self, slot: Any) -> None: pass
        def start_motion(self, *a: Any, **kw: Any) -> None: pass
        def stop_motion(self, keep_fresh: bool = True) -> None: pass
        def record_micro_chunk(self) -> None: pass
        def evaluate_in_motion(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(action="early_stop", target_xyz=None, angles=None, candidate=None)

    proxy = PreemptibleSessionProxy(_Sess(), lambda: _StopStreamer(), chunk_m=0.08, max_chunks=4)
    proxy.dispatch("goto", ([0.32, 0.0, 0.2],), {"speed": 0.10, "grip": 0.0})
    # Aborted right after micro-chunk 1 (did NOT execute chunks 2..4!)
    assert len(gotos) == 1
    assert abs(gotos[0][0] - 0.08) < 1e-6


@pytest.mark.skipif(
    not Path("ops/v3/summarize.py").is_file(),
    reason="ops/v3/summarize.py not present in standalone public checkout",
)
def test_v32_summarize_aggregates_async_metrics(tmp_path: Path) -> None:
    ep = tmp_path / "run_v32" / "libero_object_t1_D05_s152"
    ep.mkdir(parents=True)
    (ep / "result.json").write_text(json.dumps({"task": "libero_object_t1_D05", "seed": 152, "success": True, "seconds": 95.0, "turns": 12}))
    (ep / "native_rtc_telemetry.json").write_text(json.dumps({
        "native_rtc_turns": 12,
        "bg_stagger_requests": 18,
        "bg_fresh_candidates": 9,
        "in_motion_switches": 2,
        "in_motion_early_stops": 1,
        "prefetch_hits": 4,
        "overlap_saved_s": 14.5,
        "micro_chunks_executed": 22,
    }))
    out_json = tmp_path / "sum.json"
    subprocess.run([sys.executable, "ops/v3/summarize.py", "--run", f"V32={tmp_path / 'run_v32'}", "--out-json", str(out_json)], check=True)
    row = json.loads(out_json.read_text())["runs"][0]
    assert row["bg_stagger_requests"] == 18
    assert row["in_motion_switches"] == 2
    assert row["in_motion_early_stops"] == 1
    assert row["prefetch_hits"] == 4
    assert row["overlap_saved_s"] == 14.5
    assert row["micro_chunks_executed"] == 22


def test_v32_bug5_ndarray_target_chunks_and_unswitched_grip_only_on_final_chunk() -> None:
    """BUG-V3.2-5: np.ndarray 3D targets are chunked cleanly; unswitched grip is applied ONLY on final chunk."""
    gotos: List[Tuple[tuple, dict]] = []

    class _Sess:
        cameras = ["agentview", "wrist"]
        over = False
        tcp = (0.0, 0.0, 0.2)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=self.tcp)
            if name == "image":
                return np.full((32, 32, 3), 80, dtype=np.uint8)
            if name == "goto":
                gotos.append((args, dict(kwargs)))
                self.tcp = tuple(args[0])
                return SimpleNamespace(reached=True, dropped=False, blocked=False, at=self.tcp)
            return None

    class _ContStreamer:
        def publish_obs(self, slot: Any) -> None: pass
        def start_motion(self, *a: Any, **kw: Any) -> None: pass
        def stop_motion(self, keep_fresh: bool = True) -> None: pass
        def record_micro_chunk(self) -> None: pass
        def evaluate_in_motion(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(action="continue_active", target_xyz=None, angles=None, candidate=None)

    proxy = PreemptibleSessionProxy(_Sess(), lambda: _ContStreamer(), chunk_m=0.08, max_chunks=4)
    proxy.dispatch("goto", (np.array([0.24, 0.0, 0.2], dtype=np.float64),), {"speed": 0.05, "grip": 0.0})
    assert len(gotos) == 3
    assert all(kw.get("speed") == 0.05 for _, kw in gotos)
    assert all("grip" not in kw for _, kw in gotos[:-1])
    assert gotos[-1][1].get("grip") == 0.0


def test_v321_proxy_passes_drain_inflight_true_on_normal_and_false_on_early_stop() -> None:
    stop_calls: List[Tuple[bool, bool]] = []

    class _Sess:
        cameras = ["agentview", "wrist"]
        over = False
        tcp = (0.0, 0.0, 0.2)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=self.tcp)
            if name == "image":
                return np.full((32, 32, 3), 80, dtype=np.uint8)
            if name == "goto":
                self.tcp = tuple(args[0])
                return SimpleNamespace(reached=True, dropped=False, blocked=False, at=self.tcp)
            return None

    class _SpyStreamer:
        def __init__(self, action: str) -> None:
            self._action = action

        def publish_obs(self, slot: Any) -> None: pass
        def start_motion(self, *a: Any, **kw: Any) -> None: pass
        def record_micro_chunk(self) -> None: pass

        def evaluate_in_motion(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(action=self._action, target_xyz=None, angles=None, candidate=None)

        def stop_motion(self, keep_fresh: bool = True, drain_inflight: bool = False) -> None:
            stop_calls.append((keep_fresh, drain_inflight))

    p1 = PreemptibleSessionProxy(_Sess(), lambda: _SpyStreamer("continue_active"), chunk_m=0.08)
    p1.dispatch("goto", ([0.24, 0.0, 0.2],), {"speed": 0.1})
    p2 = PreemptibleSessionProxy(_Sess(), lambda: _SpyStreamer("early_stop"), chunk_m=0.08)
    p2.dispatch("goto", ([0.24, 0.0, 0.2],), {"speed": 0.1})

    assert stop_calls == [(True, True), (False, False)]


def test_v322_zero_step_tax_atomic_goto_and_all_tool_async_overlap(monkeypatch) -> None:
    """Wave-v3.2.2: <0.22m goto runs in 1 atomic call (zero step tax) AND triggers bg async overlap; >0.22m caps at 2 chunks; gripper/measure/find trigger overlap."""
    monkeypatch.delenv("RTC_V32_CHUNK_M", raising=False)
    monkeypatch.delenv("RTC_V32_MAX_CHUNKS", raising=False)
    monkeypatch.delenv("RTC_V3_ACTION_PRIORITY_AFTER_PERC", raising=False)

    from robodive_v3.gateway import AgenticRtcGateway

    gw = AgenticRtcGateway("http://127.0.0.1:18400/v1", "dummy", "sensenova-roborosi-27b")
    assert gw._action_priority_after_perc == 4
    gw.close()

    tool_calls: List[str] = []
    events: List[Tuple[str, Any]] = []

    class _Sess:
        cameras = ["agentview", "wrist"]
        over = False
        tcp = (0.0, 0.0, 0.2)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=self.tcp)
            if name == "image":
                return np.full((32, 32, 3), 80, dtype=np.uint8)
            tool_calls.append(name)
            if name == "goto":
                self.tcp = tuple(args[0])
                return SimpleNamespace(reached=True, dropped=False, blocked=False, at=self.tcp)
            return SimpleNamespace(ok=True)

    class _SpyStreamer:
        def publish_obs(self, slot: Any) -> None:
            events.append(("publish", None))
        def start_motion(self, *a: Any, **kw: Any) -> None:
            events.append(("start", None))
        def stop_motion(self, keep_fresh: bool = True, drain_inflight: bool = False) -> None:
            events.append(("stop", (keep_fresh, drain_inflight)))
        def record_micro_chunk(self) -> None:
            events.append(("chunk", None))
        def evaluate_in_motion(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(action="continue_active", target_xyz=None, angles=None, candidate=None)

    sess = _Sess()
    proxy_def = PreemptibleSessionProxy(sess, lambda: _SpyStreamer())
    assert proxy_def._chunk_m == 0.0 and proxy_def._max_chunks == 1
    # v3.6 default: long 0.50m goto executes in 1 single atomic call (ZERO hidden spatial-chunk settle-step tax!)
    proxy_def.dispatch("goto", ([0.50, 0.0, 0.2],), {"speed": 0.05})
    assert tool_calls == ["goto"]
    assert ("start", None) in events and ("stop", (True, True)) in events

    # Explicit spatial chunking opt-in (chunk_m=0.20, max_chunks=2) still works cleanly!
    tool_calls.clear()
    events.clear()
    proxy = PreemptibleSessionProxy(sess, lambda: _SpyStreamer(), chunk_m=0.20, max_chunks=2)
    assert proxy._chunk_m == 0.20 and proxy._max_chunks == 2

    # 1. Normal 0.18m (<=0.20m) goto -> 1 single atomic goto call (ZERO extra step tax!) + start/stop(drain_inflight=True)
    proxy.dispatch("goto", ([0.68, 0.0, 0.2],), {"speed": 0.05})
    assert tool_calls == ["goto"]
    assert ("start", None) in events and ("stop", (True, True)) in events

    # 2. Long 0.50m (>0.20m) goto -> capped at max_chunks=2 (only 1 midpoint check!)
    tool_calls.clear()
    events.clear()
    proxy.dispatch("goto", ([1.18, 0.0, 0.2],), {"speed": 0.05})
    assert tool_calls == ["goto", "goto"]

    # 3. Wave-v3.3: gripper triggers async overlap, while measure/find/look NEVER stream & clear stale pool!
    events.clear()
    proxy.dispatch("gripper", (), {})
    assert ("start", None) in events, "gripper did not start bg streamer"
    assert ("stop", (True, True)) in events, "gripper did not drain_inflight=True"
    for op_name in ("measure", "find", "look"):
        events.clear()
        proxy.dispatch(op_name, (), {})
        assert ("start", None) not in events, f"{op_name} must NOT start bg streamer"
        assert ("stop", (False, False)) in events, f"{op_name} must hard-clear stale pool"

    # 4. Atomic <0.22m early_stop returns Move-compatible object (has .reached/.steps) with ZERO real goto steps!
    real_gotos: List[Tuple[tuple, dict]] = []
    dry_gotos: List[Tuple[tuple, dict]] = []

    class _StopSess(_Sess):
        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "goto":
                if kwargs.get("dry_run"):
                    dry_gotos.append((args, kwargs))
                    return SimpleNamespace(ok=True, reached=False, blocked=True, at=self.tcp, angles=None, steps=0)
                real_gotos.append((args, kwargs))
            return super().dispatch(name, args, kwargs)

    class _StopStreamer(_SpyStreamer):
        _current_turn_seq = 1
        def evaluate_in_motion(self, *a: Any, between_call: bool = False, **kw: Any) -> Any:
            if between_call:
                return SimpleNamespace(action="early_stop", target_xyz=None, angles=None, candidate=None)
            return SimpleNamespace(action="continue_active", target_xyz=None, angles=None, candidate=None)

    stop_proxy = PreemptibleSessionProxy(_StopSess(), lambda: _StopStreamer())
    stop_proxy.dispatch("goto", ([0.05, 0.0, 0.2],), {"speed": 0.05})  # call 0
    real_gotos.clear()
    m = stop_proxy.dispatch("goto", ([0.10, 0.0, 0.2],), {"speed": 0.05})  # call 1 (between-call early_stop)
    assert m.reached is False and m.blocked is True and m.ok is False and m.steps == 0
    assert real_gotos == []
