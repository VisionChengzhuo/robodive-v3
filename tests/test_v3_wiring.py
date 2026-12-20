"""End-to-end wiring tests for clean `robodive_v3` (`--mode baseline | v3`, zero legacy `duplex`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import httpx
import numpy as np

from robodive_v3.vision_ik import (
    _is_session_over,
    build_session_ik_checker,
    build_session_rgb_overlay_renderer,
)


def test_v3_is_session_over_and_dry_run_ik_checker() -> None:
    assert _is_session_over(SimpleNamespace(over=False)) is False
    assert _is_session_over(SimpleNamespace(over=True)) is True
    assert _is_session_over(SimpleNamespace(over=lambda: False)) is False
    assert _is_session_over(SimpleNamespace(over=lambda: True)) is True

    calls: List[Tuple[str, tuple, dict]] = []

    class _DispatchSession:
        cameras = ["agentview", "wrist"]
        over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            calls.append((name, args, kwargs))
            assert kwargs.get("dry_run") is True
            if args[0][0] > 0.9:
                return {"reach": {"ok": False, "err_mm": 18.0, "why": "joint limit"}}
            return SimpleNamespace(reached=True, reach={"ok": True, "err_mm": 0.3})

    chk = build_session_ik_checker(_DispatchSession())
    assert chk is not None
    assert chk((0.5, 0.0, 0.2), (90.0, 0.0, 0.0)) == {"ok": True, "err_mm": 0.3, "reason": ""}
    assert chk((1.2, 0.0, 0.2), None) == {"ok": False, "err_mm": 18.0, "reason": "joint limit"}
    assert build_session_ik_checker(SimpleNamespace(dispatch=lambda *a: {"unknown": 1}))((0.5, 0.0, 0.2)) is None
    assert build_session_ik_checker(SimpleNamespace()) is None


def test_v3_overlay_renderer_tcp_arrows_and_per_view_meta() -> None:
    class _PartialFovSession:
        cameras = ["agentview", "wrist"]
        over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=(0.45, 0.0, 0.25))
            if name == "image":
                return np.full((64, 64, 3), 100, dtype=np.uint8)
            if name == "to_pixel":
                xyz, cam = args
                return (32.0 + float(xyz[0]) * 10.0, 32.0 + float(xyz[1]) * 10.0) if cam == "agentview" else None
            return None

    r = build_session_rgb_overlay_renderer(_PartialFovSession())
    out = r([{"targets_xyz": [[0.55, 0.1, 0.15]]}, {"targets_xyz": [[0.52, -0.1, 0.15]]}])
    assert out is not None
    assert out["_overlay_meta"] == {"projected_primary": True, "projected_wrist": False, "raw_only": False}
    assert r.projected_primary_count == 1 and r.raw_only_count == 0

    out_raw = r([{"targets_xyz": []}, {"targets_xyz": []}])
    assert out_raw is not None
    assert out_raw["_overlay_meta"] == {"projected_primary": False, "projected_wrist": False, "raw_only": True}
    assert r.raw_only_count == 1


def test_v3_run_episode_e2e_real_episode_and_decision2(tmp_path: Path, monkeypatch) -> None:
    """Real upstream Episode.run() + dispatch()-only session + real Decision2Client(MockTransport)."""
    import hexashell.runtime.episode as ep_mod
    from hexashell.runtime.episode import Settings
    from hexashell.runtime.session import Session as _BaseSession
    from robodive_v3.runner import run_episode

    monkeypatch.setenv("RTC_NATIVE_K", "2")
    monkeypatch.setenv("RTC_NATIVE_ACTION_M", "2")
    monkeypatch.setenv("RTC_NATIVE_ACTION_HARVEST_S", "1.0")
    monkeypatch.setenv("RTC_S2_ADAPTIVE_ADMISSION", "0")
    monkeypatch.setenv("RTC_NATIVE_IK_PRESCREEN", "1")
    monkeypatch.setattr(ep_mod.cards, "system_prompt", lambda *a, **kw: "You are a robot.")

    class _StubKernel:
        def __init__(self, *a, **kw):
            pass
        def start(self):
            pass
        def close(self):
            pass
        def run(self, code: str):
            return SimpleNamespace(stdout="ok", stderr="", error=None, seconds=0.01)

    monkeypatch.setattr(ep_mod, "Kernel", _StubKernel, raising=False)

    class _DispatchOnlySession(_BaseSession):
        cameras = ["agentview", "wrist"]
        over = False
        deadline_budgets = 1.0
        perception = {"sam3": False}
        proxy = None

        def open(self, settings, rec, attach):
            self._rec = rec
        def close(self):
            pass
        def record_name(self):
            return "v3_demo_s1"
        def prompt_folder(self):
            return "liberopro2"
        def card(self, settings):
            return ("Pick object.", 0)
        def start_pictures(self):
            return [("agentview", np.full((64, 64, 3), 90, dtype=np.uint8))]
        def dispatch(self, name, args, kwargs):
            if name == "image":
                return np.full((64, 64, 3), 120, dtype=np.uint8)
            if name == "state":
                return SimpleNamespace(at=(0.45, 0.0, 0.25))
            if name == "to_pixel":
                xyz, cam = args
                return (32.0 + float(xyz[0]) * 10.0, 32.0 + float(xyz[1]) * 10.0)
            if name == "goto" and kwargs.get("dry_run"):
                return SimpleNamespace(reached=True, reach={"ok": True, "err_mm": 0.2})
            return None
        def score(self):
            return {"success": True, "score": 1.0}

    def _sse_tool(name: str, args_d: dict) -> bytes:
        c1 = json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": f"c_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args_d)}}]}, "finish_reason": None}]})
        c2 = json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 100, "completion_tokens": 25}})
        return f"data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n".encode("utf-8")

    req_i = {"n": 0}

    def _s2_handler(request: httpx.Request) -> httpx.Response:
        i = req_i["n"]
        req_i["n"] += 1
        if i < 2:
            code = "robot.goto([0.5, 0.1, 0.2])" if i == 0 else "robot.goto([0.52, -0.05, 0.18])"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool("python", {"code": code}))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_tool("finish", {"status": "stuck", "summary": "done"}))

    def _d2_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"answers": {"select_idle": {"choice": "cand_1", "probabilities": {"cand_0": 0.20, "cand_1": 0.72, "none_replan": 0.08}}}},
        )

    settings = Settings(
        api="openai",
        api_base="http://127.0.0.1:18400/v1",
        model="sensenova-roborosi-27b",
        reasoning_effort="medium",
        max_turns=2,
        depth=False,
        skills=False,
    )
    settings.api_key = lambda: "dummy"

    res = run_episode(
        _DispatchOnlySession({"task": "v3_demo", "seed": 1}),
        settings,
        tmp_path,
        mode="v3",
        decision2_backend="decision2",
        decision2_url="https://generativelanguage.googleapis.com/v1beta/decisions",
        async_transport=httpx.MockTransport(_s2_handler),
        decision2_transport=httpx.MockTransport(_d2_handler),
    )
    assert res["mode"] == "v3"
    ep_dir = Path(res["record_dir"])
    tel = json.loads((ep_dir / "native_rtc_telemetry.json").read_text(encoding="utf-8"))
    assert tel["decision2_init_ok"] is True
    assert tel["action_bok_ok"] >= 1
    assert tel["action_bok_errors"] == 0
    assert tel["action_bok_overruled_fastest"] >= 1
    assert tel["overlay_projected_primary_count"] >= 1
    assert tel["ik_check_calls"] >= 2
    ev_txt = (ep_dir / "events.jsonl").read_text(encoding="utf-8")
    assert '"direct_stream": true' not in ev_txt

    # Verify ops/v3/summarize.py aggregates cleanly
    summ = Path("/ytech_m2v8_hdd/tcz/agentic-rtc/ops/v3/summarize.py")
    out_json = tmp_path / "summary.json"
    subprocess.run([sys.executable, str(summ), "--run", f"V3={tmp_path}", "--out-json", str(out_json)], check=True)
    sdata = json.loads(out_json.read_text(encoding="utf-8"))
    assert sdata["runs"][0]["bok_ok"] >= 1
    assert sdata["runs"][0]["overlay_projected_primary"] >= 1


def test_v3_bug4_strict_bool_ik_and_dual_arm_left_tcp_start() -> None:
    # Non-bool reached/ok strings or None MUST return None (never coerce bool("false") -> True!)
    assert build_session_ik_checker(SimpleNamespace(dispatch=lambda *a: {"reached": "false"}))((0.5, 0.0, 0.2)) is None
    assert build_session_ik_checker(SimpleNamespace(dispatch=lambda *a: {"reached": None}))((0.5, 0.0, 0.2)) is None
    assert build_session_ik_checker(SimpleNamespace(dispatch=lambda *a: SimpleNamespace(reached="false")))((0.5, 0.0, 0.2)) is None
    assert build_session_ik_checker(SimpleNamespace(dispatch=lambda *a: {"reached": False}))((0.5, 0.0, 0.2))["ok"] is False

    # Dual-arm left-arm candidate MUST project start_xyz from arms["left"].at (not right!)
    seen_pts: List[Tuple[float, float, float]] = []

    class _DualSession:
        cameras = ["head", "right_wrist", "left_wrist"]
        over = False

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(arms={"right": SimpleNamespace(at=(0.8, -0.3, 0.4)), "left": SimpleNamespace(at=(0.2, 0.3, 0.4))})
            if name == "image":
                return np.full((64, 64, 3), 100, dtype=np.uint8)
            if name == "to_pixel":
                xyz, cam = args
                seen_pts.append(tuple(xyz))
                return (32.0 + float(xyz[0]) * 10.0, 32.0 + float(xyz[1]) * 10.0)
            return None

    r = build_session_rgb_overlay_renderer(_DualSession())
    out = r([{"arm": "left", "targets_xyz": [[0.25, 0.35, 0.2]]}])
    assert out is not None and out["_overlay_meta"]["projected_primary"] is True
    assert (0.2, 0.3, 0.4) in seen_pts
    assert (0.8, -0.3, 0.4) not in seen_pts


def test_v3_ops_defaults_and_zero_legacy_references(monkeypatch) -> None:
    """Regression for BUG-V3-OPS-1/2/3: CLI defaults (history_reasoning=True, sam3_url), dummy key, zero legacy v2 refs."""
    from robodive_v3.runner import build_arg_parser

    args = build_arg_parser().parse_args(["--task", "libero_spatial_t0_BASE", "--seed", "152", "--out", "/tmp/v3t", "--sam3-url", "http://127.0.0.1:18300"])
    assert args.history_reasoning is True
    assert args.sam3_url == "http://127.0.0.1:18300"

    ops_v3 = Path("/ytech_m2v8_hdd/tcz/agentic-rtc/ops/v3")
    if ops_v3.is_dir():
        for f in ops_v3.glob("*.py"):
            txt = f.read_text(encoding="utf-8")
            assert "run_robodojo_episode_5kpro.sh" not in txt, f"Legacy v2 script ref in {f.name}"
            assert "robodive_v2" not in txt, f"Legacy robodive_v2 import in {f.name}"
        sh = ops_v3 / "run_robodojo_episode.sh"
        assert sh.is_file()
        sh_txt = sh.read_text(encoding="utf-8")
        assert "launch_xpl_v3.py" in sh_txt and "OPENAI_API_KEY" in sh_txt and "HEXASHELL_SAM3_URL" in sh_txt


def test_v3_make_robodojo_policy_host_imports_real_adapter(tmp_path: Path) -> None:
    from robodive_v3.runner import make_robodojo_policy_host

    host = make_robodojo_policy_host({"result_dir": str(tmp_path), "debug": True})
    assert hasattr(host, "reset") and hasattr(host, "update_obs") and hasattr(host, "get_action")


def test_v3_launch_xpl_registers_model_template_contract() -> None:
    lx_path = Path("/ytech_m2v8_hdd/tcz/agentic-rtc/ops/v3/launch_xpl_v3.py")
    if lx_path.is_file():
        src = lx_path.read_text(encoding="utf-8")
        assert "class Model(ModelTemplate):" in src
        assert "mod.Model = Model" in src
        for meth in ("def reset(", "def update_obs(", "def get_action(", "def on_trial_end("):
            assert meth in src, f"Missing {meth} on XPolicyLab Model"

import pytest as _pytest_v361


@_pytest_v361.fixture(autouse=True)
def _disable_v361_smart_k1_for_legacy_2msg_tests(monkeypatch):
    """Legacy v3.0-v3.3 unit tests use synthetic 2-message [system, user] fixtures to test K>1 racing."""
    monkeypatch.setenv("RTC_V361_SMART_K1", "0")
