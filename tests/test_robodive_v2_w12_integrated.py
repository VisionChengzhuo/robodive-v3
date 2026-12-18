"""RoboDive v2 Wave-12 Full-Stack Integrated L0 Test Suite (0 API Tokens).

Verifies the merged `feat/wave12-robodojo-2x` branch combining:
- `w12/perception-swan-sam3-sys1` (SWAN prewarmer, single-flight SAM3, GPU FPN wrapper, AsyncSys1)
- `w12/sys0-chunk-motion-insert` (S0 ChunkedBridge/Driver, S1 v4_adaptive, S6 AutoInsert/pre_descend/both() fusion)
- `w12/duplex-brace-cascade` (S2 BRACE 4-hazard cascade, HysteresisVisionWindow, AsyncCompaction, Late-Bound K=2, D4 telemetry, diag_breakdown)
- Glue-1 (`max_turns: 50` in BOTH deploy YAMLs) & Glue-2 (unified presets + end-to-end telemetry plumbing).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict

import pytest

from robodive_v2.duplex.contracts import DuplexConfig
from robodive_v2.duplex.engine import DuplexEpisodeRunner
from robodive_v2.eval.diag_breakdown import evaluate_paired_runs, load_episodes_from_dir, main as diag_main
from robodive_v2.eval.xpl_policy import (
    RoboDivePolicyHost,
    Sys0Wave12RuntimeToggles,
    _persist_sys0_wave12_telemetry,
    build_robodojo_integrated_config,
)
from robodive_v2.integrated import (
    IntegratedConfig,
    RoboDiveV2Runtime,
    build_arg_parser,
    config_from_args,
)
from robodive_v2.sys0.chunked_bridge import ChunkPolicyConfig, ChunkedBridge

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Wave-12 Audited Presets (`sync_baseline`, `w12_fixed_arch`, `w12_full_cascade`)
# ---------------------------------------------------------------------------
def test_w12_presets_sync_baseline_fixed_arch_and_full_cascade(monkeypatch: pytest.MonkeyPatch) -> None:
    # A. sync_baseline: strict baseline parity, all W12 features OFF, Bridge(K=1)
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "sync_baseline")
    ic_base = build_robodojo_integrated_config({})
    tg_base = Sys0Wave12RuntimeToggles.from_cfg({}, mode=ic_base.mode, two_hands=ic_base.effective_robodojo_two_hands(), icfg=ic_base)
    assert ic_base.mode == "sync_baseline"
    assert ic_base.max_turns_cap == 50
    assert ic_base.effort_routing_mode == "fixed"
    assert ic_base.images_max_cap == 90 and ic_base.images_low_cap == 60
    assert not ic_base.enable_chunked_bridge and not tg_base.chunk_policy.enabled
    assert ic_base.robodojo_motion_profile is None and tg_base.motion_profile is None
    assert not ic_base.effective_robodojo_two_hands() and not tg_base.two_hands
    assert not ic_base.enable_auto_insert and not ic_base.enable_bimanual_fuse
    assert not ic_base.enable_swan_prewarmer and not ic_base.enable_async_sys1
    assert not ic_base.enable_late_bound_k2

    host_base = RoboDivePolicyHost({"poll_s": 5.0, "result_dir": "/tmp"})
    assert not isinstance(host_base.bridge, ChunkedBridge)

    # B. w12_fixed_arch (L2-A mandatory pure-architecture fixed-effort control)
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "w12_fixed_arch")
    ic_fix = build_robodojo_integrated_config({})
    tg_fix = Sys0Wave12RuntimeToggles.from_cfg({}, mode=ic_fix.mode, two_hands=ic_fix.effective_robodojo_two_hands(), icfg=ic_fix)
    assert ic_fix.mode == "robodive_v2"
    assert ic_fix.max_turns_cap == 50
    assert ic_fix.images_max_cap == 90 and ic_fix.images_low_cap == 60
    assert ic_fix.effort_routing_mode == "fixed"
    assert ic_fix.enable_prompt_cache_key is True
    assert ic_fix.enable_hysteresis_vision_window is True and ic_fix.vision_window_symmetric_parity is True
    assert ic_fix.enable_async_compaction is True
    assert ic_fix.enable_late_bound_k2 is False
    assert ic_fix.enable_swan_prewarmer is True and ic_fix.enable_sam3_single_flight is True
    assert ic_fix.enable_pre_descend_refine is False
    assert ic_fix.enable_async_sys1 is False  # Default OFF per #19/#24!
    assert tg_fix.chunk_policy.enabled and tg_fix.chunk_policy.k_empty == 6 and tg_fix.chunk_policy.k_carry == 2
    assert tg_fix.motion_profile == "v4_adaptive"
    assert (not tg_fix.enable_auto_insert) and (not tg_fix.enable_pre_descend) and tg_fix.enable_bimanual_fuse and tg_fix.two_hands

    host_fix = RoboDivePolicyHost({"poll_s": 5.0, "result_dir": "/tmp"})
    assert isinstance(host_fix.bridge, ChunkedBridge)
    assert host_fix.bridge.policy.k_empty == 6 and host_fix.bridge.policy.k_carry == 2

    # C. w12_full_cascade (L2-B full stack) + fast model override
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "w12_full_cascade")
    monkeypatch.setenv("ROBODIVE_CASCADE_FAST_MODEL", "qwen3.8-omni-flash")
    ic_full = build_robodojo_integrated_config({})
    assert ic_full.mode == "robodive_v2"
    assert ic_full.effort_routing_mode == "adaptive_v3_cascade"
    assert ic_full.cascade_fast_model == "qwen3.8-omni-flash"
    assert ic_full.enable_late_bound_k2 is True and ic_full.late_bound_k2_min_remaining_s == 4.0
    assert ic_full.enable_prompt_cache_key is True and ic_full.enable_async_compaction is True
    assert ic_full.enable_swan_prewarmer is True and ic_full.enable_chunked_bridge is True
    assert ic_full.enable_async_sys1 is False

    # D. CLI `--w12-preset` round-trip
    ns = build_arg_parser().parse_args(
        ["--bench", "robodojo", "--task", "t", "--seed", "0", "--out", "/tmp/o", "--w12-preset", "w12_full_cascade"]
    )
    ic_cli = config_from_args(ns)
    assert ic_cli.w12_preset == "w12_full_cascade"
    assert ic_cli.effort_routing_mode == "adaptive_v3_cascade"
    assert ic_cli.cascade_fast_model == "gpt-5.6-luna"
    assert ic_cli.max_turns_cap == 50


# ---------------------------------------------------------------------------
# 2. Full Runtime Construction Across All 4 Subsystems
# ---------------------------------------------------------------------------
def test_w12_full_runtime_construction_and_all_subsystems_wired() -> None:
    rt_base = RoboDiveV2Runtime(IntegratedConfig.from_w12_preset("sync_baseline", benchmark="robodojo"))
    try:
        assert not rt_base.perception.swan_prewarmer.enabled
        assert not rt_base.live_sys1_hook._async_sys1_enabled
        assert rt_base.duplex_cfg.effort_routing_mode == "fixed"
        assert rt_base.duplex_cfg.enable_late_bound_k2 is False
    finally:
        rt_base.close()

    rt_fix = RoboDiveV2Runtime(IntegratedConfig.from_w12_preset("w12_fixed_arch", benchmark="robodojo"))
    try:
        assert rt_fix.perception.swan_prewarmer.enabled is True
        assert rt_fix.perc_cfg.enable_sam3_single_flight is True
        assert rt_fix.live_sys1_hook._async_sys1_enabled is False
        assert rt_fix.duplex_cfg.effort_routing_mode == "fixed"
        assert rt_fix.duplex_cfg.enable_async_compaction is True
        assert rt_fix.duplex_cfg.enable_prompt_cache_key is True
        assert rt_fix.live_sys0_hook.cfg.motion_profile == "v4_adaptive"
        assert rt_fix.live_sys0_hook.cfg.enable_auto_insert is False
        assert rt_fix.live_sys0_hook.cfg.enable_pre_descend is False
        assert rt_fix.live_sys0_hook.cfg.enable_bimanual_fuse is True
    finally:
        rt_fix.close()

    rt_full = RoboDiveV2Runtime(IntegratedConfig.from_w12_preset("w12_full_cascade", benchmark="robodojo"))
    try:
        assert rt_full.perception.swan_prewarmer.enabled is True
        assert rt_full.duplex_cfg.effort_routing_mode == "adaptive_v3_cascade"
        assert rt_full.duplex_cfg.cascade_fast_model == "gpt-5.6-luna"
        assert rt_full.duplex_cfg.enable_late_bound_k2 is True
        assert rt_full.duplex_cfg.enable_k2_double_buffer is True
        assert rt_full.duplex_cfg.stream_fast_cancel_httpx is True
        meta = rt_full.config.metadata_dict()
        assert meta["switches"]["w12_preset"] == "w12_full_cascade"
        assert meta["switches"]["swan_prewarmer"] is True
        assert meta["switches"]["chunked_bridge"] is True
        assert meta["switches"]["auto_insert"] is False
        assert meta["switches"]["bimanual_fuse"] is True
        assert meta["switches"]["late_bound_k2"] is True
        assert meta["switches"]["async_sys1"] is False
    finally:
        rt_full.close()


# ---------------------------------------------------------------------------
# 3. End-to-End ChunkedBridge + D4 + Parity Telemetry -> result.json -> diag_breakdown.py
# ---------------------------------------------------------------------------
def test_w12_end_to_end_chunked_bridge_d4_telemetry_to_diag_breakdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROBODIVE_GPU_SKU", "NVIDIA GeForce RTX 4090")

    # Simulate a ChunkedBridge that executed 15 actions across 4 chunk dispatches (5, 5, 4, 1) -> chunk_k_mean=3.75
    br = ChunkedBridge(poll_s=5.0, policy=ChunkPolicyConfig(enabled=True, k_empty=5, k_carry=2))
    br.get_obs_calls = 5
    br.take_action_calls = 15
    br.chunk_dispatches = 4

    class _FakeSession:
        bridge = br
        host = None
        chunked_driver = None

    def _emit_episode(ep_dir: Path, *, mode: str, task: str, ep_id: str, wall_s: float, turns: int, success: bool, use_chunk: bool) -> None:
        ep_dir.mkdir(parents=True, exist_ok=True)
        # Seed initial HexaShell-like result.json
        (ep_dir / "result.json").write_text(
            json.dumps(
                {
                    "task": task,
                    "episode_id": ep_id,
                    "success": success,
                    "turns": turns,
                    "seconds": wall_s,
                    "settings": {"max_turns": 50, "skills": False, "depth": False, "images_max": 90, "images_low": 60},
                }
            ),
            encoding="utf-8",
        )
        t_box = [0.0]

        def clk() -> float:
            return t_box[0]

        cfg = DuplexConfig(
            mode=mode,  # type: ignore[arg-type]
            effort_routing_mode=("adaptive_v3_cascade" if mode == "robodive_v2" else "fixed"),
            cascade_fast_model=("claude-haiku-5-5" if mode == "robodive_v2" else None),
        )
        runner = DuplexEpisodeRunner(cfg, clock=clk)
        runner._active_model_name = "gpt-6.2-astra"
        runner._ep_max_turns = 50
        runner._ep_skills = False
        runner._ep_use_depth = False
        runner.tracker.start_episode()
        with runner.tracker.span("cloud_wait"):
            t_box[0] += wall_s * 0.55
        runner.tracker.record_cloud_turn_timing(ttft_s=wall_s * 0.42, total_s=wall_s * 0.55)
        with runner.tracker.span("perception_wait"):
            t_box[0] += wall_s * 0.10
        with runner.tracker.span("sim_motion"):
            t_box[0] += wall_s * 0.35
        runner.tracker.record_ipc_poll(wall_s * 0.04)
        runner.tracker.record_model_turn("gpt-6.2-astra", effort="xhigh", usage={"prompt": 4000, "completion": 100, "cached": 3500, "reasoning": 30})
        if mode == "robodive_v2":
            runner.tracker.record_model_turn("claude-haiku-5-5", effort="low", usage={"prompt": 2000, "completion": 80, "cached": 1600, "reasoning": 0})
        runner.tracker.record_turn(turns)
        if use_chunk:
            runner._harvest_session_chunk_telemetry(_FakeSession())
        else:
            runner.tracker.record_action_chunk_stats(chunk_k_mean=1.0, get_obs_calls=15, take_action_calls=15)
        bd = runner.tracker.finalize()
        runner._write_breakdown(ep_dir, bd)
        if use_chunk:
            toggles = Sys0Wave12RuntimeToggles.from_cfg(
                {},
                mode="robodive_v2",
                two_hands=True,
                icfg=IntegratedConfig.from_w12_preset("w12_full_cascade", benchmark="robodojo"),
            )
            _persist_sys0_wave12_telemetry(ep_dir, br, type("H", (), {"telemetry_snapshot": lambda self: {}})(), toggles)

    base_root = tmp_path / "base"
    cand_root = tmp_path / "cand"
    tasks = [
        ("stack_blocks", True, 300.0, True, 130.0),
        ("insert_tubes", False, 310.0, True, 145.0),
        ("organize_table", True, 320.0, True, 150.0),
        ("swap_blocks", True, 270.0, True, 120.0),
    ]
    for task, b_ok, b_s, c_ok, c_s in tasks:
        _emit_episode(base_root / task / "l10", mode="sync_baseline", task=task, ep_id="l10", wall_s=b_s, turns=18, success=b_ok, use_chunk=False)
        _emit_episode(cand_root / task / "l10", mode="robodive_v2", task=task, ep_id="l10", wall_s=c_s, turns=11, success=c_ok, use_chunk=True)

    # Verify candidate result.json has ChunkedBridge + D4 + #15/#20 parity fields
    cand_res = json.loads((cand_root / "insert_tubes" / "l10" / "result.json").read_text(encoding="utf-8"))
    assert cand_res["chunk_k_mean"] == pytest.approx(3.75)
    assert cand_res["get_obs_calls"] == 5 and cand_res["take_action_calls"] == 15
    assert cand_res["latency_breakdown"]["chunk_k_mean"] == pytest.approx(3.75)
    assert cand_res["gpu_sku"] == "NVIDIA GeForce RTX 4090"
    assert cand_res["max_turns"] == 50 and cand_res["skills"] is False and cand_res["use_depth"] is False
    assert cand_res["model_call_counts"] == {"gpt-6.2-astra": 1, "claude-haiku-5-5": 1}

    # Feed directly into diag_breakdown.py with strict parity ON -> 0 violations, Stretch PASS!
    base_recs = load_episodes_from_dir(base_root)
    cand_recs = load_episodes_from_dir(cand_root)
    report = evaluate_paired_runs(base_recs, cand_recs, official_denom=4, strict_parity=True, require_gpu_sku=True, n_boot=1000)
    assert report["parity_violations"] == []
    assert report["sr"]["v2_wins"] == 1 and report["sr"]["base_wins"] == 0
    assert report["speed"]["common_success"]["mean_speedup"] > 2.0
    assert report["d4_components"]["candidate"]["chunk_k_mean"] == pytest.approx(3.75)
    assert report["d4_components"]["candidate"]["get_obs_calls"] == pytest.approx(5.0)
    assert report["d4_components"]["baseline"]["chunk_k_mean"] == pytest.approx(1.0)
    assert report["rev503_acceptance"]["stretch_pass"] is True
    assert diag_main(["--baseline", str(base_root), "--candidate", str(cand_root), "--official-denom", "4"]) == 0


# ---------------------------------------------------------------------------
# 4. Glue-1 Both Deploy YAMLs Locked max_turns=50 + Zero Upstream Diff + Static Scan
# ---------------------------------------------------------------------------
def test_w12_both_deploy_ymls_max_turns_50_zero_upstream_diff_and_static_scan() -> None:
    for rel in ("robodive_v2/eval/deploy_robodive_v2.yml", "robodive_v2/eval/xpl_robodive/deploy.yml"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert re.search(r"^max_turns:\s*50\b", txt, re.M) is not None, f"{rel} missing max_turns: 50"
        assert re.search(r"^skills:\s*false\b", txt, re.M) is not None, f"{rel} missing skills: false"

    out = subprocess.check_output(
        ["git", "diff", "--name-only", "origin/feat/robodojo-phase2-ready..HEAD", "--", "hexashell/", "xpolicylab/"],
        cwd=str(REPO_ROOT),
    ).decode("utf-8").strip()
    assert out == "", f"Upstream files modified: {out}"

    bad_tasks = re.compile(
        r"\b(insert_tubes|insert_key|plug_in_charger|fasten_screws|press_by_number|"
        r"stack_blocks|organize_table|arrange_largest|fill_egg_holder|open_drawer|"
        r"close_drawer|sort_blocks|fold_cloth|screwdriver|charger|egg_holder)\b",
        re.I,
    )
    bad_persist = re.compile(r"\b(pickle|sqlite3|shelve|memory_bank|skill_bank)\b|skills\s*=\s*True")
    bad_oracle = re.compile(r"\b(get_contact_forces|get_world_pose|check_success|is_success|use_depth\s*=\s*True)\b")
    for p in sorted((REPO_ROOT / "robodive_v2").rglob("*.py")):
        if "/tests/" in str(p) or p.name.startswith("test_"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        assert not bad_tasks.search(text), f"Task hardcode in {p}"
        assert not bad_persist.search(text), f"Persistence/skills in {p}"
        assert not bad_oracle.search(text), f"Oracle/depth in {p}"


def test_w12_responses_dev_input_preset_and_sync_baseline_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config
    from robodive_v2.integrated import IntegratedConfig

    # W12 presets enable responses_dev_input=True by default; sync_baseline forces False
    c_fixed = IntegratedConfig.from_w12_preset("w12_fixed_arch", benchmark="robodojo")
    c_casc = IntegratedConfig.from_w12_preset("w12_full_cascade", benchmark="robodojo")
    c_sync = IntegratedConfig.from_w12_preset(
        "sync_baseline",
        benchmark="robodojo",
        overrides={"responses_dev_input": True},
    )
    assert c_fixed.responses_dev_input is True
    assert c_fixed.to_duplex_config().responses_dev_input is True
    assert c_casc.responses_dev_input is True
    assert c_casc.to_duplex_config().responses_dev_input is True
    assert c_sync.responses_dev_input is False
    assert c_sync.to_duplex_config().responses_dev_input is False

    # Env override ROBODIVE_RESPONSES_DEV_INPUT=0 disables it on w12_full_cascade
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "w12_full_cascade")
    monkeypatch.setenv("ROBODIVE_RESPONSES_DEV_INPUT", "0")
    c_env_off = build_robodojo_integrated_config({})
    assert c_env_off.responses_dev_input is False

    # Env override ROBODIVE_RESPONSES_DEV_INPUT=1 stays strictly False on sync_baseline
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "sync_baseline")
    monkeypatch.setenv("ROBODIVE_RESPONSES_DEV_INPUT", "1")
    c_sync_env = build_robodojo_integrated_config({})
    assert c_sync_env.responses_dev_input is False


def test_w12_lean_and_off_prompt_profiles_and_non_sticky_brace_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    from robodive_v2.duplex.engine import build_robodive_v2_harness_addendum
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config
    from robodive_v2.integrated import IntegratedConfig

    # `off` adds zero bytes even when two_hands=True
    assert build_robodive_v2_harness_addendum(prompt_profile="off", enable_compound_cell_prompt=True, two_hands=True) == ""

    # `w12_lean` is ultra-short (<=4 bullet lines, <700 chars) and includes robot.both without 10-line bloat
    lean = build_robodive_v2_harness_addendum(prompt_profile="w12_lean", enable_compound_cell_prompt=True, two_hands=True)
    assert len(lean) < 700
    assert "robot.both(" in lean
    assert "Coordinated Dual-Arm API" not in lean
    bullets = [ln for ln in lean.splitlines() if ln.strip().startswith("- ")]
    assert len(bullets) <= 4

    # Default w12_full_cascade uses w12_lean + gpt-5.6-luna(none) + non-sticky BRACE
    c_full = IntegratedConfig.from_w12_preset("w12_full_cascade", benchmark="robodojo")
    assert c_full.prompt_profile == "w12_lean"
    assert c_full.cascade_fast_model == "gpt-5.6-luna"
    assert c_full.cascade_fast_effort == "none"
    assert c_full.brace_lock_on_strike3 is False
    assert c_full.brace_anomaly1_turns == 1
    assert c_full.brace_anomaly2_turns == 2
    assert c_full.brace_decay_clean_turns == 1

    # ROBODIVE_PROMPT_PROFILE=off overrides preset cleanly to zero-addendum baseline prompt
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "w12_full_cascade")
    monkeypatch.setenv("ROBODIVE_PROMPT_PROFILE", "off")
    c_off = build_robodojo_integrated_config({})
    assert c_off.prompt_profile == "off"
    assert c_off.enable_compound_cell_prompt is False


def test_w12_same_model_low_and_med_presets_and_router(monkeypatch: pytest.MonkeyPatch) -> None:
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config

    for preset, exp_mode, exp_eff in (
        ("w12_same_low", "adaptive_same_low", "low"),
        ("w12_same_med", "adaptive_same_med", "medium"),
    ):
        monkeypatch.setenv("ROBODIVE_W12_PRESET", preset)
        monkeypatch.delenv("ROBODIVE_PROMPT_PROFILE", raising=False)
        monkeypatch.delenv("ROBODIVE_BRACE_TURN0_BASE", raising=False)
        ic = build_robodojo_integrated_config({})
        assert ic.mode == "robodive_v2"
        assert ic.effort_routing_mode == exp_mode
        assert ic.cascade_fast_model is None
        assert ic.responses_dev_input is True
        assert ic.prompt_profile == "w12_lean"
        assert ic.enable_late_bound_k2 is False
        assert ic.brace_long_horizon_lock_turn == 20
        assert ic.brace_cum_anomaly_lock == 0
        assert ic.brace_lock_on_strike3 is False

        router = AdaptiveEffortRouter(
            mode=exp_mode,
            base_effort="xhigh",
            ceiling_model="gpt-6.2-astra",
            brace_lock_on_strike3=ic.brace_lock_on_strike3,
            brace_anomaly1_turns=ic.brace_anomaly1_turns,
            brace_anomaly2_turns=ic.brace_anomaly2_turns,
            brace_decay_clean_turns=ic.brace_decay_clean_turns,
            brace_turn0_base=ic.brace_turn0_base,
        )
        # Hot-bucket default (#151/#152): Turn 0 starts straight in low/medium (0 switches on clean episode!)
        assert ic.brace_turn0_base is False
        d0 = router.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=0))
        assert d0.effort == exp_eff and d0.target_model == "gpt-6.2-astra" and d0.tier == "tier_f"
        # Unmeasured, zoom, partly_hidden, holding, single mild_short MUST NOT thrash the hot KV bucket!
        d1 = router.select_effort(
            EffortRoutingContext(
                turn_index=1,
                measured_thing_count=1,
                prev_had_contact_zoom=True,
                holding_now=True,
                prev_motion_not_clean=True,
                prev_stdout="Thing#1 center (0.1, 0.2, 0.8) ⚠ partly hidden",
                is_bimanual=False,
            )
        )
        assert d1.effort == exp_eff and d1.target_model == "gpt-6.2-astra" and d1.tier == "tier_f"
        # Genuine hard anomaly escalates 1 turn to xhigh, then clean turn returns to hot low/medium bucket
        d2 = router.select_effort(EffortRoutingContext(turn_index=2, measured_thing_count=3, prev_had_error=True, is_bimanual=True))
        assert d2.effort == "xhigh" and d2.target_model == "gpt-6.2-astra"
        d3 = router.select_effort(EffortRoutingContext(turn_index=3, measured_thing_count=3, is_bimanual=True))
        assert d3.effort == exp_eff and d3.target_model == "gpt-6.2-astra"
        # K=2 standby uses same-model fast effort
        ok_k2, k2_eff, _ = router.should_spawn_k2(5.5, holding_now=False, stream_done=True, is_bimanual=True)
        assert ok_k2 is True and k2_eff == exp_eff

    # ROBODIVE_BRACE_TURN0_BASE=1 optionally enables xhigh Turn 0 planning
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "w12_same_low")
    monkeypatch.setenv("ROBODIVE_BRACE_TURN0_BASE", "1")
    ic_t0 = build_robodojo_integrated_config({})
    assert ic_t0.brace_turn0_base is True
    r_t0 = AdaptiveEffortRouter(
        mode="adaptive_same_low",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        brace_turn0_base=True,
    )
    assert r_t0.select_effort(EffortRoutingContext(turn_index=0, measured_thing_count=0)).effort == "xhigh"


def test_w12_same_med_monotonic_long_horizon_and_cum_anomaly_latch() -> None:
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext

    # 1. Clean episode stays in hot medium through Turn 17, then latches ONCE to xhigh at Turn 18!
    r1 = AdaptiveEffortRouter(
        mode="adaptive_same_med",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        brace_lock_on_strike3=False,
        brace_anomaly1_turns=1,
        brace_anomaly2_turns=2,
        brace_decay_clean_turns=1,
        brace_turn0_base=False,
        brace_long_horizon_lock_turn=18,
        brace_cum_anomaly_lock=4,
    )
    for t in range(18):
        d = r1.select_effort(EffortRoutingContext(turn_index=t, measured_thing_count=3, is_bimanual=True))
        assert d.effort == "medium"
    d18 = r1.select_effort(EffortRoutingContext(turn_index=18, measured_thing_count=3, is_bimanual=True))
    assert d18.effort == "xhigh" and d18.reason == "brace_long_horizon_locked_base"
    assert r1.telemetry_dict()["final_phase"] == "locked_base"
    for t in range(19, 25):
        dt = r1.select_effort(EffortRoutingContext(turn_index=t, measured_thing_count=3, is_bimanual=True))
        assert dt.effort == "xhigh" and dt.reason == "brace_locked_base"

    # 2. Cumulative 4 real anomalies latch to xhigh even before Turn 18!
    r2 = AdaptiveEffortRouter(
        mode="adaptive_same_med",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        brace_lock_on_strike3=False,
        brace_anomaly1_turns=1,
        brace_anomaly2_turns=2,
        brace_decay_clean_turns=1,
        brace_turn0_base=False,
        brace_long_horizon_lock_turn=18,
        brace_cum_anomaly_lock=4,
    )
    for t in (1, 3, 5):
        da = r2.select_effort(EffortRoutingContext(turn_index=t, measured_thing_count=3, prev_had_error=True, is_bimanual=True))
        assert da.effort == "xhigh"
        dc = r2.select_effort(EffortRoutingContext(turn_index=t + 1, measured_thing_count=3, is_bimanual=True))
        assert dc.effort == "medium"
    d4 = r2.select_effort(EffortRoutingContext(turn_index=7, measured_thing_count=3, prev_had_error=True, is_bimanual=True))
    assert d4.effort == "xhigh" and d4.reason == "brace_cum_anomaly_locked_base"
    assert r2.telemetry_dict()["final_phase"] == "locked_base"

    # 3. Verify verify_finish_escalation locks LOCKED_BASE!
    r3 = AdaptiveEffortRouter(mode="adaptive_same_med", base_effort="xhigh", ceiling_model="gpt-6.2-astra", brace_turn0_base=False)
    dv = r3.select_effort(EffortRoutingContext(turn_index=10, measured_thing_count=3, verify_finish_escalation=True, is_bimanual=True))
    assert dv.effort == "xhigh" and dv.reason == "verify_finish_high_effort"
    assert r3.telemetry_dict()["final_phase"] == "locked_base"


def test_w12_same_med_ignores_benign_measure_warnings_and_degrades_midstream_readtimeout() -> None:
    import time
    from robodive_v2.duplex.contracts import DuplexConfig
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext
    from robodive_v2.duplex.streaming_gateway import StreamingGatewayAdapter

    # 1. Same-model medium stays hot across repeated measure() warnings (`1 view`, `cameras agree only roughly`)
    #    through Turn 19, then latches ONCE to xhigh at Turn 20!
    r = AdaptiveEffortRouter(
        mode="adaptive_same_med",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        brace_lock_on_strike3=False,
        brace_anomaly1_turns=1,
        brace_anomaly2_turns=2,
        brace_decay_clean_turns=1,
        brace_turn0_base=False,
        brace_long_horizon_lock_turn=20,
        brace_cum_anomaly_lock=0,
    )
    for t in range(20):
        out = (
            "Thing#2 ⚠ 1 view (head) | Thing#3 ⚠ the cameras agree only roughly (55%)"
            if t in (1, 3, 5, 7, 9)
            else "Both: 12 steps"
        )
        d = r.select_effort(EffortRoutingContext(turn_index=t, measured_thing_count=3, prev_stdout=out, is_bimanual=True))
        assert d.effort == "medium", f"unexpected escalation at turn {t}: {d}"
    # Genuine physical failure (`BLOCKED`) STILL escalates 1 turn!
    r2 = AdaptiveEffortRouter(
        mode="adaptive_same_med",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        brace_lock_on_strike3=False,
        brace_anomaly1_turns=1,
        brace_anomaly2_turns=2,
        brace_decay_clean_turns=1,
        brace_turn0_base=False,
        brace_long_horizon_lock_turn=20,
        brace_cum_anomaly_lock=0,
    )
    db = r2.select_effort(EffortRoutingContext(turn_index=4, measured_thing_count=3, prev_stdout="Move left: BLOCKED", is_bimanual=True))
    assert db.effort == "xhigh"
    # Turn 20 latches monotonically to xhigh
    d20 = r.select_effort(EffortRoutingContext(turn_index=20, measured_thing_count=3, is_bimanual=True))
    assert d20.effort == "xhigh" and d20.reason == "brace_long_horizon_locked_base"

    # 2. Mid-stream ReadTimeout after first_tool_delta degrades cleanly to completed=False instead of raising!
    class _ReadTimeout(Exception):
        pass
    _ReadTimeout.__name__ = "ReadTimeout"

    class _FakeResp:
        status_code = 200
        headers = {"content-type": "text/event-stream"}
        def iter_bytes(self):
            import json as _json
            ev1 = _json.dumps({"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "call_id": "call_1", "name": "python"}})
            ev2 = _json.dumps({"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"code":"x=1'})
            yield ("data: " + ev1 + "\n\ndata: " + ev2 + "\n\n").encode("utf-8")
            raise _ReadTimeout("timed out")
        def close(self):
            pass

    class _FakeCtx:
        def __enter__(self):
            return _FakeResp()
        def __exit__(self, *a):
            return False

    class _FakeHttp:
        def stream(self, *a, **kw):
            return _FakeCtx()

    class _FakeGw:
        model = "gpt-6.2-astra"
        url = "http://127.0.0.1:4141/v1/responses"
        reasoning_effort = "xhigh"
        request_timeout_s = 60.0
        stream = True
        _http = _FakeHttp()
        def body(self, messages, tools, tool_choice="auto"):
            return {"model": self.model, "input": [], "tools": [], "stream": True}
        def log(self, evt):
            pass

    ad = StreamingGatewayAdapter(_FakeGw(), config=DuplexConfig(mode="robodive_v2"))
    rep = ad.ask_streaming(
        [{"role": "user", "content": "hi"}],
        [],
        deadline=time.monotonic() + 30.0,
        reasoning_effort_override="medium",
    )
    assert rep.completed is False
    assert rep.incomplete_reason == "stream_interrupted:ReadTimeout"


def test_w12_same_high_and_fixed_arch_w8d_rd_concise_zero_bucket_pingpong(monkeypatch: pytest.MonkeyPatch) -> None:
    from robodive_v2.duplex.effort_router import AdaptiveEffortRouter, EffortRoutingContext
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config

    # 1. w12_fixed_arch now uses verbatim battle-proven w8d_rd_concise matching w12_same_high 1:1
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "w12_fixed_arch")
    monkeypatch.delenv("ROBODIVE_PROMPT_PROFILE", raising=False)
    monkeypatch.delenv("ROBODIVE_BRACE_TURN0_BASE", raising=False)
    ic_fix = build_robodojo_integrated_config({})
    assert ic_fix.effort_routing_mode == "fixed"
    assert ic_fix.prompt_profile == "w12_chain_lean"
    assert ic_fix.responses_dev_input is True

    # 2. w12_same_high preset config invariants
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "w12_same_high")
    ic_hi = build_robodojo_integrated_config({})
    assert ic_hi.mode == "robodive_v2"
    assert ic_hi.effort_routing_mode == "adaptive_same_high"
    assert ic_hi.prompt_profile == "w12_chain_lean"
    assert ic_hi.cascade_fast_model is None
    assert ic_hi.responses_dev_input is True
    assert ic_hi.enable_k2_double_buffer is False and ic_hi.enable_late_bound_k2 is False
    assert ic_hi.brace_turn0_base is False
    assert ic_hi.brace_long_horizon_lock_turn == 20
    assert ic_hi.brace_cum_anomaly_lock == 0

    # 3. ZERO bucket ping-pong on Turn 0..19 even with sporadic warnings/blocks; 1-way xhigh latch at Turn 20!
    r = AdaptiveEffortRouter(
        mode="adaptive_same_high",
        base_effort="xhigh",
        ceiling_model="gpt-6.2-astra",
        brace_lock_on_strike3=False,
        brace_turn0_base=False,
        brace_long_horizon_lock_turn=20,
        brace_cum_anomaly_lock=0,
    )
    for t in range(20):
        d = r.select_effort(
            EffortRoutingContext(
                turn_index=t,
                measured_thing_count=3 if t > 0 else 0,
                prev_had_error=(t == 5),
                prev_stdout="Move left: BLOCKED" if t == 8 else "Both: 10 steps",
                is_bimanual=True,
            )
        )
        assert d.effort == "high" and d.target_model == "gpt-6.2-astra", f"unexpected switch at turn {t}: {d}"
    d20 = r.select_effort(EffortRoutingContext(turn_index=20, measured_thing_count=3, is_bimanual=True))
    assert d20.effort == "xhigh" and d20.reason == "brace_long_horizon_locked_base"
    assert r.telemetry_dict()["final_phase"] == "locked_base"

    # verify_finish and hard_stuck_triggered still lock xhigh immediately before Turn 20!
    r_vf = AdaptiveEffortRouter(mode="adaptive_same_high", base_effort="xhigh", ceiling_model="gpt-6.2-astra", brace_turn0_base=False, brace_long_horizon_lock_turn=20)
    assert r_vf.select_effort(EffortRoutingContext(turn_index=10, measured_thing_count=3, verify_finish_escalation=True)).effort == "xhigh"
    r_st = AdaptiveEffortRouter(mode="adaptive_same_high", base_effort="xhigh", ceiling_model="gpt-6.2-astra", brace_turn0_base=False, brace_long_horizon_lock_turn=20)
    assert r_st.select_effort(EffortRoutingContext(turn_index=10, measured_thing_count=3, prev_stuck=True)).effort == "xhigh"


def test_w12_chain_lean_prompt_and_auto_insert_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from robodive_v2.duplex.engine import build_robodive_v2_harness_addendum
    from robodive_v2.eval.xpl_policy import build_robodojo_integrated_config

    ch = build_robodive_v2_harness_addendum(
        prompt_profile="w12_chain_lean",
        enable_compound_cell_prompt=True,
        two_hands=True,
    )
    assert 350 <= len(ch) <= 600
    assert "grid-search" in ch
    assert "robot.both(" in ch
    assert "dry_run=True" in ch
    assert "Coordinated Dual-Arm API" not in ch
    bullets = [ln for ln in ch.splitlines() if ln.strip().startswith("- ")]
    assert len(bullets) == 3

    # AutoInsert defaults OFF in w12_same_high & w12_fixed_arch, opt-in via env var
    monkeypatch.setenv("ROBODIVE_W12_PRESET", "w12_same_high")
    monkeypatch.delenv("ROBODIVE_ENABLE_AUTO_INSERT", raising=False)
    assert build_robodojo_integrated_config({}).enable_auto_insert is False
    monkeypatch.setenv("ROBODIVE_ENABLE_AUTO_INSERT", "1")
    assert build_robodojo_integrated_config({}).enable_auto_insert is True
