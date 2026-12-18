"""Zero-intrusion XPolicyLab PolicyHost wrapper for RoboDojo (`sync_baseline` vs `robodive_v2`).

Subclasses `hexashell.xpl.adapter.PolicyHost` without modifying any upstream file under
`hexashell/` or `xpolicylab/HexaShell/`. Routes episode execution through
`robodive_v2.integrated.play_robodojo(...)` (or Wave-12 Sys0 runtime wrapper with `ChunkedBridge`
+ `ChunkedDriver` + `v4_adaptive` + `Auto-Insert` + `pre_descend` + `both()` fusion) according to
`ROBODIVE_MODE` and `ROBODIVE_*` environment variables (or `deploy.yml` keys), ensuring both
`sync_baseline` and `robodive_v2` emit transparent latency breakdowns and protocol metadata identically.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import traceback
from typing import Any, Mapping

from hexashell.xpl.adapter import PolicyHost
from hexashell.xpl.bridge import Bridge

from ..integrated import IntegratedConfig, RoboDiveV2Runtime, play_robodojo
from ..sys0.bimanual_fuse import BimanualFuseConfig
from ..sys0.chunked_bridge import ChunkPolicyConfig, ChunkedBridge, ChunkedRoboDojoSession
from ..sys0.pre_descend import Sys0PreDescendConfig

_ORIG_PLAY_ROBODOJO = play_robodojo


def _env_or_cfg(cfg: Mapping[str, Any], key: str, default: Any = None) -> Any:
    env_val = os.environ.get("ROBODIVE_" + key.upper())
    if env_val is not None and env_val != "":
        return env_val
    return cfg.get(f"robodive_{key}", cfg.get(key, default))


def _as_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _as_opt_int(val: Any) -> int | None:
    if val is None or str(val).strip() == "":
        return None
    return int(val)


@dataclass(frozen=True)
class Sys0Wave12RuntimeToggles:
    """Cleanly ablatable Wave-12 System-0 feature toggles (`sync_baseline` forces all OFF)."""

    chunk_policy: ChunkPolicyConfig
    motion_profile: str | None
    enable_auto_insert: bool
    enable_pre_descend: bool
    enable_bimanual_fuse: bool
    two_hands: bool

    @classmethod
    def from_cfg(
        cls,
        cfg: Mapping[str, Any] | None = None,
        *,
        mode: str = "robodive_v2",
        two_hands: bool = True,
        icfg: IntegratedConfig | None = None,
    ) -> "Sys0Wave12RuntimeToggles":
        raw = dict(cfg or {})
        eff_mode = str(icfg.mode if icfg is not None else (mode or "robodive_v2")).strip().lower()
        if eff_mode == "sync_baseline":
            return cls(
                chunk_policy=ChunkPolicyConfig.from_env(raw, mode="sync_baseline"),
                motion_profile=None,
                enable_auto_insert=False,
                enable_pre_descend=False,
                enable_bimanual_fuse=False,
                two_hands=False,
            )
        chunk_pol = ChunkPolicyConfig.from_env(raw, mode=eff_mode)
        if icfg is not None and icfg.enable_chunked_bridge and not chunk_pol.enabled:
            chunk_pol = ChunkPolicyConfig(
                enabled=True,
                k_empty=int(icfg.chunk_k_empty),
                k_carry=int(icfg.chunk_k_carry),
            )
        motion_raw = _env_or_cfg(raw, "motion_profile", _env_or_cfg(raw, "motion_mode", None))
        if motion_raw is None and icfg is not None:
            motion_raw = icfg.robodojo_motion_profile
        motion_prof = str(motion_raw).strip().lower() if motion_raw else None
        if motion_prof is not None and motion_prof not in ("v1", "v2", "v3", "v4_adaptive"):
            raise ValueError(f"Invalid ROBODIVE_MOTION_PROFILE={motion_prof!r}")
        enable_auto_insert = _as_bool(
            _env_or_cfg(raw, "enable_auto_insert", icfg.enable_auto_insert if icfg is not None else False),
            bool(icfg.enable_auto_insert) if icfg is not None else False,
        )
        pd_cfg = Sys0PreDescendConfig.from_env(raw, mode=eff_mode)
        pd_enabled = pd_cfg.enabled or bool(icfg is not None and icfg.enable_pre_descend_refine)
        bf_cfg = BimanualFuseConfig.from_env(raw, mode=eff_mode, two_hands_available=bool(two_hands))
        bf_enabled = bf_cfg.enabled or (bool(two_hands) and bool(icfg is not None and icfg.enable_bimanual_fuse))
        return cls(
            chunk_policy=chunk_pol,
            motion_profile=motion_prof,
            enable_auto_insert=enable_auto_insert,
            enable_pre_descend=pd_enabled,
            enable_bimanual_fuse=bf_enabled,
            two_hands=bool(two_hands),
        )

    @property
    def any_sys0_v2_active(self) -> bool:
        return bool(
            self.chunk_policy.enabled
            or self.motion_profile == "v4_adaptive"
            or self.enable_auto_insert
            or self.enable_pre_descend
            or self.enable_bimanual_fuse
        )


def _resolve_w12_preset_name(cfg: Mapping[str, Any]) -> str | None:
    val = _env_or_cfg(cfg, "w12_preset", _env_or_cfg(cfg, "preset", None))
    if val is None:
        return None
    s = str(val).strip().lower()
    return s if s else None


def build_robodojo_integrated_config(cfg: Mapping[str, Any] | None = None) -> IntegratedConfig:
    """Build `IntegratedConfig(benchmark='robodojo', ...)` from `ROBODIVE_*` env + deploy cfg."""
    raw = dict(cfg or {})
    preset_name = _resolve_w12_preset_name(raw)
    if preset_name is not None:
        ov: dict[str, Any] = {}
        api_proto = _env_or_cfg(raw, "api_protocol", None)
        if api_proto:
            ov["api_protocol"] = str(api_proto).strip().lower()
        eff_raw = _env_or_cfg(raw, "reasoning_effort", None)
        if eff_raw:
            ov["reasoning_effort"] = str(eff_raw).strip().lower()
        erm_raw = _env_or_cfg(raw, "effort_routing_mode", None)
        if erm_raw:
            erm_clean = str(erm_raw).strip().lower()
            ov["effort_routing_mode"] = "fixed" if erm_clean == "off" else erm_clean
        mt_raw = _as_opt_int(_env_or_cfg(raw, "max_turns_cap", _env_or_cfg(raw, "max_turns", None)))
        if mt_raw is not None:
            ov["max_turns_cap"] = mt_raw
        cfm = _env_or_cfg(raw, "cascade_fast_model", None)
        if cfm:
            ov["cascade_fast_model"] = str(cfm).strip()
        cfp = _env_or_cfg(raw, "cascade_fast_api_protocol", None)
        if cfp:
            ov["cascade_fast_api_protocol"] = str(cfp).strip().lower()
        cfb = _env_or_cfg(raw, "cascade_fast_api_base", None)
        if cfb:
            ov["cascade_fast_api_base"] = str(cfb).strip()
        cfk = _env_or_cfg(raw, "cascade_fast_api_key", None)
        if cfk:
            ov["cascade_fast_api_key"] = str(cfk).strip()
        cfe = _env_or_cfg(raw, "cascade_fast_effort", None)
        if cfe:
            ov["cascade_fast_effort"] = str(cfe).strip().lower()
        cft = _env_or_cfg(raw, "cascade_fast_timeout_s", None)
        if cft is not None and str(cft).strip() != "":
            ov["cascade_fast_timeout_s"] = float(cft)
        pp_raw = _env_or_cfg(raw, "prompt_profile", None)
        if pp_raw:
            pp_clean = str(pp_raw).strip().lower()
            ov["prompt_profile"] = pp_clean
            if pp_clean == "off":
                ov["enable_compound_cell_prompt"] = False
        if _env_or_cfg(raw, "responses_dev_input", None) is not None:
            ov["responses_dev_input"] = _as_bool(_env_or_cfg(raw, "responses_dev_input", True), True)
        if _env_or_cfg(raw, "brace_lock_on_strike3", None) is not None:
            ov["brace_lock_on_strike3"] = _as_bool(_env_or_cfg(raw, "brace_lock_on_strike3", False), False)
        if _env_or_cfg(raw, "brace_anomaly1_turns", None) is not None:
            ov["brace_anomaly1_turns"] = int(_env_or_cfg(raw, "brace_anomaly1_turns", 1))
        if _env_or_cfg(raw, "brace_anomaly2_turns", None) is not None:
            ov["brace_anomaly2_turns"] = int(_env_or_cfg(raw, "brace_anomaly2_turns", 2))
        if _env_or_cfg(raw, "brace_decay_clean_turns", None) is not None:
            ov["brace_decay_clean_turns"] = int(_env_or_cfg(raw, "brace_decay_clean_turns", 1))
        if _env_or_cfg(raw, "brace_turn0_base", None) is not None:
            ov["brace_turn0_base"] = _as_bool(_env_or_cfg(raw, "brace_turn0_base", True), True)
        if _env_or_cfg(raw, "brace_long_horizon_lock_turn", None) is not None:
            ov["brace_long_horizon_lock_turn"] = int(_env_or_cfg(raw, "brace_long_horizon_lock_turn", 18))
        if _env_or_cfg(raw, "brace_cum_anomaly_lock", None) is not None:
            ov["brace_cum_anomaly_lock"] = int(_env_or_cfg(raw, "brace_cum_anomaly_lock", 4))
        if _env_or_cfg(raw, "enable_auto_insert", None) is not None:
            ov["enable_auto_insert"] = _as_bool(_env_or_cfg(raw, "enable_auto_insert", False), False)
        if _env_or_cfg(raw, "enable_async_sys1", None) is not None:
            ov["enable_async_sys1"] = _as_bool(_env_or_cfg(raw, "enable_async_sys1", False), False)
        if _env_or_cfg(raw, "dev_proxy_only", None) is not None:
            ov["dev_proxy_only"] = _as_bool(_env_or_cfg(raw, "dev_proxy_only", False), False)
        if _env_or_cfg(raw, "eval_tier_tag", None):
            ov["eval_tier_tag"] = str(_env_or_cfg(raw, "eval_tier_tag", "")).strip()
        return IntegratedConfig.from_w12_preset(preset_name, benchmark="robodojo", overrides=ov)
    mode = str(_env_or_cfg(raw, "mode", "robodive_v2")).strip().lower()
    if mode not in ("sync_baseline", "robodive_v2"):
        raise ValueError(f"Invalid ROBODIVE_MODE={mode!r}; expected 'sync_baseline' or 'robodive_v2'")

    clock_mode = str(_env_or_cfg(raw, "clock_mode", "official_stepped")).strip().lower()
    if clock_mode not in ("official_stepped", "realtime_hold_still_20hz"):
        raise ValueError(f"Invalid ROBODIVE_CLOCK_MODE={clock_mode!r}")

    api_protocol = str(_env_or_cfg(raw, "api_protocol", "chat_completions")).strip().lower()
    if api_protocol not in ("chat_completions", "responses"):
        raise ValueError(f"Invalid ROBODIVE_API_PROTOCOL={api_protocol!r}")

    effort_raw = _env_or_cfg(raw, "reasoning_effort", None)
    effort = str(effort_raw).strip().lower() if effort_raw else None

    two_hands_raw = _env_or_cfg(raw, "two_hands", None)
    two_hands_val: bool | None = None if two_hands_raw is None else _as_bool(two_hands_raw, True)
    motion_prof_raw = _env_or_cfg(raw, "motion_profile", _env_or_cfg(raw, "motion_mode", None))
    motion_prof = str(motion_prof_raw).strip().lower() if motion_prof_raw else None
    if motion_prof is not None and motion_prof not in ("v1", "v2", "v3", "v4_adaptive"):
        raise ValueError(f"Invalid ROBODIVE_MOTION_PROFILE={motion_prof!r}")

    prompt_profile = str(_env_or_cfg(raw, "prompt_profile", "w5b_sweet")).strip().lower()
    if prompt_profile not in ("off", "arm_a", "arm_b", "arm_c", "w4b_safe", "w4b_fast", "w5_light", "w5_med", "w5_safe", "w5_fast", "w5b_sweet", "w5b_gold", "w6b_gold", "w8_fast", "w8d_concise", "w8d_rd_concise", "w12_lean", "w12_chain_lean", "w9_concise_safe", "w9b_concise_fast", "w9c_two_phase", "w9g_gold_inline"):
        raise ValueError(f"Invalid ROBODIVE_PROMPT_PROFILE={prompt_profile!r}")
    eff_mode_raw = str(_env_or_cfg(raw, "effort_routing_mode", _env_or_cfg(raw, "adaptive_effort", "fixed"))).strip().lower()
    if eff_mode_raw == "off":
        eff_mode_raw = "fixed"
    if eff_mode_raw not in ("fixed", "adaptive_safe", "adaptive_fast", "adaptive_fast_w12", "adaptive_med_w12", "adaptive_v2_safe", "adaptive_med_escalate", "adaptive_v3_cascade", "adaptive_same_low", "adaptive_same_med", "adaptive_same_high"):
        raise ValueError(f"Invalid ROBODIVE_EFFORT_ROUTING_MODE={eff_mode_raw!r}")
    late_turn_frac = float(_env_or_cfg(raw, "late_turn_frac", 0.50))
    enable_compound = _as_bool(_env_or_cfg(raw, "enable_compound_cell_prompt", True), True) and (
        prompt_profile != "off"
    )
    enable_hysteresis = _as_bool(_env_or_cfg(raw, "enable_hysteresis_vision_window", False), False)
    enable_cache_key = _as_bool(_env_or_cfg(raw, "enable_prompt_cache_key", False), False)
    preserve_reasoning = _as_bool(_env_or_cfg(raw, "preserve_reasoning_output", False), False)
    pd_raw = _env_or_cfg(raw, "enable_pre_descend", None)
    if pd_raw is None:
        pd_raw = _env_or_cfg(raw, "enable_pre_descend_refine", False)
    enable_pre_descend = _as_bool(pd_raw, False)

    return IntegratedConfig(
        benchmark="robodojo",
        mode=mode,  # type: ignore[arg-type]
        clock_mode=clock_mode,  # type: ignore[arg-type]
        api_protocol=api_protocol,  # type: ignore[arg-type]
        reasoning_effort=effort,
        max_turns_cap=_as_opt_int(_env_or_cfg(raw, "max_turns_cap", _env_or_cfg(raw, "max_turns", None))),
        images_max_cap=_as_opt_int(_env_or_cfg(raw, "images_max_cap", None)),
        images_low_cap=_as_opt_int(_env_or_cfg(raw, "images_low_cap", None)),
        stress_clock_scale=float(_env_or_cfg(raw, "stress_clock_scale", 1.0)),
        stress_max_steps=_as_opt_int(_env_or_cfg(raw, "stress_max_steps", None)),
        dev_proxy_only=_as_bool(_env_or_cfg(raw, "dev_proxy_only", False), False),
        eval_tier_tag=str(_env_or_cfg(raw, "eval_tier_tag", "") or ""),
        enable_stream_ast_dispatch=_as_bool(_env_or_cfg(raw, "enable_stream_ast_dispatch", True), True),
        enable_speculative_prefetch=_as_bool(_env_or_cfg(raw, "enable_speculative_prefetch", True), True),
        # Wave-9: RoboDojo K=2 defaults OFF (empirically net-negative tail wait on long xhigh turns;
        # explicitly opt-in via ROBODIVE_ENABLE_K2_DOUBLE_BUFFER=1 if needed).
        enable_k2_double_buffer=_as_bool(_env_or_cfg(raw, "enable_k2_double_buffer", False), False),
        enable_commit_lock_barrier=_as_bool(_env_or_cfg(raw, "enable_commit_lock_barrier", True), True),
        enable_compound_cell_prompt=enable_compound,
        enable_hysteresis_vision_window=enable_hysteresis,
        prompt_profile=prompt_profile,  # type: ignore[arg-type]
        effort_routing_mode=eff_mode_raw,  # type: ignore[arg-type]
        effort_late_turn_frac=late_turn_frac,
        enable_prompt_cache_key=enable_cache_key,
        preserve_reasoning_output=preserve_reasoning,
        responses_dev_input=(
            _as_bool(_env_or_cfg(raw, "responses_dev_input", False), False)
            if mode == "robodive_v2"
            else False
        ),
        enable_sys1_jev_verify=_as_bool(_env_or_cfg(raw, "enable_sys1_jev_verify", False), False),
        enable_sys1_motion_monitor=_as_bool(_env_or_cfg(raw, "enable_sys1_motion_monitor", True), True),
        enable_t3j_triangulation=_as_bool(_env_or_cfg(raw, "enable_t3j_triangulation", False), False),
        enable_episode_thing_cache=_as_bool(_env_or_cfg(raw, "enable_episode_thing_cache", True), True),
        enable_active_look_from=_as_bool(_env_or_cfg(raw, "enable_active_look_from", False), False),
        enable_pre_descend_refine=enable_pre_descend,
        enable_sys0_midmotion_preempt=_as_bool(_env_or_cfg(raw, "enable_sys0_midmotion_preempt", True), True),
        enable_bimanual_k4_alignment=_as_bool(_env_or_cfg(raw, "enable_bimanual_k4_alignment", True), True),
        enable_dual_arm_fault_isolation=_as_bool(_env_or_cfg(raw, "enable_dual_arm_fault_isolation", True), True),
        enable_soft_breakaway_lift=_as_bool(_env_or_cfg(raw, "enable_soft_breakaway_lift", True), True),
        robodojo_two_hands=two_hands_val,
        robodojo_motion_profile=(motion_prof if mode == "robodive_v2" else None),
        cascade_fast_model=(str(_env_or_cfg(raw, "cascade_fast_model", "")).strip() or None) if mode == "robodive_v2" else None,
        cascade_fast_timeout_s=float(_env_or_cfg(raw, "cascade_fast_timeout_s", 10.0)),
        cascade_fast_effort=str(_env_or_cfg(raw, "cascade_fast_effort", "low")).strip().lower(),
        enable_async_compaction=_as_bool(_env_or_cfg(raw, "enable_async_compaction", False), False),
        enable_late_bound_k2=_as_bool(_env_or_cfg(raw, "enable_late_bound_k2", False), False),
        enable_swan_prewarmer=_as_bool(_env_or_cfg(raw, "enable_swan_prewarmer", False), False),
        enable_sam3_single_flight=_as_bool(_env_or_cfg(raw, "enable_sam3_single_flight", False), False),
        enable_concurrent_measure_batch=_as_bool(_env_or_cfg(raw, "enable_concurrent_measure_batch", False), False),
        enable_async_sys1=_as_bool(_env_or_cfg(raw, "enable_async_sys1", False), False),
        enable_chunked_bridge=_as_bool(_env_or_cfg(raw, "enable_chunked_bridge", _env_or_cfg(raw, "chunk_enabled", False)), False),
        chunk_k_empty=int(_env_or_cfg(raw, "chunk_k_empty", 6)),
        chunk_k_carry=int(_env_or_cfg(raw, "chunk_k_carry", 2)),
        enable_auto_insert=_as_bool(_env_or_cfg(raw, "enable_auto_insert", False), False),
        enable_bimanual_fuse=_as_bool(_env_or_cfg(raw, "enable_bimanual_fuse", False), False),
    )


def _persist_sys0_wave12_telemetry(
    episode_dir: Path | None,
    bridge: Bridge,
    live_sys0_hook: Any,
    toggles: Sys0Wave12RuntimeToggles,
) -> None:
    """Persist S0/S1/S6 counters (`chunk_k_mean`, `get_obs_calls`, `take_action_calls`, etc.) to `result.json`."""
    if episode_dir is None:
        return
    res_path = Path(episode_dir) / "result.json"
    if not res_path.is_file():
        return
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
        sys0_tel = live_sys0_hook.telemetry_snapshot() if hasattr(live_sys0_hook, "telemetry_snapshot") else {}
        if isinstance(bridge, ChunkedBridge):
            br_tel = bridge.telemetry_dict()
            sys0_tel.update(br_tel)
            # Top-level transparent fields required by `#9` for `latency_tracker` / `diag_breakdown.py`
            data["chunk_k_mean"] = br_tel["chunk_k_mean"]
            data["get_obs_calls"] = br_tel["get_obs_calls"]
            data["take_action_calls"] = br_tel["take_action_calls"]
            data["chunk_dispatches"] = br_tel["chunk_dispatches"]
            if isinstance(data.get("latency_breakdown"), dict):
                data["latency_breakdown"]["chunk_k_mean"] = br_tel["chunk_k_mean"]
                data["latency_breakdown"]["get_obs_calls"] = br_tel["get_obs_calls"]
                data["latency_breakdown"]["take_action_calls"] = br_tel["take_action_calls"]
        data["live_sys0_telemetry"] = sys0_tel
        data["sys0_wave12_switches"] = {
            "action_chunking": toggles.chunk_policy.enabled,
            "chunk_k_empty": toggles.chunk_policy.k_empty,
            "chunk_k_carry": toggles.chunk_policy.k_carry,
            "motion_profile": toggles.motion_profile,
            "enable_auto_insert": toggles.enable_auto_insert,
            "enable_pre_descend": toggles.enable_pre_descend,
            "enable_bimanual_fuse": toggles.enable_bimanual_fuse,
            "two_hands": toggles.two_hands,
        }
        res_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _play_robodojo_sys0_v2(
    bridge: Bridge,
    info: dict[str, Any],
    cfg: dict[str, Any],
    result_dir: Path,
    *,
    icfg: IntegratedConfig,
    toggles: Sys0Wave12RuntimeToggles,
) -> Any:
    """Execute RoboDojo episode with S0 `ChunkedDriver`, S1 `v4_adaptive`, and S6 compliance/fusion."""
    from hexashell.runtime.episode import Settings

    settings = Settings.from_config(cfg)
    if hasattr(settings, "two_hands"):
        settings.two_hands = icfg.effective_robodojo_two_hands()
    if icfg.robodojo_motion_profile and hasattr(settings, "motion"):
        # Upstream `ik.speed_named()` accepts 'v1'|'v2'|'v3'; `v4_adaptive` initializes at safe 'v2'
        # and switches dynamically inside `Sys0LiveMotionHook.speed_controller`.
        settings.motion = "v2" if icfg.robodojo_motion_profile == "v4_adaptive" else str(icfg.robodojo_motion_profile)

    runtime = RoboDiveV2Runtime(icfg)
    runtime.live_sys0_hook.configure_wave12(
        motion_profile=toggles.motion_profile or getattr(settings, "motion", "v2"),
        enable_auto_insert=toggles.enable_auto_insert,
        enable_pre_descend=toggles.enable_pre_descend,
        enable_bimanual_fuse=toggles.enable_bimanual_fuse,
    )

    def _on_host_ready(host: Any, br: Bridge) -> None:
        runtime.live_sys0_hook.bind_host(host, bridge=br)

    session = ChunkedRoboDojoSession(
        bridge,
        info,
        chunk_policy=toggles.chunk_policy,
        on_host_ready=_on_host_ready,
    )
    breakdown = runtime.run_episode(session, settings, Path(result_dir))
    _persist_sys0_wave12_telemetry(runtime.runner.last_record_dir, bridge, runtime.live_sys0_hook, toggles)
    return breakdown


class RoboDivePolicyHost(PolicyHost):
    """Drop-in XPolicyLab PolicyHost routing episodes to `robodive_v2.integrated.play_robodojo`."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        self.bridge = self._make_bridge()

    def _make_bridge(self) -> Bridge:
        icfg = build_robodojo_integrated_config(self.cfg)
        if icfg.mode == "sync_baseline":
            return Bridge(self.poll_s)
        toggles = Sys0Wave12RuntimeToggles.from_cfg(
            self.cfg,
            mode=icfg.mode,
            two_hands=icfg.effective_robodojo_two_hands(),
            icfg=icfg,
        )
        if toggles.chunk_policy.enabled:
            return ChunkedBridge(self.poll_s, policy=toggles.chunk_policy)
        return Bridge(self.poll_s)

    def reset(self) -> None:
        self.last_obs = {}
        if self.debug:
            return
        self.bridge.abandon()
        self.bridge = self._make_bridge()
        self.thread = None

    def _episode(self, bridge: Bridge, info: dict[str, Any]) -> None:
        try:
            icfg = build_robodojo_integrated_config(self.cfg)
            toggles = Sys0Wave12RuntimeToggles.from_cfg(
                self.cfg,
                mode=icfg.mode,
                two_hands=icfg.effective_robodojo_two_hands(),
                icfg=icfg,
            )
            if (
                play_robodojo is _ORIG_PLAY_ROBODOJO
                and icfg.mode == "robodive_v2"
                and (isinstance(bridge, ChunkedBridge) or toggles.any_sys0_v2_active)
            ):
                _play_robodojo_sys0_v2(
                    bridge,
                    info,
                    self.cfg,
                    Path(self.result_dir),
                    icfg=icfg,
                    toggles=toggles,
                )
            else:
                play_robodojo(bridge, info, self.cfg, Path(self.result_dir), integrated_cfg=icfg)
        except Exception:  # noqa: BLE001 - reported, and the client is released below
            print("[RoboDiveV2] the episode failed:\n" + traceback.format_exc(), flush=True)
        finally:
            bridge.finish()
