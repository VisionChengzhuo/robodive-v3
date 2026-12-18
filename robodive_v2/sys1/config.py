"""Configuration for RoboDive v2 System-1 (JEV / Doppio) asynchronous verification.

All advanced capabilities are modularly toggleable and default to OFF so paired A/B
ablations against the native synchronous HexaShell baseline remain clean and auditable.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Mapping

DEFAULT_JEV_BRIDGE_URL = "http://127.0.0.1:18769/v1/systemone"
DEFAULT_JEV_UPSTREAM_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_JEV_MODEL = "jev-latest"

DEFAULT_KLINK_URL = "http://klink.internal/v1/responses"
DEFAULT_LUNA_MODEL = "gpt-6-luna-official"
DEFAULT_TERRA_MODEL = "gpt-6.1-terra-official"

DEFAULT_GATEWAY_BASE_URL = "https://llm-gateway.galbot.com/v1/chat/completions"
DEFAULT_GATEWAY_VISION_MODEL = "claude-haiku-5-5"
APPROVED_GATEWAY_VISION_MODELS = frozenset(
    {"claude-haiku-5-5", "qwen3.8-omni-flash", "gpt-6.1-terra"}
)

VALID_SYS1_BACKENDS = frozenset({"disabled", "jev", "gateway", "luna", "terra", "custom_api"})
_FORBIDDEN_LEGACY_MARKERS = ("qwen", "klink_fast_vlm")


def is_async_sys1_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff `ROBODIVE_ENABLE_ASYNC_SYS1` is explicitly enabled (default OFF = 0)."""
    src = os.environ if env is None else env
    raw = str(src.get("ROBODIVE_ENABLE_ASYNC_SYS1", "0") or "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Sys1Config:
    """Modular A/B configuration for RoboDive v2 System-1 verification & monitoring."""

    # Primary backend ("disabled" for sync baseline; "jev" for TypeSafe JEV bridge)
    backend: str = "disabled"
    jev_base_url: str = DEFAULT_JEV_BRIDGE_URL
    jev_model: str = DEFAULT_JEV_MODEL
    jev_parallel_votes: int = 2

    # Gateway fast vision model (claude-haiku-5-5 / qwen3.8-omni-flash)
    gateway_base_url: str = DEFAULT_GATEWAY_BASE_URL
    gateway_model: str = DEFAULT_GATEWAY_VISION_MODEL
    gateway_api_style: str = "auto"  # "auto" | "chat_completions" | "responses"

    # Internal KLink / Gateway fallback when JEV is unreachable
    fallback_backend: str = "luna"  # "disabled" | "gateway" | "luna" | "terra"
    fallback_base_url: str = DEFAULT_KLINK_URL
    fallback_model: str = DEFAULT_LUNA_MODEL

    # Modular A/B feature switches (default OFF until paired A/B confirms gain)
    enable_silent_finish: bool = False
    enable_pre_action_corroboration: bool = False
    enable_constrained_recheck: bool = False
    enable_stall_guard: bool = False
    enable_motion_disturbance_monitor: bool = False

    # Strict latency budgets (seconds)
    text_budget_s: float = 1.4
    image_budget_s: float = 2.5
    max_retries: int = 1
    max_concurrency: int = 4

    # Calibrated thresholds from L0 real-image ROC (0.0% FPR, asymmetric authority: ZERO hard veto)
    silent_finish_min_conf: float = 0.80  # 0/56 (0.0% FPR) with wide safety margin
    corroborate_min_conf: float = 0.80
    batch_diverge_max_prob: float = 0.10  # L0 calibrated: 21/22 (95.5%) off-target catch, 0/22 (0.0%) false recheck
    occlusion_abstain_threshold: float = 0.45

    # Constrained recheck parameters (only selects among original candidates; never invents new params)
    recheck_reasoning_effort: str = "low"

    # Object-agnostic zero-progress stall guard parameters
    stall_max_streak: int = 3
    stall_visual_l1_eps: float = 0.012
    stall_tcp_delta_eps_m: float = 0.008
    stall_gripper_delta_eps: float = 0.03

    # Pure-RGB mid-motion disturbance thresholds
    motion_target_move_thresh_m: float = 0.025
    motion_obstacle_min_area_frac: float = 0.015

    # Transport security options (never persists or logs secrets)
    proxy_url: str = ""
    allow_loopback_bridge: bool = True

    def normalized_backend(self) -> str:
        b = str(self.backend or "disabled").strip().lower()
        if b in ("", "off", "none", "false"):
            return "disabled"
        if any(m in b for m in _FORBIDDEN_LEGACY_MARKERS):
            raise ValueError(f"Legacy backend {b!r} is forbidden in RoboDive v2.")
        if b not in VALID_SYS1_BACKENDS:
            raise ValueError(f"Unsupported sys1 backend {b!r}; expected one of {sorted(VALID_SYS1_BACKENDS)}.")
        return b

    def normalized_fallback(self) -> str:
        b = str(self.fallback_backend or "disabled").strip().lower()
        if b in ("", "off", "none", "false"):
            return "disabled"
        if b not in ("gateway", "luna", "terra"):
            raise ValueError(f"Fallback backend must be 'disabled', 'gateway', 'luna', or 'terra'; got {b!r}.")
        return b

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None = None) -> "Sys1Config":
        raw = raw or {}
        base = cls()
        kwargs: dict[str, Any] = {}
        for f_name in cls.__dataclass_fields__:
            val = raw.get(f_name, getattr(base, f_name))
            env = os.getenv(f"ROBODIVE_SYS1_{f_name.upper()}")
            if env is not None:
                val = env
            cur = getattr(base, f_name)
            if isinstance(cur, bool):
                if isinstance(val, str):
                    val = val.strip().lower() in ("1", "true", "yes", "on")
                else:
                    val = bool(val)
            elif isinstance(cur, int):
                val = int(val)
            elif isinstance(cur, float):
                val = float(val)
            else:
                val = str(val)
            kwargs[f_name] = val
        return cls(**kwargs)
