"""S0 Native Action Chunking (`ChunkedBridge` + `ChunkedDriver`) strictly inside `robodive_v2/`.

Zero edits to upstream `hexashell/` or `xpolicylab/`:
- Exploits unmodified `xpolicylab/HexaShell/deploy.py:87-101` native action loop:
  `for action in answer: TASK_ENV.take_action(action); if TASK_ENV.is_episode_end(): break`
  before `TASK_ENV.get_obs()` (which runs 3-camera RTX rendering + JPEG + WebSocket RPC).
- Enforces mandatory `#9` compliance & safety bounds:
  * Empty-hand free-space cruise / `home()` / `wait()`: `K <= 6` (default `ROBODIVE_CHUNK_K_EMPTY=5`,
    <= 300 ms preemption granularity at 20 Hz).
  * Carrying held object cruise: `K <= 2` (default `ROBODIVE_CHUNK_K_CARRY=2`, preserving
    slip/stall/keeper checks between chunks).
  * Final `>= 2` ramp steps, `_settle()`, `contact=True`, `gentle=True`, and final vertical
    descent (`DESCENT_M`): FORCED `K = 1`.
  * `sync_baseline` mode: strictly `K = 1` (chunking disabled).
  * Dynamic preemption: `preempt_event` checked before EVERY chunk dispatch.
- Exposes transparent telemetry (`chunk_k_mean`, `get_obs_calls`, `take_action_calls`,
  `chunk_dispatches`, `obs_saved`, `preempted_chunks`) for `latency_tracker` / `result.json`.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from hexashell.geometry import angle_between, homogeneous, wrap_deg
from hexashell.motion import driver as _drv_mod
from hexashell.motion import ik
from hexashell.motion.chain import slide
from hexashell.motion.driver import (
    ALIAS_DEG,
    BLOCK_LAG_M,
    CLEAR_RAISE_M,
    DESCENT_M,
    DROP_READING,
    FLIP_PITCH,
    FREE_GAP_M,
    GRIP_ACTIONS,
    NEAR_TABLE_M,
    OPEN_RAISE_LAG_M,
    PRESSED_HOLD_M,
    RAISE_LAG_M,
    REACH_DEG,
    REACH_M,
    RELEASE_SHORT,
    SAME_DEG,
    SLIP_PITCH,
    SUSPECT_LAG_MM,
    SWING_DIP_M,
    SWING_OFF_M,
    Driver,
    MotionError,
    PairRefused,
    Solid,
    Stall,
    blocked_note,
    check_arm,
    display_angles,
    held_way,
    hit_words,
    other_arm,
    parse_opening,
    pushes_other,
    short_open_note,
    stretch,
)
from hexashell.motion.pose import finger_flip, rotation_of
from hexashell.robot.results import Grip, Homing, Move
from hexashell.state import Snapshot, parse_obs
from hexashell.xpl.bridge import WAIT, Bridge
from hexashell.xpl.session import RoboDojoSession

#: Hard compliance ceiling on chunk size (`#9`: <= 300ms at 20 Hz for empty cruise).
HARD_MAX_K_EMPTY = 6
#: Hard compliance ceiling while carrying (`#9`: preserves slip/stall/keeper checks).
HARD_MAX_K_CARRY = 2
#: Hard compliance ceiling for non-contact `gentle=True` mid-cruise (`#130` ruling: <=100ms).
HARD_MAX_K_GENTLE = 2
#: Hard compliance ceiling for initial gripper travel stroke.
HARD_MAX_K_GRIPPER = 4
#: Hard compliance ceiling for low-altitude empty non-descending moves (`#238/#240` ruling).
HARD_MAX_K_LOW_ALTITUDE = 2
#: Minimum final ramp steps strictly forced to `K=1`.
MIN_TAIL_K1_STEPS = 2
#: Default free-space clearance above `rig.table_z` (`#238/#240`: table_z + 0.13m ~= 0.90m).
DEFAULT_LOW_ALTITUDE_CLEARANCE_M = 0.13
#: Fallback safe altitude when `rig.table_known` is False.
FALLBACK_SAFE_Z_M = 0.90


def driver_safe_z(
    driver: Any,
    clearance_m: float = DEFAULT_LOW_ALTITUDE_CLEARANCE_M,
) -> float:
    """Return static physical free-space altitude threshold from `rig.table_z` (100% generic)."""
    rig = getattr(driver, "rig", None)
    if rig is None and hasattr(driver, "_driver"):
        rig = getattr(driver._driver, "rig", None)
    if rig is not None and bool(getattr(rig, "table_known", False)):
        tz = getattr(rig, "table_z", None)
        if tz is not None:
            return float(tz) + float(clearance_m)
    return float(FALLBACK_SAFE_Z_M)


class ChunkPreemptedError(RuntimeError):
    """Raised when dynamic preemption triggers at a chunk boundary before dispatch."""


def _env_or_cfg(cfg: Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    env_val = os.environ.get("ROBODIVE_" + key.upper())
    if env_val is not None and env_val != "":
        return env_val
    if cfg is None:
        return default
    return cfg.get(f"robodive_{key}", cfg.get(key, default))


def _as_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
    try:
        v = int(val)
    except (TypeError, ValueError):
        v = default
    return max(lo, min(hi, v))


@dataclass(frozen=True)
class ChunkPolicyConfig:
    """Immutable, compliance-clamped S0 action chunking policy (`#9`)."""

    enabled: bool = False
    k_empty: int = 6
    k_carry: int = 2
    k_gentle: int = 2
    k_gripper: int = 4
    k_low_altitude: int = HARD_MAX_K_LOW_ALTITUDE
    tail_k1_steps: int = 2
    descent_k1_margin_m: float = float(DESCENT_M)
    low_altitude_clearance_m: float = float(DEFAULT_LOW_ALTITUDE_CLEARANCE_M)
    # `#186/#188` conditional pass: strictly for pure empty-hand, high-altitude, non-descending,
    # non-contact, non-gentle, non-closing cruise (`tail_k1=1` + `[q_final, q_final]` K=2 PD hold).
    enable_empty_cruise_fast_settle: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "k_empty", _clamp_int(self.k_empty, 1, HARD_MAX_K_EMPTY, 6))
        object.__setattr__(self, "k_carry", _clamp_int(self.k_carry, 1, HARD_MAX_K_CARRY, 2))
        object.__setattr__(self, "k_gentle", _clamp_int(self.k_gentle, 1, HARD_MAX_K_GENTLE, 2))
        object.__setattr__(self, "k_gripper", _clamp_int(self.k_gripper, 1, HARD_MAX_K_GRIPPER, 4))
        object.__setattr__(
            self,
            "k_low_altitude",
            _clamp_int(self.k_low_altitude, 1, HARD_MAX_K_LOW_ALTITUDE, HARD_MAX_K_LOW_ALTITUDE),
        )
        object.__setattr__(self, "tail_k1_steps", max(MIN_TAIL_K1_STEPS, int(self.tail_k1_steps)))
        object.__setattr__(self, "descent_k1_margin_m", max(0.02, float(self.descent_k1_margin_m)))
        object.__setattr__(self, "low_altitude_clearance_m", max(0.0, float(self.low_altitude_clearance_m)))

    @classmethod
    def from_env(
        cls,
        cfg: Mapping[str, Any] | None = None,
        *,
        mode: str = "robodive_v2",
    ) -> "ChunkPolicyConfig":
        # Compliance `#9`: sync_baseline ALWAYS runs verbatim K=1.
        if str(mode or "").strip().lower() == "sync_baseline":
            return cls(
                enabled=False,
                k_empty=1,
                k_carry=1,
                k_gentle=1,
                k_gripper=1,
                k_low_altitude=1,
                tail_k1_steps=2,
                enable_empty_cruise_fast_settle=False,
            )
        enabled = _as_bool(_env_or_cfg(cfg, "enable_action_chunking", False), False)
        k_empty = _clamp_int(_env_or_cfg(cfg, "chunk_k_empty", 6), 1, HARD_MAX_K_EMPTY, 6)
        k_carry = _clamp_int(_env_or_cfg(cfg, "chunk_k_carry", 2), 1, HARD_MAX_K_CARRY, 2)
        k_gentle = _clamp_int(_env_or_cfg(cfg, "chunk_k_gentle", 2), 1, HARD_MAX_K_GENTLE, 2)
        k_gripper = _clamp_int(_env_or_cfg(cfg, "chunk_k_gripper", 4), 1, HARD_MAX_K_GRIPPER, 4)
        k_low_alt = _clamp_int(
            _env_or_cfg(cfg, "chunk_k_low_altitude", HARD_MAX_K_LOW_ALTITUDE),
            1,
            HARD_MAX_K_LOW_ALTITUDE,
            HARD_MAX_K_LOW_ALTITUDE,
        )
        tail_k1 = max(MIN_TAIL_K1_STEPS, int(_env_or_cfg(cfg, "chunk_tail_k1_steps", 2) or 2))
        low_alt_clr = float(_env_or_cfg(cfg, "low_altitude_clearance_m", DEFAULT_LOW_ALTITUDE_CLEARANCE_M) or DEFAULT_LOW_ALTITUDE_CLEARANCE_M)
        empty_fast_settle = _as_bool(_env_or_cfg(cfg, "chunk_empty_fast_settle", True), True)
        return cls(
            enabled=enabled,
            k_empty=k_empty,
            k_carry=k_carry,
            k_gentle=k_gentle,
            k_gripper=k_gripper,
            k_low_altitude=k_low_alt,
            tail_k1_steps=tail_k1,
            low_altitude_clearance_m=low_alt_clr,
            enable_empty_cruise_fast_settle=empty_fast_settle,
        )


def compute_chunk_schedule(
    num_steps: int,
    *,
    carrying: bool = False,
    contact: bool = False,
    gentle: bool = False,
    is_settle: bool = False,
    descent_mask: Sequence[bool] | None = None,
    low_altitude_mask: Sequence[bool] | None = None,
    policy: ChunkPolicyConfig | None = None,
    preserve_tail_k1: bool = True,
    empty_cruise_tail1: bool = False,
) -> list[int]:
    """Partition `num_steps` planned actions into compliant chunk sizes summing to `num_steps`.

    Enforces ALL `#9`, `#130`, `#188`, and `#238/#240` compliance bounds:
    - `enabled=False`, `contact=True`, `is_settle=True` -> strictly `[1] * num_steps`.
    - `descent_mask[i]=True` (final or low-altitude descent) -> strictly `K=1` at step `i`.
    - `low_altitude_mask[i]=True` (`z < table_z + 0.13m`):
      * `gentle=True` -> strictly `K=1`;
      * non-gentle non-descending -> capped to `min(max_k, policy.k_low_altitude)` (`<= 2`),
        and `empty_cruise_tail1` is disabled.
    - Final `>= 2` ramp steps (`preserve_tail_k1=True`, unless `#188` high-altitude empty tail1) -> `K=1`.
    - Carrying -> `K <= min(policy.k_carry, 2)`.
    - High-altitude empty cruise -> `K <= min(policy.k_empty, 6)`.
    """
    n = int(num_steps)
    if n <= 0:
        return []
    pol = policy or ChunkPolicyConfig(enabled=True)
    # Compliance `#9` + `#130` ruling: contact=True & _settle() strictly K=1;
    # non-contact gentle=True allows mid-cruise K<=2 ONLY above z_safe (low-altitude gentle -> K=1).
    if (not pol.enabled) or contact or is_settle:
        return [1] * n

    max_k = pol.k_carry if carrying else pol.k_empty
    if gentle:
        max_k = min(max_k, pol.k_gentle)
    if max_k <= 1:
        return [1] * n

    dmask = list(descent_mask) if descent_mask is not None else None
    if dmask is not None and len(dmask) != n:
        raise ValueError(f"descent_mask length {len(dmask)} != num_steps {n}")
    lmask = list(low_altitude_mask) if low_altitude_mask is not None else None
    if lmask is not None and len(lmask) != n:
        raise ValueError(f"low_altitude_mask length {len(lmask)} != num_steps {n}")
    has_descent = bool(dmask is not None and any(dmask))
    has_low_alt = bool(lmask is not None and any(lmask))
    allow_tail1 = bool(
        empty_cruise_tail1
        and pol.enable_empty_cruise_fast_settle
        and (not carrying)
        and (not contact)
        and (not gentle)
        and (not is_settle)
        and (not has_descent)
        and (not has_low_alt)
    )
    if not preserve_tail_k1:
        tail_k1 = 0
    elif allow_tail1:
        tail_k1 = 1
    else:
        tail_k1 = max(MIN_TAIL_K1_STEPS, pol.tail_k1_steps)
    tail_start = max(0, n - tail_k1)

    chunks: list[int] = []
    i = 0
    while i < n:
        in_low = bool(lmask is not None and lmask[i])
        if i >= tail_start or (dmask is not None and bool(dmask[i])) or (gentle and in_low):
            chunks.append(1)
            i += 1
            continue
        step_cap = min(max_k, pol.k_low_altitude) if in_low else max_k
        limit = min(tail_start, i + step_cap)
        end = i
        while end < limit:
            if dmask is not None and bool(dmask[end]):
                break
            # Never merge across high-altitude <-> low-altitude zone boundary
            if lmask is not None and bool(lmask[end]) != in_low:
                break
            end += 1
        k = max(1, end - i)
        chunks.append(k)
        i += k
    return chunks


def compute_descent_mask(
    chain: Any,
    actions: Sequence[np.ndarray],
    start_z: float,
    final_z: float,
    *,
    descent_margin_m: float = float(DESCENT_M),
    z_safe: float | None = None,
) -> list[bool]:
    """Mark waypoints inside final descent OR low-altitude downward descent (`z < z_safe`) as `K=1`.

    Matches upstream `driver.py:806` (`DESCENT_M = 0.02m`): a move counts as descending ONLY when
    `start_z - final_z >= descent_margin_m`. When `z_safe` is provided (`#238/#240`), EVERY
    descending waypoint below `z_safe` is marked `K=1` so downward plunges into table clutter
    check stall on every step identically to `sync_baseline`.
    """
    n = len(actions)
    if n == 0:
        return []
    margin = max(0.02, float(descent_margin_m))
    is_descending = (float(start_z) - float(final_z)) >= margin
    if not is_descending:
        return [False] * n
    thresh_z = float(final_z) + margin
    if z_safe is not None:
        thresh_z = max(thresh_z, float(z_safe))
    mask: list[bool] = []
    for q in actions:
        z_q = float(chain.grasp_pose(q)[2, 3])
        mask.append(z_q <= thresh_z)
    return mask


def compute_low_altitude_mask(
    chain: Any,
    actions: Sequence[np.ndarray],
    *,
    z_safe: float,
) -> list[bool]:
    """Mark waypoints inside the low-altitude workspace (`z < z_safe`, `#238/#240`)."""
    if not actions:
        return []
    zs = float(z_safe)
    return [float(chain.grasp_pose(q)[2, 3]) < zs for q in actions]


class ChunkedBridge(Bridge):
    """Zero-upstream-edit subclass of `hexashell.xpl.bridge.Bridge` supporting `step_chunk()`.

    Wire-compatible with unmodified `xpolicylab/HexaShell/deploy.py:87-101`: returns a `list[dict]`
    of 1..K actions from `next_actions()` and blocks until the single trailing `offer_obs()` arrives.
    """

    def __init__(
        self,
        poll_s: float = 20.0,
        *,
        policy: ChunkPolicyConfig | None = None,
    ) -> None:
        super().__init__(poll_s=poll_s)
        self.policy = policy or ChunkPolicyConfig(enabled=True)
        self._pending_chunk: list[dict[str, Any]] | None = None
        self.get_obs_calls: int = 0
        self.take_action_calls: int = 0
        self.chunk_dispatches: int = 0
        self.k1_dispatches: int = 0
        self.chunked_dispatches: int = 0
        self.max_chunk_sent: int = 0
        self.preempted_chunks: int = 0

    # -- XPolicyLab side -------------------------------------------------------------------------
    def offer_obs(self, obs: dict[str, Any]) -> int:
        with self._cv:
            self.get_obs_calls += 1
            self._obs = obs
            self._obs_seq += 1
            self._cv.notify_all()
            return self._obs_seq

    def next_actions(self) -> list:
        deadline = time.monotonic() + self.poll_s
        with self._cv:
            while True:
                if self._pending_chunk is not None:
                    chunk, self._pending_chunk = self._pending_chunk, None
                    k = len(chunk)
                    self.actions_out += k
                    self.take_action_calls += k
                    self.chunk_dispatches += 1
                    if k > 1:
                        self.chunked_dispatches += 1
                    else:
                        self.k1_dispatches += 1
                    if k > self.max_chunk_sent:
                        self.max_chunk_sent = k
                    self._cv.notify_all()
                    return chunk
                if self._pending is not None:
                    action, self._pending = self._pending, None
                    self.actions_out += 1
                    self.take_action_calls += 1
                    self.chunk_dispatches += 1
                    self.k1_dispatches += 1
                    if self.max_chunk_sent < 1:
                        self.max_chunk_sent = 1
                    self._cv.notify_all()
                    return [action]
                if self._finished or self._abandoned or self._verdict is not None:
                    return []
                left = deadline - time.monotonic()
                if left <= 0:
                    self.waits += 1
                    return WAIT
                self._cv.wait(left)

    # -- Episode side ----------------------------------------------------------------------------
    def act(self, action: dict) -> tuple[int, dict[str, Any]]:
        """Single-step action dispatch (`K=1`), 100% compatible with upstream `Bridge.act`."""
        return self.step_chunk([action])

    def step_chunk(
        self,
        actions: Sequence[dict[str, Any]],
        *,
        preempt_event: threading.Event | None = None,
        max_k: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch a compliant multi-step action chunk in one WebSocket round-trip.

        Checks `preempt_event` BEFORE dispatching every chunk (or internal sub-chunk if caller
        exceeds `HARD_MAX_K_EMPTY`). Returns `(obs_seq, obs)` after the chunk completes.
        """
        if not actions:
            seq, obs = self.latest()
            if obs is None:
                raise RuntimeError("ChunkedBridge.step_chunk called before first observation")
            return seq, obs

        cap = HARD_MAX_K_EMPTY if max_k is None else _clamp_int(max_k, 1, HARD_MAX_K_EMPTY, HARD_MAX_K_EMPTY)
        if not self.policy.enabled:
            cap = 1

        all_actions = [dict(a) for a in actions]
        last_seq = 0
        last_obs: dict[str, Any] = {}
        idx = 0
        n = len(all_actions)
        while idx < n:
            if preempt_event is not None and preempt_event.is_set():
                with self._cv:
                    self.preempted_chunks += 1
                raise ChunkPreemptedError("preempt_event set before chunk dispatch")
            sub = all_actions[idx : idx + cap]
            with self._cv:
                self._raise_if_over()
                seq = self._obs_seq
                self._pending_chunk = sub
                self._cv.notify_all()
                while self._obs_seq == seq:
                    self._raise_if_over()
                    self._cv.wait(1.0)
                last_seq = self._obs_seq
                last_obs = self._obs  # type: ignore[assignment]
            idx += len(sub)
        return last_seq, last_obs

    act_chunk = step_chunk

    def finish(self) -> None:
        with self._cv:
            self._finished = True
            self._pending = None
            self._pending_chunk = None
            self._cv.notify_all()

    @property
    def chunk_k_mean(self) -> float:
        with self._cv:
            if self.chunk_dispatches <= 0:
                return 1.0
            return float(self.take_action_calls) / float(self.chunk_dispatches)

    @property
    def obs_saved(self) -> int:
        with self._cv:
            return max(0, int(self.take_action_calls) - int(self.chunk_dispatches))

    def telemetry_dict(self) -> dict[str, Any]:
        with self._cv:
            dispatches = int(self.chunk_dispatches)
            take_calls = int(self.take_action_calls)
            mean_k = (float(take_calls) / float(dispatches)) if dispatches > 0 else 1.0
            return {
                "chunking_enabled": bool(self.policy.enabled),
                "chunk_k_empty_cap": int(self.policy.k_empty),
                "chunk_k_carry_cap": int(self.policy.k_carry),
                "chunk_k_mean": round(mean_k, 4),
                "get_obs_calls": int(self.get_obs_calls),
                "take_action_calls": take_calls,
                "chunk_dispatches": dispatches,
                "k1_dispatches": int(self.k1_dispatches),
                "chunked_dispatches": int(self.chunked_dispatches),
                "obs_saved": max(0, take_calls - dispatches),
                "max_chunk_sent": int(self.max_chunk_sent),
                "preempted_chunks": int(self.preempted_chunks),
            }


@dataclass
class ChunkExecResult:
    """Result of executing a step sequence under `ChunkedDriver`."""

    sent: int
    total: int
    stop: str = ""
    chunk_sizes: list[int] = field(default_factory=list)
    preempted: bool = False


class ChunkedDriver:
    """Zero-upstream-edit wrapper around `hexashell.motion.driver.Driver` adding compliant chunking.

    Delegates every attribute/property/method transparently to the wrapped `Driver`, overriding
    `goto`, `both`, `home`, `wait`, and `gripper` to batch eligible waypoints through
    `ChunkedBridge.step_chunk(...)` while preserving ALL `#9` bounds, upstream safety checks
    (`slip`, `stall`, `keeper`, `partner`, `_settle`), and inter-chunk dynamic preemption.
    """

    def __init__(
        self,
        driver: Driver,
        host: Any,
        bridge: ChunkedBridge,
        *,
        policy: ChunkPolicyConfig | None = None,
        preempt_event: threading.Event | None = None,
    ) -> None:
        self._driver = driver
        self._host = host
        self._bridge = bridge
        self.policy = policy or bridge.policy
        self.preempt_event = preempt_event or threading.Event()
        self.last_chunk_sizes: list[int] = []
        self.total_preempts: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._driver, name)

    @property
    def speed(self) -> ik.Speed:
        return self._driver.speed

    @speed.setter
    def speed(self, val: ik.Speed) -> None:
        self._driver.speed = val

    @property
    def now(self) -> Snapshot:
        return self._driver.now

    @now.setter
    def now(self, val: Snapshot) -> None:
        self._driver.now = val

    @property
    def actions(self) -> int:
        return self._driver.actions

    @actions.setter
    def actions(self, val: int) -> None:
        self._driver.actions = val

    def trigger_preempt(self) -> None:
        self.preempt_event.set()

    def clear_preempt(self) -> None:
        self.preempt_event.clear()

    def telemetry_dict(self) -> dict[str, Any]:
        out = self._bridge.telemetry_dict()
        out["driver_total_preempts"] = int(self.total_preempts)
        return out

    # -- Chunk transport -------------------------------------------------------------------------
    def _build_action_payload(self, joints: dict[str, np.ndarray] | None) -> dict[str, list[float]]:
        d = self._driver
        jmap = joints or {}
        action: dict[str, list[float]] = {}
        for arm in d.rig.arms:
            if arm in jmap:
                d.command[arm] = np.asarray(jmap[arm], float).copy()
            action[f"{arm}_arm_joint_state"] = [float(v) for v in d.command[arm]]
            action[f"{arm}_ee_joint_state"] = [float(d.grip_goal[arm])]
        return action

    def transmit_chunk(
        self,
        step_joints: Sequence[dict[str, np.ndarray] | None],
        *,
        preempt_event: threading.Event | None = None,
    ) -> Snapshot:
        """Build `len(step_joints)` sequential actions and send them in one `step_chunk()` RPC."""
        d = self._driver
        if not step_joints:
            return d.now
        eff_ev = preempt_event if preempt_event is not None else self.preempt_event
        if eff_ev is not None and eff_ev.is_set():
            self.total_preempts += 1
            raise ChunkPreemptedError("preempt_event set prior to transmit_chunk")

        payloads = [self._build_action_payload(j) for j in step_joints]
        if len(payloads) == 1 and not isinstance(self._bridge, ChunkedBridge):
            snap = d.link.act(payloads[0])
            d.now = snap
            d.actions += 1
        else:
            seq, obs = self._bridge.step_chunk(payloads, preempt_event=eff_ev)
            snap = parse_obs(obs, seq, previous=getattr(self._host, "snap", d.now))
            if self._host is not None:
                self._host.snap = snap
                on_step = getattr(self._host, "on_step", None)
                if callable(on_step):
                    on_step(seq, obs, payloads[-1])
            d.now = snap
            d.actions += len(payloads)

        for arm in d.rig.arms:
            d.grip_low[arm] = min(d.grip_low[arm], float(d.now.arms[arm].gripper))
            d.trail[arm] = [*d.trail[arm][-2:], d.now.arms[arm].joints.copy()]
        return d.now

    def execute_chunked_steps(
        self,
        step_joints: Sequence[dict[str, np.ndarray] | None],
        *,
        carrying: bool = False,
        contact: bool = False,
        gentle: bool = False,
        is_settle: bool = False,
        descent_mask: Sequence[bool] | None = None,
        low_altitude_mask: Sequence[bool] | None = None,
        preserve_tail_k1: bool = True,
        empty_cruise_fast_settle: bool = False,
        on_chunk_done: Callable[[int, dict[str, np.ndarray] | None, Snapshot], str] | None = None,
        preempt_event: threading.Event | None = None,
    ) -> ChunkExecResult:
        """Execute `step_joints` according to `compute_chunk_schedule()` with inter-chunk checks."""
        total = len(step_joints)
        if total == 0:
            return ChunkExecResult(sent=0, total=0)
        eff_ev = preempt_event if preempt_event is not None else self.preempt_event
        has_descent = bool(descent_mask is not None and any(descent_mask))
        has_low_alt = bool(low_altitude_mask is not None and any(low_altitude_mask))
        use_fast_arrival = bool(
            empty_cruise_fast_settle
            and self.policy.enabled
            and self.policy.enable_empty_cruise_fast_settle
            and (not carrying)
            and (not contact)
            and (not gentle)
            and (not is_settle)
            and (not has_descent)
            and (not has_low_alt)
            and preserve_tail_k1
            and total >= 3
        )
        if use_fast_arrival:
            # `#186/#188/#238`: pure empty-hand HIGH-ALTITUDE non-descending cruise ->
            # cruise `[:-1]` at K<=k_empty, then `[q_final, q_final]` as a single K=2 PD arrival hold!
            cruise_sched = compute_chunk_schedule(
                total - 1,
                carrying=False,
                contact=False,
                gentle=False,
                is_settle=False,
                descent_mask=None,
                low_altitude_mask=None,
                policy=self.policy,
                preserve_tail_k1=False,
            )
            steps_seq: list[dict[str, np.ndarray] | None] = [*step_joints, step_joints[-1]]
            schedule = [*cruise_sched, 2]
        else:
            steps_seq = list(step_joints)
            schedule = compute_chunk_schedule(
                total,
                carrying=carrying,
                contact=contact,
                gentle=gentle,
                is_settle=is_settle,
                descent_mask=descent_mask,
                low_altitude_mask=low_altitude_mask,
                policy=self.policy,
                preserve_tail_k1=preserve_tail_k1,
            )
        sent = 0
        executed_chunks: list[int] = []
        stop = ""
        preempted = False
        idx = 0
        for k in schedule:
            if eff_ev is not None and eff_ev.is_set():
                stop = "preempt"
                preempted = True
                self.total_preempts += 1
                break
            chunk = steps_seq[idx : idx + k]
            try:
                snap = self.transmit_chunk(chunk, preempt_event=eff_ev)
            except ChunkPreemptedError:
                stop = "preempt"
                preempted = True
                break
            idx += k
            sent = min(total, sent + k)
            executed_chunks.append(k)
            if on_chunk_done is not None:
                stop_reason = on_chunk_done(sent, chunk[-1], snap)
                if stop_reason:
                    stop = stop_reason
                    break
        self.last_chunk_sizes = list(executed_chunks)
        return ChunkExecResult(
            sent=sent,
            total=total,
            stop=stop,
            chunk_sizes=executed_chunks,
            preempted=preempted,
        )

    # -- Overridden Driver motions ---------------------------------------------------------------
    def wait(self, n: int) -> int:
        d = self._driver
        if not self.policy.enabled:
            return d.wait(n)
        n = int(n)
        if n < 1 or n > 200:
            raise MotionError(f"wait(n): n is a number of steps, 1..200 (one step is {d.rig.step_s:g} s)")
        any_carrying = any(d.carrying(a) for a in d.rig.arms)
        res = self.execute_chunked_steps(
            [None] * n,
            carrying=any_carrying,
            preserve_tail_k1=False,
        )
        d.log({"kind": "wait", "steps": res.sent, "chunks": res.chunk_sizes})
        return res.sent

    def home(self, arm: str = "both") -> Homing:
        d = self._driver
        if not self.policy.enabled:
            return d.home(arm)
        arms = list(d.rig.arms) if arm in ("both", None, "all") else [check_arm(arm)]
        start = d.actions
        notes: list[str] = []
        moving = [a for a in arms if d.home_offset(a)[0] > 0.005 or d.home_offset(a)[1] > 2.0]
        home_chunks: list[int] = []
        for a in moving:
            pose = d.grasp_pose(a)
            if pose[2, 3] < d.start_pose[a][2, 3] - 0.02:
                for lift in (0.06, 0.04, 0.02):
                    goal = pose.copy()
                    goal[2, 3] += lift
                    sol = ik.refine(d.chains[a], goal, d.now.arms[a].joints)
                    if not (sol.reached and sol.clear):
                        continue
                    plan, _ = ik.line_path(d.chains[a], d.now.arms[a].joints, sol.q, goal, d.speed)
                    if plan is None:
                        continue
                    lift_actions = ik.actions_for(plan, d.speed)
                    res_lift = self.execute_chunked_steps(
                        [{a: q} for q in lift_actions],
                        carrying=d.carrying(a),
                        preserve_tail_k1=True,
                        empty_cruise_fast_settle=(not d.carrying(a)),
                    )
                    home_chunks.extend(res_lift.chunk_sizes)
                    break
                else:
                    _, dip = ik.swing_curve(d.chains[a], d.now.arms[a].joints, d.start_q[a])
                    then = (
                        f"the swing home went down to z {pose[2, 3] - dip:.3f} on the way - look whether it pushed "
                        "something"
                        if dip > 0.005
                        else f"the swing home rose from z {pose[2, 3]:.3f} without going lower"
                    )
                    notes.append(
                        f"{a}: could not lift straight up first (no straight rise from here at these angles); " + then
                    )
        for a in arms:
            d.asked[a] = None
            d.aim[a] = None
            d.blocked[a] = False
            d.tips[a] = d.short[a] = d.alias[a] = None
        if moving:
            paths = {
                a: ik.actions_for(ik.Path([d.now.arms[a].joints.copy(), d.start_q[a].copy()], "swing"), d.speed)
                for a in moving
            }
            n = max(len(p) for p in paths.values())
            swing_steps = [{a: p[min(i, len(p) - 1)] for a, p in paths.items()} for i in range(n)]
            any_carry = any(d.carrying(a) for a in moving)
            res = self.execute_chunked_steps(
                swing_steps,
                carrying=any_carry,
                preserve_tail_k1=True,
                empty_cruise_fast_settle=(not any_carry),
            )
            home_chunks.extend(res.chunk_sizes)
            if not res.preempted:
                # `_settle` strictly K=1 via upstream Driver._settle
                d._settle({a: d.start_q[a] for a in moving})
        drops = [f"{a}: {msg}" for a in arms if (msg := d._dropped(a))]
        result = Homing(
            arms={a: (1000 * d.home_offset(a)[0], d.home_offset(a)[1]) for a in arms},
            steps=d.actions - start,
            steps_left=d.steps_left(),
            notes=drops + notes,
            dropped=bool(drops),
        )
        d.log(
            {
                "kind": "home",
                "arms": arms,
                "steps": result.steps,
                "chunks": home_chunks,
                **({"dropped": True} if drops else {}),
            }
        )
        return result

    def gripper(self, arm: str, opening: Any, things: Sequence[Solid] = ()) -> Grip:
        d = self._driver
        if not self.policy.enabled or d.pair is not None:
            return d.gripper(arm, opening, things=things)
        arm = check_arm(arm)
        goal = parse_opening(opening)
        before = d.now.arms[arm].gripper
        was_squeezing = d.squeezing(arm)
        delta = abs(goal - before)
        is_open_release = goal >= 0.85 and goal > before + 0.25
        is_empty_preset = (not d.carrying(arm)) and delta >= 0.30
        if (not (is_open_release or is_empty_preset)) or (goal <= 0.05 and d.tips[arm] is not None and not was_squeezing):
            return d.gripper(arm, opening, things=things)

        short = None
        if goal <= 0.05:
            d.tips[arm] = None
            short, d.short[arm] = d.short[arm], None
        released = d.held_width[arm] if goal > 0.05 and d.carrying(arm) else None
        d.grip_goal[arm] = goal
        start = d.actions
        history = [before]
        chunk_sizes: list[int] = []
        # RoboDojo ARX X5 moves gripper <= 1/5 range/step (`driver.py:5`): batch initial travel
        # up to `k_gripper` (<= 4), ALWAYS leaving final arrival/grasp confirmation step(s) at K=1!
        est_travel_steps = max(1, int(math.floor(delta / 0.21)))
        init_k = min(self.policy.k_gripper, max(1, GRIP_ACTIONS - 2), est_travel_steps)
        if init_k > 1:
            self.transmit_chunk([None] * init_k)
            chunk_sizes.append(init_k)
            history.append(d.now.arms[arm].gripper)
        while d.actions - start < GRIP_ACTIONS:
            d.send()
            chunk_sizes.append(1)
            history.append(d.now.arms[arm].gripper)
            if d.actions - start >= 2 and _drv_mod._grip_still(history, goal):
                break
        if d.rig.gripper.leads and goal > before + 0.05:
            # 2 unconditional open-arrival follow-up steps (`driver.py:1322`) -> single K=2 chunk!
            self.transmit_chunk([None, None])
            chunk_sizes.append(2)
        reading = d.now.arms[arm].gripper
        squeezing = goal <= 0.05
        holding = d.holding(arm) if squeezing else False
        if not squeezing or holding is not True:
            d.grasped[arm] = False
        elif not was_squeezing:
            d.grasped[arm] = True
            d._caught(arm, things)
        notes: list[str] = []
        if d.grasped[arm] and not was_squeezing and short is not None:
            notes.append(
                f"it closed where the open descent stopped {short} mm short, held up on something: holds "
                f"about {100 * d.rig.gripper.gap(reading, True):.1f} cm - check that it caught the right thing"
            )
        if squeezing and holding is None:
            notes.append(
                "the fingers stayed about fully open: they are blocked (pressed on the table or against "
                "something) or around something as wide as the open gripper - look before lifting"
            )
        caught = False
        if goal > 0.05 and reading < goal - 0.05:
            caught = (
                released is not None
                and reading < goal - RELEASE_SHORT
                and d.rig.gripper.gap(reading, False) < released + FREE_GAP_M
            )
            notes.append(
                short_open_note(
                    reading,
                    d.rig.table_known and d.grasp_pose(arm)[2, 3] <= d.rig.table_z + NEAR_TABLE_M,
                    caught,
                )
            )
        elif 0.05 < goal < 0.95 and reading > goal + 0.05:
            notes.append(f"stopped at {reading:.2f} instead of {goal:.2f}: something is between the fingers")
        grip = Grip(
            arm=arm,
            opening=round(reading, 3),
            width_m=d.rig.gripper.gap(reading, squeezing),
            holding=holding,
            steps=d.actions - start,
            goal=goal,
            steps_left=d.steps_left(),
            notes=notes,
            halt="Blocked" if caught else "",
        )
        d.log(
            {
                "kind": "gripper",
                "arm": arm,
                "goal": goal,
                "reading": reading,
                "steps": grip.steps,
                "chunks": chunk_sizes,
                "holding": grip.holding,
                **({"halt": grip.halt} if grip.halt else {}),
            }
        )
        return grip

    def goto(
        self,
        arm: str,
        xyz: Any = None,
        *,
        by: Any = None,
        pitch: Any = None,
        yaw: Any = None,
        roll: Any = None,
        grip: Any = None,
        path: str = "auto",
        dry_run: bool = False,
        things: Sequence[Solid] = (),
        contact: bool = False,
        gentle: bool = False,
    ) -> Move:
        d = self._driver
        # Compliance `#9` + `#130`: dry_run, contact=True, disabled chunking, or active Pair -> K=1 verbatim
        if (not self.policy.enabled) or dry_run or contact or d.pair is not None:
            return d.goto(
                arm,
                xyz=xyz,
                by=by,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                grip=grip,
                path=path,
                dry_run=dry_run,
                things=things,
                contact=contact,
                gentle=gentle,
            )

        arm = check_arm(arm)
        if path not in ("auto", "line", "swing"):
            raise MotionError("path must be 'auto' (straight line, else a joint swing close to it), 'line' or 'swing'")
        chain = d.chains[arm]
        # Exact upstream `driver.py:654` parity: `gentle=True` uses `v1` physics steps!
        speed = ik.SPEEDS["v1"] if gentle else d.speed
        q_now = d.now.arms[arm].joints.copy()
        pose_now = d.grasp_pose(arm)
        cur = d.asked[arm] if d.asked[arm] is not None else display_angles(pose_now[:3, :3])
        point = pose_now[:3, 3].copy() if xyz is None else _drv_mod._vec3(xyz, "xyz")
        if by is not None:
            point = point + _drv_mod._vec3(by, "by")
        want = (
            cur[0] if pitch is None else float(pitch),
            cur[1] if yaw is None else float(yaw),
            cur[2] if roll is None else float(roll),
        )
        goal_grip = None if grip is None else parse_opening(grip)
        alias, kept = d.alias[arm], None
        if (
            alias is not None
            and yaw is not None
            and roll is None
            and d.squeezing(arm)
            and (goal_grip is None or goal_grip <= 0.05)
            and abs(want[0]) >= FLIP_PITCH
            and abs(wrap_deg(want[1] - alias[0])) <= ALIAS_DEG
        ):
            kept = want[1]
            want = (want[0], wrap_deg(alias[1] + want[1] - alias[0]), want[2])
        if all(abs(wrap_deg(a - b)) <= SAME_DEG for a, b in zip(want, cur)):
            held = d.aim[arm] if d.aim[arm] is not None else pose_now[:3, :3]
            target = homogeneous(held, point)
        else:
            target = homogeneous(rotation_of(*want), point)
        table_z = d.rig.table_z
        if d.rig.table_known and point[2] < table_z + 0.003:
            return d._refused(
                arm,
                point,
                want,
                pose_now,
                [f"z {point[2]:.3f} is at or below the table top ({table_z:.3f}); the grasp point must stay above it"],
                d._alternatives(arm, point, want, q_now),
                dry_run=False,
            )

        opening_after = d.grip_goal[arm] if goal_grip is None else goal_grip
        flip = opening_after >= 0.9 and roll is None and abs(want[0]) >= FLIP_PITCH
        (rank, label, goal, sol), found = d._solve(arm, target, q_now, flip)
        notes: list[str] = []
        stuck = _drv_mod._stuck(sol, found)
        if rank[0] == 2 and stuck is not None and stuck.problems == ["fingertips into the table"]:
            low = ik.lowest_z(target[:3, :3], d.rig)
            for mm in range(max(1, math.ceil(1000.0 * (low - point[2]) - 1e-6) - 1), round(1000 * CLEAR_RAISE_M) + 1):
                higher = target.copy()
                higher[2, 3] = point[2] + mm / 1000.0
                best, tried = d._solve(arm, higher, q_now, flip)
                if best[0][0] < 2:
                    notes.append(
                        f"z {point[2]:.3f} is too low for the fingertips to clear the table at these angles: "
                        f"going to z {higher[2, 3]:.3f}, {mm} mm higher"
                    )
                    point, target = higher[:3, 3].copy(), higher
                    (rank, label, goal, sol), found = best, tried
                    break
        if label:
            heading = display_angles(goal[:3, :3])[1]
            notes.append(
                f"fingers turned half a turn (the same grasp for an empty gripper), so the wrist camera sees "
                f"upside down: pass yaw={heading:.0f} from now on - once the gripper closes, "
                f"yaw={want[1]:.0f} is taken as yaw={heading:.0f} (with roll=0 too, it turns the wrist "
                "half a turn)"
            )
        if kept is not None:
            notes.append(
                f"kept the fingers' heading, yaw {want[1]:.0f}: yaw {kept:.0f} names the same grasp half a "
                "turn round, and turning there would take what it holds half a turn round (with roll=0 "
                "too, it turns)"
            )
        if rank[0] == 2:
            reason = _drv_mod._miss_reason(sol, chain, goal, found)
            alternatives = d._alternatives(arm, point, want, q_now)
            return d._refused(arm, point, want, pose_now, [reason], alternatives, dry_run=False)
        final_pose = chain.grasp_pose(sol.q)
        if rank[0] == 1:
            notes.append(
                f"exact pose out of reach; going to the closest reachable pose "
                f"({1000 * sol.pos_err:.0f} mm, {math.degrees(sol.rot_err):.0f}° off)"
                + d._tilt_remark(arm, final_pose[:3, :3], goal[:3, :3])
            )
        if d.carrying(arm) and SLIP_PITCH[0] <= want[0] < SLIP_PITCH[1] and not d.slip_noted[arm]:
            d.slip_noted[arm] = True
            notes.append(
                f"holding at pitch {want[0]:.0f}: held things slipped 1 time in 3 at pitch 15-30 - tilt this "
                "low only right over the target"
            )

        span = 0.0 if d.squeezing(arm) else float(d.now.arms[arm].gripper)
        if goal_grip is not None and goal_grip > 0.05:
            span = max(span, goal_grip)
        plan, why, hint = None, "", " (try path='swing', or a waypoint)"
        if path in ("auto", "line"):
            plan, why = ik.line_path(chain, q_now, sol.q, final_pose, speed)
        if plan is None and path == "line" and things:
            swing, _ = ik.swing_path(chain, q_now, sol.q)
            hit = swing and d._path_hit(arm, [q_now, *ik.actions_for(swing, speed)], span, things, point)
            if hit:
                hint = f" (try a waypoint: on a joint swing {hit_words(hit)})"
        if plan is None and path in ("auto", "swing"):
            swing, swing_why = ik.swing_path(chain, q_now, sol.q)
            if swing is None:
                why, hint = (f"{why}, and {swing_why}" if why else swing_why), " (try a waypoint)"
            else:
                off, dip = ik.swing_curve(chain, q_now, sol.q)
                curve = f"up to {100 * off:.0f} cm off the straight line" + (
                    f" and {100 * dip:.0f} cm below its lower end" if dip >= 0.005 else ""
                )
                if path == "auto" and (off > SWING_OFF_M or dip > SWING_DIP_M):
                    hit = d._path_hit(arm, [q_now, *ik.actions_for(swing, speed)], span, things, point)
                    offer = (
                        f", and on it {hit_words(hit)}: go via a waypoint above it - each leg a straight line"
                        if hit
                        else " (it can sweep objects there, or shake loose what it holds): go via a "
                        "waypoint - each leg a straight line - or pass path='swing' to take that curve"
                    )
                    return d._refused(
                        arm,
                        point,
                        want,
                        pose_now,
                        [f"{why}, and a joint swing would carry the grasp point {curve}{offer}"],
                        dry_run=False,
                    )
                if path == "auto":
                    notes.append(f"{why}; swinging the joints instead (the grasp point moves on a curve, {curve})")
                elif off >= 0.01 or dip >= 0.005:
                    notes.append(f"the grasp point moves on a curve, {curve}")
                plan = swing
        if plan is None:
            return d._refused(arm, point, want, pose_now, [why + hint], dry_run=False)

        closing = goal_grip is not None and goal_grip <= 0.05 and not d.squeezing(arm)
        actions = ik.actions_for(plan, speed, empty=d.holding(arm) is False and not closing)
        hit = d._path_hit(arm, [q_now, *actions], span, things, point)
        if hit:
            notes.append(f"on the way {hit_words(hit)} and may hit it - lift first, or come from above")

        start_actions = d.actions
        released = (
            d.held_width[arm] if d.carrying(arm) and goal_grip is not None and goal_grip > 0.05 else None
        )
        open_descent = (
            not d.squeezing(arm)
            and d.now.arms[arm].gripper >= 0.3
            and opening_after > 0.05
            and point[2] <= pose_now[2, 3] - DESCENT_M
        )
        if goal_grip is not None:
            d.grip_goal[arm] = goal_grip
            if goal_grip > 0.05:
                d.grasped[arm] = False
        d.asked[arm] = display_angles(goal[:3, :3]) if label else want
        d.aim[arm] = goal[:3, :3].copy()
        if label:
            d.alias[arm] = (want[1], display_angles(goal[:3, :3])[1])
        elif d.alias[arm] is not None and abs(wrap_deg(want[1] - d.alias[arm][0])) <= ALIAS_DEG:
            d.alias[arm] = None
        d.grip_low[arm] = float(d.now.arms[arm].gripper)

        carry = d.carrying(arm)
        watch_slip = carry and point[2] >= pose_now[2, 3] - DESCENT_M
        watch_above = final_pose[2, 3] + DESCENT_M
        stall = Stall(chain, d.command[arm], q_now)
        keeper = other_arm(arm) if d.keeper_stop and d.carrying(other_arm(arm)) else None

        z_safe = driver_safe_z(d, self.policy.low_altitude_clearance_m)
        descent_mask = compute_descent_mask(
            chain,
            actions,
            start_z=float(pose_now[2, 3]),
            final_z=float(final_pose[2, 3]),
            descent_margin_m=self.policy.descent_k1_margin_m,
            z_safe=z_safe,
        )
        low_altitude_mask = compute_low_altitude_mask(chain, actions, z_safe=z_safe)

        def _check_chunk(sent_so_far: int, last_j: dict[str, np.ndarray] | None, snap: Snapshot) -> str:
            q_end = last_j[arm] if (last_j and arm in last_j) else d.command[arm]
            if (
                carry
                and snap.arms[arm].gripper <= DROP_READING
                and sent_so_far < len(actions)
                and (watch_slip or chain.grasp_pose(q_end)[2, 3] > watch_above)
            ):
                return "slip"
            if stall.step(q_end, snap.arms[arm].joints) and sent_so_far < len(actions):
                return "stall"
            if keeper and snap.arms[keeper].gripper <= DROP_READING and sent_so_far < len(actions):
                return "keeper"
            return ""

        pure_empty_cruise = bool(
            (not carry)
            and (keeper is None)
            and (not gentle)
            and (not closing)
            and (not any(descent_mask))
            and (not any(low_altitude_mask))
        )
        exec_res = self.execute_chunked_steps(
            [{arm: q} for q in actions],
            carrying=(carry or keeper is not None),
            contact=False,
            gentle=bool(gentle),
            is_settle=False,
            descent_mask=descent_mask,
            low_altitude_mask=low_altitude_mask,
            preserve_tail_k1=True,
            empty_cruise_fast_settle=pure_empty_cruise,
            on_chunk_done=_check_chunk,
        )
        stop, sent = exec_res.stop, exec_res.sent
        if stop:
            final_q = d.now.arms[arm].joints.copy()
            d.command[arm] = final_q.copy()
        else:
            final_q = actions[-1] if actions else sol.q

        if stop != "preempt":
            # `_settle` strictly K=1 via upstream Driver._settle; skip redundant `grip_arms` wait
            # only when `goal_grip` was already reached within 0.01 before & after the motion.
            need_grip_settle = (
                goal_grip is not None
                and (
                    abs(float(d.now.arms[arm].gripper) - float(goal_grip)) >= 0.01
                    or abs(float(d.grip_low[arm]) - float(goal_grip)) >= 0.01
                )
            )
            d._settle({arm: final_q}, grip_arms=[arm] if need_grip_settle else [], still=True)
        else:
            notes.append(f"[sys0_chunk_preempt] preempted mid-cruise after {sent} of {len(actions)} actions")

        if closing:
            d.grasped[arm] = d.holding(arm) is True and d.grip_low[arm] > d.rig.gripper.closed
            if d.grasped[arm]:
                d._caught(arm, things)
        dropped = d._dropped(arm)
        if dropped:
            notes.insert(
                0,
                (f"stopped after {sent} of {len(actions)} actions: the gripper closed fully - " + d._gone(arm))
                if stop == "slip"
                else dropped,
            )
        elif stop == "slip":
            notes.insert(
                0,
                f"stopped after {sent} of {len(actions)} actions: the gripper closed almost fully, as "
                "if what it held slipped, then opened a little again - it may still hold it, loosely: look",
            )
        if stop == "keeper":
            d._dropped(keeper)
            notes.append(f"stopped after {sent} of {len(actions)} actions: what the {keeper} arm held slipped out")

        reading = d.now.arms[arm]
        pose = slide(reading.flange, d.rig.grasp_reach)
        err_m = float(np.linalg.norm(pose[:3, 3] - target[:3, 3]))
        err_deg = math.degrees(
            min(angle_between(pose[:3, :3], target[:3, :3]), angle_between(pose[:3, :3], finger_flip(target[:3, :3])))
        )
        short = chain.grasp_pose(final_q)[:3, 3] - pose[:3, 3]
        if stop == "stall" and stall.lag > float(np.linalg.norm(short)):
            short = stall.short
        lag = float(np.linalg.norm(short))
        lag_mm = round(1000 * lag)
        blocked = lag > BLOCK_LAG_M
        d.blocked[arm] = blocked
        way = held_way(short, point - pose_now[:3, 3]) if blocked else ""
        joints = {a: d.now.arms[a].joints for a in d.rig.arms}
        held_up = open_descent and way == "up" and not pushes_other(d.chains, arm, joints, d.command)
        resting = held_up and lag_mm > round(1000 * OPEN_RAISE_LAG_M)
        raised = blocked and (stop == "stall" or lag_mm > round(1000 * RAISE_LAG_M))
        if blocked:
            head = (
                f"stopped after {sent} of {len(actions)} actions, {lag_mm} mm behind its command"
                if stop == "stall"
                else None
            )
            notes.append(blocked_note(d.chains, arm, joints, d.command, lag, head=head, touch=d._touching(arm, things), way=way))
            if lag >= PRESSED_HOLD_M and d.carrying(arm) and not pushes_other(d.chains, arm, joints, d.command):
                notes.append(
                    "what it holds rests on something below it: opening here leaves it there - look whether "
                    "that is where it should go"
                    if way == "up"
                    else "what it holds is pressed against something: opening here usually drops it - back out "
                    "along the line and look first"
                )
            if (
                d.squeezing(arm)
                and d.holding(arm) is False
                and way in ("down", "back")
                and point[2] >= pose_now[2, 3] + 0.01
            ):
                notes.append(
                    "the gripper is closed fully and the lift was held down: the fingers are probably hooked "
                    "under an edge, not holding anything - open, back out, and grip shallower"
                )
            if resting:
                notes.append(
                    "the open fingertips rest on something: a close here pinches an edge and slips - grasp "
                    "lower, by a narrower part, or from the side"
                    + ("" if raised else " (the next close here is refused once; closing again closes)")
                )
        shifted = "" if dropped else d._shifted(arm)
        if shifted:
            notes.append(shifted)
        caught = (
            released is not None
            and reading.gripper < goal_grip - RELEASE_SHORT
            and d.rig.gripper.gap(reading.gripper, False) < released + FREE_GAP_M
        )
        if caught:
            notes.append(
                short_open_note(
                    reading.gripper,
                    d.rig.table_known and pose[2, 3] <= d.rig.table_z + NEAR_TABLE_M,
                    caught=True,
                )
            )
        halt = "Dropped" if stop == "keeper" else ""
        if not halt:
            if stop == "slip" or (dropped and watch_slip and reading.gripper <= DROP_READING):
                halt = "Dropped"
            elif raised or caught:
                halt = "Blocked"
        d.tips[arm] = lag_mm if resting and not halt else None
        d.short[arm] = lag_mm if held_up and lag_mm >= SUSPECT_LAG_MM else None
        move = Move(
            arm=arm,
            reached=err_m <= REACH_M and err_deg <= REACH_DEG,
            moved=True,
            target=tuple(round(float(v), 4) for v in point),
            target_angles=want,
            at=tuple(round(float(v), 4) for v in pose[:3, 3]),
            angles=display_angles(pose[:3, :3]),
            err_mm=1000 * err_m,
            err_deg=err_deg,
            steps=d.actions - start_actions,
            path=plan.kind,
            blocked=blocked,
            dropped=bool(dropped),
            lag_mm=1000 * lag,
            skipped=len(actions) - sent,
            halt=halt,
            notes=notes,
            steps_left=d.steps_left(),
        )
        d.log(
            {
                "kind": "goto",
                "arm": arm,
                "target": list(map(float, point)),
                "angles": list(want),
                "steps": move.steps,
                "err_mm": round(move.err_mm, 1),
                "err_deg": round(err_deg, 1),
                "lag_mm": round(1000 * lag, 1),
                **({"held": way} if way else {}),
                "path": plan.kind,
                "planned": len(actions),
                "chunks": exec_res.chunk_sizes,
                **({"kept_yaw": kept} if kept is not None else {}),
                **({"dropped": True} if dropped else {}),
                **({"stopped": stop, "sent": sent} if stop else {}),
                **({"halt": halt} if halt else {}),
            }
        )
        return move

    def _finalize_grip_result(
        self,
        arm: str,
        goal: float,
        before: float,
        was_squeezing: bool,
        short: int | None,
        released: float | None,
        start_actions: int,
        chunk_sizes: list[int],
        things: Sequence[Solid],
    ) -> Grip:
        d = self._driver
        reading = d.now.arms[arm].gripper
        squeezing = goal <= 0.05
        holding = d.holding(arm) if squeezing else False
        if not squeezing or holding is not True:
            d.grasped[arm] = False
        elif not was_squeezing:
            d.grasped[arm] = True
            d._caught(arm, things)
        notes: list[str] = []
        if d.grasped[arm] and not was_squeezing and short is not None:
            notes.append(
                f"it closed where the open descent stopped {short} mm short, held up on something: holds "
                f"about {100 * d.rig.gripper.gap(reading, True):.1f} cm - check that it caught the right thing"
            )
        if squeezing and holding is None:
            notes.append(
                "the fingers stayed about fully open: they are blocked (pressed on the table or against "
                "something) or around something as wide as the open gripper - look before lifting"
            )
        caught = False
        if goal > 0.05 and reading < goal - 0.05:
            caught = (
                released is not None
                and reading < goal - RELEASE_SHORT
                and d.rig.gripper.gap(reading, False) < released + FREE_GAP_M
            )
            notes.append(
                short_open_note(
                    reading,
                    d.rig.table_known and d.grasp_pose(arm)[2, 3] <= d.rig.table_z + NEAR_TABLE_M,
                    caught,
                )
            )
        elif 0.05 < goal < 0.95 and reading > goal + 0.05:
            notes.append(f"stopped at {reading:.2f} instead of {goal:.2f}: something is between the fingers")
        grip = Grip(
            arm=arm,
            opening=round(reading, 3),
            width_m=d.rig.gripper.gap(reading, squeezing),
            holding=holding,
            steps=d.actions - start_actions,
            goal=goal,
            steps_left=d.steps_left(),
            notes=notes,
            halt="Blocked" if caught else "",
        )
        d.log(
            {
                "kind": "gripper",
                "arm": arm,
                "goal": goal,
                "reading": reading,
                "steps": grip.steps,
                "chunks": chunk_sizes,
                "holding": grip.holding,
                **({"halt": grip.halt} if grip.halt else {}),
            }
        )
        return grip

    def _both_dual_gripper(
        self,
        specs: dict[str, dict[str, Any]],
        *,
        together: bool,
        things: Sequence[Solid],
    ) -> dict[str, Grip]:
        """Chunk simultaneous dual-arm `both(left={'grip': ...}, right={'grip': ...})` under `#9` bounds."""
        d = self._driver
        goals: dict[str, float] = {}
        befores: dict[str, float] = {}
        was_squeezing: dict[str, bool] = {}
        est_steps: list[int] = []
        for arm in ("left", "right"):
            g = parse_opening(specs[arm]["grip"])
            b = float(d.now.arms[arm].gripper)
            ws = d.squeezing(arm)
            # Refusal case -> delegate verbatim to upstream `Driver.both`
            if g <= 0.05 and d.tips[arm] is not None and not ws:
                return d.both(specs.get("left"), specs.get("right"), together=together, things=things)
            delta = abs(g - b)
            is_open_rel = g >= 0.85 and g > b + 0.25
            is_close_emp = g <= 0.05 and (not d.carrying(arm)) and delta >= 0.30
            if not (is_open_rel or is_close_emp):
                return d.both(specs.get("left"), specs.get("right"), together=together, things=things)
            goals[arm] = g
            befores[arm] = b
            was_squeezing[arm] = ws
            est_steps.append(max(1, int(math.floor(delta / 0.21))))

        shorts: dict[str, int | None] = {}
        released: dict[str, float | None] = {}
        for arm in ("left", "right"):
            if goals[arm] <= 0.05:
                d.tips[arm] = None
                shorts[arm], d.short[arm] = d.short[arm], None
            else:
                shorts[arm] = None
            released[arm] = d.held_width[arm] if goals[arm] > 0.05 and d.carrying(arm) else None
            d.grip_goal[arm] = goals[arm]

        start = d.actions
        histories: dict[str, list[float]] = {arm: [befores[arm]] for arm in ("left", "right")}
        chunk_sizes: list[int] = []
        init_k = min(self.policy.k_gripper, max(1, GRIP_ACTIONS - 2), min(est_steps))
        if init_k > 1:
            self.transmit_chunk([None] * init_k)
            chunk_sizes.append(init_k)
            for arm in ("left", "right"):
                histories[arm].append(float(d.now.arms[arm].gripper))
        while d.actions - start < GRIP_ACTIONS:
            d.send()
            chunk_sizes.append(1)
            for arm in ("left", "right"):
                histories[arm].append(float(d.now.arms[arm].gripper))
            if d.actions - start >= 2 and all(
                _drv_mod._grip_still(histories[arm], goals[arm]) for arm in ("left", "right")
            ):
                break
        if d.rig.gripper.leads and any(goals[arm] > befores[arm] + 0.05 for arm in ("left", "right")):
            self.transmit_chunk([None, None])
            chunk_sizes.append(2)

        results = {
            arm: self._finalize_grip_result(
                arm,
                goals[arm],
                befores[arm],
                was_squeezing[arm],
                shorts[arm],
                released[arm],
                start,
                chunk_sizes,
                things,
            )
            for arm in ("left", "right")
        }
        d.log(
            {
                "kind": "both",
                "arms": ["left", "right"],
                "together": bool(together),
                "steps": d.actions - start,
                "chunks": chunk_sizes,
            }
        )
        return results

    def _both_mixed_grip_and_goto(
        self,
        grip_arm: str,
        grip_spec: dict[str, Any],
        move_arm: str,
        move_spec: dict[str, Any],
        *,
        together: bool,
        things: Sequence[Solid],
    ) -> dict[str, Any]:
        """Chunk `both()` when one arm is `{'grip': ...}` and the other is a non-contact `goto`."""
        d = self._driver
        goal_g = parse_opening(grip_spec["grip"])
        before_g = float(d.now.arms[grip_arm].gripper)
        was_sq_g = d.squeezing(grip_arm)
        if goal_g <= 0.05 and d.tips[grip_arm] is not None and not was_sq_g:
            return d.both(
                grip_spec if grip_arm == "left" else move_spec,
                grip_spec if grip_arm == "right" else move_spec,
                together=together,
                things=things,
            )

        # Plan moving arm once (skip double dry_run!)
        chain = d.chains[move_arm]
        q_now = d.now.arms[move_arm].joints.copy()
        pose_now = d.grasp_pose(move_arm)
        cur = d.asked[move_arm] if d.asked[move_arm] is not None else display_angles(pose_now[:3, :3])
        xyz_in = move_spec.get("xyz")
        by_in = move_spec.get("by")
        point = pose_now[:3, 3].copy() if xyz_in is None else _drv_mod._vec3(xyz_in, "xyz")
        if by_in is not None:
            point = point + _drv_mod._vec3(by_in, "by")
        want = (
            cur[0] if move_spec.get("pitch") is None else float(move_spec["pitch"]),
            cur[1] if move_spec.get("yaw") is None else float(move_spec["yaw"]),
            cur[2] if move_spec.get("roll") is None else float(move_spec["roll"]),
        )
        goal_grip_m = None if move_spec.get("grip") is None else parse_opening(move_spec["grip"])
        if all(abs(wrap_deg(a - b)) <= SAME_DEG for a, b in zip(want, cur)):
            held = d.aim[move_arm] if d.aim[move_arm] is not None else pose_now[:3, :3]
            target = homogeneous(held, point)
        else:
            target = homogeneous(rotation_of(*want), point)
        opening_after = d.grip_goal[move_arm] if goal_grip_m is None else goal_grip_m
        flip = opening_after >= 0.9 and move_spec.get("roll") is None and abs(want[0]) >= FLIP_PITCH
        (rank, label, goal, sol), _ = d._solve(move_arm, target, q_now, flip)
        if rank[0] == 2:
            chk = d.goto(move_arm, dry_run=True, things=things, **move_spec)
            raise PairRefused(str(chk))
        final_pose = chain.grasp_pose(sol.q)
        gentle_m = bool(move_spec.get("gentle", False))
        spd_m = ik.SPEEDS["v1"] if gentle_m else d.speed
        path_mode = str(move_spec.get("path", "auto"))
        plan, _ = ik.line_path(chain, q_now, sol.q, final_pose, spd_m) if path_mode in ("auto", "line") else (None, "")
        if plan is None and path_mode in ("auto", "swing"):
            plan, _ = ik.swing_path(chain, q_now, sol.q)
        if plan is None:
            chk = d.goto(move_arm, dry_run=True, things=things, **move_spec)
            raise PairRefused(str(chk))
        closing_m = goal_grip_m is not None and goal_grip_m <= 0.05 and not d.squeezing(move_arm)
        actions = ik.actions_for(plan, spd_m, empty=d.holding(move_arm) is False and not closing_m)
        # Check static clearance against stationary grip_arm
        clash = d.arms_meet({move_arm: (actions, q_now), grip_arm: ([], d.now.arms[grip_arm].joints.copy())})
        if clash:
            raise PairRefused(clash)

        # Arm both grip_arm and move_arm state
        short_g = None
        if goal_g <= 0.05:
            d.tips[grip_arm] = None
            short_g, d.short[grip_arm] = d.short[grip_arm], None
        released_g = d.held_width[grip_arm] if goal_g > 0.05 and d.carrying(grip_arm) else None
        d.grip_goal[grip_arm] = goal_g
        if goal_g > 0.05:
            d.grasped[grip_arm] = False

        if goal_grip_m is not None:
            d.grip_goal[move_arm] = goal_grip_m
            if goal_grip_m > 0.05:
                d.grasped[move_arm] = False
        d.asked[move_arm] = display_angles(goal[:3, :3]) if label else want
        d.aim[move_arm] = goal[:3, :3].copy()
        d.grip_low[move_arm] = float(d.now.arms[move_arm].gripper)

        start = d.actions
        carry_m = d.carrying(move_arm)
        # Keep K<=2 if move_arm carries OR grip_arm is still carrying (not releasing)
        eff_carry = bool(carry_m or (d.carrying(grip_arm) and goal_g <= 0.05))
        stall_m = Stall(chain, d.command[move_arm], q_now)
        z_safe = driver_safe_z(d, self.policy.low_altitude_clearance_m)
        dmask = compute_descent_mask(
            chain,
            actions,
            start_z=float(pose_now[2, 3]),
            final_z=float(final_pose[2, 3]),
            descent_margin_m=self.policy.descent_k1_margin_m,
            z_safe=z_safe,
        )
        lmask = compute_low_altitude_mask(chain, actions, z_safe=z_safe)
        history_g = [before_g]
        stop_m = ""

        def _check_mixed(sent_so_far: int, last_j: dict[str, np.ndarray] | None, snap: Snapshot) -> str:
            nonlocal stop_m
            history_g.append(float(snap.arms[grip_arm].gripper))
            q_end = last_j[move_arm] if (last_j and move_arm in last_j) else d.command[move_arm]
            if carry_m and snap.arms[move_arm].gripper <= DROP_READING and sent_so_far < len(actions):
                stop_m = "slip"
                return "slip"
            if stall_m.step(q_end, snap.arms[move_arm].joints) and sent_so_far < len(actions):
                stop_m = "stall"
                return "stall"
            return ""

        exec_res = self.execute_chunked_steps(
            [{move_arm: q} for q in actions],
            carrying=eff_carry,
            contact=False,
            gentle=gentle_m,
            is_settle=False,
            descent_mask=dmask,
            low_altitude_mask=lmask,
            preserve_tail_k1=True,
            on_chunk_done=_check_mixed,
        )
        final_q = d.now.arms[move_arm].joints.copy() if exec_res.stop else (actions[-1] if actions else sol.q)
        if exec_res.stop:
            d.command[move_arm] = final_q.copy()

        all_chunks = list(exec_res.chunk_sizes)
        if not exec_res.preempted:
            grip_arms_settle: list[str] = []
            if goal_grip_m is not None and (
                abs(float(d.now.arms[move_arm].gripper) - float(goal_grip_m)) >= 0.01
                or abs(float(d.grip_low[move_arm]) - float(goal_grip_m)) >= 0.01
            ):
                grip_arms_settle.append(move_arm)
            d._settle({move_arm: final_q}, grip_arms=grip_arms_settle, still=True)
            history_g.append(float(d.now.arms[grip_arm].gripper))
            # Finish any remaining grip_arm travel if move_arm was shorter than GRIP_ACTIONS
            while d.actions - start < GRIP_ACTIONS and not _drv_mod._grip_still(history_g, goal_g):
                d.send()
                all_chunks.append(1)
                history_g.append(float(d.now.arms[grip_arm].gripper))
            if d.rig.gripper.leads and goal_g > before_g + 0.05 and (d.actions - start) < 7:
                self.transmit_chunk([None, None])
                all_chunks.append(2)

        if closing_m:
            d.grasped[move_arm] = d.holding(move_arm) is True and d.grip_low[move_arm] > d.rig.gripper.closed
            if d.grasped[move_arm]:
                d._caught(move_arm, things)
        dropped_m = d._dropped(move_arm)
        reading_m = d.now.arms[move_arm]
        pose_m = slide(reading_m.flange, d.rig.grasp_reach)
        err_m = float(np.linalg.norm(pose_m[:3, 3] - target[:3, 3]))
        err_deg = math.degrees(
            min(angle_between(pose_m[:3, :3], target[:3, :3]), angle_between(pose_m[:3, :3], finger_flip(target[:3, :3])))
        )
        short_v = chain.grasp_pose(final_q)[:3, 3] - pose_m[:3, 3]
        lag = float(np.linalg.norm(short_v))
        blocked_m = lag > BLOCK_LAG_M
        d.blocked[move_arm] = blocked_m
        notes_m: list[str] = []
        if exec_res.preempted:
            notes_m.append(f"[sys0_chunk_preempt] preempted mid-both after {exec_res.sent} of {len(actions)} actions")
        if dropped_m:
            notes_m.append(dropped_m)
        halt_m = ""
        if stop_m == "slip" or dropped_m:
            halt_m = "Dropped"
        elif blocked_m and (stop_m == "stall" or round(1000 * lag) > round(1000 * RAISE_LAG_M)):
            halt_m = "Blocked"
        move_res = Move(
            arm=move_arm,
            reached=err_m <= REACH_M and err_deg <= REACH_DEG,
            moved=True,
            target=tuple(round(float(v), 4) for v in point),
            target_angles=want,
            at=tuple(round(float(v), 4) for v in pose_m[:3, 3]),
            angles=display_angles(pose_m[:3, :3]),
            err_mm=1000 * err_m,
            err_deg=err_deg,
            steps=d.actions - start,
            path=plan.kind,
            blocked=blocked_m,
            dropped=bool(dropped_m),
            lag_mm=1000 * lag,
            skipped=max(0, len(actions) - exec_res.sent),
            halt=halt_m,
            notes=notes_m,
            steps_left=d.steps_left(),
        )
        grip_res = self._finalize_grip_result(
            grip_arm, goal_g, before_g, was_sq_g, short_g, released_g, start, all_chunks, things
        )
        d.log(
            {
                "kind": "both",
                "arms": ["left", "right"],
                "together": bool(together),
                "steps": d.actions - start,
                "chunks": all_chunks,
            }
        )
        return {move_arm: move_res, grip_arm: grip_res}

    def both(
        self,
        left: dict | None,
        right: dict | None,
        *,
        together: bool = False,
        things: Sequence[Solid] = (),
    ) -> dict:
        """Run dual-arm `both()` with `#9`-compliant synchronized chunking (dual-goto, dual-grip, & mixed)."""
        d = self._driver
        if not self.policy.enabled:
            return d.both(left, right, together=together, things=things)
        specs = {arm: dict(spec) for arm, spec in (("left", left), ("right", right)) if spec is not None}
        if not specs:
            raise MotionError("both() needs a motion for at least one arm")
        if len(specs) == 1:
            arm, spec = next(iter(specs.items()))
            if set(spec) == {"grip"}:
                return {arm: self.gripper(arm, spec["grip"], things=things)}
            return {arm: self.goto(arm, things=things, **spec)}

        # Compliance `#9` + `#130`: any contact=True stays strictly K=1 via upstream `Driver.both`;
        # non-contact gentle=True uses v1 physics steps + K<=2 mid-cruise (tail/descent/settle K=1).
        for spec in specs.values():
            if bool(spec.get("contact", False)):
                return d.both(left, right, together=together, things=things)

        grip_only_arms = [arm for arm, spec in specs.items() if set(spec) == {"grip"}]
        if len(grip_only_arms) == 2:
            return self._both_dual_gripper(specs, together=together, things=things)
        if len(grip_only_arms) == 1:
            g_arm = grip_only_arms[0]
            m_arm = "right" if g_arm == "left" else "left"
            return self._both_mixed_grip_and_goto(
                g_arm, specs[g_arm], m_arm, specs[m_arm], together=together, things=things
            )

        # Dual-arm goto: plan each arm ONCE (eliminating prior double dry_run IK overhead!)
        plans: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
        arm_ctx: dict[str, dict[str, Any]] = {}
        for arm, spec in specs.items():
            chain = d.chains[arm]
            q_now = d.now.arms[arm].joints.copy()
            pose_now = d.grasp_pose(arm)
            cur = d.asked[arm] if d.asked[arm] is not None else display_angles(pose_now[:3, :3])
            xyz_in = spec.get("xyz")
            by_in = spec.get("by")
            point = pose_now[:3, 3].copy() if xyz_in is None else _drv_mod._vec3(xyz_in, "xyz")
            if by_in is not None:
                point = point + _drv_mod._vec3(by_in, "by")
            want = (
                cur[0] if spec.get("pitch") is None else float(spec["pitch"]),
                cur[1] if spec.get("yaw") is None else float(spec["yaw"]),
                cur[2] if spec.get("roll") is None else float(spec["roll"]),
            )
            goal_grip = None if spec.get("grip") is None else parse_opening(spec["grip"])
            if all(abs(wrap_deg(a - b)) <= SAME_DEG for a, b in zip(want, cur)):
                held = d.aim[arm] if d.aim[arm] is not None else pose_now[:3, :3]
                target = homogeneous(held, point)
            else:
                target = homogeneous(rotation_of(*want), point)
            table_z = d.rig.table_z
            if d.rig.table_known and point[2] < table_z + 0.003:
                chk = d.goto(arm, dry_run=True, things=things, **spec)
                raise PairRefused(str(chk))
            opening_after = d.grip_goal[arm] if goal_grip is None else goal_grip
            flip = opening_after >= 0.9 and spec.get("roll") is None and abs(want[0]) >= FLIP_PITCH
            (rank, label, goal, sol), _ = d._solve(arm, target, q_now, flip)
            if rank[0] == 2:
                chk = d.goto(arm, dry_run=True, things=things, **spec)
                raise PairRefused(str(chk))
            final_pose = chain.grasp_pose(sol.q)
            arm_gentle = bool(spec.get("gentle", False))
            arm_spd = ik.SPEEDS["v1"] if arm_gentle else d.speed
            path_mode = str(spec.get("path", "auto"))
            plan, _ = ik.line_path(chain, q_now, sol.q, final_pose, arm_spd) if path_mode in ("auto", "line") else (None, "")
            if plan is None and path_mode in ("auto", "swing"):
                swing, _ = ik.swing_path(chain, q_now, sol.q)
                if swing is not None:
                    off, dip = ik.swing_curve(chain, q_now, sol.q)
                    if path_mode == "auto" and (off > SWING_OFF_M or dip > SWING_DIP_M):
                        chk = d.goto(arm, dry_run=True, things=things, **spec)
                        raise PairRefused(str(chk))
                    plan = swing
            if plan is None:
                chk = d.goto(arm, dry_run=True, things=things, **spec)
                raise PairRefused(str(chk))
            closing = goal_grip is not None and goal_grip <= 0.05 and not d.squeezing(arm)
            actions = ik.actions_for(plan, arm_spd, empty=d.holding(arm) is False and not closing)
            plans[arm] = (actions, q_now)
            arm_ctx[arm] = {
                "chain": chain,
                "q_now": q_now,
                "pose_now": pose_now,
                "point": point,
                "want": want,
                "target": target,
                "goal": goal,
                "label": label,
                "sol": sol,
                "final_pose": final_pose,
                "plan": plan,
                "goal_grip": goal_grip,
                "closing": closing,
            }

        clash = d.arms_meet(plans)
        if clash:
            raise PairRefused(clash)

        if together:
            max_len = max(len(a) for a, _ in plans.values())
            for arm in plans:
                acts, q0 = plans[arm]
                plans[arm] = (stretch(acts, q0, max_len), q0)

        max_steps = max(len(a) for a, _ in plans.values())
        start_actions = d.actions
        z_safe = driver_safe_z(d, self.policy.low_altitude_clearance_m)
        stalls: dict[str, Stall] = {}
        carrying_map: dict[str, bool] = {}
        descent_masks: dict[str, list[bool]] = {}
        low_alt_masks: dict[str, list[bool]] = {}
        for arm in ("left", "right"):
            ctx = arm_ctx[arm]
            acts = plans[arm][0]
            if ctx["goal_grip"] is not None:
                d.grip_goal[arm] = ctx["goal_grip"]
                if ctx["goal_grip"] > 0.05:
                    d.grasped[arm] = False
            d.asked[arm] = display_angles(ctx["goal"][:3, :3]) if ctx["label"] else ctx["want"]
            d.aim[arm] = ctx["goal"][:3, :3].copy()
            d.grip_low[arm] = float(d.now.arms[arm].gripper)
            carrying_map[arm] = d.carrying(arm)
            stalls[arm] = Stall(ctx["chain"], d.command[arm], ctx["q_now"])
            dm = compute_descent_mask(
                ctx["chain"],
                acts,
                start_z=float(ctx["pose_now"][2, 3]),
                final_z=float(ctx["final_pose"][2, 3]),
                descent_margin_m=self.policy.descent_k1_margin_m,
                z_safe=z_safe,
            )
            lm = compute_low_altitude_mask(ctx["chain"], acts, z_safe=z_safe)
            descent_masks[arm] = dm + [False] * (max_steps - len(dm))
            low_alt_masks[arm] = lm + [False] * (max_steps - len(lm))

        combined_steps: list[dict[str, np.ndarray]] = []
        combined_descent: list[bool] = []
        combined_low_alt: list[bool] = []
        for i in range(max_steps):
            step_j: dict[str, np.ndarray] = {}
            for arm in ("left", "right"):
                acts = plans[arm][0]
                if i < len(acts):
                    step_j[arm] = acts[i]
            combined_steps.append(step_j)
            combined_descent.append(bool(descent_masks["left"][i] or descent_masks["right"][i]))
            combined_low_alt.append(bool(low_alt_masks["left"][i] or low_alt_masks["right"][i]))

        stop_by_arm: dict[str, str] = {"left": "", "right": ""}

        def _check_both(sent_so_far: int, last_j: dict[str, np.ndarray] | None, snap: Snapshot) -> str:
            for arm in ("left", "right"):
                q_end = last_j[arm] if (last_j and arm in last_j) else d.command[arm]
                if carrying_map[arm] and snap.arms[arm].gripper <= DROP_READING and sent_so_far < max_steps:
                    stop_by_arm[arm] = "slip"
                    return f"slip:{arm}"
                if stalls[arm].step(q_end, snap.arms[arm].joints) and sent_so_far < max_steps:
                    stop_by_arm[arm] = "stall"
                    return f"stall:{arm}"
            return ""

        any_gentle = any(bool(sp.get("gentle", False)) for sp in specs.values())
        any_closing = any(bool(arm_ctx[a]["closing"]) for a in ("left", "right"))
        pure_empty_both = bool(
            (not carrying_map["left"])
            and (not carrying_map["right"])
            and (not any_gentle)
            and (not any_closing)
            and (not any(combined_descent))
            and (not any(combined_low_alt))
        )
        exec_res = self.execute_chunked_steps(
            combined_steps,
            carrying=bool(carrying_map["left"] or carrying_map["right"]),
            contact=False,
            gentle=any_gentle,
            is_settle=False,
            descent_mask=combined_descent,
            low_altitude_mask=combined_low_alt,
            preserve_tail_k1=True,
            empty_cruise_fast_settle=pure_empty_both,
            on_chunk_done=_check_both,
        )

        finals: dict[str, np.ndarray] = {}
        grip_arms: list[str] = []
        for arm in ("left", "right"):
            acts = plans[arm][0]
            if exec_res.stop:
                finals[arm] = d.now.arms[arm].joints.copy()
                d.command[arm] = finals[arm].copy()
            else:
                finals[arm] = acts[-1] if acts else arm_ctx[arm]["sol"].q
            gg = arm_ctx[arm]["goal_grip"]
            if gg is not None and (
                abs(float(d.now.arms[arm].gripper) - float(gg)) >= 0.01
                or abs(float(d.grip_low[arm]) - float(gg)) >= 0.01
            ):
                grip_arms.append(arm)
        if not exec_res.preempted:
            d._settle(finals, grip_arms=grip_arms, still=True)

        results: dict[str, Move] = {}
        for arm in ("left", "right"):
            ctx = arm_ctx[arm]
            acts = plans[arm][0]
            if ctx["closing"]:
                d.grasped[arm] = d.holding(arm) is True and d.grip_low[arm] > d.rig.gripper.closed
                if d.grasped[arm]:
                    d._caught(arm, things)
            dropped = d._dropped(arm)
            reading = d.now.arms[arm]
            pose = slide(reading.flange, d.rig.grasp_reach)
            err_m = float(np.linalg.norm(pose[:3, 3] - ctx["target"][:3, 3]))
            err_deg = math.degrees(
                min(
                    angle_between(pose[:3, :3], ctx["target"][:3, :3]),
                    angle_between(pose[:3, :3], finger_flip(ctx["target"][:3, :3])),
                )
            )
            short = ctx["chain"].grasp_pose(finals[arm])[:3, 3] - pose[:3, 3]
            lag = float(np.linalg.norm(short))
            blocked = lag > BLOCK_LAG_M
            d.blocked[arm] = blocked
            notes: list[str] = []
            if exec_res.preempted:
                notes.append(f"[sys0_chunk_preempt] preempted mid-both after {exec_res.sent} of {max_steps} actions")
            if dropped:
                notes.append(dropped)
            halt = ""
            if stop_by_arm[arm] == "slip" or dropped:
                halt = "Dropped"
            elif blocked and (stop_by_arm[arm] == "stall" or round(1000 * lag) > round(1000 * RAISE_LAG_M)):
                halt = "Blocked"
            results[arm] = Move(
                arm=arm,
                reached=err_m <= REACH_M and err_deg <= REACH_DEG,
                moved=True,
                target=tuple(round(float(v), 4) for v in ctx["point"]),
                target_angles=ctx["want"],
                at=tuple(round(float(v), 4) for v in pose[:3, 3]),
                angles=display_angles(pose[:3, :3]),
                err_mm=1000 * err_m,
                err_deg=err_deg,
                steps=d.actions - start_actions,
                path=ctx["plan"].kind,
                blocked=blocked,
                dropped=bool(dropped),
                lag_mm=1000 * lag,
                skipped=max(0, len(acts) - exec_res.sent),
                halt=halt,
                notes=notes,
                steps_left=d.steps_left(),
            )
        d.log(
            {
                "kind": "both",
                "arms": ["left", "right"],
                "together": bool(together),
                "steps": d.actions - start_actions,
                "chunks": exec_res.chunk_sizes,
            }
        )
        return results


def install_chunked_driver(
    host: Any,
    bridge: ChunkedBridge,
    *,
    policy: ChunkPolicyConfig | None = None,
    preempt_event: threading.Event | None = None,
) -> ChunkedDriver:
    """Wrap `host.driver` in-place with `ChunkedDriver` without touching upstream `hexashell/`."""
    existing = getattr(host, "driver", None)
    if isinstance(existing, ChunkedDriver):
        return existing
    if existing is None:
        raise RuntimeError("Cannot install ChunkedDriver: host.driver is None")
    cdrv = ChunkedDriver(
        existing,
        host,
        bridge,
        policy=policy or bridge.policy,
        preempt_event=preempt_event,
    )
    host.driver = cdrv
    return cdrv


class ChunkedRoboDojoSession(RoboDojoSession):
    """Zero-upstream-edit `RoboDojoSession` subclass installing `ChunkedDriver` post-`open()`."""

    def __init__(
        self,
        bridge: Bridge,
        info: dict[str, Any],
        *,
        chunk_policy: ChunkPolicyConfig | None = None,
        on_host_ready: Callable[[Any, Bridge], None] | None = None,
    ) -> None:
        super().__init__(bridge, info)
        self._chunk_policy = chunk_policy
        self._on_host_ready = on_host_ready
        self.chunked_driver: ChunkedDriver | None = None

    def open(self, settings: Any, rec: Any, attach: Any) -> None:
        super().open(settings, rec, attach)
        if self.host is not None and isinstance(self.bridge, ChunkedBridge):
            pol = self._chunk_policy or self.bridge.policy
            if pol.enabled:
                self.chunked_driver = install_chunked_driver(self.host, self.bridge, policy=pol)
        if self._on_host_ready is not None and self.host is not None:
            self._on_host_ready(self.host, self.bridge)
