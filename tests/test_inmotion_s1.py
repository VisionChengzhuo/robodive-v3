"""CAG module (`robodive_v3/runner.py`) offline unit tests:
1. Default-OFF backward parity when CAG env flags are unset.
2. Pre-Arrival In-Motion S1 triggers across step-hook, single-shot short goto, and macro-chunk pre-final chunk,
   respecting `_is_final_early_s2_motion_in_cell`, `<= 0.055m` / `lead_s`, `will_change_grip`, retry-on-False,
   and single-launch dedup per `(hard_epoch, turn_seq, motion_seq)`.
3. Full lifecycle cancellation parity (`in_cell_op`, `non_plain_look`, `grid=True`, exceptions, `subsequent_goto`,
   `subsequent_op:gripper`, `unexpected_holding_drop`, concurrent cancel generation race) and preservation across
   plain 7-key `hexashell` `look('all', tile=True)`.
4. Mid-Motion Visual Watchdog throttling (`>= 0.45s`, long moves `planned >= 1.5s, elapsed >= 0.5s, eta >= 0.6s`),
   zero false-preempt when `poll` stays False (`conf < 0.85` / `streak == 1`), and clean O(1) preemption +
   `_lock_driver_pose` + tail-skip when `poll` returns `(True, reason, conf >= 0.85)` even with `CAG_MID_PREEMPT=0`!
"""
from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from robodive_v3.cag_engine import CAGConfig, CAGEngine
from robodive_v3.runner import PreemptibleSessionProxy


def _make_conv() -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "pick up the cube"},
    ]


def _make_tools() -> List[Dict[str, Any]]:
    return [{"type": "function", "function": {"name": "python", "parameters": {"type": "object"}}}]


class _MockDriver:
    """Minimal RoboDojo driver stub supporting `transmit()` hooking & `_lock_driver_pose()`."""

    def __init__(self, tcp_steps: List[Tuple[float, float, float]], step_sleep_s: float = 0.0) -> None:
        self.pair = None
        self.tcp_steps = list(tcp_steps)
        self.step_sleep_s = float(step_sleep_s)
        self.idx = 0
        self.locked = False
        self.rig = SimpleNamespace(arms={"right": None})
        self.now = SimpleNamespace(arms={"right": SimpleNamespace(joints=np.array([1.0, 2.0, 3.0]))})
        self.command: Dict[str, Any] = {}

    def transmit(self, joints: Any = None) -> Any:
        if self.step_sleep_s > 0.0:
            time.sleep(self.step_sleep_s)
        if self.idx < len(self.tcp_steps) - 1:
            self.idx += 1
        return SimpleNamespace(ok=True)


class _MockRoboDojoSession:
    """Minimal RoboDojo-like session whose `goto` steps through `host.driver.transmit()`."""

    over = False

    def __init__(self, tcp_steps: List[Tuple[float, float, float]], *, step_sleep_s: float = 0.0, holding: bool = False) -> None:
        self.driver = _MockDriver(tcp_steps, step_sleep_s=step_sleep_s)
        self.host = SimpleNamespace(driver=self.driver)
        self.holding = holding
        self.dispatched: List[Tuple[str, tuple, dict]] = []

    @property
    def current_tcp(self) -> Tuple[float, float, float]:
        return self.driver.tcp_steps[min(self.driver.idx, len(self.driver.tcp_steps) - 1)]

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        self.dispatched.append((name, args, kwargs))
        if name == "state":
            return SimpleNamespace(at=self.current_tcp, holding=self.holding)
        if name == "image":
            return np.zeros((16, 16, 3), dtype=np.uint8)
        if name == "look":
            return "[picture attached: head]"
        if name == "goto":
            while self.driver.idx < len(self.driver.tcp_steps) - 1:
                self.driver.transmit()
            return SimpleNamespace(
                ok=True,
                reached=True,
                blocked=False,
                dropped=False,
                at=self.current_tcp,
                steps=len(self.driver.tcp_steps) - 1,
                holding=self.holding,
            )
        return SimpleNamespace(ok=True, steps=1, holding=self.holding)


class _Wave8FakeCag:
    """Controllable CAGEngine stub implementing exact module public contract ."""

    def __init__(
        self,
        *,
        pre_s1_enabled: bool = False,
        pre_s1_lead_s: float = 0.6,
        visual_preempt_enabled: bool = False,
        mid_preempt_enabled: bool = False,
        active_code: str = "robot.goto('right', (0.15, 0.20, 0.30))",
        eta_fn: Optional[Any] = None,
    ) -> None:
        self.enabled = True
        self.config = SimpleNamespace(
            unified_inmotion_bridge=True,
            mid_preempt_enabled=mid_preempt_enabled,
        )
        self.inmotion_pre_s1_enabled = pre_s1_enabled
        self.inmotion_pre_s1_lead_s = pre_s1_lead_s
        self.inmotion_visual_preempt_enabled = visual_preempt_enabled
        self._current_turn_seq = 1
        self._motion_seq = 0
        self._hard_epoch = 1
        self._snap = SimpleNamespace(
            hard_epoch=1,
            obs_epoch=1,
            turn_seq=1,
            motion_seq=0,
            active_code=active_code,
            active_summary="goto target",
            task_description="pick cube",
            primary_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
            wrist_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
            left_wrist_rgb=None,
            tcp_xyz=(0.10, 0.20, 0.30),
            arms_tcp=None,
            holding=False,
            arms_holding=None,
            obs_ts=time.monotonic(),
        )
        self.scheduler = SimpleNamespace(
            latest_snapshot=lambda: self._snap,
            update_live_obs=self._update_live_obs,
            record_motion_outcome=self._record_motion_outcome,
        )
        self._eta_fn = eta_fn
        self.pre_s1_launches: List[Dict[str, Any]] = []
        self.pre_s1_launch_returns: List[bool] = []
        self.pre_s1_cancels: List[str] = []
        self.visual_submits: List[Dict[str, Any]] = []
        self.visual_polls: List[int] = []
        self.mid_preempt_records: List[Tuple[str, int]] = []
        self.tail_skips: int = 0
        self.armed_visual_preempt: Optional[Tuple[int, str, float]] = None
        self.cancel_raises: bool = False
        self.on_launch_hook: Optional[Any] = None

    def _update_live_obs(self, **kw: Any) -> Any:
        for k in ("primary_rgb", "wrist_rgb", "left_wrist_rgb", "tcp_xyz", "arms_tcp", "holding", "arms_holding", "motion_seq"):
            if k in kw and kw[k] is not None:
                setattr(self._snap, k, kw[k])
        self._snap.obs_epoch += 1
        self._snap.obs_ts = time.monotonic()
        return self._snap

    def _record_motion_outcome(self, **kw: Any) -> None:
        self.last_outcome = dict(kw)

    def next_motion_seq(self) -> Tuple[int, int, int, str]:
        self._motion_seq += 1
        self._snap.motion_seq = self._motion_seq
        return self._motion_seq, 1, self._current_turn_seq, "live_s2_bok"

    def estimate_motion_eta_rem_s(self, rem_d: float, elapsed_s: float = 0.0, moved_m: float = 0.0) -> float:
        if callable(self._eta_fn):
            return float(self._eta_fn(rem_d, elapsed_s, moved_m))
        return round(max(0.0, rem_d / 0.15), 3)

    def launch_pre_arrival_s1(self, **kw: Any) -> bool:
        self.pre_s1_launches.append(dict(kw))
        if callable(self.on_launch_hook):
            self.on_launch_hook()
        if self.pre_s1_launch_returns:
            return bool(self.pre_s1_launch_returns.pop(0))
        return True

    def cancel_pre_arrival_s1(self, reason: str = "") -> bool:
        self.pre_s1_cancels.append(str(reason))
        if self.cancel_raises:
            raise RuntimeError("pre_s1_cancel_boom")
        return True

    def submit_inmotion_visual_check(self, rgb_b64: Any, **kw: Any) -> bool:
        self.visual_submits.append({"rgb_b64": rgb_b64, **kw})
        return True

    def poll_inmotion_visual_preempt(self, motion_seq: int, *, consume: bool = True) -> Tuple[bool, str, float]:
        self.visual_polls.append(int(motion_seq))
        if self.armed_visual_preempt is not None:
            m_armed, reason, conf = self.armed_visual_preempt
            if m_armed == int(motion_seq):
                if consume:
                    self.armed_visual_preempt = None
                return (True, reason, conf)
        return (False, "", 0.0)

    def record_mid_preempt(self, *, reason: str = "", turn_seq: int = 0) -> None:
        self.mid_preempt_records.append((reason, turn_seq))

    def record_mid_preempt_tail_skip(self) -> None:
        self.tail_skips += 1

    def on_non_motion_op(self, op: str) -> None:
        self._hard_epoch += 1
        self._snap.hard_epoch = self._hard_epoch

    def on_motion_exception(self, status: str) -> None:
        self._hard_epoch += 1
        self._snap.hard_epoch = self._hard_epoch

    def on_partial_move(self) -> None:
        pass


def test_w8b_default_off_backward_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """When CAG env flags are unset (default 0), ZERO pre-arrival S1 or visual watchdog calls fire."""
    monkeypatch.delenv("RTC_CAG_INMOTION_PRE_S1", raising=False)
    monkeypatch.delenv("RTC_CAG_INMOTION_VISUAL_PREEMPT", raising=False)
    cag = _Wave8FakeCag(pre_s1_enabled=False, visual_preempt_enabled=False)
    sess = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.12, 0.20, 0.30), (0.14, 0.20, 0.30)], step_sleep_s=0.02)
    proxy = PreemptibleSessionProxy(
        sess,
        streamer_getter=lambda: None,
        cag_getter=lambda: cag,
        inflight_sample_period_s=0.05,
        chunk_m=0.0,
        max_chunks=1,
    )
    proxy.dispatch("goto", ("right", [0.14, 0.20, 0.30]), {})
    assert cag.pre_s1_launches == []
    assert cag.visual_submits == []
    assert cag.visual_polls == []


def test_w8b_pre_arrival_s1_triggers_step_single_and_macro_chunk() -> None:
    """Pre-Arrival In-Motion S1 triggers cleanly across:
    (1) single-shot short `goto <= 0.055m`,
    (2) step-hook near-end arrival with retry-on-False and single-launch dedup,
    (3) macro-chunk pre-final-chunk (`<= 0.055m`),
    and strictly respects AST gate (`if g.holding:` terminal lift allowed; non-final / perception / holding-flip skipped)."""
    # 1. Single-shot short move (0.04m <= 0.055m, eta = 0.267s <= 0.6s)
    cag = _Wave8FakeCag(pre_s1_enabled=True, pre_s1_lead_s=0.6, active_code="robot.goto('right', (0.14, 0.20, 0.30))")
    sess = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.14, 0.20, 0.30)])
    proxy = PreemptibleSessionProxy(
        sess, streamer_getter=lambda: None, cag_getter=lambda: cag, inflight_sample_period_s=0.05, chunk_m=0.0, max_chunks=1
    )
    proxy.dispatch("goto", ("right", [0.14, 0.20, 0.30]), {})
    assert len(cag.pre_s1_launches) == 1
    call0 = cag.pre_s1_launches[0]
    assert call0["expected_target_xyz"] == (0.14, 0.20, 0.30)
    assert call0["motion_seq"] == 1
    assert call0["turn_seq"] == 1
    assert 0.0 <= call0["eta_rem_s"] <= 0.6

    # 2. Step-hook long move (0.20m -> approaches within 0.055m), first call returns False (empty pool),
    #    second call returns True -> latches dedup so step 3 does NOT relaunch!
    cag2 = _Wave8FakeCag(
        pre_s1_enabled=True,
        pre_s1_lead_s=0.6,
        active_code="g=robot.gripper('right','close')\nif g.holding:\n    robot.goto('right', (0.30, 0.20, 0.30))\n",
        eta_fn=lambda rem_d, el, mv: rem_d / 0.12,
    )
    cag2.pre_s1_launch_returns = [False, True, True]
    steps = [
        (0.10, 0.20, 0.30),
        (0.20, 0.20, 0.30),  # rem=0.10 > 0.055 -> skip
        (0.26, 0.20, 0.30),  # rem=0.04 <= 0.055, eta=0.33s -> launch #1 returns False (rollback tkey!)
        (0.28, 0.20, 0.30),  # rem=0.02 <= 0.055, eta=0.17s -> launch #2 returns True (latched!)
        (0.295, 0.20, 0.30), # rem=0.005 -> dedup blocks relaunch!
        (0.30, 0.20, 0.30),
    ]
    sess2 = _MockRoboDojoSession(steps, step_sleep_s=0.06)
    proxy2 = PreemptibleSessionProxy(
        sess2, streamer_getter=lambda: None, cag_getter=lambda: cag2, inflight_sample_period_s=0.05, chunk_m=0.0, max_chunks=1
    )
    proxy2._cell_turn_seq = 1
    proxy2._cell_motion_idx = 1  # gripper was idx 0, this terminal goto inside `if g.holding:` is idx 1!
    proxy2.dispatch("goto", ("right", [0.30, 0.20, 0.30]), {})
    assert len(cag2.pre_s1_launches) == 2
    assert cag2.pre_s1_launches[-1]["expected_target_xyz"] == (0.30, 0.20, 0.30)

    # 3. Holding-changing goto (`grip='close'` while `holding=False`) MUST NOT launch!
    cag3 = _Wave8FakeCag(pre_s1_enabled=True, active_code="robot.goto('right', (0.14, 0.20, 0.30), grip='close')")
    sess3 = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.14, 0.20, 0.30)], holding=False)
    proxy3 = PreemptibleSessionProxy(
        sess3, streamer_getter=lambda: None, cag_getter=lambda: cag3, chunk_m=0.0, max_chunks=1
    )
    proxy3.dispatch("goto", ("right", [0.14, 0.20, 0.30]), {"grip": "close"})
    assert cag3.pre_s1_launches == []

    # 4. Macro-chunk pre-final-chunk trigger (no driver.transmit, 0.09m split into 2x 0.045m <= 0.055m)
    class _ChunkSess:
        over = False

        def __init__(self) -> None:
            self.tcp = (0.10, 0.20, 0.30)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=self.tcp, holding=False)
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            if name == "goto":
                self.tcp = tuple(float(v) for v in args[0])
                return SimpleNamespace(ok=True, reached=True, blocked=False, dropped=False, at=self.tcp, steps=5, holding=False)
            return {"ok": True}

    cag4 = _Wave8FakeCag(pre_s1_enabled=True, pre_s1_lead_s=0.6, active_code="robot.goto((0.19, 0.20, 0.30))")
    proxy4 = PreemptibleSessionProxy(
        _ChunkSess(), streamer_getter=lambda: None, cag_getter=lambda: cag4, chunk_m=0.05, max_chunks=2
    )
    proxy4.dispatch("goto", ([0.19, 0.20, 0.30],), {})
    assert len(cag4.pre_s1_launches) == 1
    assert cag4.pre_s1_launches[0]["expected_target_xyz"] == (0.19, 0.20, 0.30)


def test_w8b_pre_arrival_s1_lifecycle_cancels_and_concurrency(caplog: pytest.LogCaptureFixture) -> None:
    """Pre-Arrival In-Motion S1 mirrors certified CAG lifecycle cancellations:
    - Preserved across plain 7-key `hexashell` `look('all', tile=True)` (0 cancels!).
    - Cancelled on `grid=True` (`in_cell_op:look`), `tile=1` (`non_plain_look`), `find` (`in_cell_op:find`),
      `subsequent_op:gripper`, `subsequent_goto`, and concurrent cancel generation race!
    - Logs warning when `cancel_pre_arrival_s1` raises."""
    cag = _Wave8FakeCag(pre_s1_enabled=True, active_code="robot.goto('right', (0.14, 0.20, 0.30))\nrobot.look('all', tile=True)")
    sess = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.14, 0.20, 0.30)])
    proxy = PreemptibleSessionProxy(sess, streamer_getter=lambda: None, cag_getter=lambda: cag, chunk_m=0.0, max_chunks=1)

    proxy.dispatch("goto", ("right", [0.14, 0.20, 0.30]), {})
    assert len(cag.pre_s1_launches) == 1
    assert cag.pre_s1_cancels == []

    # Plain 7-key hexashell look('all', tile=True) -> 0 cancels!
    hex_plain = dict(grid=False, marks=None, masks=None, crop=None, zoom=None, tile=True, note=None)
    proxy.dispatch("look", ("all",), hex_plain)
    assert cag.pre_s1_cancels == []

    # Non-bool tile=1 -> non_plain_look cancel
    proxy.dispatch("look", ("all",), dict(hex_plain, tile=1))
    assert cag.pre_s1_cancels == ["non_plain_look"]

    # grid=True -> in_cell_op:look cancel
    cag.pre_s1_cancels.clear()
    proxy._cell_turn_seq = 1
    proxy._cell_motion_idx = 1
    proxy.dispatch("look", ("head",), dict(hex_plain, grid=True))
    assert cag.pre_s1_cancels == ["in_cell_op:look"]

    # Perception op (`find`), `gripper`, `subsequent_goto` -> all cancel
    cag.pre_s1_cancels.clear()
    proxy.dispatch("find", ("cup",), {})
    assert "in_cell_op:find" in cag.pre_s1_cancels

    cag.pre_s1_cancels.clear()
    proxy.dispatch("gripper", ("close",), {})
    assert "subsequent_op:gripper" in cag.pre_s1_cancels

    # Concurrent cancel race during launch_pre_arrival_s1 -> triggers `concurrent_cancel_race`!
    cag.pre_s1_cancels.clear()
    entered = threading.Event()
    release = threading.Event()

    def _slow_launch_hook() -> None:
        entered.set()
        release.wait(timeout=2.0)

    cag.on_launch_hook = _slow_launch_hook
    cag._snap.active_code = "robot.goto((0.14, 0.20, 0.30))"
    cag._snap.motion_seq = 99
    proxy._cag_active_motion_seq = 99
    out: List[bool] = []
    t = threading.Thread(
        target=lambda: out.append(
            proxy._maybe_launch_pre_arrival_s1(
                cag,
                expected_target_xyz=(0.14, 0.20, 0.30),
                eta_rem_s=0.25,
                obs_now=time.monotonic(),
                arm="right",
                call_idx=0,
            )
        )
    )
    t.start()
    assert entered.wait(timeout=2.0)
    tc_mid = threading.Thread(target=lambda: proxy._cancel_pre_arrival_s1(cag, reason="mid_launch_interrupt"))
    tc_mid.start()
    time.sleep(0.03)  # Serialized under `_pre_s1_launch_lock`: waits for O(1) launch to return, then cancels it!
    release.set()
    t.join(timeout=2.0)
    tc_mid.join(timeout=2.0)
    assert out == [True]
    assert "mid_launch_interrupt" in cag.pre_s1_cancels
    assert proxy._pre_s1_triggered_key == (-1, -1, -1)

    # Cancel exception logs warning (no silent swallow)
    cag.cancel_raises = True
    with caplog.at_level(logging.WARNING):
        proxy._cancel_pre_arrival_s1(cag, reason="test_warn")
    assert any("cancel_pre_arrival_s1(test_warn) failed" in r.message for r in caplog.records)


def test_w8b_visual_watchdog_throttle_anti_false_preempt_and_clean_stop() -> None:
    """Mid-Motion Visual Watchdog (module A2):
    - Skips short moves (`planned_dur < 1.5s`, `elapsed < 0.5s`, `eta_rem < 0.6s`).
    - Submits throttled visual checks on long moves (`>= 0.45s`, `proprio_confirm=False` when `CAG_MID_PREEMPT=0`).
    - Does NOT preempt when `poll` returns `(False, "", 0.0)` (e.g. `conf < 0.85` or `streak == 1`).
    - Cleanly locks driver pose, cancels Early-S2 & Pre-Arrival S1, returns clean early-stop Move, records
      `visual_anomaly:<reason>`, and skips subsequent tail `goto` in the same cell EVEN WHEN `CAG_MID_PREEMPT=0`!"""
    # Part A: Short move (`eta = 0.4s`, `planned < 1.5s`) -> ZERO visual submissions, finishes normally!
    cag_short = _Wave8FakeCag(
        visual_preempt_enabled=True,
        mid_preempt_enabled=False,
        eta_fn=lambda rem_d, el, mv: 0.4,
    )
    sess_short = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.12, 0.20, 0.30), (0.14, 0.20, 0.30)], step_sleep_s=0.05)
    proxy_short = PreemptibleSessionProxy(
        sess_short, streamer_getter=lambda: None, cag_getter=lambda: cag_short, inflight_sample_period_s=0.05, chunk_m=0.0, max_chunks=1
    )
    res_short = proxy_short.dispatch("goto", ("right", [0.14, 0.20, 0.30]), {})
    assert getattr(res_short, "reached", False) is True
    assert cag_short.visual_submits == []
    assert len(cag_short.visual_polls) >= 2  # O(1) poll ran every step

    # Part B: Long move (`elapsed >= 0.5s, eta = 1.4s >= 0.6s, planned >= 1.9s >= 1.5s`), poll stays False -> completes cleanly!
    cag_ok = _Wave8FakeCag(
        visual_preempt_enabled=True,
        mid_preempt_enabled=False,
        eta_fn=lambda rem_d, el, mv: 1.4,
    )
    steps_long = [(0.10 + 0.02 * i, 0.20, 0.30) for i in range(12)]  # 11 steps * 0.08s = 0.88s
    sess_ok = _MockRoboDojoSession(steps_long, step_sleep_s=0.08)
    proxy_ok = PreemptibleSessionProxy(
        sess_ok, streamer_getter=lambda: None, cag_getter=lambda: cag_ok, inflight_sample_period_s=0.05, chunk_m=0.0, max_chunks=1
    )
    proxy_ok._inmotion_visual_period_s = 0.20
    res_ok = proxy_ok.dispatch("goto", ("right", [0.32, 0.20, 0.30]), {})
    assert getattr(res_ok, "reached", False) is True
    assert len(cag_ok.visual_submits) >= 1
    assert all(sub["proprio_confirm"] is False for sub in cag_ok.visual_submits)
    assert all(sub["motion_seq"] == 1 for sub in cag_ok.visual_submits)
    assert cag_ok.mid_preempt_records == []

    # Part C: Long move where 2nd visual check arms `(True, "object_slipped", 0.91)` -> clean stop + tail skip (CAG_MID_PREEMPT=0)!
    early_cancels: List[str] = []

    class _GwStub:
        _early_live_s2_enabled = True

        def cancel_early_live_s2(self, reason: str = "") -> bool:
            early_cancels.append(reason)
            return True

    cag_pre = _Wave8FakeCag(
        pre_s1_enabled=True,
        visual_preempt_enabled=True,
        mid_preempt_enabled=False,  # Explicitly OFF! Visual Watchdog must still abort cleanly & skip tail!
        eta_fn=lambda rem_d, el, mv: 1.4,
    )
    orig_submit = cag_pre.submit_inmotion_visual_check

    def _arm_on_second_submit(rgb_b64: Any, **kw: Any) -> bool:
        ok = orig_submit(rgb_b64, **kw)
        if len(cag_pre.visual_submits) >= 2:
            cag_pre.armed_visual_preempt = (int(kw["motion_seq"]), "object_slipped", 0.91)
        return ok

    cag_pre.submit_inmotion_visual_check = _arm_on_second_submit  # type: ignore[method-assign]
    steps_pre = [(0.10 + 0.015 * i, 0.20, 0.30) for i in range(18)]  # 17 steps * 0.08s = 1.36s
    sess_pre = _MockRoboDojoSession(steps_pre, step_sleep_s=0.08)
    proxy_pre = PreemptibleSessionProxy(
        sess_pre,
        streamer_getter=lambda: None,
        cag_getter=lambda: cag_pre,
        gateway_getter=lambda: _GwStub(),
        inflight_sample_period_s=0.05,
        chunk_m=0.0,
        max_chunks=1,
    )
    proxy_pre._inmotion_visual_period_s = 0.18
    res_pre = proxy_pre.dispatch("goto", ("right", [0.40, 0.20, 0.30]), {})
    assert getattr(res_pre, "reached", True) is False
    assert sess_pre.driver.idx < len(steps_pre) - 1, "Arm should have stopped BEFORE completing all steps!"
    assert "right" in sess_pre.driver.command, "Driver pose must be locked on visual preempt!"
    assert any(r == "visual_anomaly:object_slipped" for r in early_cancels)
    assert any(r == "visual_anomaly:object_slipped" for r in cag_pre.pre_s1_cancels)
    assert cag_pre.mid_preempt_records == [("visual_anomaly:object_slipped", 1)]
    assert cag_pre.last_outcome["exec_status"] == "mid_preempt"

    # Subsequent tail goto in the SAME committed turn_seq=1 MUST be skipped cleanly (even with CAG_MID_PREEMPT=0)!
    n_dispatched_before = len(sess_pre.dispatched)
    res_tail = proxy_pre.dispatch("goto", ("right", [0.45, 0.20, 0.30]), {})
    assert getattr(res_tail, "reached", True) is False
    assert not any(op == "goto" for op, _, _ in sess_pre.dispatched[n_dispatched_before:]), "Tail goto should NOT dispatch physical goto!"
    assert cag_pre.tail_skips == 1


def test_w8b_r2_p0_1_p0_2_p1_1_races_and_authoritative_mseq() -> None:
    """CAG module R2 regressions :
    - [guard] Concurrent cancel occurring DURING `latest_snapshot()` (before reservation) aborts launch cleanly!
    - [guard] Authoritative `_cag_active_motion_seq` rejects lagged `snap.motion_seq != active_mseq` in BOTH A1 & A2!
    - [guard] Serialized launch/cleanup (`_pre_s1_launch_lock`) guarantees a stale cancelled launch CANNOT destroy a newer launch!"""
    # [guard]: Cancel during latest_snapshot() -> must NOT call launch_pre_arrival_s1 at all!
    cag_p01 = _Wave8FakeCag(pre_s1_enabled=True, active_code="robot.goto('right', (0.14, 0.20, 0.30))")
    sess_p01 = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.14, 0.20, 0.30)])
    proxy_p01 = PreemptibleSessionProxy(sess_p01, streamer_getter=lambda: None, cag_getter=lambda: cag_p01, chunk_m=0.0, max_chunks=1)
    proxy_p01._cag_active_motion_seq = 7
    cag_p01._snap.motion_seq = 7
    orig_latest = cag_p01.scheduler.latest_snapshot

    def _snap_with_concurrent_cancel() -> Any:
        s = orig_latest()
        proxy_p01._cancel_pre_arrival_s1(cag_p01, reason="pre_reserve_cancel")
        return s

    cag_p01.scheduler.latest_snapshot = _snap_with_concurrent_cancel
    launched_p01 = proxy_p01._maybe_launch_pre_arrival_s1(
        cag_p01, expected_target_xyz=(0.14, 0.20, 0.30), eta_rem_s=0.2, obs_now=time.monotonic(), arm="right", call_idx=0
    )
    assert launched_p01 is False
    assert cag_p01.pre_s1_launches == [], "Pre-reservation cancel must prevent launch_pre_arrival_s1!"

    # [guard]: Lagged snapshot (`snap.motion_seq = 4` while `_cag_active_motion_seq = 5`) rejected in BOTH A1 & A2!
    cag_p02 = _Wave8FakeCag(
        pre_s1_enabled=True,
        visual_preempt_enabled=True,
        active_code="robot.goto('right', (0.14, 0.20, 0.30))",
        eta_fn=lambda rem_d, el, mv: 1.4,
    )
    sess_p02 = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.14, 0.20, 0.30)])
    proxy_p02 = PreemptibleSessionProxy(sess_p02, streamer_getter=lambda: None, cag_getter=lambda: cag_p02, chunk_m=0.0, max_chunks=1)
    proxy_p02._cag_active_motion_seq = 5
    cag_p02._snap.motion_seq = 4  # Lagged M-1 snapshot!
    assert (
        proxy_p02._maybe_launch_pre_arrival_s1(
            cag_p02, expected_target_xyz=(0.14, 0.20, 0.30), eta_rem_s=0.2, obs_now=time.monotonic(), arm="right", call_idx=0
        )
        is False
    )
    assert cag_p02.pre_s1_launches == []

    # A2 lagged snapshot during step hook must NOT submit visual check!
    steps_lag = [(0.10 + 0.015 * i, 0.20, 0.30) for i in range(10)]
    sess_lag = _MockRoboDojoSession(steps_lag, step_sleep_s=0.07)
    proxy_lag = PreemptibleSessionProxy(
        sess_lag, streamer_getter=lambda: None, cag_getter=lambda: cag_p02, inflight_sample_period_s=0.05, chunk_m=0.0, max_chunks=1
    )
    lag_reads = [0]

    def _lagged_latest_snap() -> Any:
        lag_reads[0] += 1
        d = dict(vars(cag_p02._snap))
        d["motion_seq"] = max(0, int(cag_p02._motion_seq) - 1)  # Always lagged M-1!
        return SimpleNamespace(**d)

    cag_p02.scheduler.latest_snapshot = _lagged_latest_snap
    proxy_lag.dispatch("goto", ("right", [0.30, 0.20, 0.30]), {})
    assert lag_reads[0] >= 1, "Expected A2 path to inspect latest_snapshot"
    assert cag_p02.visual_submits == [], "Lagged snap.motion_seq != active_mseq must NEVER submit A2 visual check!"

    # [guard]: Full serialization of `_cancel_pre_arrival_s1` and `_maybe_launch_pre_arrival_s1`:
    # (a) Cancel A inside `cancel_fn` MUST complete BEFORE newer Launch B can execute (Cancel A can NEVER cancel Launch B!)
    cag_p11 = _Wave8FakeCag(pre_s1_enabled=True, active_code="robot.goto('right', (0.14, 0.20, 0.30))")
    sess_p11 = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.14, 0.20, 0.30)])
    proxy_p11 = PreemptibleSessionProxy(sess_p11, streamer_getter=lambda: None, cag_getter=lambda: cag_p11, chunk_m=0.0, max_chunks=1)
    proxy_p11._cag_active_motion_seq = 11
    cag_p11._snap.motion_seq = 11
    cancel_entered = threading.Event()
    cancel_release = threading.Event()
    order_a: List[str] = []

    orig_cancel = cag_p11.cancel_pre_arrival_s1

    def _blocking_cancel(reason: str = "") -> bool:
        order_a.append(f"cancel_start:{reason}")
        if reason == "cancel_a":
            cancel_entered.set()
            cancel_release.wait(timeout=2.0)
        ok = orig_cancel(reason=reason)
        order_a.append(f"cancel_done:{reason}")
        return ok

    def _track_launch() -> None:
        mseq = cag_p11.pre_s1_launches[-1]["motion_seq"]
        order_a.append(f"launch:{mseq}")

    cag_p11.cancel_pre_arrival_s1 = _blocking_cancel  # type: ignore[method-assign]
    cag_p11.on_launch_hook = _track_launch

    tc = threading.Thread(target=lambda: proxy_p11._cancel_pre_arrival_s1(cag_p11, reason="cancel_a"))
    tc.start()
    assert cancel_entered.wait(timeout=2.0)
    # While Cancel A has already bumped `_pre_s1_gen` & cleared key and is mid-`cancel_fn()`, launch B concurrently!
    res_b: List[bool] = []
    tb = threading.Thread(
        target=lambda: res_b.append(
            proxy_p11._maybe_launch_pre_arrival_s1(
                cag_p11, expected_target_xyz=(0.14, 0.20, 0.30), eta_rem_s=0.2, obs_now=time.monotonic(), arm="right", call_idx=0
            )
        )
    )
    tb.start()
    time.sleep(0.05)  # Give B time to block on `_pre_s1_launch_lock`!
    cancel_release.set()
    tc.join(timeout=2.0)
    tb.join(timeout=2.0)
    assert res_b == [True], "Newer launch B must succeed after Cancel A finishes cancel_fn()"
    assert order_a == ["cancel_start:cancel_a", "cancel_done:cancel_a", "launch:11"], f"Bad cancel->launch ordering: {order_a}"
    assert proxy_p11._pre_s1_triggered_key == (1, 1, 11), "Launch B dedup key must stay intact!"

    # (b) Concurrent Cancel arriving while Launch A is inside `launch_fn()` waits for Launch A, then cleanly cancels it!
    cag_p11b = _Wave8FakeCag(pre_s1_enabled=True, active_code="robot.goto('right', (0.14, 0.20, 0.30))")
    proxy_p11b = PreemptibleSessionProxy(sess_p11, streamer_getter=lambda: None, cag_getter=lambda: cag_p11b, chunk_m=0.0, max_chunks=1)
    proxy_p11b._cag_active_motion_seq = 12
    cag_p11b._snap.motion_seq = 12
    launch_entered = threading.Event()
    launch_release = threading.Event()
    order_b: List[str] = []

    def _blocking_launch() -> None:
        mseq = cag_p11b.pre_s1_launches[-1]["motion_seq"]
        order_b.append(f"launch_start:{mseq}")
        launch_entered.set()
        launch_release.wait(timeout=2.0)
        order_b.append(f"launch_done:{mseq}")

    orig_cancel_b = cag_p11b.cancel_pre_arrival_s1

    def _track_cancel_b(reason: str = "") -> bool:
        order_b.append(f"cancel:{reason}")
        return orig_cancel_b(reason=reason)

    cag_p11b.on_launch_hook = _blocking_launch
    cag_p11b.cancel_pre_arrival_s1 = _track_cancel_b  # type: ignore[method-assign]

    res_la: List[bool] = []
    tla = threading.Thread(
        target=lambda: res_la.append(
            proxy_p11b._maybe_launch_pre_arrival_s1(
                cag_p11b, expected_target_xyz=(0.14, 0.20, 0.30), eta_rem_s=0.2, obs_now=time.monotonic(), arm="right", call_idx=0
            )
        )
    )
    tla.start()
    assert launch_entered.wait(timeout=2.0)
    tca = threading.Thread(target=lambda: proxy_p11b._cancel_pre_arrival_s1(cag_p11b, reason="ext_cancel_12"))
    tca.start()
    time.sleep(0.05)  # Cancel waits on `_pre_s1_launch_lock` until Launch A finishes!
    launch_release.set()
    tla.join(timeout=2.0)
    tca.join(timeout=2.0)
    assert res_la == [True]
    assert order_b == ["launch_start:12", "launch_done:12", "cancel:ext_cancel_12"], f"Bad launch->cancel ordering: {order_b}"
    assert proxy_p11b._pre_s1_triggered_key == (-1, -1, -1), "Post-launch cancel must clear dedup key!"


def test_w8b_r2_p1_2_to_p1_5_floor_chunk_throttle_partial_and_containment(monkeypatch: pytest.MonkeyPatch) -> None:
    """CAG module R2 regressions :
    - [guard] `RTC_CAG_INMOTION_VISUAL_PERIOD_S` strictly enforces finite `>= 0.45s` floor!
    - [guard] Visual throttle persists across macro-chunks of the SAME logical motion (`motion_seq`)!
    - [guard] Recoverable `partial_move` cancels BOTH Early-S2 and Pre-Arrival S1!
    - [guard] Speculative geometry/ETA exceptions NEVER escape and NEVER break physical `goto`!"""
    # [guard]: Floor >= 0.45s and non-finite NaN fallback to 0.45s
    monkeypatch.setenv("RTC_CAG_INMOTION_VISUAL_PERIOD_S", "0.10")
    sess_f = _MockRoboDojoSession([(0.10, 0.20, 0.30)])
    p_low = PreemptibleSessionProxy(sess_f, streamer_getter=lambda: None)
    assert p_low._inmotion_visual_period_s == 0.45
    monkeypatch.setenv("RTC_CAG_INMOTION_VISUAL_PERIOD_S", "nan")
    p_nan = PreemptibleSessionProxy(sess_f, streamer_getter=lambda: None)
    assert p_nan._inmotion_visual_period_s == 0.45
    monkeypatch.delenv("RTC_CAG_INMOTION_VISUAL_PERIOD_S", raising=False)

    # [guard]: Cross-chunk throttle persistence: 2 chunks of the SAME logical goto (total ~0.85s, period 0.45s) -> at most 1 submit!
    cag_ch = _Wave8FakeCag(
        visual_preempt_enabled=True,
        mid_preempt_enabled=False,
        eta_fn=lambda rem_d, el, mv: 1.4,
    )

    class _TwoChunkRoboDojoSess:
        over = False

        def __init__(self) -> None:
            self.driver = _MockDriver([(0.10, 0.20, 0.30)], step_sleep_s=0.07)
            self.host = SimpleNamespace(driver=self.driver)
            self.tcp = (0.10, 0.20, 0.30)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return SimpleNamespace(at=self.tcp, holding=False)
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            if name == "goto":
                tgt = tuple(float(v) for v in args[1])
                start = self.tcp
                self.driver.tcp_steps = [
                    (start[0] + (tgt[0] - start[0]) * (i / 6.0), start[1], start[2]) for i in range(7)
                ]
                self.driver.idx = 0
                for _ in range(6):
                    self.driver.transmit()
                    self.tcp = self.driver.tcp_steps[self.driver.idx]
                return SimpleNamespace(ok=True, reached=True, blocked=False, dropped=False, at=self.tcp, steps=6, holding=False)
            return {"ok": True}

    sess_ch = _TwoChunkRoboDojoSess()
    proxy_ch = PreemptibleSessionProxy(
        sess_ch, streamer_getter=lambda: None, cag_getter=lambda: cag_ch, inflight_sample_period_s=0.05, chunk_m=0.08, max_chunks=2
    )
    # 2 chunks x 6 steps x 0.07s = ~0.84s total; first submit at elapsed >= 0.50s (during chunk 2!) -> persisted period 0.45s limits to 1 submit!
    proxy_ch.dispatch("goto", ("right", [0.24, 0.20, 0.30]), {})
    assert len(cag_ch.visual_submits) == 1, f"Expected persistent cross-chunk 0.45s throttle (1 submit), got {len(cag_ch.visual_submits)}"

    # [guard]: Recoverable partial_move cancels BOTH Early-S2 & Pre-Arrival S1!
    early_c: List[str] = []

    class _GwP14:
        _early_live_s2_enabled = True

        def cancel_early_live_s2(self, reason: str = "") -> bool:
            early_c.append(reason)
            return True

    cag_p14 = _Wave8FakeCag(pre_s1_enabled=True)
    proxy_p14 = PreemptibleSessionProxy(
        _MockRoboDojoSession([(0.10, 0.20, 0.30)]),
        streamer_getter=lambda: None,
        cag_getter=lambda: cag_p14,
        gateway_getter=lambda: _GwP14(),
    )
    partial_res = SimpleNamespace(ok=False, reached=False, blocked=True, dropped=False, steps=4, holding=False)
    proxy_p14._finalize_cag_motion(
        cag_p14,
        op="goto",
        arm="right",
        m_seq=1,
        m_cell_idx=1,
        m_turn_seq=1,
        m_source="live_s2_bok",
        t_start=time.monotonic() - 0.5,
        res=partial_res,
        early_stopped=False,
        exc_raised=False,
    )
    assert "partial_move" in early_c
    assert "partial_move" in cag_p14.pre_s1_cancels

    # [guard]: Exceptions inside speculative geometry/ETA blocks (macro-chunk & single-shot/step-hook)
    # MUST NOT crash physical `goto`!
    eta_boom_n = [0]

    def _boom_eta(rem_d: float, el: float, mv: float) -> float:
        eta_boom_n[0] += 1
        raise RuntimeError("transient_eta_boom")

    # (a) Macro-chunk pre-final-chunk `_read_tcp_xyz` + ETA exception containment:
    cag_p15 = _Wave8FakeCag(
        pre_s1_enabled=True,
        active_code="robot.goto('right', (0.24, 0.20, 0.30))",
        eta_fn=_boom_eta,
    )
    sess_p15 = _TwoChunkRoboDojoSess()
    orig_sess_dispatch = sess_p15.dispatch
    goto_chunks_done = [0]

    def _track_chunk_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        out = orig_sess_dispatch(name, args, kwargs)
        if name == "goto":
            goto_chunks_done[0] += 1
        return out

    sess_p15.dispatch = _track_chunk_dispatch  # type: ignore[method-assign]
    proxy_p15 = PreemptibleSessionProxy(
        sess_p15, streamer_getter=lambda: None, cag_getter=lambda: cag_p15, chunk_m=0.08, max_chunks=2
    )
    orig_read_tcp = proxy_p15._read_tcp_xyz
    tcp_boom_n = [0]

    import sys as _sys

    def _boom_on_final_chunk_tcp(arm: Optional[str] = None) -> Optional[Tuple[float, float, float]]:
        # Throw specifically on the direct `dispatch()` call inside the macro-chunk pre-final-chunk
        # speculative block (after chunk 1 completes & `_publish_live_obs` finishes, before chunk 2 runs)!
        caller = _sys._getframe(1).f_code.co_name
        if goto_chunks_done[0] == 1 and caller == "dispatch" and tcp_boom_n[0] == 0:
            tcp_boom_n[0] += 1
            raise RuntimeError("transient_tcp_read_boom")
        return orig_read_tcp(arm=arm)

    proxy_p15._read_tcp_xyz = _boom_on_final_chunk_tcp  # type: ignore[method-assign]
    res_p15 = proxy_p15.dispatch("goto", ("right", [0.24, 0.20, 0.30]), {})
    assert tcp_boom_n[0] == 1, "Expected macro-chunk speculative _read_tcp_xyz to fire and be contained"
    assert getattr(res_p15, "reached", False) is True

    # (b) Single-shot pre-motion & step-hook ETA exception containment:
    cag_p15b = _Wave8FakeCag(
        pre_s1_enabled=True,
        active_code="robot.goto('right', (0.14, 0.20, 0.30))",
        eta_fn=_boom_eta,
    )
    sess_p15b = _MockRoboDojoSession([(0.10, 0.20, 0.30), (0.12, 0.20, 0.30), (0.14, 0.20, 0.30)], step_sleep_s=0.03)
    proxy_p15b = PreemptibleSessionProxy(
        sess_p15b, streamer_getter=lambda: None, cag_getter=lambda: cag_p15b, inflight_sample_period_s=0.02, chunk_m=0.0, max_chunks=1
    )
    res_p15b = proxy_p15b.dispatch("goto", ("right", [0.14, 0.20, 0.30]), {})
    assert eta_boom_n[0] >= 1, "Expected speculative ETA exception to fire and be contained"
    assert getattr(res_p15b, "reached", False) is True


def test_w81b_ast_gate_guarded_if_state_test_and_prior_perception() -> None:
    """CAG.1B : Verify guarded `if` AST extensions & strict fail-closed bounds:
    - Real RoboDojo `if robot.state().right.holding:` test allowed (zero-arg allowlisted state attrs only).
    - Depth-4/5 linear `if m.ok:` / `if g.holding:` chains allowed under capped Pre-S1 budget (`max_if_depth=5, max_paths=16`)
      while preserving default CAG `max_if_depth=3, max_paths=8` parity.
    - Leading top-level prior perception (`look`/`find`/`measure`) BEFORE first motion allowed ONLY when
      `allow_prior_perception=True` (Pre-Arrival S1), NEVER for Early Live-S2 (`False`), and NEVER after any motion."""
    fn = PreemptibleSessionProxy._is_final_early_s2_motion_in_cell

    # 1. Real 5kpro play_stacking_toy t=76: `if robot.state().right.holding:`
    state_if = (
        "if robot.state().right.holding:\n"
        "    robot.goto('right', (0.033, -0.217, 0.90), pitch=90, yaw=90, gentle=True)\n"
        "    robot.goto('right', (0.033, -0.217, 0.840), pitch=90, yaw=90, contact=True)\n"
        "    robot.gripper('right', 'open')\n"
        "    robot.goto('right', (0.247, -0.056, 0.87), pitch=90, yaw=0, grip='open')\n"
        "else:\n"
        "    print('star not held')\n"
    )
    assert fn(state_if, 2) is False
    assert fn(state_if, 3) is True
    assert fn("if not robot.state().left.holding and robot.state().holding:\n    robot.goto((0.1, 0.2, 0.3))\n", 0) is True
    # Fail-closed state tests (args, unknown attr, shadowed `state`, `robot.things`)
    assert fn("if robot.state('bad').holding:\n    robot.goto((0.1, 0.2, 0.3))\n", 0) is False
    assert fn("if robot.state().evil_prop:\n    robot.goto((0.1, 0.2, 0.3))\n", 0) is False
    assert fn("state = evil\nif state().holding:\n    robot.goto((0.1, 0.2, 0.3))\n", 0) is False
    assert fn("if robot.things:\n    robot.goto((0.1, 0.2, 0.3))\n", 0) is False

    # 2. Real 5kpro3 put_bottles t=27: depth-4 linear `if m.ok:` / `if g.holding:` chain
    depth4_chain = (
        "m=robot.goto('left',(-0.066,-0.299,0.95),pitch=90,yaw=16,grip='open'); print(m)\n"
        "if m.ok:\n"
        "    m=robot.goto('left',(-0.066,-0.299,0.792),pitch=90,yaw=16,grip='open'); print(m)\n"
        "    if m.ok:\n"
        "        g=robot.gripper('left','close'); print(g)\n"
        "        if g.holding:\n"
        "            m=robot.goto('left',(-0.066,-0.299,0.95),pitch=90,yaw=16); print(m)\n"
        "            if m.ok:\n"
        "                m=robot.goto('left',(-0.2,-0.25,1.0),pitch=60,yaw=0); print(m)\n"
    )
    assert fn(depth4_chain, 4) is False  # Default CAG depth=3 parity preserved!
    assert fn(depth4_chain, 4, max_if_depth=5, max_paths=16) is True
    assert fn(depth4_chain, 3, max_if_depth=5, max_paths=16) is False  # Non-final goto rejected!
    # Hard caps & strict type validation
    assert fn(depth4_chain, 4, max_if_depth=6, max_paths=16) is False
    assert fn(depth4_chain, 4, max_if_depth=5, max_paths=17) is False
    assert fn(depth4_chain, 4, max_if_depth=True, max_paths=16) is False  # type: ignore[arg-type]
    assert fn(depth4_chain, 4, allow_prior_perception=1) is False  # type: ignore[arg-type]

    # 3. Real 5kpro classify_objects t=40 & play_stacking_toy t=45: leading prior perception BEFORE motions
    leading_look = (
        "robot.look('head')\n"
        "robot.goto('right',(0.148,-0.184,0.89),pitch=90,yaw=6,grip='open')\n"
        "robot.goto('right',(0.148,-0.184,0.779),pitch=90,yaw=6,grip='open')\n"
        "g=robot.gripper('right','close'); print(g)\n"
        "if g.holding: robot.goto('right',by=(0,0,0.11),grip='close')\n"
    )
    assert fn(leading_look, 3) is False  # Early-S2 keeps strict whole-cell perception-free!
    assert fn(leading_look, 3, allow_prior_perception=True) is True
    assert fn(leading_look, 2, allow_prior_perception=True) is False

    leading_find_measure = (
        "t=robot.find('head','yellow square')[1]; robot.measure(t)\n"
        "robot.goto('left',(-0.419,-0.064,0.779),pitch=90,yaw=-13,grip='open')\n"
        "g=robot.gripper('left','close'); print(g)\n"
        "if g.holding: robot.goto('left',(-0.419,-0.064,0.89),pitch=90,yaw=-13)\n"
    )
    assert fn(leading_find_measure, 2) is False
    assert fn(leading_find_measure, 2, allow_prior_perception=True) is True
    assert fn(leading_find_measure, 1, allow_prior_perception=True) is False

    # Strict fail-closed rejection EVEN when `allow_prior_perception=True`:
    # (a) Trailing perception after final goto
    assert fn("robot.goto('left',(-0.1,-0.2,0.9))\nprint(robot.measure('doll'))\n", 0, allow_prior_perception=True) is False
    assert fn("robot.goto('left',(-0.1,-0.2,0.9))\nrobot.find('head','doll')\n", 0, allow_prior_perception=True) is False
    assert fn("robot.goto('left',(-0.1,-0.2,0.9))\nrobot.look('head', grid=True)\n", 0, allow_prior_perception=True) is False
    # [guard]: Leading `look(..., grid=True/crop=...)` MUST stay fail-closed even with `allow_prior_perception=True`!
    assert fn("robot.look('head', grid=True)\nrobot.goto('left',(-0.1,-0.2,0.9))\n", 0, allow_prior_perception=True) is False
    assert fn("robot.look('head', crop=(0,0,10,10))\nrobot.goto('left',(-0.1,-0.2,0.9))\n", 0, allow_prior_perception=True) is False
    # (b) Interleaved perception between motions
    assert fn("robot.goto('left',(-0.1,-0.2,0.9))\nrobot.measure('doll')\nrobot.goto('left',(-0.1,-0.2,0.8))\n", 1, allow_prior_perception=True) is False
    # (c) Conditional perception inside `if`
    assert fn("if flag:\n    robot.find('head','doll')\nrobot.goto('left',(-0.1,-0.2,0.9))\n", 0, allow_prior_perception=True) is False
    # (d) Motion nested inside perception or untrusted attribute on perception result
    assert fn("robot.measure(robot.goto('left',(-0.1,-0.2,0.9)))\n", 0, allow_prior_perception=True) is False
    assert fn("t = robot.find('head','doll')[0]\nif t.ok:\n    robot.goto('left',(-0.1,-0.2,0.9))\n", 0, allow_prior_perception=True) is False
    # (e) Pure perception cell with zero motions
    assert fn("t = robot.find('head','doll')[0]\nrobot.measure(t)\n", 0, allow_prior_perception=True) is False


def test_w81b_relative_by_goto_pre_s1_and_fail_closed_parsing() -> None:
    """CAG.1B : Real `hexashell` relative `goto('right', None, by=(0,0,0.10))` post-grasp lifts
    resolve `expected_target_xyz = tcp + by` (or `base_xyz + by`), stay atomic single-shot (preserving original
    `(args, kwargs)` verbatim), and trigger Pre-Arrival In-Motion S1 cleanly; malformed `by=` stays fail-closed!"""
    # 1. Exact real `hexashell/robot/proxy.py:64` dual-arm dispatch: `args=('right', None), kwargs={'by': (0,0,0.10), 'grip': 'close'}`
    steps = [(0.10, 0.20, 0.30 + 0.02 * i) for i in range(6)]  # 0.30 -> 0.40 (10cm lift!)
    sess = _MockRoboDojoSession(steps, step_sleep_s=0.04, holding=True)
    orig_sess_disp = sess.dispatch

    def _dual_state_disp(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "state":
            r_arm = SimpleNamespace(at=sess.current_tcp, holding=sess.holding)
            l_arm = SimpleNamespace(at=(0.0, 0.0, 0.0), holding=False)
            return SimpleNamespace(
                at=sess.current_tcp,
                holding=sess.holding,
                arms={"right": r_arm, "left": l_arm},
                right=r_arm,
                left=l_arm,
            )
        return orig_sess_disp(name, args, kwargs)

    sess.dispatch = _dual_state_disp  # type: ignore[method-assign]
    cag = _Wave8FakeCag(
        pre_s1_enabled=True,
        pre_s1_lead_s=0.6,
        active_code="robot.look('head')\nif robot.state().right.holding: robot.goto('right', by=(0, 0, 0.10), grip='close')",
    )
    cag._snap.holding = True
    cag._snap.arms_holding = {"right": True}
    # Force chunk_m=0.04, max_chunks=2 to prove `by=` stays strictly atomic single-shot (1 goto dispatch, original args/kw intact)!
    proxy = PreemptibleSessionProxy(
        sess,
        streamer_getter=lambda: None,
        cag_getter=lambda: cag,
        inflight_sample_period_s=0.05,
        chunk_m=0.04,
        max_chunks=2,
    )
    res = proxy.dispatch(
        "goto",
        ("right", None),
        {"by": (0.0, 0.0, 0.10), "pitch": None, "yaw": None, "roll": None, "grip": "close", "dry_run": False},
    )
    assert getattr(res, "reached", False) is True
    goto_calls = [(a, kw) for (nm, a, kw) in sess.dispatched if nm == "goto"]
    assert len(goto_calls) == 1, f"Relative by= goto must stay atomic single-shot, got {len(goto_calls)}"
    assert goto_calls[0][0] == ("right", None)
    assert goto_calls[0][1]["by"] == (0.0, 0.0, 0.10)
    assert len(cag.pre_s1_launches) == 1, f"Expected Pre-Arrival S1 launch on relative by= lift, got {cag.pre_s1_launches}"
    tgt = cag.pre_s1_launches[0]["expected_target_xyz"]
    assert abs(tgt[0] - 0.10) < 1e-6 and abs(tgt[1] - 0.20) < 1e-6 and abs(tgt[2] - 0.40) < 1e-6

    # 2. Direct parser checks: dual-arm base+by, single-arm (None,)+by, and fail-closed invalid forms
    assert proxy._parse_goto_relative_by(("right", (0.1, 0.2, 0.3)), {"by": (0.0, 0.0, 0.05)}) == (
        "right",
        (0.1, 0.2, 0.3),
        (0.0, 0.0, 0.05),
    )
    assert proxy._parse_goto_relative_by(("left",), {"by": [0.0, 0.0, 0.10]}) == ("left", None, (0.0, 0.0, 0.10))
    assert proxy._parse_goto_relative_by(("both", None), {"by": (0.0, 0.0, 0.10)}) is None
    assert proxy._parse_goto_relative_by(("right", SimpleNamespace(at=(0.1, 0.2, 0.3))), {"by": (0.0, 0.0, 0.10)}) is None
    assert proxy._parse_goto_relative_by(("right", (0.1, 0.2, 0.3)), {"xyz": (0.1, 0.2, 0.3), "by": (0.0, 0.0, 0.1)}) is None
    assert proxy._parse_goto_relative_by(("right", None), {"arm": "right", "by": (0.0, 0.0, 0.1)}) is None
    # [guard]: Duplicate positional + keyword membership (including explicit None!) rejected fail-closed!
    assert proxy._parse_goto_relative_by(("right", None), {"xyz": (0.1, 0.2, 0.3), "by": (0.0, 0.0, 0.1)}) is None
    assert proxy._parse_goto_relative_by(("right", None), {"xyz": None, "by": (0.0, 0.0, 0.1)}) is None
    assert proxy._parse_goto_relative_by(("right", None), {"arm": None, "by": (0.0, 0.0, 0.1)}) is None
    assert proxy._parse_goto_relative_by(("right",), {"arm": None, "by": (0.0, 0.0, 0.1)}) is None
    assert proxy._parse_goto_relative_by(("right", None), {"by": (False, 0.0, 0.1)}) is None
    assert proxy._parse_goto_relative_by(("right", None), {"by": (float("nan"), 0.0, 0.1)}) is None

    # Single-arm LIBERO session format: `(None,)` or `()`
    class _SingleArmSess:
        over = False
        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            return SimpleNamespace(ok=True, at=(0.1, 0.2, 0.3), holding=False)

    proxy_sa = PreemptibleSessionProxy(_SingleArmSess(), streamer_getter=lambda: None)
    assert proxy_sa._is_dual is False
    assert proxy_sa._parse_goto_relative_by((None,), {"by": (0.0, 0.0, 0.15)}) == (None, None, (0.0, 0.0, 0.15))
    assert proxy_sa._parse_goto_relative_by((), {"by": (0.0, 0.0, 0.15)}) == (None, None, (0.0, 0.0, 0.15))
    assert proxy_sa._parse_goto_relative_by(((0.1, 0.2, 0.3),), {"by": (0.0, 0.0, 0.15)}) == (
        None,
        (0.1, 0.2, 0.3),
        (0.0, 0.0, 0.15),
    )
    assert proxy_sa._parse_goto_relative_by((None,), {"arm": "left", "by": (0.0, 0.0, 0.15)}) is None
    assert proxy_sa._parse_goto_relative_by((None,), {"arm": None, "by": (0.0, 0.0, 0.15)}) is None
    assert proxy_sa._parse_goto_relative_by((None,), {"xyz": (0.1, 0.2, 0.3), "by": (0.0, 0.0, 0.15)}) is None
    assert proxy_sa._parse_goto_relative_by((None,), {"xyz": None, "by": (0.0, 0.0, 0.15)}) is None


def test_inmotion_pre_s1_lead_scaled_distance_gate() -> None:
    """Pre-Arrival S1: Pre-Arrival S1 launch distance scales cleanly with `pre_s1_lead` (`max(0.055, min(0.14, 0.10*lead))`):
    - `LEAD_S=1.2` fires at `rem_d=0.10m` (>0.055m) while rejecting `rem_d=0.15m`;
    - `LEAD_S=0.6` stays bounded at `0.06m` (rejects `rem_d=0.10m`);
    - Early Live-S2 remains strictly bounded at `<= 0.055m`!"""
    # 1) Direct helper scaling checks
    cag_06 = _Wave8FakeCag(pre_s1_enabled=True, pre_s1_lead_s=0.6)
    cag_12 = _Wave8FakeCag(pre_s1_enabled=True, pre_s1_lead_s=1.2)
    cag_20 = _Wave8FakeCag(pre_s1_enabled=True, pre_s1_lead_s=2.0)
    sess_stub = _MockRoboDojoSession([(0.0, 0.0, 0.0)], step_sleep_s=0.0)
    p_chk = PreemptibleSessionProxy(sess_stub, streamer_getter=lambda: None)
    assert p_chk._get_inmotion_pre_s1_max_rem_d(cag_06) == pytest.approx(0.06, abs=1e-9)
    assert p_chk._get_inmotion_pre_s1_max_rem_d(cag_12) == pytest.approx(0.12, abs=1e-9)
    assert p_chk._get_inmotion_pre_s1_max_rem_d(cag_20) == pytest.approx(0.14, abs=1e-9)

    # 2) End-to-end single-shot dispatch at 0.10m distance (eta=0.9s):
    #    - LEAD_S=1.2 -> Pre-Arrival S1 FIRES at 0.10m, while Early-S2 does NOT fire (>0.055m)!
    #    - LEAD_S=0.6 -> Pre-Arrival S1 does NOT fire at 0.10m (>0.06m)!
    #    - LEAD_S=1.2 at 0.15m -> Pre-Arrival S1 does NOT fire (>0.12m)!
    for lead_s, dist_m, expect_launch in (
        (1.2, 0.10, 1),
        (1.2, 0.15, 0),
        (0.6, 0.10, 0),
    ):
        # Single-step motion starting at x=0.0 moving to x=dist_m with eta_fn returning 0.9s (or 0.4s for lead 0.6)
        eta_val = 0.9 if lead_s >= 1.0 else 0.4
        cag = _Wave8FakeCag(
            pre_s1_enabled=True,
            pre_s1_lead_s=lead_s,
            active_code=f"robot.goto('right', ({dist_m:.2f}, 0.20, 0.30))",
            eta_fn=lambda rem_d, el, mv, _ev=eta_val: _ev,
        )
        # Keep steps strictly >= dist_m away until final arrival so step-hook doesn't mask pre-goto distance gate!
        sess = _MockRoboDojoSession([(0.0, 0.20, 0.30)], step_sleep_s=0.0)
        gw_early_calls: List[Any] = []

        class _GwEarlySpy:
            def prelaunch_early_live_s2(self, *a: Any, **kw: Any) -> bool:
                gw_early_calls.append((a, kw))
                return True

            def cancel_early_live_s2(self, *a: Any, **kw: Any) -> bool:
                return False

            @property
            def early_live_s2_enabled(self) -> bool:
                return True

        proxy = PreemptibleSessionProxy(
            sess,
            streamer_getter=lambda: None,
            cag_getter=lambda: cag,
            gateway_getter=lambda: _GwEarlySpy(),
            inflight_sample_period_s=0.05,
        )
        proxy.dispatch("goto", ("right", (dist_m, 0.20, 0.30)), {"dry_run": False})
        assert len(cag.pre_s1_launches) == expect_launch, (
            f"lead_s={lead_s}, dist_m={dist_m}: expected {expect_launch} launches, got {len(cag.pre_s1_launches)}"
        )
        assert len(gw_early_calls) == 0, "Early Live-S2 MUST stay strictly bounded <= 0.055m!"
