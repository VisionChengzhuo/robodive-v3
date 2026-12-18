"""Same-timestamp evidence tracker and generation/turn staleness guard.

Guarantees:
1. Only the latest real frame is retained for active verification; late results from
   interrupted turns or older generations are deterministically discarded.
2. Heartbeat frames (`is_heartbeat=True`) NEVER overwrite real pre-action or post-action
   change frames, preventing temporal-diff erasure.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple

from .types import FrameEnvelope


class SameTimestampFrameTracker:
    """Thread-safe tracker isolating real transition frames from heartbeat frames."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_generation: int = 0
        self._active_turn_id: int = 0
        self._active_cell_id: str = ""
        self._latest_real: Optional[FrameEnvelope] = None
        self._prev_real: Optional[FrameEnvelope] = None
        self._latest_heartbeat: Optional[FrameEnvelope] = None
        self._pre_action_by_cell: Dict[str, FrameEnvelope] = {}
        self._post_action_by_cell: Dict[str, FrameEnvelope] = {}

    def reset(self) -> None:
        with self._lock:
            self._active_generation = 0
            self._active_turn_id = 0
            self._active_cell_id = ""
            self._latest_real = None
            self._prev_real = None
            self._latest_heartbeat = None
            self._pre_action_by_cell.clear()
            self._post_action_by_cell.clear()

    def advance_generation(self, generation: int, *, turn_id: int = 0, cell_id: str = "") -> None:
        """Advance active generation (e.g., on preemption or new turn), invalidating older in-flight calls."""
        with self._lock:
            if int(generation) >= self._active_generation:
                self._active_generation = int(generation)
            if int(turn_id) >= self._active_turn_id:
                self._active_turn_id = int(turn_id)
            if cell_id:
                self._active_cell_id = str(cell_id)

    def ingest(self, envelope: FrameEnvelope, *, role: str = "obs") -> bool:
        """Record an incoming frame envelope.

        Returns True if accepted as newer/current; False if out-of-order/stale.
        Heartbeat frames (`envelope.is_heartbeat == True`) NEVER overwrite `_latest_real`,
        `_prev_real`, `_pre_action_by_cell`, or `_post_action_by_cell`!
        """
        with self._lock:
            if envelope.generation < self._active_generation:
                return False
            if envelope.generation > self._active_generation:
                self._active_generation = envelope.generation
            if envelope.turn_id > self._active_turn_id:
                self._active_turn_id = envelope.turn_id
            if envelope.cell_id:
                self._active_cell_id = envelope.cell_id

            if envelope.is_heartbeat:
                if (
                    self._latest_heartbeat is None
                    or envelope.frame_id >= self._latest_heartbeat.frame_id
                ):
                    self._latest_heartbeat = envelope
                return True

            if self._latest_real is not None and envelope.frame_id < self._latest_real.frame_id:
                return False

            if self._latest_real is not None and envelope.frame_id > self._latest_real.frame_id:
                self._prev_real = self._latest_real
            self._latest_real = envelope

            cid = envelope.cell_id or f"turn_{envelope.turn_id}"
            if role == "pre_action":
                self._pre_action_by_cell[cid] = envelope
            elif role == "post_action":
                self._post_action_by_cell[cid] = envelope
            return True

    def is_stale(
        self,
        *,
        generation: int,
        frame_id: int,
        turn_id: Optional[int] = None,
        cell_id: Optional[str] = None,
    ) -> bool:
        """Return True if a late result belongs to an interrupted generation or superseded turn/cell/frame."""
        with self._lock:
            if int(generation) < self._active_generation:
                return True
            if turn_id is not None and int(turn_id) < self._active_turn_id:
                return True
            if cell_id and self._active_cell_id and str(cell_id) != self._active_cell_id:
                return True
            if self._latest_real is not None and int(frame_id) < self._latest_real.frame_id:
                return True
            return False

    @property
    def active_cell_id(self) -> str:
        with self._lock:
            return self._active_cell_id

    def get_before_after_pair(self, cell_id: str = "") -> Tuple[Optional[FrameEnvelope], Optional[FrameEnvelope]]:
        """Return real `(before_frame, after_frame)` guaranteed untainted by heartbeat frames."""
        with self._lock:
            if cell_id and cell_id in self._pre_action_by_cell and cell_id in self._post_action_by_cell:
                return self._pre_action_by_cell[cell_id], self._post_action_by_cell[cell_id]
            return self._prev_real, self._latest_real

    @property
    def latest_real(self) -> Optional[FrameEnvelope]:
        with self._lock:
            return self._latest_real

    @property
    def latest_heartbeat(self) -> Optional[FrameEnvelope]:
        with self._lock:
            return self._latest_heartbeat

    @property
    def active_generation(self) -> int:
        with self._lock:
            return self._active_generation
