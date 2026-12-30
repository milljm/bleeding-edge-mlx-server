"""Condition-bound sequence watermark shared by the log and progress buffers."""

from __future__ import annotations

import threading


class SequencedCondition:
    """RLock + Condition + monotonic sequence for change-notification waits.

    Readers poll `wait(last_seen, timeout)` to block until the sequence moves
    past `last_seen`; writers advance it with `_bump` under the condition.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._seq = 0

    def _bump(self) -> None:
        """Advance the sequence and wake all waiters."""
        self._seq += 1
        self._cv.notify_all()

    def wait(self, seq: int, timeout: float) -> int:
        """Latest sequence after waiting up to `timeout` for a change past `seq`."""
        with self._cv:
            if self._seq != seq:
                return self._seq
            self._cv.wait(timeout)
            return self._seq

    def seq(self) -> int:
        """Latest sequence number."""
        with self._lock:
            return self._seq
