"""Notification policies on top of raw per-sample anomaly flags.

raw        : one notification for every anomalous sample.
debounce3  : one notification when K (=3) consecutive anomalous observations first occur;
             no further notification while the same uninterrupted streak continues.
The streak resets on a normal observation, a source-time gap > max_gap_s, a sequence
discontinuity (out of order / missing message) or a new run. A duplicate (same sequence
as the last one) is ignored and does not advance the counter.

This is an illustrative, predeclared rule, not a threshold tuned on test data. The raw
anomaly flag itself is never changed by the policy. Java analogy: a small per-key state
machine, like a stateful Kafka Streams processor keyed by (run, device, model).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

POLICIES = ("raw", "debounce3")


@dataclass
class DebounceState:
    k: int = 3
    max_gap_s: float = 60.0
    last_seq: int | None = None
    last_ts: pd.Timestamp | None = None
    streak: int = 0
    notified: bool = False

    def reset(self) -> None:
        self.streak, self.notified = 0, False

    def update(self, seq: int, ts: pd.Timestamp, is_anomaly: bool) -> tuple[bool, bool, str]:
        """Return (notify, debounced_active, event) for one observation.

        event is one of: 'ok', 'duplicate', 'discontinuity', 'gap'."""
        event = "ok"
        if self.last_seq is not None:
            if seq == self.last_seq:
                return False, self.streak >= self.k, "duplicate"
            if seq != self.last_seq + 1:
                event = "discontinuity"
                self.reset()
            elif (ts - self.last_ts).total_seconds() > self.max_gap_s:
                event = "gap"
                self.reset()
        self.last_seq, self.last_ts = seq, ts
        if not is_anomaly:
            self.reset()
            return False, False, event
        self.streak += 1
        if self.streak >= self.k and not self.notified:
            self.notified = True
            return True, True, event
        return False, self.streak >= self.k, event


class PolicyTracker:
    """Keeps one DebounceState per (run_id, device_id, model); bounded by run count."""

    def __init__(self, k: int = 3, max_gap_s: float = 60.0, max_keys: int = 64):
        self.k, self.max_gap_s, self.max_keys = k, max_gap_s, max_keys
        self.states: dict[tuple[str, str, str], DebounceState] = {}

    def update(self, run_id: str, device_id: str, model: str, seq: int, ts: pd.Timestamp,
               is_anomaly: bool) -> tuple[bool, bool, str]:
        key = (run_id, device_id, model)
        if key not in self.states:
            if len(self.states) >= self.max_keys:
                self.states.pop(next(iter(self.states)))  # drop oldest run's state
            self.states[key] = DebounceState(self.k, self.max_gap_s)
        return self.states[key].update(seq, ts, is_anomaly)


def alert_id(run_id: str, device_id: str, model: str, policy: str, message_id: str) -> str:
    return f"{run_id}:{device_id}:{model}:{policy}:{message_id}"


def debounce_notifications(timestamps: pd.Series, flags: np.ndarray, k: int = 3,
                           max_gap_s: float = 60.0) -> np.ndarray:
    """Offline helper: same state machine over an ordered stream (sequence = position)."""
    st = DebounceState(k, max_gap_s)
    ts = pd.to_datetime(pd.Series(timestamps)).reset_index(drop=True)
    out = np.zeros(len(flags), dtype=bool)
    for i, (t, f) in enumerate(zip(ts, flags)):
        out[i] = st.update(i, t, bool(f))[0]
    return out
