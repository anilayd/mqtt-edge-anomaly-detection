"""Notification policy state machine."""
import numpy as np
import pandas as pd

from src.debounce import DebounceState, PolicyTracker, alert_id, debounce_notifications

T0 = pd.Timestamp("2020-06-05 10:00:00")


def t(i, step=10):
    return T0 + pd.Timedelta(seconds=i * step)


def run(flags, step=10, k=3):
    st = DebounceState(k)
    return [st.update(i, t(i, step), f)[0] for i, f in enumerate(flags)]


def test_notifies_once_on_third_consecutive():
    assert run([1, 1, 1, 1, 1, 0, 1, 1, 1]) == [0, 0, 1, 0, 0, 0, 0, 0, 1]


def test_reset_on_normal_observation():
    assert run([1, 1, 0, 1, 1, 0]) == [0] * 6


def test_reset_on_source_gap():
    st = DebounceState(3, max_gap_s=60)
    out = [st.update(0, t(0), True), st.update(1, t(1), True), st.update(2, t(1) + pd.Timedelta(seconds=61), True)]
    assert [o[0] for o in out] == [False, False, False] and out[2][2] == "gap"


def test_gap_of_exactly_60_s_does_not_reset():
    st = DebounceState(3, max_gap_s=60)
    st.update(0, t(0), True)
    st.update(1, t(0) + pd.Timedelta(seconds=60), True)
    assert st.update(2, t(0) + pd.Timedelta(seconds=120), True)[0]


def test_duplicate_does_not_advance_counter():
    st = DebounceState(3)
    st.update(0, t(0), True)
    assert st.update(0, t(0), True)[2] == "duplicate"
    assert not st.update(1, t(1), True)[0]  # only 2 distinct anomalies so far
    assert st.update(2, t(2), True)[0]


def test_sequence_discontinuity_resets():
    st = DebounceState(3)
    st.update(0, t(0), True)
    st.update(1, t(1), True)
    notify, active, ev = st.update(5, t(5), True)  # messages 2-4 missing
    assert not notify and ev == "discontinuity" and st.streak == 1


def test_tracker_separates_runs_and_models():
    tr = PolicyTracker(3)
    for i in range(2):
        tr.update("r1", "d", "iforest", i, t(i), True)
    assert not tr.update("r2", "d", "iforest", 2, t(2), True)[0]   # new run starts fresh
    assert not tr.update("r1", "d", "baseline", 2, t(2), True)[0]  # other model independent
    assert tr.update("r1", "d", "iforest", 2, t(2), True)[0]


def test_alert_id_deterministic_and_unique_per_policy():
    a = alert_id("r", "d", "iforest", "raw", "00000001")
    assert a == alert_id("r", "d", "iforest", "raw", "00000001") != alert_id("r", "d", "iforest", "debounce3", "00000001")


def test_offline_helper_matches_state_machine():
    flags = np.array([1, 1, 1, 0, 1, 1, 1, 1], dtype=bool)
    ts = pd.Series([t(i) for i in range(len(flags))])
    assert debounce_notifications(ts, flags).tolist() == [bool(x) for x in run(flags)]
