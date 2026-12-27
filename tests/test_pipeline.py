"""Fast unit tests on synthetic data (the real dataset is not needed)."""
import numpy as np
import pandas as pd
import pytest

from src.baseline import RobustBaseline
from src.preprocessing import chronological_split, label_events, sample_rows, to_feature_matrix
from src.thresholds import alarms, calibrate_threshold

INTERVALS = pd.DataFrame({"event_id": ["E1"], "start": [pd.Timestamp("2020-04-18 00:00:00")],
                          "end": [pd.Timestamp("2020-04-18 23:59:00")]})


def test_interval_boundaries_inclusive():
    ts = pd.Series(pd.to_datetime(["2020-04-17 23:59:59", "2020-04-18 00:00:00",
                                   "2020-04-18 23:59:00", "2020-04-18 23:59:01"]))
    assert list(label_events(ts, INTERVALS)) == ["", "E1", "E1", ""]


def test_feature_order_is_enforced():
    df = pd.DataFrame({"b": [2.0], "a": [1.0]})
    assert to_feature_matrix(df, ["a", "b"]).tolist() == [[1.0, 2.0]]
    with pytest.raises(KeyError):
        to_feature_matrix(df, ["a", "c"])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_missing_or_nonfinite_rejected(bad):
    with pytest.raises(ValueError):
        to_feature_matrix(pd.DataFrame({"a": [1.0, bad]}), ["a"])


def _frame():
    ts = pd.date_range("2020-02-27", "2020-04-02", freq="6h")
    return pd.DataFrame({"timestamp": ts, "a": np.arange(len(ts), dtype=float)})


def test_split_is_chronological_disjoint_and_deterministic():
    cfg = {"train_start": "2020-02-01", "train_end": "2020-02-29 23:59:59",
           "calib_start": "2020-03-01", "calib_end": "2020-03-31 23:59:59",
           "test_start": "2020-04-01", "test_end": "2020-09-30 23:59:59"}
    s1, s2 = chronological_split(_frame(), cfg), chronological_split(_frame(), cfg)
    assert s1["train"].timestamp.max() < s1["calib"].timestamp.min()
    assert s1["calib"].timestamp.max() < s1["test"].timestamp.min()
    assert sum(len(p) for p in s1.values()) == len(_frame())
    for k in s1:
        pd.testing.assert_frame_equal(s1[k], s2[k])


def test_sampling_is_deterministic_and_sorted():
    df = _frame()
    a, b = sample_rows(df, 20, 42), sample_rows(df, 20, 42)
    pd.testing.assert_frame_equal(a, b)
    assert a.timestamp.is_monotonic_increasing


def test_baseline_zero_mad_and_constant_columns():
    X = np.column_stack([np.r_[np.zeros(90), np.arange(1, 11)],  # MAD = 0 -> falls back
                         np.full(100, 5.0),                       # constant -> excluded
                         np.random.default_rng(0).normal(size=100)])
    b = RobustBaseline(["spiky", "const", "normal"]).fit(X)
    assert b.scale_source_[0] in ("iqr", "std") and b.scale_source_[1] == "constant"
    assert b.excluded == ["const"]
    assert np.isfinite(b.score(X)).all()


def test_threshold_budget_and_strict_rule():
    s = np.arange(1000, dtype=float)
    t = calibrate_threshold(s, 0.01)
    assert alarms(s, t).mean() <= 0.01
    ties = np.r_[np.zeros(990), np.ones(10)]
    assert alarms(ties, calibrate_threshold(ties, 0.05)).sum() == 10  # strict > with ties
