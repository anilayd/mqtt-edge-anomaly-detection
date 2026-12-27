"""Synthetic tests for metrics, event delays, missing observations and undefined metrics."""
import numpy as np
import pandas as pd
import pytest

from src.evaluate import event_metrics, observed_hours, sample_metrics

IV = pd.DataFrame({"event_id": ["E1", "E2"],
                   "start": pd.to_datetime(["2020-04-01 01:00:00", "2020-04-02 00:00:00"]),
                   "end": pd.to_datetime(["2020-04-01 02:00:00", "2020-04-02 01:00:00"])})


def test_confusion_matrix_and_metrics():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    pred = np.array([1, 1, 0, 1, 0, 0, 0, 0], dtype=bool)
    scores = np.array([.9, .8, .3, .7, .2, .1, .1, .0])
    m = sample_metrics(y, scores, pred, observed_hours=2.0)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 4, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["false_positive_rate"] == pytest.approx(1 / 5)
    assert m["alarms_per_observed_hour"] == pytest.approx(1.5)
    assert m["false_alarms_per_observed_hour_outside_events"] == pytest.approx(0.5)
    assert 0 <= m["roc_auc"] <= 1 and 0 <= m["pr_auc_average_precision"] <= 1


def test_undefined_metrics_are_none():
    y = np.zeros(5, dtype=int)  # no positives
    pred = np.zeros(5, dtype=bool)  # no alarms
    m = sample_metrics(y, np.zeros(5), pred, observed_hours=0.0)
    assert m["precision"] is None and m["recall"] is None and m["f1"] is None
    assert m["roc_auc"] is None and m["pr_auc_average_precision"] is None
    assert m["alarms_per_observed_hour"] is None
    assert m["false_positive_rate"] == 0.0


def test_zero_precision_and_recall_gives_zero_f1():
    y = np.array([1, 0])
    m = sample_metrics(y, np.array([0.1, 0.9]), np.array([False, True]), 1.0)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0


def _test_frame():
    # E1: observations start 10 min after onset (missing data at onset), alarm at 01:30.
    # E2: no observations at all (completely missing).
    ts = pd.to_datetime(["2020-04-01 00:50:00", "2020-04-01 01:10:00", "2020-04-01 01:20:00",
                         "2020-04-01 01:30:00", "2020-04-01 03:00:00"])
    return pd.DataFrame({"timestamp": ts}), np.array([True, False, False, True, False])


def test_event_delay_and_missing_onset():
    from src.preprocessing import label_events
    test, pred = _test_frame()
    labels = label_events(test.timestamp, IV)
    ev = {e["event_id"]: e for e in event_metrics(test, labels, pred, IV)}
    e1 = ev["E1"]
    assert e1["observed_samples"] == 3 and e1["alarm_samples"] == 1 and e1["any_alarm"]
    assert e1["delay_from_onset_min"] == 30.0           # from documented onset
    assert e1["delay_from_first_observation_min"] == 20.0  # data missing for first 10 min
    assert e1["first_observation"] == "2020-04-01 01:10:00"


def test_event_without_observations_or_alarm_gives_null_delay():
    from src.preprocessing import label_events
    test, pred = _test_frame()
    e2 = [e for e in event_metrics(test, label_events(test.timestamp, IV), pred, IV) if e["event_id"] == "E2"][0]
    assert e2["observed_samples"] == 0 and not e2["any_alarm"]
    assert e2["alarm_rate"] is None and e2["delay_from_onset_min"] is None and e2["first_observation"] is None


def test_observed_hours_ignores_gaps():
    ts = pd.Series(pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10", "2020-01-01 05:00:00",
                                   "2020-01-01 05:00:10"]))
    assert observed_hours(ts, gap_s=60) == pytest.approx(20 / 3600)
