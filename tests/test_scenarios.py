"""Scenario config bounds, replay ordering/pacing and edge-service handling."""
import json

import pandas as pd
import pytest

from src import sensor_simulator
from src.config import load_config, resolve
from src.mqtt_common import load_scenarios
from src.preprocessing import load_intervals

SC = load_scenarios()
CFG = load_config()


def test_scenario_windows_inside_test_period_and_well_formed():
    t0, t1 = pd.Timestamp(CFG["split"]["test_start"]), pd.Timestamp(CFG["split"]["test_end"])
    for sid in ("S1", "S2"):
        s = SC["scenarios"][sid]
        a, b = pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
        assert t0 <= a < b <= t1 and s["replay_speed"] > 0


def test_s1_outside_intervals_and_s2_contains_onset():
    iv = load_intervals(resolve(CFG["data"]["failure_intervals"]))
    s1, s2 = SC["scenarios"]["S1"], SC["scenarios"]["S2"]
    a, b = pd.Timestamp(s1["start"]), pd.Timestamp(s1["end"])
    assert all(b < r.start or a > r.end for r in iv.itertuples())
    e = iv.set_index("event_id").loc[s2["event_id"]]
    assert pd.Timestamp(s2["start"]) < e.start <= pd.Timestamp(s2["end"])


class FakeInfo:
    def wait_for_publish(self, timeout=None):
        pass

    def is_published(self):
        return True


class FakeClient:
    def __init__(self):
        self.sent = []

    def connect(self, *a, **k):
        pass

    loop_start = loop_stop = disconnect = connect

    def publish(self, topic, payload, qos, retain):
        assert qos == 1 and retain is False
        self.sent.append(json.loads(payload))
        return FakeInfo()


def test_replay_preserves_order_values_and_caps_gaps(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(sensor_simulator, "make_client", lambda role: fake)
    sleeps = []
    monkeypatch.setattr(sensor_simulator.time, "sleep", lambda s: sleeps.append(s))
    rows = pd.DataFrame({"timestamp": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10",
                                                      "2020-01-01 05:00:00"]),
                         "a": [1.0, 2.0, 3.0]})
    stats = sensor_simulator.replay(rows, ["a"], "run", speed=10, max_gap_wait=0.5, sc=SC)
    assert stats["attempted"] == stats["acknowledged"] == 3
    assert [m["sequence"] for m in fake.sent] == [1, 2, 3]
    assert [m["features"]["a"] for m in fake.sent] == [1.0, 2.0, 3.0]
    assert fake.sent[2]["source_timestamp"] == "2020-01-01T05:00:00"  # source time kept despite the cap
    assert all(s <= 1.0 + 1e-6 for s in sleeps)                      # 5 h gap capped, 10 s/10 = 1 s


def test_replay_reports_broker_unavailable():
    sc = json.loads(json.dumps(SC))
    sc["mqtt"]["port"] = 1  # nothing listens here
    rows = pd.DataFrame({"timestamp": pd.to_datetime(["2020-01-01"]), "a": [1.0]})
    with pytest.raises(OSError):
        sensor_simulator.replay(rows, ["a"], "run", 10, 0.5, sc)
