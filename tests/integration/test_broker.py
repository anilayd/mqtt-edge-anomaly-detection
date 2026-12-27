"""Real-broker integration tests (run with: pytest -m integration; needs Mosquitto on 127.0.0.1:1883).

An in-process edge bridge uses a unique topic prefix so these tests never interfere
with a running demo (separate topics = separate "queues").
"""
import copy
import json
import threading
import time
import uuid

import numpy as np
import pytest

from src.config import load_config
from src.edge_service import EdgeService
from src.model_io import if_score, load_models
from src.mqtt_common import build_telemetry, load_scenarios, make_client, topics
from src.preprocessing import to_feature_matrix
from src.sensor_simulator import replay, scenario_rows

pytestmark = pytest.mark.integration
CFG = load_config()


@pytest.fixture(scope="module")
def bridge():
    sc = copy.deepcopy(load_scenarios())
    sc["mqtt"]["topic_prefix"] = f"test/{uuid.uuid4().hex[:8]}"
    t = topics(sc["mqtt"]["topic_prefix"])
    svc = EdgeService(CFG, sc)
    results, ready = {}, threading.Event()
    edge, sink = make_client("t-edge"), make_client("t-sink")

    def edge_msg(c, u, msg):
        rec, _ = svc.handle(msg.payload)
        if rec:
            c.publish(t["inference"], json.dumps(rec), qos=1)

    def sink_msg(c, u, msg):
        d = json.loads(msg.payload)
        results.setdefault((d["run_id"], d["message_id"]), []).append(d)

    edge.on_message, sink.on_message = edge_msg, sink_msg
    sink.on_subscribe = lambda *a: ready.set()
    for c in (edge, sink):
        c.connect(sc["mqtt"]["host"], sc["mqtt"]["port"])
        c.loop_start()
    edge.subscribe(t["telemetry"], qos=1)
    sink.subscribe(t["inference"], qos=1)
    assert ready.wait(5)
    time.sleep(0.3)
    yield sc, svc, results
    for c in (edge, sink):
        c.loop_stop()
        c.disconnect()


def wait_for(results, run_id, n, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end and sum(1 for k in results if k[0] == run_id) < n:
        time.sleep(0.1)
    return {k[1]: v for k, v in results.items() if k[0] == run_id}


@pytest.mark.parametrize("window", [("S1", "2020-04-03 06:00:00", "2020-04-03 06:05:00"),
                                    ("S2", "2020-06-05 10:00:00", "2020-06-05 10:05:00")])
def test_window_delivery_and_parity(bridge, window):
    sc, svc, results = bridge
    rows = scenario_rows(CFG, window[1], window[2])
    run_id = f"it-{window[0]}-{uuid.uuid4().hex[:6]}"
    stats = replay(rows, CFG["features"], run_id, speed=1000, max_gap_wait=0.05, sc=sc)
    got = wait_for(results, run_id, len(rows))
    assert stats["attempted"] == stats["acknowledged"] == len(rows)
    assert set(got) == {f"{i:08d}" for i in range(1, len(rows) + 1)}
    meta, iforest, baseline = load_models(CFG)
    off = if_score(iforest, to_feature_matrix(rows, CFG["features"]))
    on = np.array([got[f"{i:08d}"][0]["iforest"]["score"] for i in range(1, len(rows) + 1)])
    assert np.array_equal(on, off)


def test_malformed_and_duplicate_messages_do_not_break_service(bridge):
    sc, svc, results = bridge
    t = topics(sc["mqtt"]["topic_prefix"])
    rows = scenario_rows(CFG, "2020-06-05 10:00:00", "2020-06-05 10:00:30")
    row = rows.iloc[0]
    run_id = f"it-bad-{uuid.uuid4().hex[:6]}"
    good = json.dumps(build_telemetry(run_id, 1, "dev", row.timestamp.isoformat(),
                                      {f: float(row[f]) for f in CFG["features"]}))
    bad_before = svc.counters["invalid"]
    pub = make_client("t-pub")
    pub.connect(sc["mqtt"]["host"], sc["mqtt"]["port"])
    pub.loop_start()
    for payload in (b"garbage", json.dumps({"schema_version": 1}), good, good):
        pub.publish(t["telemetry"], payload, qos=1).wait_for_publish(5)
    got = wait_for(results, run_id, 1)
    time.sleep(1)
    pub.loop_stop()
    pub.disconnect()
    assert list(got) == ["00000001"] and len(got["00000001"]) == 1  # duplicate processed once
    assert svc.counters["invalid"] - bad_before == 2
