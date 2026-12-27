"""Telemetry contract validation (synthetic, no broker)."""
import json

import pytest

from src.mqtt_common import InvalidMessage, build_telemetry, parse_telemetry, topics

F = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]


def good(**over):
    msg = build_telemetry("run-1", 7, "dev", "2020-06-05T10:00:00", {f: float(i) for i, f in enumerate(F)})
    msg.update(over)
    return msg


def enc(m):
    return json.dumps(m).encode()


def test_valid_message_roundtrip():
    m = parse_telemetry(enc(good()), F)
    assert m["message_id"] == "00000007" and m["sequence"] == 7 and list(m["features"]) == F


def test_topics():
    assert topics("a/b") == {"telemetry": "a/b/telemetry", "inference": "a/b/inference",
                             "alerts": "a/b/alerts", "edge_status": "a/b/status/edge"}


@pytest.mark.parametrize("payload", [b"not json", b"[1,2]", b"\xff\xfe"])
def test_garbage_rejected(payload):
    with pytest.raises(InvalidMessage):
        parse_telemetry(payload, F)


@pytest.mark.parametrize("over", [{"schema_version": 2}, {"run_id": ""}, {"message_id": 5}, {"sequence": -1},
                                  {"sequence": True}, {"source_timestamp": "yesterday"}, {"features": [1, 2]}])
def test_bad_fields_rejected(over):
    with pytest.raises(InvalidMessage):
        parse_telemetry(enc(good(**over)), F)


@pytest.mark.parametrize("value", [True, "1.0", None, float("nan"), float("inf")])
def test_non_numeric_or_nonfinite_feature_rejected(value):
    m = good()
    m["features"]["TP2"] = value
    payload = json.dumps(m, allow_nan=True).encode()
    with pytest.raises(InvalidMessage):
        parse_telemetry(payload, F)


def test_missing_or_extra_feature_rejected():
    m = good()
    del m["features"]["H1"]
    with pytest.raises(InvalidMessage):
        parse_telemetry(enc(m), F)
    m = good()
    m["features"]["label"] = 1.0  # labels/extra keys must never reach the model
    with pytest.raises(InvalidMessage):
        parse_telemetry(enc(m), F)
