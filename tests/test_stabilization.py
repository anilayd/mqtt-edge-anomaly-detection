"""Regression tests for the pre-presentation stabilization pass."""
import argparse
import json

import pytest

from src.mqtt_common import InvalidMessage, build_telemetry, parse_telemetry
from src.run_scenario import validate_run
from src.sensor_simulator import positive_speed, replay

F = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]


# ---- replay speed -------------------------------------------------------------
@pytest.mark.parametrize("value, expected", [("100", 100.0), (0.5, 0.5), (1000, 1000.0)])
def test_valid_speeds(value, expected):
    assert positive_speed(value) == expected


@pytest.mark.parametrize("value", ["0", 0, "-5", "nan", "inf", "-inf", "fast", None, True])
def test_invalid_speeds_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        positive_speed(value)


def test_replay_rejects_zero_speed_before_connecting():
    with pytest.raises(argparse.ArgumentTypeError):
        replay(None, F, "run", speed=0, max_gap_wait=1.0, sc={})


# ---- timestamps -------------------------------------------------------------------
def msg(**over):
    m = build_telemetry("r", 1, "dev", "2020-06-05T10:00:00", {f: 1.0 for f in F})
    m.update(over)
    return json.dumps(m).encode()


def test_builder_output_is_valid():
    m = parse_telemetry(msg(), F)
    assert m["sent_at"].endswith("+00:00")


@pytest.mark.parametrize("over", [
    {"source_timestamp": "2020-06-05T10:00:00+00:00"},   # aware historical time
    {"source_timestamp": "2020-06-05T10:00:00Z"},
    {"source_timestamp": "2020-13-05T10:00:00"},         # month 13
    {"sent_at": "2026-12-10T09:00:00"},                  # naive send time
    {"sent_at": "not-a-time"},
    {"sent_at": "2026-12-10T25:00:00+00:00"},
])
def test_bad_timestamps_rejected(over):
    with pytest.raises(InvalidMessage):
        parse_telemetry(msg(**over), F)


# ---- duplicate key includes device_id -------------------------------------------
def test_duplicate_key_is_per_device():
    from src.config import load_config, resolve
    cfg = load_config()
    if not (resolve("models") / "model_meta.json").exists() or not resolve(cfg["data"]["raw_csv"]).exists():
        pytest.skip("needs local models and dataset")
    from src.edge_service import EdgeService
    from src.mqtt_common import load_scenarios
    svc = EdgeService(cfg, load_scenarios())
    a = json.loads(msg())
    b = dict(a, device_id="other-device")
    assert svc.handle(json.dumps(a).encode())[0] is not None
    assert svc.handle(json.dumps(b).encode())[0] is not None       # same run/message, other device
    assert svc.handle(json.dumps(a).encode()) == (None, [])        # true duplicate
    assert svc.counters["duplicates"] == 1


# ---- scenario validation ------------------------------------------------------------
PAR_OK = {"iforest": {"compared": 10, "score_mismatches": 0, "flag_mismatches": 0},
          "baseline": {"compared": 10, "score_mismatches": 0, "flag_mismatches": 0}}
EXP = {"iforest:raw": 3, "iforest:debounce3": 1, "baseline:raw": 0, "baseline:debounce3": 0}
DB_OK = {"unique_inference_rows": 10, "alert_rows": {"iforest:raw": 3, "iforest:debounce3": 1}, "duplicate_receipts": 0}


def test_validation_passes_when_everything_matches():
    v = validate_run(True, PAR_OK, 10, EXP, dict(EXP), 0, DB_OK)
    assert v["passed"] and all(v["checks"].values())


def test_complete_delivery_alone_is_not_success():
    bad_par = {**PAR_OK, "iforest": {"compared": 10, "score_mismatches": 1, "flag_mismatches": 1}}
    v = validate_run(True, bad_par, 10, EXP, dict(EXP), 0, DB_OK)
    assert v["checks"]["delivery_complete"] and not v["checks"]["score_parity"]
    assert not v["checks"]["anomaly_flag_parity"] and not v["passed"]


@pytest.mark.parametrize("received, dups", [({**EXP, "iforest:debounce3": 0}, 0), (dict(EXP), 1)])
def test_notification_count_mismatch_fails(received, dups):
    assert not validate_run(True, PAR_OK, 10, EXP, received, dups, DB_OK)["passed"]


@pytest.mark.parametrize("persisted", [None, {**DB_OK, "unique_inference_rows": 9},
                                       {**DB_OK, "alert_rows": {"iforest:raw": 3}}])
def test_persistence_failures(persisted):
    v = validate_run(True, PAR_OK, 10, EXP, dict(EXP), 0, persisted)
    assert v["checks"]["sqlite_persistence"] is False and not v["passed"]


def test_persistence_can_be_skipped_explicitly():
    v = validate_run(True, PAR_OK, 10, EXP, dict(EXP), 0, None, require_db=False)
    assert v["checks"]["sqlite_persistence"].startswith("skipped") and v["passed"]


def test_partial_parity_coverage_fails():
    par = {m: dict(v, compared=9) for m, v in PAR_OK.items()}  # one message never compared
    assert not validate_run(True, par, 10, EXP, dict(EXP), 0, DB_OK)["passed"]
