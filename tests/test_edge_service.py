"""EdgeService core with the real trained models (no broker). Skipped if artifacts are absent."""
import json

import numpy as np
import pytest

from src.config import load_config, resolve
from src.mqtt_common import build_telemetry, load_scenarios

CFG = load_config()
pytestmark = pytest.mark.skipif(not (resolve("models") / "model_meta.json").exists()
                                or not resolve(CFG["data"]["raw_csv"]).exists(),
                                reason="needs local trained models and dataset")


@pytest.fixture(scope="module")
def svc():
    from src.edge_service import EdgeService
    return EdgeService(CFG, load_scenarios())


@pytest.fixture(scope="module")
def rows():
    from src.sensor_simulator import scenario_rows
    s = load_scenarios()["scenarios"]["S2"]
    return scenario_rows(CFG, "2020-06-05 10:00:00", "2020-06-05 10:05:00")


def payload(row, seq, run="t-run"):
    return json.dumps(build_telemetry(run, seq, "dev", row.timestamp.isoformat(),
                                      {f: float(getattr(row, f)) for f in CFG["features"]})).encode()


def test_scores_match_offline_and_threshold_is_strict(svc, rows):
    from src.model_io import if_score, load_models
    from src.preprocessing import to_feature_matrix
    meta, iforest, baseline = load_models(CFG)
    X = to_feature_matrix(rows, CFG["features"])
    off = if_score(iforest, X)
    for i, row in enumerate(rows.itertuples(index=False), start=1):
        rec, _ = svc.handle(payload(row, i, run="parity"))
        assert rec["iforest"]["score"] == off[i - 1]
        assert rec["iforest"]["is_anomaly"] == (off[i - 1] > rec["iforest"]["threshold"])
        assert rec["baseline"]["score"] == baseline.score(X[i - 1:i])[0]


def test_duplicate_and_invalid_messages(svc, rows):
    row = next(rows.itertuples(index=False))
    before = dict(svc.counters)
    rec, _ = svc.handle(payload(row, 1, run="dup"))
    assert rec is not None
    assert svc.handle(payload(row, 1, run="dup")) == (None, [])
    assert svc.handle(b"{garbage") == (None, [])
    assert svc.counters["duplicates"] == before["duplicates"] + 1
    assert svc.counters["invalid"] == before["invalid"] + 1


def test_alerts_correlate_with_inference(svc, rows):
    seen = 0
    for i, row in enumerate(rows.itertuples(index=False), start=1):
        rec, alerts = svc.handle(payload(row, i, run="alerts"))
        for a in alerts:
            assert a["message_id"] == rec["message_id"] and a["run_id"] == "alerts"
            assert a["score"] == rec[a["model"]]["score"]
            assert a["alert_id"].endswith(f'{a["model"]}:{a["policy"]}:{rec["message_id"]}')
            seen += 1
        assert rec["iforest"]["notify_raw"] == rec["iforest"]["is_anomaly"]
    assert seen > 0  # E3 onset window produces alerts
