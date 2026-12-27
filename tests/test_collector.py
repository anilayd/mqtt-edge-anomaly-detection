"""SQLite idempotency and alert-before-inference handling."""
from src.collector import FEATURES, connect, store_alert, store_inference


def rec(mid="00000001", run="r1"):
    m = {"score": 0.5, "threshold": 0.7, "is_anomaly": False, "debounced_active": False, "model_ms": 1.0}
    return {"run_id": run, "message_id": mid, "device_id": "d", "sequence": int(mid), "source_timestamp": "2020-06-05T10:00:00",
            "sent_at": "x", "received_at": "x", "processed_at": "x", "features": {f: 1.0 for f in FEATURES},
            "iforest": m, "baseline": m, "processing_ms": 2.0, "model_version": "v1"}


def alert(aid="r1:d:iforest:raw:00000001"):
    return {"alert_id": aid, "run_id": "r1", "device_id": "d", "message_id": "00000001", "sequence": 1,
            "source_timestamp": "2020-06-05T10:00:00", "model": "iforest", "policy": "raw", "score": 0.8,
            "threshold": 0.7, "created_at": "x"}


def test_inference_idempotent_and_duplicates_counted(tmp_path):
    con = connect(tmp_path / "t.db")
    assert store_inference(con, rec()) and not store_inference(con, rec())
    assert store_inference(con, rec("00000002"))
    assert con.execute("SELECT COUNT(*) FROM inference").fetchone()[0] == 2
    assert con.execute("SELECT count FROM duplicate_receipts WHERE kind='inference'").fetchone()[0] == 1


def test_alert_before_inference_is_kept_and_idempotent(tmp_path):
    con = connect(tmp_path / "t.db")
    assert store_alert(con, alert())            # arrives first: stored independently
    assert not store_alert(con, alert())        # redelivery ignored
    assert store_inference(con, rec())
    assert con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 1


def test_same_message_id_in_different_runs_is_distinct(tmp_path):
    con = connect(tmp_path / "t.db")
    assert store_inference(con, rec(run="r1")) and store_inference(con, rec(run="r2"))
