"""Collector: the single writer that persists inference records and alerts to SQLite.

The dashboard never subscribes to MQTT itself; it only reads this database. This keeps
Streamlit reruns from creating new subscribers (Java analogy: a consumer service that
writes to a DB, and a read-only UI on top of it).
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import sqlite3
import threading
from pathlib import Path

from src.config import resolve
from src.mqtt_common import load_scenarios, make_client, topics, utc_now_iso

log = logging.getLogger(__name__)
DEFAULT_DB = "data/runtime/iot.db"
FEATURES = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS inference (
  run_id TEXT NOT NULL, message_id TEXT NOT NULL, device_id TEXT, sequence INTEGER,
  source_timestamp TEXT, sent_at TEXT, received_at TEXT, processed_at TEXT, collected_at TEXT,
  {", ".join(f'"{f}" REAL' for f in FEATURES)},
  if_score REAL, if_threshold REAL, if_anomaly INTEGER, if_debounced_active INTEGER, if_model_ms REAL,
  mad_score REAL, mad_threshold REAL, mad_anomaly INTEGER, mad_debounced_active INTEGER, mad_model_ms REAL,
  processing_ms REAL, model_version TEXT,
  PRIMARY KEY (run_id, message_id));
CREATE INDEX IF NOT EXISTS idx_inference_run_seq ON inference(run_id, sequence);
CREATE TABLE IF NOT EXISTS alerts (
  alert_id TEXT PRIMARY KEY, run_id TEXT, device_id TEXT, message_id TEXT, sequence INTEGER,
  source_timestamp TEXT, model TEXT, policy TEXT, score REAL, threshold REAL, created_at TEXT, collected_at TEXT);
CREATE INDEX IF NOT EXISTS idx_alerts_run ON alerts(run_id, model, policy);
CREATE TABLE IF NOT EXISTS duplicate_receipts (
  kind TEXT, item_id TEXT, run_id TEXT, count INTEGER, PRIMARY KEY (kind, item_id));
CREATE TABLE IF NOT EXISTS status (component TEXT PRIMARY KEY, payload TEXT, updated_at TEXT);
"""

INSERT_INFERENCE = f"""INSERT OR IGNORE INTO inference VALUES ({", ".join("?" * (9 + len(FEATURES) + 12))})"""
INSERT_ALERT = "INSERT OR IGNORE INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = resolve(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(SCHEMA)
    return conn


def _dup(conn: sqlite3.Connection, kind: str, item_id: str, run_id: str) -> None:
    conn.execute("INSERT INTO duplicate_receipts VALUES (?,?,?,1) "
                 "ON CONFLICT(kind, item_id) DO UPDATE SET count = count + 1", (kind, item_id, run_id))


def store_inference(conn: sqlite3.Connection, r: dict) -> bool:
    """Insert one inference record; returns False (and counts a duplicate) if already stored."""
    i, b = r["iforest"], r["baseline"]
    row = (r["run_id"], r["message_id"], r["device_id"], r["sequence"], r["source_timestamp"], r["sent_at"],
           r["received_at"], r["processed_at"], utc_now_iso(), *[r["features"][f] for f in FEATURES],
           i["score"], i["threshold"], int(i["is_anomaly"]), int(i["debounced_active"]), i["model_ms"],
           b["score"], b["threshold"], int(b["is_anomaly"]), int(b["debounced_active"]), b["model_ms"],
           r["processing_ms"], r["model_version"])
    with conn:  # short transaction
        new = conn.execute(INSERT_INFERENCE, row).rowcount == 1
        if not new:
            _dup(conn, "inference", f'{r["run_id"]}:{r["message_id"]}', r["run_id"])
    return new


def store_alert(conn: sqlite3.Connection, a: dict) -> bool:
    """Alerts are stored independently: they may arrive before their inference record."""
    row = (a["alert_id"], a["run_id"], a["device_id"], a["message_id"], a["sequence"], a["source_timestamp"],
           a["model"], a["policy"], a["score"], a["threshold"], a["created_at"], utc_now_iso())
    with conn:
        new = conn.execute(INSERT_ALERT, row).rowcount == 1
        if not new:
            _dup(conn, "alert", a["alert_id"], a["run_id"])
    return new


def store_status(conn: sqlite3.Connection, component: str, payload: str) -> None:
    with conn:
        conn.execute("INSERT INTO status VALUES (?,?,?) ON CONFLICT(component) DO UPDATE SET "
                     "payload=excluded.payload, updated_at=excluded.updated_at", (component, payload, utc_now_iso()))


def main() -> None:
    ap = argparse.ArgumentParser(description="Persist inference records and alerts to SQLite")
    ap.add_argument("--db", default=DEFAULT_DB)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sc = load_scenarios()
    m = sc["mqtt"]
    t = topics(m["topic_prefix"])
    conn = connect(args.db)
    counts = {"inference_new": 0, "inference_dup": 0, "alerts_new": 0, "alerts_dup": 0, "errors": 0}
    stop = threading.Event()
    client = make_client("collector")

    def on_connect(c, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("connect failed: %s", reason_code)
            return
        for topic in (t["inference"], t["alerts"], t["edge_status"]):
            c.subscribe(topic, qos=m["qos"])
        store_status(conn, "collector", json.dumps({"status": "online", "at": utc_now_iso()}))
        log.info("collector connected; writing to %s", resolve(args.db))

    def on_message(c, userdata, msg):
        try:
            data = json.loads(msg.payload)
            if msg.topic == t["inference"]:
                key = "inference_new" if store_inference(conn, data) else "inference_dup"
            elif msg.topic == t["alerts"]:
                key = "alerts_new" if store_alert(conn, data) else "alerts_dup"
            else:
                store_status(conn, "edge", msg.payload.decode())
                return
            counts[key] += 1
        except (json.JSONDecodeError, KeyError, TypeError, sqlite3.Error) as e:
            counts["errors"] += 1
            log.warning("could not store message from %s: %s", msg.topic, e)

    client.on_connect, client.on_message = on_connect, on_message
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set():
        try:
            client.connect(m["host"], m["port"], keepalive=30)
            break
        except OSError as e:
            log.error("broker unavailable (%s); retrying in 3 s", e)
            stop.wait(3)
    client.loop_start()
    try:
        while not stop.wait(30):
            log.info("counts %s", counts)
    finally:
        store_status(conn, "collector", json.dumps({"status": "offline", "at": utc_now_iso()}))
        client.loop_stop()
        client.disconnect()
        conn.close()
        log.info("stopped; counts %s", counts)


if __name__ == "__main__":
    main()
