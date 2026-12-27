"""Run one controlled scenario through the full MQTT pipeline and evaluate it.

Requires running: Mosquitto, `python -m src.edge_service`, and (for persistence checks)
`python -m src.collector`. This process publishes the real rows AND subscribes to the
inference topic, so publish->inference-receipt latency is measured with one monotonic
clock (time.perf_counter_ns) in one process. Historical source time is never used for
latency.

Outputs: results/integration/<scenario>/<run_id>/{summary.json, online_records.csv}
and one line appended to results/integration/runs_index.csv.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from src.collector import DEFAULT_DB
from src.config import load_config, resolve
from src.debounce import debounce_notifications
from src.evaluate import observed_hours
from src.model_io import if_score, load_models, primary_threshold
from src.mqtt_common import load_scenarios, make_client, topics
from src.preprocessing import label_events, load_intervals, to_feature_matrix
from src.sensor_simulator import positive_speed, replay, scenario_rows
from src.thresholds import alarms

log = logging.getLogger(__name__)
ATOL, RTOL = 1e-9, 1e-7  # float parity tolerance: JSON round-trip of float64 is exact, so this is generous
OUT_DIR = "results/integration"


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def wait_edge_online(sc: dict, timeout: float = 5.0) -> dict | None:
    m, t = sc["mqtt"], topics(sc["mqtt"]["topic_prefix"])
    got, ev = {}, threading.Event()
    c = make_client("probe")
    c.on_message = lambda cl, u, msg: (got.update(json.loads(msg.payload)), ev.set())
    c.on_connect = lambda cl, u, f, rc, p: cl.subscribe(t["edge_status"], qos=1)
    c.connect(m["host"], m["port"])
    c.loop_start()
    ev.wait(timeout)
    c.loop_stop()
    c.disconnect()
    return got or None


def first_delay(ts: pd.Series, flags: np.ndarray, onset: pd.Timestamp) -> float | None:
    """Minutes from documented onset to first flagged sample at/after onset (source time)."""
    m = (ts >= onset).to_numpy() & flags
    return round((ts[m].iloc[0] - onset).total_seconds() / 60, 2) if m.any() else None


def db_counts(db: Path, run_id: str, expected: int, wait_s: float,
              expected_alerts: dict[str, int] | None = None) -> dict | None:
    """Poll the collector's database until the run is fully persisted (or wait_s elapses)."""
    deadline = time.monotonic() + wait_s
    while not db.exists():
        if time.monotonic() > deadline:
            return None
        time.sleep(0.5)
    while True:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        try:
            n_inf = con.execute("SELECT COUNT(*) FROM inference WHERE run_id=?", (run_id,)).fetchone()[0]
            n_alerts = dict(con.execute("SELECT model||':'||policy, COUNT(*) FROM alerts WHERE run_id=? GROUP BY 1",
                                        (run_id,)).fetchall())
            dups = con.execute("SELECT COALESCE(SUM(count),0) FROM duplicate_receipts WHERE run_id=?",
                               (run_id,)).fetchone()[0]
        finally:
            con.close()
        alerts_done = expected_alerts is None or all(n_alerts.get(k, 0) >= v for k, v in expected_alerts.items())
        if (n_inf >= expected and alerts_done) or time.monotonic() > deadline:
            return {"unique_inference_rows": n_inf, "alert_rows": n_alerts, "duplicate_receipts": dups}
        time.sleep(0.5)


def validate_run(delivery_complete: bool, parity: dict, n_sent: int, expected_alerts: dict[str, int],
                 received_alerts: dict[str, int], duplicate_alerts: int, persisted: dict | None,
                 require_db: bool = True) -> dict:
    """Scenario success = complete delivery AND exact parity AND expected notifications AND persistence."""
    checks = {
        "delivery_complete": bool(delivery_complete),
        "score_parity": all(v["score_mismatches"] == 0 and v["compared"] == n_sent for v in parity.values()),
        "anomaly_flag_parity": all(v["flag_mismatches"] == 0 and v["compared"] == n_sent for v in parity.values()),
        "mqtt_notification_counts": received_alerts == expected_alerts and duplicate_alerts == 0,
    }
    if require_db:
        checks["sqlite_persistence"] = bool(persisted) and persisted["unique_inference_rows"] == n_sent \
            and persisted["alert_rows"] == {k: v for k, v in expected_alerts.items() if v}
    else:
        checks["sqlite_persistence"] = "skipped (--no-collector)"
    required = [v for v in checks.values() if not isinstance(v, str)]
    return {"checks": checks, "expected_notifications": expected_alerts,
            "received_notifications": received_alerts, "passed": bool(required) and all(required)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run and evaluate one scenario end-to-end over MQTT")
    ap.add_argument("--scenario", required=True, choices=["S1", "S2"])
    ap.add_argument("--speed", type=positive_speed, default=None, help="finite factor > 0 (default from config)")
    ap.add_argument("--max-messages", type=int, default=None)
    ap.add_argument("--label", default="demo", help="free-text tag, e.g. latency-10x")
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for results after replay")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--persist-timeout", type=float, default=30.0, help="seconds to wait for SQLite persistence")
    ap.add_argument("--no-collector", action="store_true", help="skip the SQLite persistence check")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg, sc = load_config(), load_scenarios()
    meta, iforest, baseline = load_models(cfg)
    feats = meta["features"]
    s = sc["scenarios"][args.scenario]
    speed = args.speed if args.speed is not None else positive_speed(s["replay_speed"])
    rows = scenario_rows(cfg, s["start"], s["end"], args.max_messages)
    run_id = f"{args.scenario}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"

    # Offline expectations for exactly these rows (same models, thresholds and policy code as the edge service).
    X_all = to_feature_matrix(rows, feats)
    off_all = {"iforest": if_score(iforest, X_all), "baseline": baseline.score(X_all)}
    th = {mm: primary_threshold(meta, mm) for mm in off_all}
    raw_all = {mm: alarms(off_all[mm], th[mm]) for mm in off_all}
    db_all = {mm: debounce_notifications(rows.timestamp, raw_all[mm], sc["policy"]["debounce_consecutive"],
                                         sc["policy"]["debounce_max_gap_seconds"]) for mm in off_all}

    status = wait_edge_online(sc)
    if not status or status.get("status") != "online":
        raise SystemExit(f"edge service is not online (status: {status}). Start: python -m src.edge_service")

    m, t = sc["mqtt"], topics(sc["mqtt"]["topic_prefix"])
    sent_ns: dict[str, int] = {}
    recv: dict[str, dict] = {}
    recv_ns: dict[str, int] = {}
    alerts: dict[str, dict] = {}
    dup = {"inference": 0, "alerts": 0, "foreign": 0}
    lock, subscribed = threading.Lock(), threading.Event()

    def on_connect(c, u, f, rc, p):
        c.subscribe([(t["inference"], m["qos"]), (t["alerts"], m["qos"])])

    def on_subscribe(c, u, mid, rcs, p):
        subscribed.set()

    def on_message(c, u, msg):
        now = time.perf_counter_ns()
        d = json.loads(msg.payload)
        if d.get("run_id") != run_id:
            dup["foreign"] += 1
            return
        with lock:
            if msg.topic == t["inference"]:
                if d["message_id"] in recv:
                    dup["inference"] += 1
                else:
                    recv[d["message_id"]], recv_ns[d["message_id"]] = d, now
            else:
                if d["alert_id"] in alerts:
                    dup["alerts"] += 1
                else:
                    alerts[d["alert_id"]] = d

    sub = make_client("scenario")
    sub.on_connect, sub.on_subscribe, sub.on_message = on_connect, on_subscribe, on_message
    sub.connect(m["host"], m["port"])
    sub.loop_start()
    if not subscribed.wait(5):
        raise SystemExit("could not subscribe to result topics")

    log.info("run %s: replaying %d real rows of %s at %sx", run_id, len(rows), args.scenario, speed)
    stats = replay(rows, feats, run_id, speed, s["max_gap_wait_seconds"], sc,
                   on_sent=lambda mid, ns: sent_ns.__setitem__(mid, ns))
    n_sent = stats["attempted"]
    expected = {f"{i:08d}" for i in range(1, n_sent + 1)}
    expected_alerts = {f"{mm}:{p}": int(f[:n_sent].sum()) for mm in off_all
                       for p, f in (("raw", raw_all[mm]), ("debounce3", db_all[mm]))}

    def alert_counts() -> dict[str, int]:
        with lock:
            vals = list(alerts.values())
        return {k: sum(1 for a in vals if f'{a["model"]}:{a["policy"]}' == k) for k in expected_alerts}

    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline and not (expected <= set(recv) and alert_counts() == expected_alerts):
        time.sleep(0.2)
    time.sleep(0.5)  # short grace so unexpected extra alerts/duplicates would also be counted
    sub.loop_stop()
    sub.disconnect()

    # ---------- delivery accounting ----------
    got = set(recv)
    missing, unexpected = sorted(expected - got), sorted(got - expected)
    complete = not missing and not unexpected and stats["acknowledged"] == stats["attempted"]

    # ---------- offline parity on the exact same rows ----------
    sent_rows = rows.head(n_sent).copy()
    sent_rows["message_id"] = [f"{i:08d}" for i in range(1, len(sent_rows) + 1)]
    off = {mm: v[:n_sent] for mm, v in off_all.items()}
    parity = {}
    on_idx = sent_rows["message_id"].isin(got).to_numpy()
    for mm in off:
        on_scores = np.array([recv[i][mm]["score"] for i in sent_rows["message_id"][on_idx]])
        off_scores = off[mm][on_idx]
        on_flags = np.array([recv[i][mm]["is_anomaly"] for i in sent_rows["message_id"][on_idx]], dtype=bool)
        off_flags = alarms(off_scores, th[mm])
        parity[mm] = {"compared": int(on_idx.sum()),
                      "max_abs_score_diff": float(np.max(np.abs(on_scores - off_scores))) if on_idx.any() else None,
                      "score_mismatches": int((~np.isclose(on_scores, off_scores, atol=ATOL, rtol=RTOL)).sum()),
                      "flag_mismatches": int((on_flags != off_flags).sum())}

    # ---------- latency ----------
    lat = np.array([(recv_ns[i] - sent_ns[i]) / 1e6 for i in recv_ns if i in sent_ns])
    model_ms = {mm: np.array([recv[i][mm]["model_ms"] for i in recv]) for mm in off}
    proc_ms = np.array([recv[i]["processing_ms"] for i in recv])

    # ---------- detection / notifications (source time) ----------
    ts = sent_rows["timestamp"].reset_index(drop=True)
    intervals = load_intervals(resolve(cfg["data"]["failure_intervals"]))
    labels = label_events(ts, intervals).to_numpy()
    hours = observed_hours(ts, cfg["data"]["gap_threshold_seconds"])
    detection = {}
    for mm in off:
        raw, db_off = raw_all[mm][:n_sent], db_all[mm][:n_sent]
        online_alerts = {p: sum(1 for a in alerts.values() if a["model"] == mm and a["policy"] == p)
                         for p in ("raw", "debounce3")}
        d = {"raw_alarm_samples": int(raw.sum()), "raw_alarm_rate": float(raw.mean()) if len(raw) else None,
             "raw_alarms_per_observed_hour": raw.sum() / hours if hours else None,
             "debounce3_notifications_offline": int(db_off.sum()),
             "online_alerts_received": online_alerts,
             "online_matches_offline_policy": online_alerts["raw"] == int(raw.sum())
                                              and online_alerts["debounce3"] == int(db_off.sum()),
             "raw_alarms_outside_documented_intervals": int((raw & (labels == "")).sum()),
             "raw_alarms_inside_documented_intervals": int((raw & (labels != "")).sum())}
        if s.get("event_id"):
            ev = intervals.set_index("event_id").loc[s["event_id"]]
            d["event"] = {"event_id": s["event_id"], "documented_onset": str(ev.start),
                          "window_starts_before_onset": bool(ts.iloc[0] <= ev.start),
                          "first_raw_alarm_delay_min": first_delay(ts, raw, ev.start),
                          "first_debounce3_notification_delay_min": first_delay(ts, db_off, ev.start),
                          "raw_alarms_before_onset": int((raw & (ts < ev.start).to_numpy()).sum())}
        detection[mm] = d

    persisted = None if args.no_collector else db_counts(resolve(args.db), run_id, len(expected),
                                                          args.persist_timeout, expected_alerts)
    received_alerts = alert_counts()
    validation = validate_run(complete, parity, n_sent, expected_alerts, received_alerts, dup["alerts"],
                              persisted, require_db=not args.no_collector)
    checks = validation["checks"]
    summary = {
        "run_id": run_id, "scenario": args.scenario, "label": args.label, "title": s["title"],
        "source_window": [s["start"], s["end"]], "replay_speed": speed, "max_gap_wait_seconds": s["max_gap_wait_seconds"],
        "replay_mode": "time-scaled historical replay (accelerated), source gaps capped for waiting only",
        "rows_in_window": int(len(rows)), "first_source_timestamp": str(ts.iloc[0]), "last_source_timestamp": str(ts.iloc[-1]),
        "max_source_gap_s": float(ts.diff().dt.total_seconds().max()) if len(ts) > 1 else None,
        "observed_hours": round(hours, 3),
        "publisher": stats,
        "delivery": {"expected_ids": len(expected), "unique_inference_received": len(got), "missing_ids": missing[:50],
                     "missing_count": len(missing), "unexpected_count": len(unexpected),
                     "duplicate_inference_receipts": dup["inference"], "duplicate_alert_receipts": dup["alerts"],
                     "complete": complete},
        "persisted_in_sqlite": persisted,
        "parity_vs_offline": {"atol": ATOL, "rtol": RTOL, **parity},
        "latency_ms": {
            "publish_to_inference_receipt": {"n": int(len(lat)), "median": pct(lat, 50), "p95": pct(lat, 95),
                                             "max": float(lat.max()) if len(lat) else None},
            "edge_processing_validation_plus_both_models": {"median": pct(proc_ms, 50), "p95": pct(proc_ms, 95)},
            **{f"model_only_{mm}": {"median": pct(v, 50), "p95": pct(v, 95)} for mm, v in model_ms.items()},
            "clock": "single process, time.perf_counter_ns (monotonic); same host",
        },
        "throughput_msgs_per_s": round(len(got) / stats["wall_seconds"], 2) if stats["wall_seconds"] else None,
        "detection": detection,
        "validation": validation,
    }
    out = resolve(OUT_DIR) / args.scenario / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    pd.DataFrame([{"message_id": i, "source_timestamp": recv[i]["source_timestamp"],
                   **{f"{mm}_score": recv[i][mm]["score"] for mm in off},
                   **{f"{mm}_anomaly": recv[i][mm]["is_anomaly"] for mm in off},
                   **{f"{mm}_notify_debounce3": recv[i][mm]["notify_debounce3"] for mm in off},
                   "latency_ms": (recv_ns[i] - sent_ns[i]) / 1e6} for i in sorted(recv)]
                 ).to_csv(out / "online_records.csv", index=False)
    idx = resolve(OUT_DIR) / "runs_index.csv"
    row = pd.DataFrame([{"run_id": run_id, "scenario": args.scenario, "label": args.label, "speed": speed,
                   "messages": len(got), "complete": complete, "validated": validation["passed"],
                   "latency_median_ms": summary["latency_ms"]["publish_to_inference_receipt"]["median"],
                   "latency_p95_ms": summary["latency_ms"]["publish_to_inference_receipt"]["p95"],
                   "if_raw_alarms": detection["iforest"]["raw_alarm_samples"],
                   "if_debounce3": detection["iforest"]["debounce3_notifications_offline"],
                   "summary": str(out.relative_to(resolve("."))) + "/summary.json"}]
                 )
    if idx.exists():  # rewrite whole file so a new column never misaligns older rows
        row = pd.concat([pd.read_csv(idx), row], ignore_index=True)
    row.to_csv(idx, index=False)
    print(json.dumps({k: summary[k] for k in ("run_id", "delivery", "parity_vs_offline", "latency_ms",
                                              "persisted_in_sqlite")}, indent=1, default=str))
    print(json.dumps(detection, indent=1, default=str))
    print(json.dumps(validation, indent=1))
    if not validation["passed"]:
        failed = [k for k, v in checks.items() if v is False]
        raise SystemExit(f"scenario validation FAILED ({', '.join(failed)}): see {out / 'summary.json'}")
    log.info("scenario validation passed: %s", out / "summary.json")


if __name__ == "__main__":
    main()
