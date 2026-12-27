"""Simulated edge inference service (runs locally; not an embedded device).

Subscribes to telemetry, validates each message with the shared contract, scores it
with BOTH existing models (robust MAD baseline and Isolation Forest) using the same
functions as offline evaluation, applies the raw and 3-consecutive notification
policies, and publishes one inference record per message plus alert messages.

Java/Spring analogy: a @KafkaListener that validates a DTO, calls two scoring
services, and produces to two output topics. Models are loaded once at startup,
like singleton beans.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import threading
import time
from collections import OrderedDict

import numpy as np
import pandas as pd

from src.config import load_config
from src.debounce import PolicyTracker, alert_id
from src.model_io import if_score, load_models, primary_threshold
from src.mqtt_common import InvalidMessage, load_scenarios, make_client, parse_telemetry, topics, utc_now_iso
from src.preprocessing import features_from_mapping
from src.thresholds import alarms

log = logging.getLogger(__name__)
MODELS = ("iforest", "baseline")


class EdgeService:
    """MQTT-independent core so it can be unit-tested without a broker."""

    def __init__(self, cfg: dict, sc: dict, max_seen: int = 200_000):
        self.meta, iforest, baseline = load_models(cfg)
        self.features = self.meta["features"]
        self.scorers = {"iforest": lambda x: if_score(iforest, x), "baseline": baseline.score}
        self.thresholds = {m: primary_threshold(self.meta, m) for m in MODELS}
        pol = sc["policy"]
        self.tracker = PolicyTracker(pol["debounce_consecutive"], pol["debounce_max_gap_seconds"])
        self.seen: OrderedDict[tuple[str, str, str], None] = OrderedDict()
        self.max_seen = max_seen
        self.counters = {"received": 0, "processed": 0, "duplicates": 0, "invalid": 0}

    def handle(self, payload: bytes) -> tuple[dict | None, list[dict]]:
        received_at = utc_now_iso()
        t0 = time.perf_counter_ns()
        self.counters["received"] += 1
        try:
            msg = parse_telemetry(payload, self.features)
            x = features_from_mapping(msg["features"], self.features)  # trained order, finite check
        except (InvalidMessage, KeyError, ValueError) as e:
            self.counters["invalid"] += 1
            log.warning("rejected telemetry: %s", e)
            return None, []
        key = (msg["device_id"], msg["run_id"], msg["message_id"])
        if key in self.seen:  # QoS 1 may redeliver: idempotent handling per device/run/message
            self.counters["duplicates"] += 1
            return None, []
        self.seen[key] = None
        if len(self.seen) > self.max_seen:
            self.seen.popitem(last=False)

        src_ts = pd.Timestamp(msg["source_timestamp"])
        record = {k: msg[k] for k in ("run_id", "device_id", "message_id", "sequence", "source_timestamp", "sent_at")}
        record.update({"received_at": received_at, "features": msg["features"],
                       "model_version": self.meta["model_version"], "primary_budget": self.meta["primary_budget"]})
        alerts = []
        for m in MODELS:
            ts = time.perf_counter_ns()
            score = float(self.scorers[m](x)[0])
            model_ms = (time.perf_counter_ns() - ts) / 1e6
            th = self.thresholds[m]
            is_anom = bool(alarms(np.array([score]), th)[0])
            notify_db, active_db, policy_event = self.tracker.update(
                msg["run_id"], msg["device_id"], m, msg["sequence"], src_ts, is_anom)
            record[m] = {"score": score, "threshold": th, "is_anomaly": is_anom, "model_ms": model_ms,
                         "notify_raw": is_anom, "notify_debounce3": notify_db, "debounced_active": active_db,
                         "policy_event": policy_event}
            for policy, notify in (("raw", is_anom), ("debounce3", notify_db)):
                if notify:
                    alerts.append({"alert_id": alert_id(msg["run_id"], msg["device_id"], m, policy, msg["message_id"]),
                                   "run_id": msg["run_id"], "device_id": msg["device_id"],
                                   "message_id": msg["message_id"], "sequence": msg["sequence"],
                                   "source_timestamp": msg["source_timestamp"], "model": m, "policy": policy,
                                   "score": score, "threshold": th, "created_at": utc_now_iso()})
        record["processing_ms"] = (time.perf_counter_ns() - t0) / 1e6  # validation + both models + policy
        record["processed_at"] = utc_now_iso()
        self.counters["processed"] += 1
        return record, alerts


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the edge inference service")
    ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg, sc = load_config(), load_scenarios()
    svc = EdgeService(cfg, sc)
    m = sc["mqtt"]
    t = topics(m["topic_prefix"])
    client = make_client("edge")
    # Last will: the broker marks the service offline if it disappears without a clean disconnect.
    client.will_set(t["edge_status"], json.dumps({"status": "offline", "at": None}), qos=1, retain=True)
    stop = threading.Event()

    def on_connect(c, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("connect failed: %s", reason_code)
            return
        c.subscribe(t["telemetry"], qos=m["qos"])  # (re)subscribe after every reconnect
        c.publish(t["edge_status"], json.dumps({"status": "online", "at": utc_now_iso(),
                                                "model_version": svc.meta["model_version"]}), qos=1, retain=True)
        log.info("edge service connected; listening on %s", t["telemetry"])

    def on_disconnect(c, userdata, flags, reason_code, properties):
        if not stop.is_set():
            log.warning("disconnected (%s); paho will retry", reason_code)

    def on_message(c, userdata, msg):
        record, alerts = svc.handle(msg.payload)
        if record is None:
            return
        c.publish(t["inference"], json.dumps(record), qos=m["qos"], retain=False)
        for a in alerts:
            c.publish(t["alerts"], json.dumps(a), qos=m["qos"], retain=False)

    client.on_connect, client.on_disconnect, client.on_message = on_connect, on_disconnect, on_message
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set():
        try:
            client.connect(m["host"], m["port"], keepalive=30)
            break
        except OSError as e:
            log.error("broker unavailable at %s:%s (%s); retrying in 3 s", m["host"], m["port"], e)
            stop.wait(3)
    client.loop_start()
    try:
        while not stop.wait(30):
            log.info("counters %s", svc.counters)
    finally:
        try:
            client.publish(t["edge_status"], json.dumps({"status": "offline", "at": utc_now_iso()}), qos=1,
                           retain=True).wait_for_publish(2)
        except (RuntimeError, ValueError):
            pass
        client.loop_stop()
        client.disconnect()
        log.info("stopped; counters %s", svc.counters)


if __name__ == "__main__":
    main()
