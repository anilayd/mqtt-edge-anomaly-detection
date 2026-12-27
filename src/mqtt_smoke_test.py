"""MQTT smoke test: publish one real MetroPT-3 telemetry row, receive it, score it.

Not the final edge service; it only proves broker connectivity, the telemetry JSON
contract and that a received message can be scored by the trained model.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from datetime import datetime, timezone

import paho.mqtt.client as mqtt

from src.config import load_config
from src.model_io import if_score, load_models, primary_threshold
from src.preprocessing import chronological_split, features_from_mapping, load_dataset
from src.thresholds import alarms

TOPIC = "industrial/metro-compressor-01/telemetry"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1883)
    args = ap.parse_args()
    cfg = load_config()
    meta, model, _ = load_models(cfg)
    row = chronological_split(load_dataset(cfg), cfg["split"])["test"].iloc[0]
    feats = meta["features"]
    payload = {"schema_version": 1, "device_id": "metro-compressor-01", "message_id": str(uuid.uuid4()),
               "source_timestamp": str(row.timestamp), "sent_at": None,
               "features": {f: float(row[f]) for f in feats}}

    got: dict = {}
    done, subscribed = threading.Event(), threading.Event()

    def on_subscribe(client, userdata, mid, reason_codes, properties):
        subscribed.set()

    def on_message(client, userdata, msg):
        got["recv_ns"] = time.perf_counter_ns()
        got["msg"] = json.loads(msg.payload)
        done.set()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"smoke-{uuid.uuid4().hex[:6]}")
    client.on_subscribe, client.on_message = on_subscribe, on_message
    client.connect(args.host, args.port)
    client.loop_start()
    client.subscribe(TOPIC, qos=1)
    if not subscribed.wait(5):
        raise SystemExit("subscribe failed")
    payload["sent_at"] = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter_ns()
    client.publish(TOPIC, json.dumps(payload), qos=1, retain=False).wait_for_publish(5)
    ok = done.wait(5)
    client.loop_stop()
    client.disconnect()
    if not ok:
        raise SystemExit("message not received")
    msg = got["msg"]
    if msg.get("message_id") != payload["message_id"]:
        raise SystemExit(f"message_id mismatch: sent {payload['message_id']}, received {msg.get('message_id')}")
    x = features_from_mapping(msg["features"], feats)  # same validation/order as training
    score = float(if_score(model, x)[0])
    th = primary_threshold(meta, "iforest")
    result = {"received_same_message_id": True,
              "pub_to_receive_ms_single_message": (got["recv_ns"] - t0) / 1e6,
              "source_timestamp": msg["source_timestamp"], "score": score, "threshold": th, "is_anomaly": bool(alarms(score, th))}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
