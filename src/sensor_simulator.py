"""Virtual sensor: replays real MetroPT-3 rows over MQTT in chronological order.

Pacing ("time-scaled mode"): the wait before each message is the real source-time
difference to the previous row divided by `speed`, capped at `max_gap_wait` seconds so
that hours-long data gaps do not stall a demo. Source timestamps are never changed;
the cap only shortens waiting time. This is an accelerated historical replay, not live
physical telemetry.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import signal
import time
import uuid
from typing import Callable

import pandas as pd

from src.config import load_config
from src.model_io import load_models
from src.mqtt_common import build_telemetry, load_scenarios, make_client, topics
from src.preprocessing import load_dataset, to_feature_matrix

log = logging.getLogger(__name__)
ACK_TIMEOUT_S = 5.0


def positive_speed(value) -> float:
    """Replay speed must be a finite number > 0 (usable as an argparse type)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"replay speed must be a number, got {value!r}") from None
    if isinstance(value, bool) or not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"replay speed must be finite and > 0, got {value!r}")
    return v


def scenario_rows(cfg: dict, start: str, end: str, max_messages: int | None = None) -> pd.DataFrame:
    """Real rows in [start, end] (inclusive), chronological; features validated as finite."""
    df = load_dataset(cfg)
    w = df[(df.timestamp >= pd.Timestamp(start)) & (df.timestamp <= pd.Timestamp(end))].reset_index(drop=True)
    if max_messages:
        w = w.head(max_messages)
    to_feature_matrix(w, cfg["features"])  # raises on NaN/inf
    return w


def replay(rows: pd.DataFrame, features: list[str], run_id: str, speed: float, max_gap_wait: float,
           sc: dict, on_sent: Callable[[str, int], None] | None = None,
           stop: Callable[[], bool] = lambda: False) -> dict:
    """Publish rows; returns attempted/acknowledged counts. `on_sent(message_id, t_ns)` is
    called right before each publish with a monotonic timestamp (used for latency)."""
    speed = positive_speed(speed)  # also guards direct calls
    m = sc["mqtt"]
    topic = topics(m["topic_prefix"])["telemetry"]
    client = make_client("replay")
    client.connect(m["host"], m["port"], keepalive=30)
    client.loop_start()
    stats = {"run_id": run_id, "attempted": 0, "acknowledged": 0, "failed": 0, "interrupted": False}
    t_wall0 = time.monotonic()
    try:
        prev_src = None
        next_due = time.monotonic()
        for seq, row in enumerate(rows.itertuples(index=False), start=1):
            if stop():
                stats["interrupted"] = True
                break
            src = row.timestamp
            if prev_src is not None:
                delta = (src - prev_src).total_seconds()
                next_due += min(delta / speed, max_gap_wait)
            prev_src = src
            sleep = next_due - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            msg = build_telemetry(run_id, seq, m["device_id"], src.isoformat(),
                                  {f: float(getattr(row, f)) for f in features})
            if on_sent:
                on_sent(msg["message_id"], time.perf_counter_ns())
            info = client.publish(topic, json.dumps(msg), qos=m["qos"], retain=False)
            stats["attempted"] += 1
            try:
                info.wait_for_publish(timeout=ACK_TIMEOUT_S)  # bounded wait = simple back-pressure
                acked = info.is_published()
            except (ValueError, RuntimeError) as e:  # e.g. broker connection lost
                log.warning("publish %s failed: %s", msg["message_id"], e)
                acked = False
            if acked:
                stats["acknowledged"] += 1
            else:
                stats["failed"] += 1
    finally:
        client.loop_stop()
        client.disconnect()
    stats["wall_seconds"] = round(time.monotonic() - t_wall0, 3)
    if len(rows):
        stats["source_first"] = rows.timestamp.iloc[0].isoformat()
        stats["source_last"] = rows.timestamp.iloc[min(stats["attempted"], len(rows)) - 1].isoformat() if stats["attempted"] else None
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a scenario window over MQTT (no result checks)")
    ap.add_argument("--scenario", required=True, choices=["S1", "S2"])
    ap.add_argument("--speed", type=positive_speed, default=None, help="finite factor > 0 (default from config)")
    ap.add_argument("--max-messages", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg, sc = load_config(), load_scenarios()
    load_models(cfg)  # fail early if model/config/dataset are inconsistent
    s = sc["scenarios"][args.scenario]
    rows = scenario_rows(cfg, s["start"], s["end"], args.max_messages)
    run_id = args.run_id or f"{args.scenario}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    stopping = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stopping.__setitem__("flag", True))
    log.info("Replaying %d real rows (%s .. %s) as run %s at %sx", len(rows), s["start"], s["end"], run_id,
             args.speed if args.speed is not None else s["replay_speed"])
    speed = args.speed if args.speed is not None else positive_speed(s["replay_speed"])
    stats = replay(rows, cfg["features"], run_id, speed, s["max_gap_wait_seconds"], sc,
                   stop=lambda: stopping["flag"])
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
