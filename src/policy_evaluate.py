"""S3: raw vs 3-consecutive notification policy on the complete held-out test stream.

Uses the existing models and fixed March thresholds (no tuning) and the SAME
debounce state machine as the edge service (src/debounce.py). Notification counts are
not sample classification metrics; per-sample precision/recall stay in results/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.debounce import debounce_notifications
from src.evaluate import batched, observed_hours
from src.model_io import if_score, load_models, primary_threshold
from src.mqtt_common import load_scenarios
from src.preprocessing import chronological_split, label_events, load_dataset, load_intervals, to_feature_matrix
from src.thresholds import alarms

log = logging.getLogger(__name__)


def evaluate_policy(ts: pd.Series, labels: np.ndarray, notify: np.ndarray, intervals: pd.DataFrame,
                    hours: float) -> dict:
    outside = notify & (labels == "")
    events = []
    for iv in intervals.itertuples():
        m = labels == iv.event_id
        n = notify & m
        first = ts[n].iloc[0] if n.any() else None
        events.append({"event_id": iv.event_id, "notifications": int(n.sum()), "notified": bool(n.any()),
                       "first_notification": str(first) if first is not None else None,
                       "delay_from_onset_min": round((first - iv.start).total_seconds() / 60, 2) if first is not None else None})
    return {"notifications_total": int(notify.sum()),
            "notifications_inside_documented_intervals": int((notify & (labels != "")).sum()),
            "notifications_outside_documented_intervals": int(outside.sum()),
            "outside_notifications_per_observed_hour": float(outside.sum() / hours),
            "events_notified": int(sum(e["notified"] for e in events)),
            "events_missed": [e["event_id"] for e in events if not e["notified"]],
            "events": events}


def main() -> None:
    ap = argparse.ArgumentParser(description="S3 offline policy comparison on the full test stream")
    ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg, sc = load_config(), load_scenarios()
    meta, iforest, baseline = load_models(cfg)
    k, gap = sc["policy"]["debounce_consecutive"], sc["policy"]["debounce_max_gap_seconds"]
    test = chronological_split(load_dataset(cfg), cfg["split"])["test"]
    intervals = load_intervals(resolve(cfg["data"]["failure_intervals"]))
    ts = test.timestamp.reset_index(drop=True)
    labels = label_events(ts, intervals).to_numpy()
    hours = observed_hours(ts, cfg["data"]["gap_threshold_seconds"])
    X = to_feature_matrix(test, meta["features"])
    scores = {"iforest": batched(lambda b: if_score(iforest, b), X), "baseline": batched(baseline.score, X)}

    out = {"scope": "complete held-out test stream (Apr-Sep 2020), offline, same policy code as edge service",
           "rows": int(len(test)), "observed_hours": round(hours, 2), "threshold_budget": meta["primary_budget"],
           "policy": {"debounce_consecutive": k, "max_gap_seconds": gap, "note": sc["policy"]["note"]}, "models": {}}
    rows = []
    for m, s in scores.items():
        raw = alarms(s, primary_threshold(meta, m))
        db = debounce_notifications(ts, raw, k, gap)
        res = {"raw": evaluate_policy(ts, labels, raw, intervals, hours),
               "debounce3": evaluate_policy(ts, labels, db, intervals, hours)}
        r, d = res["raw"]["notifications_total"], res["debounce3"]["notifications_total"]
        res["reduction_percent"] = round(100 * (1 - d / r), 2) if r else None
        out["models"][m] = res
        for p in ("raw", "debounce3"):
            e = res[p]
            rows.append({"model": m, "policy": p, "notifications": e["notifications_total"],
                         "inside_intervals": e["notifications_inside_documented_intervals"],
                         "outside_intervals": e["notifications_outside_documented_intervals"],
                         "outside_per_observed_hour": round(e["outside_notifications_per_observed_hour"], 3),
                         "events_notified": e["events_notified"],
                         **{f"{ev['event_id']}_delay_min": ev["delay_from_onset_min"] for ev in e["events"]}})
    dst = resolve("results/integration")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "s3_policy_comparison.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(rows).to_csv(dst / "s3_policy_comparison.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print({m: out["models"][m]["reduction_percent"] for m in out["models"]})


if __name__ == "__main__":
    main()
