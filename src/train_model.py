"""Fit baseline + Isolation Forest on February, calibrate thresholds on March.

Training data (Feb) is used for every fitted parameter; calibration data (Mar)
only selects alarm thresholds. Test data (Apr onwards) is not loaded here.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import joblib
from sklearn.ensemble import IsolationForest

from src.baseline import RobustBaseline
from src.config import load_config, resolve
from src.model_io import MODEL_VERSION, if_score, relevant_config_hash
from src.preprocessing import (chronological_split, label_events, load_dataset, load_intervals, sample_rows,
                               source_fingerprint, to_feature_matrix)
from src.thresholds import alarms, calibrate_threshold

log = logging.getLogger(__name__)

def main() -> None:
    ap = argparse.ArgumentParser(description="Train baseline and Isolation Forest")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config) if args.config else load_config()
    feats, seed = cfg["features"], cfg["seed"]
    models_dir = resolve(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(cfg)
    intervals = load_intervals(resolve(cfg["data"]["failure_intervals"]))
    parts = chronological_split(df, cfg["split"])
    train, calib = parts["train"], parts["calib"]
    del parts, df  # test split is never used in this script
    for name, part in (("train", train), ("calib", calib)):
        n_ev = int((label_events(part.timestamp, intervals) != "").sum())
        if n_ev:
            raise RuntimeError(f"{name} split contains {n_ev} documented failure rows")
    log.info("train=%d rows, calib=%d rows, both free of documented failures", len(train), len(calib))

    X_train_full = to_feature_matrix(train, feats)
    baseline = RobustBaseline(feats).fit(X_train_full)

    ifc = cfg["isolation_forest"]
    train_sample = sample_rows(train, ifc["train_sample_size"], seed)
    model = IsolationForest(n_estimators=ifc["n_estimators"], max_samples=ifc["max_samples"],
                            contamination="auto", random_state=seed, n_jobs=1)
    model.fit(to_feature_matrix(train_sample, feats))

    X_cal = to_feature_matrix(calib, feats)
    cal_scores = {"baseline": baseline.score(X_cal), "iforest": if_score(model, X_cal)}
    thresholds = {}
    for method, s in cal_scores.items():
        thresholds[method] = {}
        for b in cfg["threshold"]["sensitivity_budgets"]:
            t = calibrate_threshold(s, b)
            thresholds[method][str(b)] = {"threshold": t, "calib_alarm_rate": float(alarms(s, t).mean()),
                                         "calib_ties_at_threshold": int((s == t).sum())}

    joblib.dump(model, models_dir / f"iforest_{MODEL_VERSION}.joblib")
    joblib.dump(baseline, models_dir / f"baseline_{MODEL_VERSION}.joblib")
    meta = {
        "model_version": MODEL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": feats, "seed": seed, "config_sha256": relevant_config_hash(cfg),
        "dataset_fingerprint": source_fingerprint(resolve(cfg["data"]["raw_csv"])),
        "train_window": [str(train.timestamp.min()), str(train.timestamp.max())], "train_rows": len(train),
        "iforest_train_sample_rows": len(train_sample),
        "calib_window": [str(calib.timestamp.min()), str(calib.timestamp.max())], "calib_rows": len(calib),
        "iforest_params": {**ifc, "contamination": "auto (not used for thresholds)"},
        "baseline": {"median": baseline.median_.tolist(), "scale": baseline.scale_.tolist(),
                     "scale_source": baseline.scale_source_, "excluded": baseline.excluded},
        "primary_budget": cfg["threshold"]["primary_budget"],
        "threshold_rule": cfg["threshold"]["rule"],
        "thresholds": thresholds,
    }
    with open(models_dir / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log.info("baseline scale sources: %s", dict(zip(feats, baseline.scale_source_)))
    log.info("thresholds: %s", json.dumps(thresholds, indent=1))


if __name__ == "__main__":
    main()
