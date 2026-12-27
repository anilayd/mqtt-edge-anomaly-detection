"""Model persistence helpers shared by evaluation, benchmarking and (MQTT) inference.

Model metadata records a hash of the experiment settings that determine the model
and a fingerprint of the source dataset; loading refuses mismatching models.
Only load joblib files produced locally by src.train_model (joblib is not safe for
untrusted files).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from src.config import resolve
from src.preprocessing import source_fingerprint

MODEL_VERSION = "v1"
RELEVANT_CONFIG_KEYS = ("features", "split", "seed", "isolation_forest", "threshold")


def relevant_config_hash(cfg: dict) -> str:
    """Hash of config sections that change the model or thresholds (paths excluded)."""
    sub = {k: cfg[k] for k in RELEVANT_CONFIG_KEYS}
    intervals = resolve(cfg["data"]["failure_intervals"])
    sub["failure_intervals_sha256"] = hashlib.sha256(Path(intervals).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(sub, sort_keys=True).encode()).hexdigest()


def validate_model_meta(meta: dict, cfg: dict, dataset_fp: dict | None = None) -> None:
    """Raise ValueError if the saved model does not match the current config/dataset."""
    problems = []
    if meta.get("features") != cfg["features"]:
        problems.append("feature list/order differs from config")
    if meta.get("config_sha256") != relevant_config_hash(cfg):
        problems.append("experiment config (features/split/seed/model/threshold/intervals) changed since training")
    if dataset_fp is not None and meta.get("dataset_fingerprint") != dataset_fp:
        problems.append("source dataset fingerprint differs from the one used for training")
    if problems:
        raise ValueError("Model metadata validation failed: " + "; ".join(problems) + ". Re-run python -m src.train_model.")


def load_models(cfg: dict, check_dataset: bool = True):
    """Load validated (meta, iforest, baseline)."""
    models_dir = resolve(cfg["paths"]["models_dir"])
    meta = json.loads((models_dir / "model_meta.json").read_text())
    fp = source_fingerprint(resolve(cfg["data"]["raw_csv"])) if check_dataset else None
    validate_model_meta(meta, cfg, fp)
    v = meta["model_version"]
    return meta, joblib.load(models_dir / f"iforest_{v}.joblib"), joblib.load(models_dir / f"baseline_{v}.joblib")


def if_score(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Higher = more anomalous (negated sklearn score_samples)."""
    return -model.score_samples(X)


def primary_threshold(meta: dict, method: str) -> float:
    return float(meta["thresholds"][method][str(meta["primary_budget"])]["threshold"])
