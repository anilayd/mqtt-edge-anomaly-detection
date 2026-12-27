"""Loading, labelling and splitting MetroPT-3 data.

The same `to_feature_matrix` function is used for training, offline evaluation
and (later) streaming inference so the feature order can never drift.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve

log = logging.getLogger(__name__)

ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
EXPECTED_COLUMNS = ["timestamp", *ANALOG, *DIGITAL]  # exact source spelling (incl. "DV_eletric")


def load_raw(csv_path: Path) -> pd.DataFrame:
    """Read the raw CSV, drop the unnamed index column, parse naive timestamps, sort."""
    df = pd.read_csv(csv_path)
    first = df.columns[0]
    if first.startswith("Unnamed") or first == "":
        df = df.rename(columns={first: "source_index"})
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")
    # Timestamps have no timezone in the source; we keep them naive (no tz invented).
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S")
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return df


@lru_cache(maxsize=8)
def _sha256(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_fingerprint(path: Path) -> dict:
    """Content fingerprint of a source file (size + SHA-256; hashed once per process)."""
    st = Path(path).stat()
    return {"bytes": st.st_size, "sha256": _sha256(str(path), st.st_size, st.st_mtime_ns)}


def _cache_meta_path(parquet: Path) -> Path:
    return parquet.with_name(parquet.name + ".source.json")


def load_dataset(cfg: dict, use_cache: bool = True) -> pd.DataFrame:
    """Load the parsed dataset, rebuilding the parquet cache if the source CSV changed."""
    raw = resolve(cfg["data"]["raw_csv"])
    parquet = resolve(cfg["data"]["processed_parquet"])
    meta_path = _cache_meta_path(parquet)
    fp = source_fingerprint(raw)
    if use_cache and parquet.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == fp:
            return pd.read_parquet(parquet)
        log.info("Source CSV changed since caching; rebuilding %s", parquet)
    df = load_raw(raw)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet, index=False)
    meta_path.write_text(json.dumps(fp))
    log.info("Cached %d rows to %s", len(df), parquet)
    return df


def load_intervals(path: Path) -> pd.DataFrame:
    iv = pd.read_csv(path)
    iv["start"] = pd.to_datetime(iv["start"])
    iv["end"] = pd.to_datetime(iv["end"])
    if (iv["end"] < iv["start"]).any():
        raise ValueError("Interval with end before start")
    if iv["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id in failure intervals")
    iv = iv.sort_values("start").reset_index(drop=True)
    if (iv["start"].iloc[1:].to_numpy() <= iv["end"].iloc[:-1].to_numpy()).any():
        raise ValueError("Failure intervals overlap")
    return iv


def label_events(timestamps: pd.Series, intervals: pd.DataFrame) -> pd.Series:
    """Return the event_id for each timestamp inside an interval (inclusive bounds), else ''.

    Labels are a proxy: outside an interval means 'no documented failure', not 'healthy'.
    """
    ts = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    labels = pd.Series("", index=ts.index, dtype=object)
    for row in intervals.itertuples():
        mask = (ts >= row.start) & (ts <= row.end)
        labels[mask] = row.event_id
    return labels


SPLITS = ("train", "calib", "test")


def validate_split_bounds(split_cfg: dict) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Parse split windows and require start <= end and strictly increasing, non-overlapping windows."""
    bounds = {n: (pd.Timestamp(split_cfg[f"{n}_start"]), pd.Timestamp(split_cfg[f"{n}_end"])) for n in SPLITS}
    for n, (start, end) in bounds.items():
        if end < start:
            raise ValueError(f"{n} split ends before it starts")
    for a, b in zip(SPLITS, SPLITS[1:]):
        if bounds[b][0] <= bounds[a][1]:
            raise ValueError(f"{a} and {b} split windows overlap or are out of order")
    return bounds


def chronological_split(df: pd.DataFrame, split_cfg: dict) -> dict[str, pd.DataFrame]:
    """Split by inclusive date windows. No shuffling; deterministic."""
    out = {}
    for name, (start, end) in validate_split_bounds(split_cfg).items():
        out[name] = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)].reset_index(drop=True)
    return out


def validate_features(X: np.ndarray) -> np.ndarray:
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or infinite values")
    return X


def features_from_mapping(values: dict, features: list[str]) -> np.ndarray:
    """Build a 1-row matrix from a {name: value} mapping (e.g. an MQTT message) in trained order."""
    missing = [f for f in features if f not in values]
    if missing:
        raise KeyError(f"Missing feature values: {missing}")
    return validate_features(np.array([[float(values[f]) for f in features]], dtype=np.float64))


def to_feature_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Select features in the exact trained order and reject missing / non-finite values."""
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    return validate_features(df.loc[:, features].to_numpy(dtype=np.float64))


def sample_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Deterministic random sample (kept in chronological order)."""
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed).sort_values("timestamp", kind="stable")


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse raw CSV and cache it as parquet")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config) if args.config else load_config()
    df = load_dataset(cfg, use_cache=False)
    log.info("Rows: %d, range %s -> %s", len(df), df.timestamp.min(), df.timestamp.max())


if __name__ == "__main__":
    main()
