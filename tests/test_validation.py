"""Split-boundary, interval, parquet-cache and model-metadata validation tests."""
import json

import pandas as pd
import pytest

from src import model_io
from src.preprocessing import (EXPECTED_COLUMNS, chronological_split, features_from_mapping, load_dataset,
                               load_intervals, source_fingerprint, validate_split_bounds)

GOOD = {"train_start": "2020-02-01", "train_end": "2020-02-29 23:59:59",
        "calib_start": "2020-03-01", "calib_end": "2020-03-31 23:59:59",
        "test_start": "2020-04-01", "test_end": "2020-09-30 23:59:59"}


def test_valid_split_bounds_pass():
    assert list(validate_split_bounds(GOOD)) == ["train", "calib", "test"]


@pytest.mark.parametrize("change", [
    {"calib_start": "2020-02-29 23:59:59"},   # touches train end (inclusive) -> overlap
    {"calib_start": "2020-02-15"},            # overlaps train
    {"test_start": "2020-03-31"},             # overlaps calibration
    {"train_end": "2020-01-01"},              # ends before it starts
])
def test_overlapping_or_inverted_splits_rejected(change):
    with pytest.raises(ValueError):
        chronological_split(pd.DataFrame({"timestamp": pd.to_datetime([])}), {**GOOD, **change})


def test_overlapping_failure_intervals_rejected(tmp_path):
    p = tmp_path / "iv.csv"
    p.write_text("event_id,start,end\nE1,2020-04-01 00:00,2020-04-01 05:00\nE2,2020-04-01 05:00,2020-04-01 06:00\n")
    with pytest.raises(ValueError):
        load_intervals(p)


def test_features_from_mapping_order_and_validation():
    assert features_from_mapping({"b": 2, "a": 1}, ["a", "b"]).tolist() == [[1.0, 2.0]]
    with pytest.raises(KeyError):
        features_from_mapping({"a": 1}, ["a", "b"])
    with pytest.raises(ValueError):
        features_from_mapping({"a": float("nan")}, ["a"])


def _write_csv(path, value):
    row = ["2020-02-01 00:00:00"] + [str(value)] * (len(EXPECTED_COLUMNS) - 1)
    path.write_text("," + ",".join(EXPECTED_COLUMNS) + "\n0," + ",".join(row) + "\n")


def _cfg(tmp_path):
    return {"data": {"raw_csv": str(tmp_path / "raw.csv"), "processed_parquet": str(tmp_path / "p" / "d.parquet")}}


def test_parquet_cache_rebuilt_when_source_changes(tmp_path):
    cfg = _cfg(tmp_path)
    _write_csv(tmp_path / "raw.csv", 1.0)
    assert load_dataset(cfg)["TP2"].iloc[0] == 1.0
    assert load_dataset(cfg)["TP2"].iloc[0] == 1.0  # served from cache
    _write_csv(tmp_path / "raw.csv", 2.5)            # source changes
    assert load_dataset(cfg)["TP2"].iloc[0] == 2.5   # cache invalidated
    meta = json.loads((tmp_path / "p" / "d.parquet.source.json").read_text())
    assert meta == source_fingerprint(tmp_path / "raw.csv")


def _model_cfg(tmp_path):
    iv = tmp_path / "iv.csv"
    iv.write_text("event_id,start,end\nE1,2020-04-01 00:00,2020-04-01 05:00\n")
    return {"features": ["a", "b"], "split": GOOD, "seed": 42, "isolation_forest": {"n_estimators": 10},
            "threshold": {"primary_budget": 0.01}, "data": {"failure_intervals": str(iv)}}


def test_model_meta_validation(tmp_path):
    cfg = _model_cfg(tmp_path)
    fp = {"bytes": 1, "sha256": "x"}
    meta = {"features": ["a", "b"], "config_sha256": model_io.relevant_config_hash(cfg), "dataset_fingerprint": fp}
    model_io.validate_model_meta(meta, cfg, fp)  # matches -> no error
    with pytest.raises(ValueError, match="dataset"):
        model_io.validate_model_meta(meta, cfg, {"bytes": 1, "sha256": "y"})
    with pytest.raises(ValueError, match="config"):
        model_io.validate_model_meta(meta, {**cfg, "seed": 7}, fp)
    with pytest.raises(ValueError, match="feature"):
        model_io.validate_model_meta(meta, {**cfg, "features": ["b", "a"]}, fp)


def test_config_hash_ignores_paths_but_tracks_intervals(tmp_path):
    cfg = _model_cfg(tmp_path)
    h = model_io.relevant_config_hash(cfg)
    assert model_io.relevant_config_hash({**cfg, "paths": {"results_dir": "elsewhere"}}) == h
    with open(cfg["data"]["failure_intervals"], "a") as f:
        f.write("E2,2020-05-01 00:00,2020-05-01 01:00\n")
    assert model_io.relevant_config_hash(cfg) != h
