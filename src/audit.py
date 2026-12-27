"""Data audit: verify the CSV against the bundled description and save evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.preprocessing import ANALOG, DIGITAL, chronological_split, label_events, load_dataset, load_intervals

log = logging.getLogger(__name__)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def event_coverage(df: pd.DataFrame, intervals: pd.DataFrame, nominal_s: float, gap_s: float) -> pd.DataFrame:
    rows = []
    for iv in intervals.itertuples():
        sub = df[(df.timestamp >= iv.start) & (df.timestamp <= iv.end)]
        duration_s = (iv.end - iv.start).total_seconds()
        expected = duration_s / nominal_s + 1
        gaps = sub.timestamp.diff().dt.total_seconds()
        rows.append({
            "event_id": iv.event_id,
            "start": str(iv.start), "end": str(iv.end),
            "duration_h": round(duration_s / 3600, 2),
            "observed_samples": int(len(sub)),
            "expected_samples_at_nominal": int(expected),
            "coverage_ratio": round(len(sub) / expected, 4),
            "first_observation": str(sub.timestamp.min()) if len(sub) else None,
            "last_observation": str(sub.timestamp.max()) if len(sub) else None,
            "onset_missing_min": round((sub.timestamp.min() - iv.start).total_seconds() / 60, 2) if len(sub) else None,
            "internal_gaps_over_threshold": int((gaps > gap_s).sum()),
            "max_internal_gap_min": round(float(gaps.max()) / 60, 2) if len(sub) > 1 else None,
        })
    return pd.DataFrame(rows)


def plot_overview(df, intervals, out):
    daily = df.set_index("timestamp")[["TP2", "Reservoirs", "Motor_current", "Oil_temperature"]].resample("1h").mean()
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for ax, col in zip(axes, daily.columns):
        ax.plot(daily.index, daily[col], lw=0.5, color="#33658a")
        ax.set_ylabel(col)
        for iv in intervals.itertuples():
            ax.axvspan(iv.start, iv.end, color="#d1495b", alpha=0.35)
    axes[0].set_title("MetroPT-3 hourly means; red = documented failure intervals (approximate)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_normal_vs_event(df, labels, out):
    fig, axes = plt.subplots(1, len(ANALOG), figsize=(16, 3.5))
    is_event = labels != ""
    for ax, col in zip(axes, ANALOG):
        ax.boxplot([df.loc[~is_event, col], df.loc[is_event, col]], showfliers=False)
        ax.set_xticks([1, 2], ["no doc.\nfailure", "failure\ninterval"])
        ax.set_title(col, fontsize=9)
    fig.suptitle("Test period (Apr-Sep): analog signals outside vs inside documented intervals")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit MetroPT-3 CSV")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-checksum", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config) if args.config else load_config()
    res = resolve(cfg["paths"]["results_dir"])
    (res / "figures").mkdir(parents=True, exist_ok=True)
    raw = resolve(cfg["data"]["raw_csv"])
    gap_s = cfg["data"]["gap_threshold_seconds"]

    df = load_dataset(cfg)
    intervals = load_intervals(resolve(cfg["data"]["failure_intervals"]))
    labels = label_events(df.timestamp, intervals)

    dt = df.timestamp.diff().dt.total_seconds().dropna()
    nominal = float(dt.median())
    vc = dt.value_counts()
    gaps = dt[dt > gap_s]
    gap_idx = gaps.sort_values(ascending=False).head(10).index
    largest = [{"after": str(df.timestamp[i - 1]), "before": str(df.timestamp[i]),
                "gap_hours": round(dt[i] / 3600, 2)} for i in gap_idx]

    feats = ANALOG + DIGITAL
    values = df[feats].to_numpy(dtype=float)
    splits = chronological_split(df, cfg["split"])
    split_info = {}
    for name, part in splits.items():
        lab = label_events(part.timestamp, intervals)
        split_info[name] = {
            "rows": int(len(part)),
            "first": str(part.timestamp.min()), "last": str(part.timestamp.max()),
            "documented_failure_rows": int((lab != "").sum()),
            "events_present": sorted(set(lab[lab != ""])),
        }

    audit = {
        "source": {
            "file": str(raw.relative_to(resolve("."))),
            "bytes": raw.stat().st_size,
            "sha256": None if args.no_checksum else sha256(raw),
            "origin": "UCI Machine Learning Repository, MetroPT-3 dataset (id 791)",
        },
        "rows": int(len(df)),
        "columns": list(df.columns),
        "time_range": [str(df.timestamp.min()), str(df.timestamp.max())],
        "source_index_step_values": {str(k): int(v) for k, v in df["source_index"].diff().value_counts().head(5).items()}
            if "source_index" in df else None,
        "max_source_index": int(df["source_index"].max()) if "source_index" in df else None,
        "sampling_interval_seconds": {
            "median": nominal,
            "top_values": {str(k): int(v) for k, v in vc.head(8).items()},
            "share_equal_to_median": round(float((dt == nominal).mean()), 6),
        },
        "gaps_over_threshold": {"threshold_s": gap_s, "count": int(len(gaps)),
                                "total_hours": round(float(gaps.sum()) / 3600, 2), "largest": largest},
        "duplicate_timestamps": int(df.timestamp.duplicated().sum()),
        "missing_values": int(df[feats].isna().sum().sum()),
        "nonfinite_values": int((~np.isfinite(values)).sum()),
        "rows_per_month": {str(k): int(v) for k, v in df.groupby(df.timestamp.dt.to_period("M")).size().items()},
        "analog_stats": json.loads(df[ANALOG].describe().round(4).to_json()),
        "digital_unique_values": {c: sorted(map(float, df[c].unique()))[:10] for c in DIGITAL},
        "splits": split_info,
        "documented_failure_rows_total": int((labels != "").sum()),
        "documentation_claims": {"points": 15169480, "rate": "1 Hz", "period": "February-August 2020"},
    }
    with open(res / "data_audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    cov = event_coverage(df, intervals, nominal, gap_s)
    cov.to_csv(res / "event_coverage.csv", index=False)

    plot_overview(df, intervals, res / "figures" / "overview_event_shading.png")
    test = splits["test"]
    plot_normal_vs_event(test, label_events(test.timestamp, intervals), res / "figures" / "normal_vs_event_boxplots.png")

    log.info("rows=%d range=%s median_dt=%.1fs gaps>%ds=%d dup=%d missing=%d",
             audit["rows"], audit["time_range"], nominal, gap_s, len(gaps),
             audit["duplicate_timestamps"], audit["missing_values"])
    log.info("splits=%s", json.dumps(split_info))
    print(cov.to_string(index=False))


if __name__ == "__main__":
    main()
