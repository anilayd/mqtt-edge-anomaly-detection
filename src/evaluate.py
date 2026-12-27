"""Evaluate both detectors on the held-out chronological test period (Apr-Sep 2020).

Thresholds are read from models/model_meta.json (fixed on March data before this
script runs). Labels come from documented failure intervals and are proxies.
"""
from __future__ import annotations

import argparse
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from src.config import load_config, resolve
from src.preprocessing import chronological_split, label_events, load_dataset, load_intervals, to_feature_matrix
from src.model_io import if_score, load_models
from src.thresholds import alarms

log = logging.getLogger(__name__)
BATCH = 200_000


def safe_div(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def sample_metrics(y: np.ndarray, scores: np.ndarray, pred: np.ndarray, observed_hours: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if precision is not None and recall is not None else None)
    both = len(np.unique(y)) == 2
    return {
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": precision, "recall": recall, "f1": f1,
        "false_positive_rate": safe_div(fp, fp + tn),
        "roc_auc": float(roc_auc_score(y, scores)) if both else None,
        "pr_auc_average_precision": float(average_precision_score(y, scores)) if both else None,
        "alarms_total": int(pred.sum()),
        "alarms_per_observed_hour": safe_div(pred.sum(), observed_hours),
        "false_alarms_per_observed_hour_outside_events": safe_div(fp, observed_hours),
    }


def event_metrics(test: pd.DataFrame, labels: pd.Series, pred: np.ndarray, intervals: pd.DataFrame) -> list[dict]:
    rows = []
    for iv in intervals.itertuples():
        m = (labels == iv.event_id).to_numpy()
        ts = test.timestamp[m]
        p = pred[m]
        first_alarm = ts[p].min() if p.any() else None
        first_obs = ts.min() if m.any() else None
        rows.append({
            "event_id": iv.event_id,
            "observed_samples": int(m.sum()),
            "alarm_samples": int(p.sum()),
            "alarm_rate": safe_div(p.sum(), m.sum()),
            "any_alarm": bool(p.any()),
            "first_observation": str(first_obs) if first_obs is not None else None,
            "first_alarm": str(first_alarm) if first_alarm is not None else None,
            # Delay from documented onset; null if no alarm. Delay from first observed
            # sample is also given because data may be missing at onset.
            "delay_from_onset_min": round((first_alarm - iv.start).total_seconds() / 60, 2) if first_alarm is not None else None,
            "delay_from_first_observation_min": round((first_alarm - first_obs).total_seconds() / 60, 2) if first_alarm is not None else None,
        })
    return rows


def observed_hours(ts: pd.Series, gap_s: float) -> float:
    """Sum of sampling intervals, ignoring gaps larger than the gap threshold."""
    dt = ts.diff().dt.total_seconds().dropna()
    return float(dt[dt <= gap_s].sum()) / 3600


def batched(fn, X: np.ndarray) -> np.ndarray:
    return np.concatenate([fn(X[i:i + BATCH]) for i in range(0, len(X), BATCH)])


def plot_timeline(test, scores, thresholds, intervals, out):
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    s = pd.DataFrame({"timestamp": test.timestamp, **scores}).set_index("timestamp")
    hourly_max = s.resample("1h").max()
    for ax, method in zip(axes, ["iforest", "baseline"]):
        ax.plot(hourly_max.index, hourly_max[method], lw=0.5, color="#33658a", label="hourly max score")
        ax.axhline(thresholds[method], color="black", ls="--", lw=0.8, label="1% calib. threshold")
        for iv in intervals.itertuples():
            ax.axvspan(iv.start, iv.end, color="#d1495b", alpha=0.35)
        ax.set_ylabel(method)
        if method == "baseline":
            ax.set_yscale("log")
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_title("Test-period anomaly scores (red = documented failure intervals)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_curves(y, scores, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        axes[0].plot(fpr, tpr, label=method)
        axes[1].plot(r, p, label=method)
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[0].set(xlabel="FPR", ylabel="TPR", title="ROC (test)")
    axes[1].axhline(y.mean(), color="k", ls=":", lw=0.8, label="prevalence")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate detectors on the test period")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config) if args.config else load_config()
    res = resolve(cfg["paths"]["results_dir"])
    meta, model, baseline = load_models(cfg)  # validated against config + dataset fingerprint
    feats = meta["features"]

    intervals = load_intervals(resolve(cfg["data"]["failure_intervals"]))
    test = chronological_split(load_dataset(cfg), cfg["split"])["test"]
    labels = label_events(test.timestamp, intervals)
    y = (labels != "").to_numpy().astype(int)
    X = to_feature_matrix(test, feats)
    scores = {"iforest": batched(lambda b: if_score(model, b), X), "baseline": batched(baseline.score, X)}
    hours = observed_hours(test.timestamp, cfg["data"]["gap_threshold_seconds"])

    primary = str(meta["primary_budget"])
    out = {"test_window": [str(test.timestamp.min()), str(test.timestamp.max())], "test_rows": int(len(test)),
           "positive_rows": int(y.sum()), "prevalence": float(y.mean()), "observed_hours": round(hours, 2),
           "primary_budget": meta["primary_budget"], "threshold_rule": meta["threshold_rule"], "methods": {}}
    comp_rows, event_rows = [], []
    for method, s in scores.items():
        out["methods"][method] = {}
        for budget, th in meta["thresholds"][method].items():
            pred = alarms(s, th["threshold"])
            sm = sample_metrics(y, s, pred, hours)
            ev = event_metrics(test, labels, pred, intervals)
            sm.update({"threshold": th["threshold"], "calib_alarm_rate": th["calib_alarm_rate"],
                       "test_ties_at_threshold": int((s == th["threshold"]).sum()),
                       "events_detected": int(sum(e["any_alarm"] for e in ev)), "events_total": len(ev)})
            out["methods"][method][budget] = {"sample_metrics": sm, "events": ev}
            comp_rows.append({"method": method, "budget": float(budget), "primary": budget == primary, **sm})
            event_rows += [{"method": method, "budget": float(budget), **e} for e in ev]

    (res / "metrics.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(comp_rows).to_csv(res / "metrics_comparison.csv", index=False)
    pd.DataFrame(event_rows).to_csv(res / "event_metrics.csv", index=False)
    if not args.no_plots:
        th1 = {m: meta["thresholds"][m][primary]["threshold"] for m in scores}
        plot_timeline(test, scores, th1, intervals, res / "figures" / "test_score_timeline.png")
        plot_curves(y, scores, res / "figures" / "roc_pr_curves.png")

    cols = ["method", "budget", "precision", "recall", "f1", "false_positive_rate", "roc_auc",
            "pr_auc_average_precision", "alarms_per_observed_hour", "events_detected"]
    print(pd.DataFrame(comp_rows)[cols].to_string(index=False))
    print(pd.DataFrame([r for r in event_rows if str(r["budget"]) == primary]).drop(columns=["first_observation"]).to_string(index=False))


if __name__ == "__main__":
    main()
