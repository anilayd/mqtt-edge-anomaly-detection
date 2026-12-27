"""Presentation figures from ACTUAL integration result files (no synthetic values)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config, resolve
from src.preprocessing import load_intervals

OUT = resolve("results/integration/figures")


def latest(label: str, scenario: str) -> pd.Series:
    idx = pd.read_csv(resolve("results/integration/runs_index.csv"))
    sel = idx[(idx.label == label) & (idx.scenario == scenario) & (idx.complete)]
    if sel.empty:
        raise SystemExit(f"no complete run with label {label} for {scenario}")
    return sel.iloc[-1]


def timeline(scenario: str, run: pd.Series, intervals: pd.DataFrame) -> None:
    d = resolve(run.summary).parent
    s = json.loads((d / "summary.json").read_text())
    r = pd.read_csv(d / "online_records.csv", parse_dates=["source_timestamp"])
    th = s["detection"]
    meta = json.loads(resolve("models/model_meta.json").read_text())
    thr = {m: meta["thresholds"][m][str(meta["primary_budget"])]["threshold"] for m in ("iforest", "baseline")}
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    for ax, m, title in ((axes[0], "iforest", "Isolation Forest"), (axes[1], "baseline", "Robust MAD baseline")):
        ax.plot(r.source_timestamp, r[f"{m}_score"], lw=0.7, color="#33658a", label="score")
        ax.axhline(thr[m], color="black", ls="--", lw=0.9, label="threshold (1% March budget)")
        a = r[r[f"{m}_anomaly"]]
        ax.scatter(a.source_timestamp, a[f"{m}_score"], s=6, color="#d1495b", label="raw alarm", zorder=3)
        n = r[r[f"{m}_notify_debounce3"]]
        ax.scatter(n.source_timestamp, n[f"{m}_score"], s=60, marker="v", color="#edae49",
                   edgecolor="black", label="3-consecutive notification", zorder=4)
        lo, hi = r.source_timestamp.min(), r.source_timestamp.max()
        for iv in intervals.itertuples():
            if iv.end >= lo and iv.start <= hi:
                ax.axvspan(max(iv.start, lo), min(iv.end, hi), color="#d1495b", alpha=0.12,
                           label=f"documented {iv.event_id} (approx.)")
        if m == "baseline":
            ax.set_yscale("symlog")
        ax.set_ylabel(title)
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_title(f"{scenario}: {s['title']} — MQTT replay run {s['run_id']} "
                      f"({s['delivery']['unique_inference_received']} messages, {s['replay_speed']:g}x)", fontsize=10)
    axes[1].set_xlabel("Source time (2020 dataset)")
    fig.tight_layout()
    fig.savefig(OUT / f"{scenario}_score_timeline.png", dpi=130)
    plt.close(fig)


def policy_chart() -> None:
    df = pd.read_csv(resolve("results/integration/s3_policy_comparison.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m, title in ((axes[0], "iforest", "Isolation Forest"), (axes[1], "baseline", "Robust MAD baseline")):
        d = df[df.model == m].set_index("policy")
        x = range(len(d))
        ax.bar([i - 0.2 for i in x], d.inside_intervals, 0.4, label="inside documented intervals", color="#33658a")
        ax.bar([i + 0.2 for i in x], d.outside_intervals, 0.4, label="outside documented intervals", color="#d1495b")
        ax.set_xticks(list(x), ["raw (every anomalous sample)", "3 consecutive"])
        ax.set_yscale("log")
        for i, p in enumerate(d.index):
            ax.text(i, max(d.inside_intervals[p], d.outside_intervals[p]) * 1.3,
                    f"events notified {d.events_notified[p]}/4", ha="center", fontsize=8)
        ax.set_title(f"{title}: notifications on full test stream", fontsize=10)
        ax.set_ylabel("notifications (log scale)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "S3_policy_comparison.png", dpi=130)
    plt.close(fig)


def latency_chart() -> None:
    model_only = json.loads(resolve("results/latency.json").read_text())["single_sample"]["iforest"]
    bars = [("IF model-only\n(offline benchmark)", model_only["median_ms"], model_only["p95_ms"])]
    s100 = json.loads((resolve(latest("demo-100x", "S1").summary)).read_text())
    e = s100["latency_ms"]["edge_processing_validation_plus_both_models"]
    bars.append(("Edge processing\n(validate + both models)", e["median"], e["p95"]))
    for label, name in (("latency-10x", "10x"), ("demo-100x", "100x"), ("latency-1000x", "1000x")):
        s = json.loads(resolve(latest(label, "S1").summary).read_text())
        p = s["latency_ms"]["publish_to_inference_receipt"]
        bars.append((f"MQTT publish → inference\nreceipt, {name} replay (n={p['n']})", p["median"], p["p95"]))
    fig, ax = plt.subplots(figsize=(10, 4))
    x = range(len(bars))
    ax.bar([i - 0.2 for i in x], [b[1] for b in bars], 0.4, label="median", color="#33658a")
    ax.bar([i + 0.2 for i in x], [b[2] for b in bars], 0.4, label="p95", color="#edae49")
    ax.set_xticks(list(x), [b[0] for b in bars], fontsize=8)
    ax.set_ylabel("milliseconds")
    ax.set_title("Latency on one laptop (Apple M1 Pro, Docker Mosquitto) — model-only vs end-to-end MQTT", fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "latency_comparison.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    intervals = load_intervals(resolve(cfg["data"]["failure_intervals"]))
    for sc in ("S1", "S2"):
        timeline(sc, latest("demo-100x", sc), intervals)
    policy_chart()
    latency_chart()
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
