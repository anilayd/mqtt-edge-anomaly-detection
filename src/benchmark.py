"""Model-only inference latency on this computer (no MQTT, no network).

Measures one-sample-at-a-time scoring (the streaming case) with warm-up and
repeated calls timed by time.perf_counter_ns, plus a separate batch throughput.
These numbers describe a laptop, not embedded edge hardware.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import time

import numpy as np
import sklearn

from src.config import load_config, resolve
from src.model_io import if_score, load_models
from src.preprocessing import chronological_split, load_dataset, to_feature_matrix

log = logging.getLogger(__name__)


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def hardware_info() -> dict:
    """Detect CPU model and RAM at runtime (macOS sysctl, Linux /proc; None if unavailable)."""
    cpu, mem = None, None
    if platform.system() == "Darwin":
        cpu = _sysctl("machdep.cpu.brand_string")
        mem_b = _sysctl("hw.memsize")
        mem = int(mem_b) if mem_b and mem_b.isdigit() else None
    elif platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), None)
            with open("/proc/meminfo") as f:
                kb = next((int(l.split()[1]) for l in f if l.startswith("MemTotal")), None)
                mem = kb * 1024 if kb else None
        except OSError:
            pass
    return {"machine": platform.machine(), "system": platform.platform(), "cpu_model": cpu or platform.processor() or None,
            "logical_cpus": os.cpu_count(), "memory_gib": round(mem / 2**30, 1) if mem else None}


def time_single(fn, X: np.ndarray, warmup: int, repeats: int) -> dict:
    for i in range(warmup):
        fn(X[i % len(X)][None, :])
    t = np.empty(repeats)
    for i in range(repeats):
        row = X[i % len(X)][None, :]
        t0 = time.perf_counter_ns()
        fn(row)
        t[i] = time.perf_counter_ns() - t0
    ms = t / 1e6
    return {"n": repeats, "warmup": warmup, "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)), "mean_ms": float(ms.mean()), "max_ms": float(ms.max())}


def time_batch(fn, X: np.ndarray) -> dict:
    fn(X[:1000])
    t0 = time.perf_counter_ns()
    fn(X)
    sec = (time.perf_counter_ns() - t0) / 1e9
    return {"rows": len(X), "seconds": sec, "rows_per_second": len(X) / sec}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark model-only inference latency")
    ap.add_argument("--config", default=None)
    ap.add_argument("--repeats", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=200)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config) if args.config else load_config()
    models_dir, res = resolve(cfg["paths"]["models_dir"]), resolve(cfg["paths"]["results_dir"])
    meta, model, baseline = load_models(cfg)
    v = meta["model_version"]

    test = chronological_split(load_dataset(cfg), cfg["split"])["test"]
    X = to_feature_matrix(test.sample(n=100_000, random_state=cfg["seed"]), meta["features"])
    fns = {"iforest": lambda b: if_score(model, b), "baseline": baseline.score}
    out = {
        "scope": "model-only scoring on local laptop; excludes MQTT, JSON parsing and network",
        "hardware": hardware_info(),
        "software": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__},
        "model_file_bytes": {m: (models_dir / f"{m}_{v}.joblib").stat().st_size for m in fns},
        "single_sample": {m: time_single(f, X, args.warmup, args.repeats) for m, f in fns.items()},
        "batch": {m: time_batch(f, X) for m, f in fns.items()},
    }
    (res / "latency.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("model_file_bytes", "single_sample", "batch")}, indent=1))


if __name__ == "__main__":
    main()
