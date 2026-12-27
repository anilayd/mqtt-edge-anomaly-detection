# Demo Guide — MQTT Edge AI Anomaly Detection

All commands run from the repository root (`final_project/`). They were tested on 10 Dec 2026 on macOS
(Apple M1 Pro), Python 3.12.16, Docker Desktop with `eclipse-mosquitto:2` (Mosquitto 2.1.4).

What the demo is: an **accelerated historical replay** of real MetroPT-3 measurements (2020) through a local
MQTT broker into a local "edge" inference service. It is not live physical telemetry and not an embedded device.

## 0. One-time setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The dataset must exist at `metropt+3+dataset/MetroPT3(AirCompressor).csv` and the trained models in `models/`
(already present; `python -m src.train_model` recreates them deterministically). Check everything once:

```bash
.venv/bin/python -m pytest
```

Expected: `91 passed, 3 deselected`. With the broker running: `.venv/bin/python -m pytest -m integration` → `3 passed`.

## 1. Start the services (four terminals, in this order)

Terminal 1 — broker (bound to 127.0.0.1 only):

```bash
docker compose up -d
```

Terminal 2 — edge inference service (loads both models once; wait for `listening on industrial/metro-compressor-01/telemetry`):

```bash
.venv/bin/python -m src.edge_service
```

Terminal 3 — collector (wait for `collector connected; writing to …/data/runtime/iot.db`):

```bash
.venv/bin/python -m src.collector
```

Terminal 4 — dashboard, then open http://127.0.0.1:8501:

```bash
.venv/bin/streamlit run dashboard/app.py --server.address 127.0.0.1
```

The sidebar shows `edge: online` and `collector: online` only when those services have reported it via MQTT.

## 2. Demo sequence (about 10 minutes)

Each command replays real rows, waits for every result and all trailing alerts, and writes
`results/integration/<scenario>/<run_id>/summary.json`. Run them in a fifth terminal. At 100x, 6 hours of
data takes about 3.6 minutes. Keep **Follow latest run** ticked in the dashboard sidebar: the new run appears
automatically while it is still being replayed.

A run counts as successful only if all five checks in `summary.json` → `validation.checks` pass:
`delivery_complete`, `score_parity`, `anomaly_flag_parity` (online = offline for every message),
`mqtt_notification_counts` (raw and 3-consecutive alerts received = expected from the same policy code) and
`sqlite_persistence` (every inference record and alert stored by the collector). The command prints
`scenario validation passed` and exits with code 0; otherwise it names the failed checks and exits non-zero.
Use `--no-collector` only if you deliberately run without the collector (persistence check is then skipped).
Replay speed must be a finite number > 0 (`--speed 0`, `nan`, `inf` are rejected).

**S1 — operation without documented failure** (2020-04-03 06:00–11:59:59):

```bash
.venv/bin/python -m src.run_scenario --scenario S1 --label demo-100x
```

What you should see (from the 10 Dec run): Motor_current shows regular loading/idle cycles; the IF score stays
mostly below the dashed threshold; **4 raw IF alarms, 0 three-consecutive notifications** out of 2,179 messages.

**S2 — documented air leak E3** (2020-06-05 08:00–14:00; E3 starts 10:00):

```bash
.venv/bin/python -m src.run_scenario --scenario S2 --label demo-100x
```

What you should see: before 10:00 normal cycles; right after 10:00 Motor_current stays high (compressor keeps
running), the IF score crosses the threshold and stays above it, the red E3 shading starts. First raw IF alarm
0.73 min and the single 3-consecutive notification 1.88 min after the documented onset (source time).
1,448 raw IF alarms vs **1** debounced notification.

**S3 — raw vs 3-consecutive policy** (full test stream, offline, same policy code):

```bash
.venv/bin/python -m src.policy_evaluate
```

Shows the table: IF raw 33,560 notifications vs 265 with the 3-consecutive rule (−99.2 %), still 4/4 events.
Figure: `results/integration/figures/S3_policy_comparison.png`. The S2 dashboard run shows the same contrast live.

**Recommended for the presentation: 1000x** (≈23 s per scenario; say clearly that it is a 1000x accelerated replay):

```bash
.venv/bin/python -m src.run_scenario --scenario S1 --speed 1000 --label demo-1000x
```

```bash
.venv/bin/python -m src.run_scenario --scenario S2 --speed 1000 --label demo-1000x
```

Rehearsal on 10 Dec 2026 (16:11–16:13), both runs **validation passed** (all five checks true):

| Run | Messages sent/received/stored | IF raw / 3-consec. | MAD raw | E3 first alarm / notification | Publish→inference median / p95 |
|---|---|---|---|---|---|
| `S1-20261210-161153-9aa6` | 2,179 / 2,179 / 2,179 | 4 / 0 | 16 | — | 26.8 / 47.8 ms |
| `S2-20261210-161225-d50e` | 2,179 / 2,179 / 2,179 | 1,448 / 1 | 6 | 0.73 / 1.88 min | 25.3 / 47.2 ms |

Both took 22.6 s wall time (≈96 messages/s, paced by the publisher waiting for each broker acknowledgement).
During S2 the dashboard (Follow latest run) switched to the new run by itself and showed it as "receiving".
`python -m src.policy_evaluate` re-run afterwards produced byte-identical S3 files.

## 3. Following the newest run vs opening an old one

- **Follow latest run** (sidebar checkbox, on by default): always shows the run with the most recently stored record.
- Untick it to pick any **historical run** from the list, or open one directly with
  `http://127.0.0.1:8501/?run=<run_id>` (add `&refresh=0` to stop auto-refresh). Run ids are listed in
  `results/integration/runs_index.csv`.

Each run has its own `run_id`, so old runs never mix with new ones; always check the run id shown on top.

## 4. Stop and clean up

Stop services with `Ctrl+C` in terminals 2–4 (they publish `offline` and exit cleanly), then:

```bash
docker compose down
```

Start the next demo with an empty dashboard (keeps the old database as a backup, never deletes it):

```bash
mv data/runtime/iot.db "data/runtime/iot_backup_$(date +%Y%m%d_%H%M%S).db"
```

(Stop the collector first; also move `iot.db-wal`/`iot.db-shm` if present.)

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `edge service is not online` from run_scenario | Start terminal 2 and wait for the `listening` line. |
| `broker unavailable … retrying` | `docker compose up -d`; check Docker Desktop is running; port 1883 free. |
| Dashboard says "No database yet" | Collector not started, or no run yet. |
| `Model metadata validation failed` | Config or dataset changed since training; restore them or run `python -m src.train_model`. |
| Run ends with `run incomplete` | Messages were lost (e.g. broker restarted). See `summary.json` → `delivery`. Re-run. |
| Port 8501 in use | add `--server.port 8502`. |

## 6. Which latency is which (say this precisely)

| Measured quantity | Where | What it includes | What it excludes |
|---|---|---|---|
| Model-only time | `results/latency.json`, dashboard "IF model-only time" | one Isolation Forest score call | everything else |
| Edge processing time | dashboard "Edge processing time", `summary.json` | JSON validation + both models + alert policy inside the edge service | MQTT transport |
| **Publish → inference receipt** | `summary.json` → `latency_ms.publish_to_inference_receipt` | publisher → broker → edge service → broker → back to the measuring process (same host, one monotonic clock) | SQLite write, dashboard |
| Database persistence | not measured as a latency | the collector's insert into SQLite (checked for completeness, not timed) | — |
| Dashboard rendering | not measured | Streamlit reads SQLite every 2 s (auto-refresh), so what you see can lag up to ~2 s plus render time | — |

Never call publish→inference receipt "dashboard latency", and never subtract historical source timestamps.

## 7. Fallback if the live demo fails

Show saved **real** results (and say they are saved, not live):

- Dashboard screenshots: `results/integration/screenshots/dashboard_S1_top.jpg`, `dashboard_S2_top.jpg`,
  `dashboard_S2_scores_notifications.jpg` (captured from the 10 Dec runs).
- Figures: `results/integration/figures/S1_score_timeline.png`, `S2_score_timeline.png`,
  `S3_policy_comparison.png`, `latency_comparison.png`.
- Numbers: rehearsal runs `results/integration/S1/S1-20261210-161153-9aa6/summary.json`,
  `results/integration/S2/S2-20261210-161225-d50e/summary.json`; 100x runs `results/integration/S1/S1-20261210-122907-8538/summary.json`,
  `results/integration/S2/S2-20261210-123254-206c/summary.json`, `results/integration/s3_policy_comparison.csv`.
