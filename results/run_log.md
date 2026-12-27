# Run log

Some planning, report and handoff files named below are not part of this repository.

## 2026-11-29 — progress milestone
Environment: macOS 15 (Darwin 24.5), Apple M1 Pro 16 GB, Python 3.12.16 (Homebrew), packages in requirements.txt.

| Command | Outcome |
|---|---|
| `python -m src.audit` | OK (~25 s first run incl. parquet cache). 1,516,948 rows, 2020-02-01 00:00:00 → 2020-09-01 03:59:50, median Δt 10 s, 331 gaps > 60 s, 0 duplicates, 0 missing. Train/calib contain 0 documented-failure rows. |
| `python -m src.train_model` | OK. Baseline scales all from MAD; 1 % thresholds: baseline 3495.21, IF 0.71980; realised calib alarm rates 0.992 % / 0.998 %. |
| `python -m src.evaluate` | OK. 1 % budget — IF: P 0.574, R 0.643, F1 0.607, FPR 1.37 %, ROC-AUC 0.984, AP 0.462, 4/4 events. Baseline: P 0.003, R 0.001, F1 0.002, FPR 1.16 %, ROC-AUC 0.885, AP 0.102, 2/4 events. |
| `python -m src.benchmark` | OK. Single-sample median/p95: IF 2.72/3.04 ms, baseline 0.005/0.005 ms (n=2000, warm-up 200). Batch IF ≈ 332k rows/s. |
| `pytest -q` | 8 passed. |
| `python reports/build_pdf.py` | OK, 1-page PDF. |

Reference metadata (5 papers) verified via Crossref DOI lookups; abstracts checked via Crossref/OpenAlex.
Two shortlisted Elsevier papers (procs.2024.01.034, aej.2023.12.065) could not be read (publisher blocked fetch) and are not cited.

### Optional (P1) — MQTT smoke test
`docker compose up -d` (eclipse-mosquitto:2, bound to 127.0.0.1:1883) then `python -m src.mqtt_smoke_test`:
one real telemetry row (2020-04-01 00:00:09) published with QoS 1 and received with the same message_id; scored by
the IF model (score 0.5060 < threshold 0.7198, not anomalous). Single-message publish→receive time 1.9 ms — one
sample only, NOT a latency evaluation. Broker stopped afterwards with `docker compose down`.

## 2026-11-29 — review fixes (Phase 1 report, Phase 2 code)
Report: drift claim softened, "4/4" qualified, baseline explanation framed as interpretation, StandardScaler
omission and MAD fallback documented, PR-AUC renamed AP, calibration alarm rates (0.992 % / 0.998 %) and
confusion counts added, architecture diagram added (implemented vs smoke-tested vs planned). All numbers
re-checked against results/*.json and models/model_meta.json. PDF: 1 page, checked visually.

Code: parquet cache invalidation (source fingerprint), model metadata validation (config hash + dataset
fingerprint), split/interval overlap checks, runtime hardware detection in benchmark, pytest.ini, shared
inference helpers (`src/model_io.py`), MQTT smoke test fails on message_id mismatch. 16 new tests.

Re-run: `python -m src.audit`, `python -m src.train_model`, `python -m src.evaluate --no-plots`, `python -m src.benchmark` (x3).
- data_audit.json, event_coverage.csv, metrics.json, metrics_comparison.csv, event_metrics.csv: byte-identical to previous run.
- iforest_v1.joblib and baseline_v1.joblib: identical SHA-256; thresholds and baseline parameters identical.
  model_meta.json gained `config_sha256` and `dataset_fingerprint` (replaces `config_sha256_12`).
- Latency varies run to run (no result error): IF single-sample median/p95 over four runs 2.72/3.04, 2.97/3.82,
  2.99/3.67, 3.00/3.33 ms; results/latency.json holds the last run. Baseline 0.005/0.005 ms in every run.
  Hardware now auto-detected: Apple M1 Pro, 8 logical CPUs, 16.0 GiB, macOS 15.5 arm64.
- `pytest`: 24 passed. MQTT smoke test (Docker Mosquitto, loopback) passed again; broker stopped afterwards.

## 2026-11-29 — progress report simplified (instructor: ~1 page on work done)
Removed the related-work section and the bibliography from the progress report; kept a MetroPT-3 source
note; added the Isolation Forest rationale; redrew the architecture diagram (implemented / smoke-tested /
planned). Related work and the verified references moved to reports/literature_notes.md for the final report.
No experiments were re-run and no models were retrained; all numbers are unchanged. PDF: 1 A4 page, 9.3 pt body, checked visually.

## 2026-12-10 — final prototype (FINAL_PROJECT_PLAN.md)
Phase A: `pytest` 24 passed; offline artifacts (results/*.json|csv, models/*) SHA-256 recorded; Docker 20.10.12,
Mosquitto 2.1.4 via `docker compose up -d`. Installed streamlit 1.68.0 (altair 6.4.0).

New: src/{mqtt_common,sensor_simulator,edge_service,debounce,collector,run_scenario,policy_evaluate,integration_figures}.py,
dashboard/app.py, config/scenarios.json, tests/{test_mqtt_common,test_debounce,test_collector,test_scenarios,test_edge_service}.py,
tests/integration/test_broker.py, docs/{DEMO_GUIDE,TECHNICAL_HANDOFF,PRESENTATION_FACTS}.md.

Scenario windows chosen from data before any scoring: S1 2020-04-03 06:00–11:59:59 (first window meeting the rule in
scenarios.json), S2 2020-06-05 08:00–14:00 (E3 onset). Both windows: 2,179 rows, max gap 10 s.

Runs (services: edge_service + collector running; `python -m src.run_scenario ...`):
| run_id | label | speed | sent/acked/received/stored | parity | e2e median/p95 ms |
|---|---|---|---|---|---|
| S2-20261210-122750-237f | smoke | 1000 | 60/60/60/60 | exact | 33.0/100.6 |
| S1-20261210-122907-8538 | demo-100x | 100 | 2179/2179/2179/2179 | exact | 19.7/37.8 |
| S2-20261210-123254-206c | demo-100x | 100 | 2179/2179/2179/2179 | exact | 18.8/36.3 |
| S1-20261210-123641-96f0 | latency-10x | 10 | 200/200/200/200 | exact | 23.3/38.4 |
| S1-20261210-124004-45ef | latency-1000x | 1000 | 2179/2179/2179/2179 | exact | 24.7/46.0 |
| S1-20261210-124218-bda0 | broker-restart-test | 20 | 300/298/297/297 | exact (297) | 21.0/36.1 — INCOMPLETE by design |
A first broker-restart attempt crashed the publisher (`is_published()` raises when disconnected); fixed in
sensor_simulator.replay, then re-run (row above). Edge service and collector reconnected on their own.

`python -m src.policy_evaluate` (S3): IF raw 33,560 → 3-consecutive 265 notifications (−99.21 %), 4/4 events;
MAD raw 12,118 → 360 (−97.03 %), events 2/4 → 1/4. IF raw totals equal results/metrics.json (consistency check).
`python -m src.integration_figures`: 4 figures. Dashboard checked in browser against DB values; 3 screenshots saved.
Final checks: `pytest` 61 passed (3 deselected); `pytest -m integration` 3 passed; offline artifacts byte-identical
to Phase A (no retraining).

## 2026-12-10 (afternoon) — stabilization pass after code review
Changes: run_scenario validation (`validate_run`: delivery, score parity, flag parity, MQTT notification counts,
SQLite persistence; waits for trailing alerts/persistence; non-zero exit on failure; `validation` block in
summary.json; `validated` column in runs_index.csv, older rows empty); replay speed must be finite and > 0
(`positive_speed`, CLI and `replay`); telemetry timestamps: source_timestamp naive, sent_at timezone-aware,
malformed rejected; edge duplicate key now (device_id, run_id, message_id); dashboard "Follow latest run" option
(manual historical selection kept; `?run=` disables follow). New tests: tests/test_stabilization.py (30).

Results: `pytest` 91 passed, 3 deselected; `pytest -m integration` 3 passed. `--speed 0` and `--speed nan` rejected by CLI.
Rehearsal at 1000x (edge_service + collector + dashboard running):
| run_id | sent/received/stored | validation | IF raw/db3 | MAD raw | e2e median/p95 ms |
|---|---|---|---|---|---|
| S1-20261210-161153-9aa6 | 2179/2179/2179 | passed (5/5) | 4/0 | 16 | 26.8/47.8 |
| S2-20261210-161225-d50e | 2179/2179/2179 | passed (5/5) | 1448/1 | 6 | 25.3/47.2 |
S2 E3 delays 0.73 / 1.88 min (unchanged). Dashboard followed the S2 run automatically while receiving; manual
`?run=` selection verified. `python -m src.policy_evaluate` → S3 json/csv byte-identical. Offline artifacts
(results/*.json|csv, models/*) byte-identical; no retraining.
