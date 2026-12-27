# MQTT-Based Edge AI Anomaly Detection for Industrial IoT Systems (CMP764)

**Anıl Aydın** · CMP764 Next Generation IoT Applications, Fall 2026

Real MetroPT-3 air-compressor measurements are replayed over MQTT. A local edge service scores every message with
an Isolation Forest (and a simple MAD baseline for comparison), sends alerts, and a dashboard shows the results.

**Demo video:** [download the MP4](https://github.com/anilayd/mqtt-edge-anomaly-detection/raw/main/deliverables/demo_video/CMP764_Anil_Aydin_Demo.mp4) (4 min, 10 MB, English subtitles), or open `deliverables/demo_video/CMP764_Anil_Aydin_Demo.mp4` after cloning

![Dashboard during the documented air leak](results/integration/screenshots/dashboard_S2_scores_notifications.jpg)

```
replay publisher -> Mosquitto (MQTT) -> edge inference service -> Mosquitto -> collector -> SQLite -> Streamlit dashboard
```

## Main results
Held-out test period (April to September 2020), threshold fixed on March data (`results/metrics.json`):

| Model | Precision | Recall | F1 | False-positive rate | ROC-AUC | Average precision | Failure periods with an alarm |
|---|---|---|---|---|---|---|---|
| Isolation Forest | 0.574 | 0.643 | 0.607 | 1.37 % | 0.984 | 0.462 | 4 / 4 |
| MAD baseline | 0.003 | 0.001 | 0.002 | 1.16 % | 0.885 | 0.102 | 2 / 4 |

| Scenario | Result |
|---|---|
| S1: no documented failure, MQTT replay | 2,179 messages, 4 raw anomalies, 0 notifications |
| S2: documented air leak (E3), MQTT replay | 2,179 messages, 1,448 raw anomalies, 1 notification |
| S3: raw vs. three-consecutive alert rule, full test period, offline | 33,560 vs. 265 notifications, 4 / 4 failure periods still notified |

This is an accelerated replay of historical data on one laptop, not a physical embedded deployment. The failure
labels are documented time intervals and only approximate ground truth. The system does not predict failures.

## Setup
```bash
brew install python@3.12            # macOS; any Python 3.12 works
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset
Download MetroPT-3 from UCI (https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)
and extract it so that `metropt+3+dataset/MetroPT3(AirCompressor).csv` exists in the
project root (path configurable in `config/experiment.json`). Raw data is never committed.
Failure intervals from the bundled description are in `config/failure_intervals.csv`
(approximate ground truth; E2 renumbered because the source repeats "#1").

## Pipeline (run in order)
```bash
python -m src.preprocessing   # parse CSV -> data/processed/metropt3.parquet
python -m src.audit           # results/data_audit.json, event_coverage.csv, figures
python -m src.train_model     # fit on Feb, thresholds from Mar -> models/
python -m src.evaluate        # test Apr-Sep -> results/metrics*.{json,csv}, event_metrics.csv
python -m src.benchmark       # model-only latency -> results/latency.json
pytest                        # 91 unit tests, no broker needed (4 are skipped without the dataset)
docker compose up -d          # optional: local Mosquitto on 127.0.0.1:1883
python -m src.mqtt_smoke_test # optional: one-message MQTT publish/subscribe check
```

## MQTT prototype (details in docs/DEMO_GUIDE.md)
```bash
docker compose up -d                          # Mosquitto on 127.0.0.1:1883 (anonymous, local demo only)
python -m src.edge_service                    # terminal 2: edge inference (MAD + Isolation Forest)
python -m src.collector                       # terminal 3: SQLite writer (data/runtime/iot.db)
streamlit run dashboard/app.py                # terminal 4: http://127.0.0.1:8501
python -m src.run_scenario --scenario S1      # replay + evaluate S1 (also S2)
python -m src.policy_evaluate                 # S3: raw vs 3-consecutive policy on full test stream
python -m src.integration_figures             # figures in results/integration/figures/
pytest -m integration                         # broker tests (broker must be running)
```

## Method summary
- Features: 7 analog signals (`TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current`).
- Split: train = Feb 2020, calibration = Mar 2020 (both verified free of documented failures), test = Apr–Sep 2020.
- All model parameters fitted on training data only; calibration is used only for thresholds.
- Threshold: (1 − budget) quantile of calibration scores, alarm iff score > threshold; primary budget 1 %, sensitivity 2 %/5 %.
- Scores: higher = more anomalous (Isolation Forest uses `-score_samples`).

## Reproducibility safeguards
- `data/processed/metropt3.parquet` has a sidecar `*.source.json` (CSV size + SHA-256); the cache is rebuilt automatically when the CSV changes.
- `models/model_meta.json` stores a hash of the model-relevant config (features, split, seed, Isolation Forest, threshold, failure-interval file) and the dataset fingerprint. `evaluate`, `benchmark` and the MQTT smoke test refuse to run with a mismatching model; re-run `python -m src.train_model`.
- Split windows must be ordered and non-overlapping; failure intervals must not overlap.
- Shared functions (`src/preprocessing.features_from_mapping`, `src/model_io.if_score`/`load_models`, `src/thresholds.alarms`) are reused by offline evaluation and MQTT inference.
- `pytest` discovers tests only under `tests/` (`pytest.ini`).

## Layout
`src/` pipeline and MQTT services · `dashboard/` Streamlit app · `docs/` demo guide · `config/` experiment + failure intervals · `tests/` unit tests ·
`results/` metrics, figures, `run_log.md` · `models/` fitted models and metadata ·
`deliverables/demo_video/` demo video, subtitles and evidence of the recorded runs.

`results/latency.json` holds model-only measurements on a laptop, not on embedded edge hardware.

## Data and references
- MetroPT-3 dataset, UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
- F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," IEEE ICDM, 2008, doi:10.1109/ICDM.2008.17

## Use of AI tools
ChatGPT assisted with project planning and technical review. Claude assisted with coding, testing, documentation and
the automated recording of the demo video.
