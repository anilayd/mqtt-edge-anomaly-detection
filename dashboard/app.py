"""Streamlit monitoring dashboard (read-only view of the collector's SQLite database).

It never subscribes to MQTT: Streamlit reruns this script on every interaction, so a
subscriber here would be duplicated. Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.collector import DEFAULT_DB, FEATURES  # noqa: E402

DB = ROOT / DEFAULT_DB
MAX_POINTS = 5000      # bounded read per refresh
STALE_AFTER_S = 15

st.set_page_config(page_title="Compressor Edge Monitor", layout="wide")


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=5)
    try:
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


def ago(iso: str | None) -> float | None:
    if not iso:
        return None
    return (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds()


@st.cache_data
def intervals() -> pd.DataFrame:
    iv = pd.read_csv(ROOT / "config" / "failure_intervals.csv", parse_dates=["start", "end"])
    return iv


st.title("Metro compressor — edge anomaly monitor")
st.caption("Accelerated **historical replay** of real MetroPT-3 measurements through MQTT. "
           "This is not live physical telemetry. Source time = time in the 2020 dataset; "
           "received time = when this computer processed the message.")

if not DB.exists():
    st.info(f"No database yet at `{DEFAULT_DB}`. Start the collector (`python -m src.collector`) and replay a scenario.")
    st.stop()

runs = query("SELECT run_id, COUNT(*) AS n, MIN(source_timestamp) AS src_from, MAX(source_timestamp) AS src_to, "
             "MAX(collected_at) AS last_collected FROM inference GROUP BY run_id ORDER BY last_collected DESC LIMIT 50")
status = query("SELECT component, payload, updated_at FROM status")

with st.sidebar:
    st.header("Run")
    if runs.empty:
        st.info("Database is empty. Replay a scenario (see docs/DEMO_GUIDE.md).")
        st.stop()
    run_ids = runs.run_id.tolist()
    wanted = st.query_params.get("run")  # optional: open a specific run via ?run=<run_id>
    # Follow mode always shows the run with the most recently stored record (a new replay appears automatically).
    follow = st.checkbox("Follow latest run", value=wanted not in run_ids)
    if follow:
        run_id = run_ids[0]
        st.markdown(f"Following newest run:  \n`{run_id}`")
    else:
        run_id = st.selectbox("Historical run (newest first)", run_ids,
                              index=run_ids.index(wanted) if wanted in run_ids else 0)
    sensor = st.selectbox("Sensor trend", FEATURES, index=FEATURES.index("Motor_current"))
    show_mad = st.checkbox("Show MAD baseline score", value=False)
    auto = st.checkbox("Auto-refresh every 2 s", value=st.query_params.get("refresh", "1") != "0")
    st.divider()
    st.subheader("Service status (from MQTT status topic)")
    for row in status.itertuples():
        p = json.loads(row.payload) if row.payload else {}
        st.write(f"**{row.component}**: {p.get('status', '?')} (reported {row.updated_at[:19]} UTC)")
    st.caption("Status comes from messages the services publish; 'online' is only shown if reported.")

df = query("SELECT * FROM (SELECT * FROM inference WHERE run_id=? ORDER BY sequence DESC LIMIT ?) ORDER BY sequence",
           (run_id, MAX_POINTS))
df["source_timestamp"] = pd.to_datetime(df.source_timestamp)
ALERT_SQL = ("SELECT source_timestamp, model, policy, score, threshold, message_id FROM alerts "
             "WHERE run_id=? AND policy=? ORDER BY sequence DESC LIMIT 200")
alerts = pd.concat([query(ALERT_SQL, (run_id, "debounce3")), query(ALERT_SQL, (run_id, "raw"))])
counts = query("SELECT model, policy, COUNT(*) AS n FROM alerts WHERE run_id=? GROUP BY model, policy", (run_id,))
n_total = int(runs.set_index("run_id").loc[run_id, "n"])
last = df.iloc[-1]
lag = ago(runs.set_index("run_id").loc[run_id, "last_collected"])


def cnt(model, policy):
    r = counts[(counts.model == model) & (counts.policy == policy)]
    return int(r.n.iloc[0]) if len(r) else 0


state = "receiving" if lag is not None and lag < STALE_AFTER_S else "idle / finished"
st.markdown(f"**Run** `{run_id}` · state: **{state}** (last record stored {lag:.0f} s ago) · "
            f"latest source time **{last.source_timestamp}** · last processed at {str(last.processed_at)[:19]} UTC")

c = st.columns(3)
c[0].metric("Unique messages processed", f"{n_total:,}")
c[1].metric("Isolation Forest raw state (latest message)", "ANOMALY" if last.if_anomaly else "normal")
c[2].metric("Debounced state (3 consecutive)", "ACTIVE" if last.if_debounced_active else "inactive")
c = st.columns(3)
c[0].metric("IF notifications: raw / 3-consecutive", f"{cnt('iforest', 'raw')} / {cnt('iforest', 'debounce3')}")
c[1].metric("IF model-only time, median (ms)", f"{df.if_model_ms.median():.2f}")
c[2].metric("Edge processing time, p95 (ms)", f"{df.processing_ms.quantile(0.95):.2f}")
st.caption("A cleared alarm does not mean the fault is resolved. Model-only and edge-processing times are measured "
           "inside the edge service; MQTT end-to-end latency is reported in results/integration.")

iv = intervals()
lo, hi = df.source_timestamp.min(), df.source_timestamp.max()
iv = iv[(iv.end >= lo) & (iv.start <= hi)].assign(start=lambda d: d.start.clip(lower=lo), end=lambda d: d.end.clip(upper=hi))
shade = (alt.Chart(iv).mark_rect(opacity=0.15, color="#d1495b").encode(x="start:T", x2="end:T")
         if len(iv) else None)


def layered(chart):
    return (shade + chart) if shade is not None else chart


def hline(value: float):
    """One horizontal threshold line (a single-row chart, so it is drawn once)."""
    return alt.Chart(pd.DataFrame({"threshold": [value]})).mark_rule(color="black", strokeDash=[4, 3]).encode(
        y="threshold:Q")


x = alt.X("source_timestamp:T", title="Source time (2020 dataset)", axis=alt.Axis(format="%m-%d %H:%M"))
st.subheader(f"Sensor: {sensor}")
st.altair_chart(layered(alt.Chart(df).mark_line(color="#33658a").encode(x=x, y=alt.Y(f"{sensor}:Q"))),
                use_container_width=True)

st.subheader("Isolation Forest score vs threshold")
base = alt.Chart(df).encode(x=x)
if_chart = (base.mark_line(color="#33658a").encode(y=alt.Y("if_score:Q", title="IF anomaly score",
                                                           scale=alt.Scale(zero=False)))
            + hline(float(df.if_threshold.iloc[0]))
            + alt.Chart(df[df.if_anomaly == 1]).mark_point(color="#d1495b", size=12).encode(x=x, y="if_score:Q"))
st.altair_chart(layered(if_chart), use_container_width=True)
if show_mad:
    st.subheader("MAD baseline score vs threshold (log scale, separate axis)")
    mad = (base.mark_line(color="#888").encode(y=alt.Y("mad_score:Q", scale=alt.Scale(type="symlog")))
           + hline(float(df.mad_threshold.iloc[0])))
    st.altair_chart(layered(mad), use_container_width=True)
st.caption("Red shading = documented failure interval (approximate label, shown for evaluation only; "
           "labels are never sent to the model).")

st.subheader("Notifications")
left, right = st.columns(2)
left.markdown("**3-consecutive policy** (operator-facing)")
left.dataframe(alerts[alerts.policy == "debounce3"], use_container_width=True, hide_index=True)
right.markdown("**Raw policy** (every anomalous sample, most recent 200)")
right.dataframe(alerts[alerts.policy == "raw"], use_container_width=True, hide_index=True)

if auto:
    time.sleep(2)
    st.rerun()
