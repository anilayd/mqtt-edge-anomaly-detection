"""Shared MQTT contract: topics, client factory, telemetry schema validation.

Think of this module as the "DTO + validator + KafkaTemplate factory" of the project:
every process (replay publisher, edge service, collector, scenario runner) uses the
same topic names and the same message checks.
"""
from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from typing import Any

import paho.mqtt.client as mqtt

from src.config import load_config, resolve

SCHEMA_VERSION = 1
SCENARIOS_FILE = "config/scenarios.json"


def load_scenarios() -> dict:
    return load_config(resolve(SCENARIOS_FILE))


def topics(prefix: str) -> dict[str, str]:
    return {"telemetry": f"{prefix}/telemetry", "inference": f"{prefix}/inference", "alerts": f"{prefix}/alerts",
            "edge_status": f"{prefix}/status/edge"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def make_client(role: str) -> mqtt.Client:
    """Paho 2.x client with explicit callback API, unique id and automatic reconnect back-off."""
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{role}-{uuid.uuid4().hex[:8]}",
                         clean_session=True)
    client.reconnect_delay_set(min_delay=1, max_delay=10)
    return client


def build_telemetry(run_id: str, sequence: int, device_id: str, source_timestamp: str,
                    features: dict[str, float]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "message_id": f"{sequence:08d}",
        "device_id": device_id,
        "sequence": sequence,
        "source_timestamp": source_timestamp,   # historical, naive (no timezone invented)
        "sent_at": utc_now_iso(),               # actual wall-clock send time (UTC)
        "features": features,
    }


class InvalidMessage(ValueError):
    """Raised for telemetry that must be rejected (logged and counted, never crashes the service)."""


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def parse_telemetry(payload: bytes, features: list[str]) -> dict[str, Any]:
    """Decode and validate one telemetry message against the trained feature list."""
    try:
        msg = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise InvalidMessage(f"not valid JSON: {e}") from e
    if not isinstance(msg, dict):
        raise InvalidMessage("payload is not a JSON object")
    if msg.get("schema_version") != SCHEMA_VERSION:
        raise InvalidMessage(f"unsupported schema_version {msg.get('schema_version')!r}")
    for key in ("run_id", "message_id", "device_id", "source_timestamp", "sent_at"):
        if not isinstance(msg.get(key), str) or not msg[key]:
            raise InvalidMessage(f"missing or invalid {key}")
    if not isinstance(msg.get("sequence"), int) or isinstance(msg.get("sequence"), bool) or msg["sequence"] < 0:
        raise InvalidMessage("missing or invalid sequence")
    try:
        src_ts = datetime.fromisoformat(msg["source_timestamp"])
        sent_ts = datetime.fromisoformat(msg["sent_at"])
    except ValueError as e:
        raise InvalidMessage(f"malformed timestamp: {e}") from e
    if src_ts.tzinfo is not None:  # historical dataset time is naive; we never invent or accept a zone
        raise InvalidMessage("source_timestamp must be timezone-naive (historical dataset time)")
    if sent_ts.tzinfo is None or sent_ts.utcoffset() is None:
        raise InvalidMessage("sent_at must be a timezone-aware wall-clock timestamp")
    feats = msg.get("features")
    if not isinstance(feats, dict):
        raise InvalidMessage("features must be an object")
    if set(feats) != set(features):
        raise InvalidMessage(f"feature set mismatch: expected {features}, got {sorted(feats)}")
    bad = [k for k in features if not _is_number(feats[k])]
    if bad:
        raise InvalidMessage(f"non-numeric or non-finite feature values: {bad}")
    return msg
