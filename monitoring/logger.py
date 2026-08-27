"""
Logs every prediction made by the API to a JSON-lines file, and provides
a simple summary function to read that log back for the /stats endpoint.

JSON-lines (one JSON object per line) chosen over a database here since
we're just appending simple records, not needing complex queries or
concurrent-write handling — see project discussion for the reasoning.
"""

import json
import time
from pathlib import Path

LOG_FILE = Path("monitoring/predictions.log")


def log_prediction(input_data: dict, fraud_probability: float, is_fraud: bool,
                    risk_level: str, latency_ms: float):
    """
    Appends one prediction record to the log file.
    Called once per /predict request, right after a prediction is made.
    """
    record = {
        "timestamp": time.time(),
        "fraud_probability": fraud_probability,
        "is_fraud": is_fraud,
        "risk_level": risk_level,
        "latency_ms": latency_ms,
        # Logging Amount_scaled/Time_scaled only, not the full 31 fields —
        # enough to spot-check later without bloating every log line
        "amount_scaled": input_data.get("Amount_scaled"),
        "is_early_morning": input_data.get("is_early_morning"),
    }

    # 'a' = append mode — each call adds one line, never overwrites
    # existing history. Creates the file automatically if it doesn't exist.
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")


def get_stats() -> dict:
    """
    Reads the full log and returns a summary: total predictions made,
    how many were flagged fraud, and average latency.
    Used by the /stats endpoint.
    """
    if not LOG_FILE.exists():
        return {
            "total_predictions": 0,
            "fraud_flagged": 0,
            "fraud_rate": 0.0,
            "avg_latency_ms": 0.0
        }

    total = 0
    fraud_count = 0
    latency_sum = 0.0

    with open(LOG_FILE, "r") as f:
        for line in f:
            record = json.loads(line)
            total += 1
            if record["is_fraud"]:
                fraud_count += 1
            latency_sum += record["latency_ms"]

    return {
        "total_predictions": total,
        "fraud_flagged": fraud_count,
        "fraud_rate": round(fraud_count / total, 4) if total > 0 else 0.0,
        "avg_latency_ms": round(latency_sum / total, 2) if total > 0 else 0.0
    }