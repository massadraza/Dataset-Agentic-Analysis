import json
from pathlib import Path

LOG_PATH = Path("logs/predictions.jsonl")
DRIFT_THRESHOLD = 0.6
DRIFT_WINDOW = 100


def check_drift() -> dict:
    """Returns drift status dict. Never raises exceptions."""
    if not LOG_PATH.exists():
        return {"status": "no_data", "avg_confidence": None, "drift_detected": False}

    try:
        with open(LOG_PATH) as f:
            logs = [json.loads(line) for line in f if line.strip()]
    except Exception as e:
        return {"status": "error", "error": str(e), "drift_detected": False}

    if not logs:
        return {"status": "no_data", "avg_confidence": None, "drift_detected": False}

    recent = logs[-DRIFT_WINDOW:]
    valid = [e["confidence"] for e in recent if e.get("confidence") is not None]
    if not valid:
        return {"status": "no_confidence_data", "avg_confidence": None, "drift_detected": False}

    avg_conf = sum(valid) / len(valid)
    drift = avg_conf < DRIFT_THRESHOLD

    return {
        "status": "ok",
        "total_predictions": len(logs),
        "window_size": len(recent),
        "avg_confidence": round(avg_conf, 4),
        "drift_detected": drift,
        "threshold": DRIFT_THRESHOLD,
    }


if __name__ == "__main__":
    import json as _json
    print(_json.dumps(check_drift(), indent=2))
