import json
from pathlib import Path
from collections import Counter

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

LOG_PATH = Path("logs/predictions.jsonl")
DRIFT_WINDOW = 100
DRIFT_THRESHOLD = 0.6


def load_logs():
    if not LOG_PATH.exists():
        return []
    with open(LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_dashboard():
    logs = load_logs()
    if not logs:
        print("No predictions logged yet.")
        return

    confs = [e["confidence"] for e in logs if e.get("confidence") is not None]
    classes = [e["predicted_class"] for e in logs if e.get("predicted_class")]
    latencies = [e["latency_ms"] for e in logs if e.get("latency_ms") is not None]

    stats = [
        ["Total predictions", len(logs)],
        ["Avg confidence", f"{sum(confs)/len(confs):.4f}" if confs else "N/A"],
        ["Min confidence", f"{min(confs):.4f}" if confs else "N/A"],
        ["Max confidence", f"{max(confs):.4f}" if confs else "N/A"],
        ["Avg latency (ms)", f"{sum(latencies)/len(latencies):.1f}" if latencies else "N/A"],
        ["Most predicted class", Counter(classes).most_common(1)[0][0] if classes else "N/A"],
    ]

    if HAS_TABULATE:
        print(tabulate(stats, tablefmt="grid"))
    else:
        for row in stats:
            print(f"  {row[0]}: {row[1]}")

    # drift alert
    recent = logs[-DRIFT_WINDOW:]
    valid_confs = [e["confidence"] for e in recent if e.get("confidence") is not None]
    if valid_confs:
        avg_conf = sum(valid_confs) / len(valid_confs)
        if avg_conf < DRIFT_THRESHOLD:
            print(
                f"\nDRIFT ALERT: avg confidence over last {len(recent)} predictions "
                f"= {avg_conf:.4f} (threshold: {DRIFT_THRESHOLD})"
            )
        else:
            print(f"\nDrift OK: avg confidence = {avg_conf:.4f} (threshold: {DRIFT_THRESHOLD})")


if __name__ == "__main__":
    run_dashboard()
