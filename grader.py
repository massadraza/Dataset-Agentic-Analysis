#!/usr/bin/env python3
"""
grader.py — scores the ml-image-classifier project 0-10.
Stages scoring below 6 are flagged for re-run.
"""
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

RERUN_THRESHOLD = 6


@dataclass
class StageResult:
    name: str
    score: int
    max_score: int
    notes: List[str] = field(default_factory=list)
    needs_rerun: bool = False


def check_scaffold() -> StageResult:
    notes, score = [], 0
    for fpath, desc in [
        ("requirements.txt", "Dependencies file"),
        (".gitignore", "Git ignore"),
        ("Makefile", "Makefile"),
        ("checkpoints/.gitkeep", "Checkpoints dir"),
        ("data/.gitkeep", "Data dir"),
    ]:
        if Path(fpath).exists():
            score += 2
            notes.append(f"PASS {desc}: {fpath}")
        else:
            notes.append(f"FAIL {desc}: {fpath} missing")
    score = min(score, 10)
    return StageResult("scaffold", score, 10, notes, score < RERUN_THRESHOLD)


def check_ml_pipeline() -> StageResult:
    notes, score = [], 0
    for fpath, desc in [
        ("model/cnn.py", "CNN model definition"),
        ("model/train.py", "Training script"),
        ("model/register_model.py", "MLflow model registration"),
        ("compare_runs.py", "Run comparison script"),
    ]:
        if Path(fpath).exists():
            score += 2
            notes.append(f"PASS {desc}: {fpath}")
        else:
            notes.append(f"FAIL {desc}: {fpath} missing")

    if Path("model/train.py").exists():
        content = Path("model/train.py").read_text()
        if "SEEDS" in content or "seed" in content.lower():
            score += 1
            notes.append("PASS Multi-seed training detected")
        if "mlflow" in content:
            score += 1
            notes.append("PASS MLflow integration detected")

    score = min(score, 10)
    return StageResult("ml_pipeline", score, 10, notes, score < RERUN_THRESHOLD)


def check_deployment() -> StageResult:
    notes, score = [], 0
    for fpath, desc in [
        ("main.py", "FastAPI app entry point"),
        ("app/model.py", "Model loading + predict"),
        ("app/routers.py", "API routers"),
        ("app/schemas.py", "Pydantic schemas"),
        ("ui/app.py", "Gradio frontend"),
        ("tests/test_api.py", "API tests"),
    ]:
        if Path(fpath).exists():
            score += 1
            notes.append(f"PASS {desc}: {fpath}")
        else:
            notes.append(f"FAIL {desc}: {fpath} missing")

    if Path("app/routers.py").exists():
        content = Path("app/routers.py").read_text()
        if "content_type" in content or "image/" in content:
            score += 2
            notes.append("PASS Content-type validation in routers")
        if "10 * 1024" in content or "10MB" in content or "10_485_760" in content:
            score += 2
            notes.append("PASS File size validation in routers")

    score = min(score, 10)
    return StageResult("deployment", score, 10, notes, score < RERUN_THRESHOLD)


def check_reliability() -> StageResult:
    notes, score = [], 0
    for fpath, desc in [
        ("app/middleware.py", "JSONL prediction logger middleware"),
        ("app/drift_checker.py", "Drift detection checker"),
        ("monitor_dashboard.py", "Monitoring dashboard"),
        ("grader.py", "Project grader"),
        ("logs/.gitkeep", "Logs directory placeholder"),
    ]:
        if Path(fpath).exists():
            score += 2
            notes.append(f"PASS {desc}: {fpath}")
        else:
            notes.append(f"FAIL {desc}: {fpath} missing")
    score = min(score, 10)
    return StageResult("reliability", score, 10, notes, score < RERUN_THRESHOLD)


def run_grader():
    print("=" * 60)
    print("ML IMAGE CLASSIFIER — PROJECT GRADER")
    print("=" * 60)

    stages = [check_scaffold(), check_ml_pipeline(), check_deployment(), check_reliability()]

    total = sum(s.score for s in stages)
    max_total = sum(s.max_score for s in stages)
    overall = round(total / max_total * 10, 1)

    for stage in stages:
        status = "NEEDS RERUN" if stage.needs_rerun else "OK"
        print(f"\n[{stage.name.upper()}] Score: {stage.score}/{stage.max_score} — {status}")
        for note in stage.notes:
            print(f"  {note}")

    print("\n" + "=" * 60)
    print(f"OVERALL SCORE: {overall}/10")
    needs = [s.name for s in stages if s.needs_rerun]
    print(f"Stages needing re-run: {needs or 'none'}")
    print("=" * 60)

    result = {
        "overall_score": overall,
        "stages": [
            {"name": s.name, "score": s.score, "max_score": s.max_score, "needs_rerun": s.needs_rerun}
            for s in stages
        ],
        "needs_rerun": needs,
    }

    Path(".agent_memory").mkdir(exist_ok=True)
    with open(".agent_memory/grader_result.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\nGrader result saved to .agent_memory/grader_result.json")
    return result


if __name__ == "__main__":
    run_grader()
