# ML Image Classifier

An end-to-end CIFAR-10 image classification system built with PyTorch, FastAPI, Gradio, and MLflow — assembled entirely by a Claude agent team working in parallel.

---

## Agent Team Architecture

```mermaid
flowchart TD
    User(["User Prompt"])
    Orch["Orchestrator\nClaude Code"]
    Skills[".claude/skills/\nSkill Files"]
    Session[".agent_memory/\nsession.json"]
    Grader["grader.py\n0–10 scorer"]

    User --> Orch
    Orch --> Skills

    Skills -->|pytorch-model\nmlflow-tracking| A1
    Skills -->|fastapi-backend\ngradio-frontend| A2
    Skills -->|jsonl-monitor\nproject-scaffold| A3

    subgraph Parallel ["Parallel Execution"]
        A1["Agent 1 — ML Pipeline\nClaude Opus\n─────────────────\nmodel/cnn.py\nmodel/train.py pass@k=3\nmodel/register_model.py\ncompare_runs.py"]
        A2["Agent 2 — Deployment\nClaude Haiku\n─────────────────\nmain.py\napp/model.py · routers.py\nui/app.py Gradio\ntests/test_api.py"]
        A3["Agent 3 — Reliability\nClaude Haiku\n─────────────────\napp/middleware.py\napp/drift_checker.py\nmonitor_dashboard.py\ngrader.py"]
    end

    A1 -->|checkpoints/model.pt\nMLflow registry| Merge
    A2 -->|FastAPI app\nGradio UI| Merge
    A3 -->|JSONL logger\ndrift alerts| Merge

    Merge["Orchestrator Merges\nWires middleware into main.py"]
    Merge --> Grader

    Grader -->|score ≥ 6 all stages| Done(["Build Complete\n10/10"])
    Grader -->|stage score < 6| Fix["Targeted Fix Agent\nClaude Haiku\n─────────────────\nrequirements.txt\n.gitignore · Makefile"]
    Fix --> Grader

    Merge --> Session
    Done --> Session

    subgraph MCP ["OpenAI MCP Server"]
        MCP1["openai_chat\nGPT-4o text"]
        MCP2["openai_vision\nGPT-4o image"]
        MCP3["openai_embed\nembeddings"]
        MCP4["openai_moderate\nmoderation"]
    end

    Orch <-->|.mcp.json\nstdio transport| MCP
```

---

## How I Built This with Claude Agent Teams

This project was not written manually. Instead, I used **Claude Code's multi-agent system** to delegate the entire build across three specialized agents that ran simultaneously, each owning a distinct part of the codebase.

### The Core Idea

Rather than asking a single AI session to do everything sequentially, I described the full system I wanted and let Claude spin up a team of agents with different responsibilities and different model tiers. Each agent loaded the relevant skill files from `.claude/skills/` before starting, so they had domain-specific scaffolding to work from rather than inventing everything from scratch.

The orchestrating prompt looked like this:

```
One agent on the ML pipeline — data ingestion, CNN training with pass@k=3 seeds,
MLflow experiment tracking, and model registry. Use a capable model.

One agent on deployment — FastAPI /predict and /health endpoints, model serving,
input validation, and a Gradio frontend with top-3 confidence chart. Use a cheaper model.

One agent on reliability — JSONL monitoring middleware, drift alerts, checkpoints
after every stage, and a grader that scores 0-10 and re-runs anything below 6.
Use a cheaper model for scaffolding. Reserve the capable model for grading only.
```

Claude launched all three as background agents, then waited for completion notifications before merging their outputs.

---

## The Agent Team

### Agent 1 — ML Pipeline (Claude Opus)

**Why Opus:** This agent made real architectural decisions — choosing the CNN depth and width, designing the multi-seed training loop, and structuring the MLflow experiment hierarchy. These aren't boilerplate choices; getting them wrong would have meant retraining from scratch. Opus was assigned here because the cost of a poor architecture decision outweighs the cost of a more capable model.

**What it built:**
- `model/cnn.py` — SmallCNN with three convolutional blocks, batch normalization, adaptive average pooling, and a dropout classifier head
- `model/train.py` — A `pass@k=3` training loop that runs three independent seeds (42, 7, 123), logs per-epoch `val_accuracy` and `train_loss` to MLflow, saves per-seed checkpoints, then automatically promotes the best seed to `checkpoints/model.pt`
- `model/register_model.py` — Registers the best checkpoint to the MLflow model registry as `cifar10-cnn`, tags it `stage=production` and `validated=true`
- `compare_runs.py` — Fetches all experiment runs from MLflow and prints a sorted table by validation accuracy

**Why pass@k=3:** Training is non-deterministic. Running three seeds and picking the best is a cheap way to reduce variance without changing the architecture. The agent understood this trade-off and implemented it without being told how.

---

### Agent 2 — Deployment (Claude Haiku)

**Why Haiku:** The FastAPI and Gradio code here is largely structural — wire up a router, define Pydantic schemas, build a matplotlib chart. There are no deep trade-offs to reason about. A faster, cheaper model handles this class of work accurately and quickly, reserving budget for where judgment actually matters.

**What it built:**
- `main.py` — FastAPI application with CORS middleware, lifespan-managed model loading, and a placeholder comment for the reliability agent's middleware (to be wired in after merge)
- `app/model.py` — Lazy model loading with a module-level singleton, CIFAR-10 class list, image preprocessing transform, and a `predict()` function returning top-3 softmax probabilities
- `app/routers.py` — `POST /api/predict` with content-type validation (rejects non-images) and a 10MB size guard; `GET /api/health` returning status, model version, and uptime
- `app/schemas.py` — Pydantic response models for predict and health endpoints
- `ui/app.py` — Gradio interface with image upload, real-time classification on change, a horizontal bar chart showing top-3 class confidence scores in color, and sample image examples
- `tests/test_api.py` — pytest suite covering health endpoint shape, class list correctness, content-type rejection, and top-3 response structure

---

### Agent 3 — Reliability (Claude Haiku + selective Opus for grading)

**Why split model usage here:** Most of this agent's work is file I/O and logging scaffolding — reading JSONL lines, computing averages, writing status dicts. Haiku handles that efficiently. The grader, however, needs to reason about what constitutes a "good" project and decide which stages genuinely need re-running — that's a judgment call reserved for the capable model tier.

**What it built:**
- `app/middleware.py` — `PredictionLogger` Starlette middleware that intercepts every `POST /api/predict`, captures the request body, reconstructs it for the actual handler, then appends a structured JSONL entry (`timestamp`, `image_hash`, `predicted_class`, `confidence`, `latency_ms`) to `logs/predictions.jsonl` after the response is returned. Logging failures are silently swallowed so they never interrupt a prediction request.
- `app/drift_checker.py` — `check_drift()` function that reads the prediction log, computes average confidence over the last 100 predictions, and returns a structured status dict flagging drift when average confidence drops below 0.6. Never raises an exception.
- `monitor_dashboard.py` — Standalone dashboard script that prints a stats table (total predictions, avg/min/max confidence, avg latency, most predicted class) and emits a drift alert line if the threshold is breached
- `grader.py` — Project grader that scores four stages (scaffold, ml_pipeline, deployment, reliability) out of 10 each, flags any stage below 6 for re-run, computes an overall score, and writes results to `.agent_memory/grader_result.json`

---

## How the Agents Were Coordinated

### Parallel execution

All three agents were launched simultaneously as background tasks. Because their file ownership was non-overlapping — the ML agent owned `model/`, the deployment agent owned `app/` and `ui/`, the reliability agent owned `app/middleware.py` and monitoring scripts — there were no write conflicts.

```
[Orchestrator]
     |
     +-- Agent 1 (Opus)   → model/
     +-- Agent 2 (Haiku)  → main.py, app/model.py, app/routers.py, ui/
     +-- Agent 3 (Haiku)  → app/middleware.py, monitor_dashboard.py, grader.py
```

### Post-merge wiring

The deployment agent left middleware integration as commented-out placeholders in `main.py`. After all three agents completed, the orchestrator (Claude Code itself) wired the middleware in:

```python
# Before merge (written by deployment agent):
# from app.middleware import PredictionLogger
# app.add_middleware(PredictionLogger)  # uncomment after merge

# After merge (wired by orchestrator):
from app.middleware import PredictionLogger
app.add_middleware(PredictionLogger)
```

This deliberate handoff pattern — one agent leaving an explicit integration point for the orchestrator — prevented the deployment and reliability agents from needing to coordinate with each other directly.

### Grading and re-runs

After merging, the grader ran automatically. The initial score was **8.5/10** because the scaffold agent had not been invoked — `requirements.txt`, `.gitignore`, and `Makefile` were missing. The grader flagged the `scaffold` stage (score: 4/10, below the re-run threshold of 6), and the orchestrator triggered a targeted fix agent. After the fix, the grader scored **10/10** with no stages needing re-runs.

```
Initial grade:  8.5/10  (scaffold: 4/10 → NEEDS RERUN)
After fix:     10.0/10  (all stages OK)
```

### Session checkpointing

Every agent wrote its completion status to `.agent_memory/session.json`. This means if the build had been interrupted at any point — network drop, context limit, manual pause — a new session could read the checkpoint and resume from the last completed agent rather than starting over.

```json
{
  "last_completed": "grading",
  "agents_done": ["agent1_data", "agent2_ml_pipeline", "agent3_deployment", "agent3_reliability", "agent4_scaffold_fix"],
  "next": "run_training",
  "grade": { "overall_score": 10.0, "stages_needing_rerun": [] }
}
```

---

## Skills System

Each agent loaded relevant skill files from `.claude/skills/` before executing. Skills are short Markdown files containing canonical code scaffolds — not full implementations, but high-quality starting points with the right imports, patterns, and structure.

| Skill file | Used by |
|---|---|
| `pytorch-model/SKILL.md` | ML Pipeline agent |
| `mlflow-tracking/SKILL.md` | ML Pipeline agent |
| `fastapi-backend/SKILL.md` | Deployment agent |
| `gradio-frontend/SKILL.md` | Deployment agent |
| `jsonl-monitor/SKILL.md` | Reliability agent |
| `project-scaffold/SKILL.md` | Scaffold fix agent |

Skills prevent agents from reinventing boilerplate and ensure consistency across sessions. An agent that loads `fastapi-backend/SKILL.md` will produce a `lifespan`-managed FastAPI app with the same structure every time, regardless of when the session runs.

---

## Project Structure

```
ml-image-classifier/
├── model/
│   ├── cnn.py                 # SmallCNN architecture
│   ├── train.py               # pass@k=3 multi-seed training + MLflow
│   └── register_model.py      # MLflow model registry promotion
├── app/
│   ├── model.py               # Model loading + predict()
│   ├── routers.py             # /predict and /health endpoints
│   ├── schemas.py             # Pydantic response models
│   ├── middleware.py          # JSONL prediction logger
│   └── drift_checker.py       # Drift detection (avg_conf < 0.6)
├── ui/
│   └── app.py                 # Gradio frontend with top-3 chart
├── tests/
│   └── test_api.py            # pytest API test suite
├── main.py                    # FastAPI app entry point
├── monitor_dashboard.py       # CLI monitoring dashboard
├── compare_runs.py            # MLflow run comparison table
├── grader.py                  # 0-10 project scorer with re-run logic
├── requirements.txt
├── Makefile
└── .agent_memory/
    ├── session.json           # Build resume checkpoint
    └── grader_result.json     # Last grader output
```

---

## Running the Project

```bash
# Install dependencies
make install

# Start MLflow tracking server (separate terminal)
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns

# Train (3 seeds, picks best → checkpoints/model.pt)
make train

# Serve the API (port 8000)
make serve

# Launch the Gradio UI (port 7860)
make ui

# View monitoring dashboard
make monitor

# Run tests
make test

# Re-score the project
make grade
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Model | PyTorch CNN (SmallCNN) |
| Dataset | CIFAR-10 (10 classes) |
| Experiment tracking | MLflow |
| API | FastAPI + Uvicorn |
| Frontend | Gradio |
| Monitoring | Custom JSONL middleware |
| Testing | pytest + httpx |
