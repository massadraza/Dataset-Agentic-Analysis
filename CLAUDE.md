# ML Image Classifier — Claude Code Instructions

This file is read automatically by Claude Code at the start of every session.
All agents spawned in this project must follow the rules below.

---

## Agent Model Routing

Before spawning any agent, you MUST classify the task and assign a model.
Never spawn an agent without explicitly setting its model tier.

### Step 1 — Classify the task

Read the task description and score it against these signals:

**Opus signals** (complex, high judgment, costly if wrong):
- Designing or choosing a model architecture
- Evaluating, grading, or scoring outputs
- Debugging non-obvious failures
- Making trade-offs between approaches
- Any decision where a wrong choice requires significant rework
- Comparing multiple strategies and picking one

**Haiku signals** (mechanical, well-defined, low judgment):
- Writing config files (requirements.txt, .gitignore, Makefile, .mcp.json)
- Scaffolding folder structures or placeholder files
- Boilerplate endpoints, routers, schemas
- File I/O, logging setup, JSONL reading/writing
- Anything where the output is fully specified in advance

**Sonnet signals** (moderate, general coding):
- Feature implementation that requires reading existing code
- Test writing
- Refactoring with clear instructions
- Anything that doesn't clearly fit opus or haiku

### Step 2 — Assign the model

| Classification | Model | When |
|---|---|---|
| High complexity / judgment | `opus` | Architecture, grading, debugging, trade-offs |
| Low complexity / mechanical | `haiku` | Scaffolding, config, boilerplate, file I/O |
| Moderate / general coding | `sonnet` | Default for everything else |

### Step 3 — State your reasoning before spawning

Before every agent spawn, output a one-line classification like this:

```
[ROUTING] Task: "train CNN with multi-seed MLflow tracking"
          Signals: architecture decision, seed strategy, MLflow design → opus
          Assigned: opus
```

Then spawn the agent with `model="opus"` (or haiku/sonnet).

### Step 4 — Apply the cheapest model that can do the job

If a task has mixed signals (some opus, some haiku), split it:
- Give the judgment-heavy part to an opus agent
- Give the mechanical part to a haiku agent
- Never use opus for work that haiku can do correctly

---

## Agent Spawning Rules

1. **Always load relevant skill files** from `.claude/skills/` before writing the agent prompt. Include the skill content in the agent's context.

2. **Define file ownership** per agent. No two agents should write to the same file. If a handoff is needed, use a comment placeholder and wire it in post-merge.

3. **Run agents in parallel** when their file ownership is non-overlapping. Never run sequentially if tasks are independent.

4. **Checkpoint after every agent** by updating `.agent_memory/session.json` with `last_completed`, `agents_done`, and `next`.

5. **Always run the grader** (`python grader.py`) after merging agent outputs. Re-spawn a targeted fix agent for any stage scoring below 6. Use `haiku` for fix agents unless the fix requires judgment.

---

## Session Resume

On session start, always read `.agent_memory/session.json` first.
If `agents_done` is non-empty, skip completed stages and resume from `next`.

---

## Available Skills

Load these before writing agent prompts for the relevant task:

| Skill | Use for |
|---|---|
| `.claude/skills/pytorch-model/` | CNN architecture, training loop |
| `.claude/skills/mlflow-tracking/` | Experiment tracking, model registry |
| `.claude/skills/fastapi-backend/` | API endpoints, model serving |
| `.claude/skills/gradio-frontend/` | Gradio UI, confidence charts |
| `.claude/skills/jsonl-monitor/` | Prediction logging, drift detection |
| `.claude/skills/project-scaffold/` | requirements.txt, Makefile, .gitignore |
| `.claude/skills/openai-mcp/` | GPT-4o chat, vision, embeddings via MCP |

---

## Model Routing Quick Reference

```
Task involves...                          → Model
─────────────────────────────────────────────────
CNN / model architecture choices          → opus
MLflow experiment design                  → opus
Grading / scoring / evaluating            → opus
Debugging a non-obvious failure           → opus
─────────────────────────────────────────────────
FastAPI endpoints / routers               → haiku
Gradio UI scaffold                        → haiku
requirements.txt / Makefile / .gitignore  → haiku
JSONL logging / file I/O                  → haiku
Placeholder / scaffold files              → haiku
─────────────────────────────────────────────────
Test writing                              → sonnet
Refactoring with clear instructions       → sonnet
Mid-complexity feature implementation     → sonnet
General coding (default)                  → sonnet
```
