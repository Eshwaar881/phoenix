# Phoenix — Self-Evaluating & Self-Improving AI Agents

**LearningPanda National AI Agent Hackathon — PS02 (Track 1)**
Theme: *Building autonomous, reliable, adaptive and self-improving AI.*

Phoenix is a closed feedback loop in which an AI agent **evaluates itself, diagnoses its own
failures, rewrites its own operating instructions, sandbox-tests the changes, and keeps them
only if they measurably work** — no manual intervention at any step.

```
        ┌──────────────────────────────────────────────────────────┐
        │                     CLOSED FEEDBACK LOOP                  │
        │                                                          │
        │   execute benchmark ──► record traces (JSONL)            │
        │        │                                               │
        │        ▼                                               │
        │   failure classifier ──► failure classes + root causes   │
        │        │                                               │
        │        ▼                                               │
        │   candidate generator (multiple strategies per class)    │
        │        │                                               │
        │        ▼                                               │
        │   sandbox test on validation split                       │
        │        │                                               │
        │        ▼                                               │
        │   accept if improved ◄──► ROLL BACK if degraded          │
        │        │                                               │
        │        └──► versioned history (auditable, every patch) ──┘
```

## Why this matches PS02

| PS02 requirement | Phoenix implementation |
|---|---|
| Execute agent against benchmark of tasks | 24-task built-in suite + generated held-out tasks (`core/tasks.py`) |
| Record execution traces, tool calls, intermediate outputs | JSONL trace log per version (`core/trace.py`) |
| Categorize failures into meaningful classes | Six failure classes: wrong_tool, bad_args, missing_instruction, skipped_verification, context_loss, premature_answer (`eval/classify.py`) |
| Identify root causes | Failure class → missing operating rule mapping |
| Automatically optimize prompts / tool selection / workflow | Fix library patches system prompt; compression strategy optimizes token cost (`optimize/fixes.py`) |
| Test multiple improvement strategies | Verbose vs compact rule variants per class, compared on validation |
| Compare modified agents against previous versions | Every version stores train/val success (`optimize/history.py`) |
| Roll back degrading modifications | Sandbox gating: candidates that lower validation success are rolled back and logged |
| Maintain version history | Full audit trail in `results/history.json` |

## Quickstart (no API keys needed)

```bash
pip install -r requirements.txt

# 1. Run the self-improvement loop (mock provider = deterministic, reproducible)
python phoenix.py improve --iterations 6

# 2. Final metrics incl. held-out generalization
python phoenix.py report

# 3. The demo dashboard: improvement curves, failure-class collapse, rollbacks
python phoenix.py dashboard

# 4. Inspect what the agent learned
python phoenix.py show v6
```

Expected: baseline train success ≈ 5–15% → final ≈ 85–95%, with zero degradation
surviving (regressing patches are rolled back automatically).

## Ask, learn and quiz

`python phoenix.py dashboard`, then pick **Ask & Learn**.

1. Ask any question. In `live` mode the agent answers, grades itself (0-10) and revises once if the grade is low.
   In `mock` (offline) mode it cannot generate answers: you teach them.
2. Mark the answer right or wrong, and add the correct answer if you know it.
3. In live mode a correction also produces a general rule, kept only if the agent then passes a re-test
   (same AI as grader, so treat it as a heuristic).
4. **Quiz**: 5 questions by default, at most 10, drawn from everything asked. Open mistakes come first
   and clear after 2 correct answers in a row.
5. **Research**: accuracy figures, rule history and a CSV event log.

Memory is stored per user in `data/memory/`. Hosts with temporary disks will lose it on restart.

## Live mode (real LLM)

```bash
export OPENAI_API_KEY=sk-...
python phoenix.py --provider live --model gpt-4o-mini improve --iterations 4
```

Any OpenAI-compatible endpoint works (`--base-url`, local vLLM/Ollama included).
The harness, classifier, sandbox gating and version history are unchanged — only the
policy that produces answers is swapped (`core/llm.py`).

## How the mock provider works (for reviewers)

To make the loop reproducible and judge-friendly with no keys, the mock provider simulates a
realistic flawed agent: an attempt succeeds only when the task's required operating rules are
present in the system prompt. The baseline prompt contains **none** of the six rules, so it
fails across all failure classes. The optimizer never "cheats" — it only sees traces and
failure classifications, proposes patches from its fix library, and gates acceptance on
validation performance, exactly as it would against a live model.

## Results format (judges)

- `results/history.json` — every version: status (accepted / rolled-back / baseline),
  train & validation success, token cost, remaining failure classes, full prompt diff.
- `results/summary.json` — baseline vs final, **held-out generalization delta**,
  iterations-to-peak, rollback count, failure-detection precision/recall/F1, token cost.
- `data/traces/*.jsonl` — full execution traces: tool calls, per-task success,
  failure class, latency.

## Suggested 2-minute demo script

1. **0:00–0:20** — Show baseline: run `improve`, v0 fails ~90% of tasks. "Our agent starts broken."
2. **0:20–1:05** — Let the loop run live: watch versions get accepted, failure classes shrink.
3. **1:05–1:30** — Highlight a **rolled-back** version: "It tried a patch, validation got worse, so it undid it — no human involved."
4. **1:30–2:00** — Dashboard: improvement curves, baseline-vs-final failure-class bars, `report` held-out numbers.

## Project layout

```
phoenix.py               CLI: improve / report / dashboard / show
phoenix/
  core/    tasks.py llm.py agent.py trace.py     # benchmark, providers, agent, traces
  eval/    classify.py scoring.py                # failure classes, metrics, F1
  optimize/ engine.py fixes.py history.py         # THE feedback loop, fix library, versions
  tools/   registry.py                          # tool catalog + sandboxed executors
  viz/     dashboard.py                           # Streamlit demo UI
results/  history.json summary.json             # generated
data/traces/                                      # generated JSONL execution traces
```
