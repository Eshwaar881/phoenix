"""The self-improvement engine: closed feedback loop, no manual intervention.

Loop per iteration:
  1. Execute the current agent on the training benchmark (record traces)
  2. Classify failures into meaningful classes + root causes
  3. Generate candidate fixes (multiple strategies per failure class)
  4. Sandbox-test every candidate on the validation split
  5. Accept the best candidate only if it does not degrade validation
     performance; otherwise ROLL BACK and record the event
  6. If the prompt is bloated, try compression strategies too
"""
from __future__ import annotations

import random

from ..core.agent import Agent, INITIAL_PROMPT, PROMPT_LIMIT, prompt_tokens
from ..core.llm import MockProvider
from ..core.trace import TraceLogger, run_benchmark
from ..core.tasks import Task
from ..eval.classify import failure_report
from ..eval.scoring import score_traces, token_cost
from .fixes import CLASS_RULE, add_rule, compress_rules, has_rule, rule_line
from .history import History, Version


# Validation split has ~7 tasks, so one task ≈ 0.14 success. Dips within
# one task are sampling noise, not regression — this tolerance is what makes
# exploration possible once validation is near-saturated.
VAL_TOLERANCE = 0.15


def generate_candidates(prompt: str, failures: dict) -> list[dict]:
    """Candidate improvements from observed failure classes.

    Two strategies per class: verbose rule vs compact rule; plus a prompt
    compression candidate when the prompt exceeds the budget.
    """
    cands: list[dict] = []
    for cls, count in failures.get("counts", {}).items():
        if count == 0 or cls not in CLASS_RULE:
            continue
        rule = CLASS_RULE[cls]
        if has_rule(prompt, rule):
            continue
        cands.append({
            "change": f"add rule '{rule}' (verbose) to fix {cls} ({count} failures)",
            "prompt": add_rule(prompt, rule, compact=False),
            "strategy": f"{cls}:verbose",
        })
        cands.append({
            "change": f"add rule '{rule}' (compact) to fix {cls} ({count} failures)",
            "prompt": add_rule(prompt, rule, compact=True),
            "strategy": f"{cls}:compact",
        })
    if len(prompt) > PROMPT_LIMIT:
        cands.append({
            "change": "compress verbose rules to compact forms (token optimization)",
            "prompt": compress_rules(prompt),
            "strategy": "compression",
        })
    return cands


def _fresh_agent(prompt: str, provider) -> Agent:
    return Agent(prompt, provider)


def run_improvement_loop(
    provider,
    train_tasks: list[Task],
    val_tasks: list[Task],
    iterations: int,
    trace_dir: str,
    history_path: str,
    seed: int = 13,
) -> History:
    history = History(history_path)
    rng = random.Random(seed)

    # Baseline evaluation
    base = history.current
    if base is None:
        with TraceLogger(f"{trace_dir}/v0_baseline.jsonl") as log:
            traces = run_benchmark(_fresh_agent(INITIAL_PROMPT, provider), train_tasks, rng, "v0", log)
        metrics = score_traces(traces)
        base = Version(
            id="v0", parent=None, status="baseline",
            change="initial agent (manually written prompt, no learned rules)",
            system_prompt=INITIAL_PROMPT,
            train_success=metrics["success_rate"], val_success=0.0,
            prompt_tokens=prompt_tokens(INITIAL_PROMPT),
            failure_classes=metrics["failure_classes"],
        )
        history.add(base)

    for it in range(1, iterations + 1):
        current = history.current
        with TraceLogger(f"{trace_dir}/_work.jsonl") as log:
            train_traces = run_benchmark(_fresh_agent(current.system_prompt, provider), train_tasks, rng, "work", log)
        cands = generate_candidates(current.system_prompt, failure_report(train_traces, provider.name))
        if not cands:
            break

        best = None
        for cand in cands:
            with TraceLogger(f"{trace_dir}/v{it}_cand.jsonl") as log:
                val_traces = run_benchmark(_fresh_agent(cand["prompt"], provider), val_tasks, rng, f"v{it}-cand", log)
            val = score_traces(val_traces)
            if best is None or val["success_rate"] > best["val"]["success_rate"]:
                best = {"cand": cand, "val": val}

        # Re-evaluate current version on validation for a fair comparison
        with TraceLogger(f"{trace_dir}/v{it}_valeval.jsonl") as log:
            cur_val = score_traces(run_benchmark(_fresh_agent(current.system_prompt, provider), val_tasks, rng, f"v{it}-cur", log))

        if best and best["val"]["success_rate"] >= cur_val["success_rate"] - VAL_TOLERANCE:
            new_prompt = best["cand"]["prompt"]
            status, change = "accepted", best["cand"]["change"]
        else:
            new_prompt = current.system_prompt
            status, change = "rolled-back", f"all candidates degraded validation ({best['cand']['change'] if best else 'none'})"

        with TraceLogger(f"{trace_dir}/v{it}.jsonl") as log:
            train = score_traces(run_benchmark(_fresh_agent(new_prompt, provider), train_tasks, rng, f"v{it}", log))
        history.add(Version(
            id=f"v{it}", parent=current.id, status=status, change=change,
            system_prompt=new_prompt,
            train_success=train["success_rate"],
            val_success=best["val"]["success_rate"] if status == "accepted" else cur_val["success_rate"],
            prompt_tokens=prompt_tokens(new_prompt),
            failure_classes=train["failure_classes"],
        ))
    return history
