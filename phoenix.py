#!/usr/bin/env python3
"""Phoenix CLI — self-evaluating, self-improving AI agents (PS02).

Commands:
  python phoenix.py improve   --iterations 6      run the closed feedback loop
  python phoenix.py report                      final metrics + summary.json
  python phoenix.py dashboard                   launch the improvement-curve UI
  python phoenix.py show v3                     inspect a version's prompt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from phoenix.core.agent import INITIAL_PROMPT, Agent
from phoenix.core.llm import MockProvider, OpenAICompatProvider
from phoenix.core.tasks import builtin_suite, heldout_suite, split_tasks
from phoenix.core.trace import TraceLogger, run_benchmark
from phoenix.eval.classify import classify, failure_report
from phoenix.eval.scoring import detection_f1, score_traces, token_cost
from phoenix.optimize.engine import run_improvement_loop
from phoenix.optimize.history import History

ROOT = Path(__file__).parent
TRACE_DIR = ROOT / "data" / "traces"
RESULTS = ROOT / "results"


def get_provider(args):
    if args.provider == "live":
        return OpenAICompatProvider(model=args.model, base_url=args.base_url,
                                    api_key=os.environ.get("OPENAI_API_KEY"))
    return MockProvider(seed=args.seed)


def cmd_improve(args):
    train, val = split_tasks(builtin_suite())
    provider = get_provider(args)
    history = run_improvement_loop(
        provider, train, val, iterations=args.iterations,
        trace_dir=str(TRACE_DIR), history_path=RESULTS / "history.json", seed=args.seed,
    )
    print(f"\n{'='*64}\nImprovement loop complete: {len(history.versions)} versions")
    print(f"{'ver':<6}{'status':<12}{'train':<8}{'val':<8}{'tokens':<8} change")
    for e in history.events():
        print(f"{e['version']:<6}{e['status']:<12}{e['train_success']:<8.2f}{e['val_success']:<8.2f}"
              f"{e['prompt_tokens']:<8}{e['change'][:60]}")


def cmd_report(args):
    history = History(RESULTS / "history.json")
    provider = get_provider(args)
    rng_seed = args.seed
    import random

    rng = random.Random(rng_seed)
    heldout = heldout_suite()
    final = history.current
    agent = Agent(final.system_prompt, provider)
    with TraceLogger(TRACE_DIR / "heldout_final.jsonl") as log:
        traces = run_benchmark(agent, heldout, rng, "heldout", log)
    held = score_traces(traces)
    base = history.versions[0]
    events = history.events()

    summary = {
        "baseline_train_success": base.train_success,
        "final_train_success": final.train_success,
        "final_val_success": final.val_success,
        "heldout_success": held["success_rate"],
        "generalization_delta": round(held["success_rate"] - base.train_success, 3),
        "versions": len(history.versions),
        "rollbacks": sum(1 for e in events if e["status"] == "rolled-back"),
        "iterations_to_peak": next((i for i, e in enumerate(events) if e["val_success"] == final.val_success), None),
        "token_cost": token_cost(final.system_prompt, traces),
        "final_failure_classes": final.failure_classes,
        "detection_f1": _detection_scores(),
        "versions_timeline": events,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "versions_timeline"}, indent=2))
    print(f"\nFull timeline -> results/history.json\nSummary     -> results/summary.json")


def _detection_scores():
    """Failure-class detection quality: classifier output vs ground truth."""
    import re

    from phoenix.core.trace import load_traces

    # earliest main run (baseline) has the richest failure distribution
    files = sorted((f for f in TRACE_DIR.glob("v*.jsonl") if re.fullmatch(r"v\d+\.jsonl", f.name)),
                   key=lambda p: int(re.fullmatch(r"v(\d+)\.jsonl", p.name).group(1)))
    if not files:
        return None
    gold, pred = [], []
    for t in load_traces(files[0]):
        gold.append(t["failure_class"] or "ok")
        pred.append(classify(t, "mock") or "ok")
    return detection_f1(gold, pred)


def cmd_dashboard(args):
    import subprocess
    subprocess.run([sys.executable, "-m", "streamlit", "run", "phoenix/viz/dashboard.py"], check=False)


def cmd_show(args):
    history = History(RESULTS / "history.json")
    v = next((x for x in history.versions if x.id == args.version), None)
    if not v:
        sys.exit(f"version {args.version} not found")
    print(f"--- {v.id} ({v.status}) ---\n{v.system_prompt}\n")
    print(f"train={v.train_success:.2f} val={v.val_success:.2f} failures={v.failure_classes}")


def main():
    p = argparse.ArgumentParser(description="Phoenix — self-improving AI agents")
    p.add_argument("--provider", choices=["mock", "live"], default="mock")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--base-url", default=None)
    p.add_argument("--seed", type=int, default=13)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("improve"); sp.add_argument("--iterations", type=int, default=6); sp.set_defaults(fn=cmd_improve)
    sp = sub.add_parser("report"); sp.set_defaults(fn=cmd_report)
    sp = sub.add_parser("dashboard"); sp.set_defaults(fn=cmd_dashboard)
    sp = sub.add_parser("show"); sp.add_argument("version"); sp.set_defaults(fn=cmd_show)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
