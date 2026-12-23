"""Scoring: success rate, failure-class distribution, token cost, detection F1."""
from __future__ import annotations

from collections import Counter

from ..core.agent import prompt_tokens


def score_traces(traces: list[dict]) -> dict:
    n = len(traces) or 1
    successes = sum(1 for t in traces if t["success"])
    classes = Counter(t["failure_class"] for t in traces if not t["success"] and t["failure_class"])
    return {
        "tasks": len(traces),
        "successes": successes,
        "success_rate": successes / n,
        "failure_classes": dict(classes),
        "recurring_failures": {k: v for k, v in classes.items() if v > 1},
    }


def detection_f1(gold: list[str], predicted: list[str]) -> dict:
    """Failure-class detection quality (macro precision/recall/F1)."""
    labels = sorted(set(gold) | set(predicted))
    tp = fp = fn = 0
    for g, p in zip(gold, predicted):
        tp += g == p and g != "ok"
        fp += g != p and p != "ok"
        fn += g != p and g != "ok" and p == "ok"
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}


def token_cost(system_prompt: str, traces: list[dict]) -> dict:
    per_call = prompt_tokens(system_prompt)
    return {
        "prompt_tokens_per_call": per_call,
        "total_tokens": per_call * max(1, len(traces)),
    }
