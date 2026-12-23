"""Failure classification: turns raw traces into labeled failure classes.

Mock mode recovers the class from missing rules (perfect oracle). Live mode
uses trace heuristics; an LLM classifier can be plugged in here.
"""
from __future__ import annotations

from collections import Counter

from ..core.tasks import RULE_FAILURE


def classify(trace: dict, provider_name: str) -> str | None:
    if trace["success"]:
        return None
    if provider_name == "mock":
        missing = trace.get("missing_rules") or []
        return RULE_FAILURE[missing[0]] if missing else "reasoning_error"
    # live heuristics
    calls = trace.get("tool_calls", [])
    if any(not c.get("ok") for c in calls):
        return "bad_args"
    if not calls:
        return "missing_instruction"
    return "reasoning_error"


def failure_report(traces: list[dict], provider_name: str) -> dict:
    """Ranked failure classes with root-cause hints (the 'why' behind failures)."""
    counts: Counter = Counter()
    root_causes: Counter = Counter()
    for t in traces:
        cls = classify(t, provider_name)
        if cls:
            counts[cls] += 1
            for r in t.get("missing_rules", []):
                root_causes[r] += 1
    total = max(1, len(traces))
    return {
        "counts": dict(counts.most_common()),
        "rates": {k: round(v / total, 3) for k, v in counts.items()},
        "root_causes": dict(root_causes.most_common()),
    }
