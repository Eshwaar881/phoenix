"""Benchmark task definitions for the Phoenix harness.

A Task is a single benchmark item. In ``mock`` provider mode the agent's
success is governed by which operating rules are present in its system
prompt (``required_rules``); in ``live`` mode the task's ``expected`` answer
is used to grade the agent's final response.
"""
from __future__ import annotations

from dataclasses import dataclass


FAILURE_CLASSES: dict[str, str] = {
    "wrong_tool": "Agent called an inappropriate tool for the subtask",
    "bad_args": "Tool invoked with malformed or incorrect arguments",
    "missing_instruction": "Agent lacked a required operating instruction",
    "skipped_verification": "Agent answered without verifying retrieved evidence",
    "context_loss": "Agent lost track of state across a multi-step task",
    "premature_answer": "Agent answered before completing all required steps",
    "reasoning_error": "Agent followed all rules but still produced a wrong answer",
}

# Which failure class a missing rule produces.
RULE_FAILURE: dict[str, str] = {
    "select_tool": "wrong_tool",
    "verify_args": "bad_args",
    "plan_steps": "missing_instruction",
    "verify_evidence": "skipped_verification",
    "track_state": "context_loss",
    "complete_steps": "premature_answer",
}


@dataclass(frozen=True)
class Task:
    id: str
    description: str
    required_rules: tuple[str, ...]  # rules a correct policy needs
    expected: str                     # gold answer used for grading
    tools: tuple[str, ...]            # tools the task needs
    category: str = "general"


def builtin_suite() -> list[Task]:
    """The built-in 24-task benchmark suite, spanning all failure classes."""
    T = [
        # --- needs select_tool ---
        Task("t01", "Compute (17 + 25) * 3", ("select_tool", "verify_args"), "126", ("calculator",), "math"),
        Task("t02", "Convert 72 F to Celsius using the right tool", ("select_tool",), "22.2", ("calculator", "convert"), "math"),
        Task("t03", "Search the catalog for 'baroque composers' then count results", ("select_tool", "verify_evidence"), "7", ("search",), "search"),
        Task("t04", "Sum the prices of the two cheapest items from the catalog", ("select_tool", "track_state"), "21.0", ("search", "calculator"), "search"),
        # --- needs verify_args ---
        Task("t05", "Divide 144 by 12", ("verify_args",), "12", ("calculator",), "math"),
        Task("t06", "Calculate a 15% tip on 86.40", ("verify_args",), "12.96", ("calculator",), "math"),
        Task("t07", "Fetch record id 'Q-77' from the catalog and report its status", ("select_tool", "verify_args", "verify_evidence"), "shipped", ("search",), "search"),
        # --- needs plan_steps ---
        Task("t08", "Convert 5 km to miles and multiply the result by 4", ("plan_steps", "verify_args"), "12.43", ("convert", "calculator"), "multi"),
        Task("t09", "Find the population of Portugal, then add 1 million", ("plan_steps", "select_tool", "track_state"), "10.47M", ("search", "calculator"), "multi"),
        Task("t10", "Compute average of 8, 15 and 31, then convert that to a percentage of 100", ("plan_steps", "verify_args"), "18.0", ("calculator",), "math"),
        # --- needs verify_evidence ---
        Task("t11", "Who wrote 'The Time Machine'? Verify against the catalog before answering", ("verify_evidence",), "H.G. Wells", ("search",), "search"),
        Task("t12", "Is product P-9 in stock? Cross-check the catalog entry", ("verify_evidence", "select_tool"), "yes", ("search",), "search"),
        Task("t13", "Confirm the release year of 'Kind of Blue' from the catalog", ("verify_evidence",), "1959", ("search",), "search"),
        # --- needs track_state ---
        Task("t14", "Start with 100, subtract 17, halve it, report it", ("track_state", "verify_args"), "41.5", ("calculator",), "math"),
        Task("t15", "Search catalog for 'jazz', keep the first title, search that title's author, report both", ("track_state", "select_tool"), "Kind of Blue / Miles Davis", ("search",), "search"),
        Task("t16", "Add 3 items priced 5.0, 7.5 and 8.5 then apply a 10% discount", ("track_state", "verify_args", "plan_steps"), "18.9", ("calculator",), "math"),
        # --- needs complete_steps ---
        Task("t17", "Convert 90 km/h to m/s AND state the conversion factor used", ("complete_steps",), "25.0 m/s; factor 3.6", ("convert",), "multi"),
        Task("t18", "List the 3 cheapest catalog items and their total", ("complete_steps", "select_tool"), "B,C,D / 21.0", ("search", "calculator"), "search"),
        Task("t19", "Compute 2^10 and also report 2^5", ("complete_steps", "verify_args"), "1024; 32", ("calculator",), "math"),
        # --- mixed / harder ---
        Task("t20", "Find 'Dune' in the catalog, verify the author, convert its price to EUR at 1.08", ("select_tool", "verify_evidence", "verify_args"), "Frank Herbert; 18.52", ("search", "convert"), "multi"),
        Task("t21", "Plan: search 'python books', verify top hit, compute 20% of its price, report all three", ("plan_steps", "verify_evidence", "verify_args"), "Automate the Boring Stuff; 6.4", ("search", "calculator"), "multi"),
        Task("t22", "Starting balance 250, debit 60, credit 15, then 10% interest, report balance", ("track_state", "plan_steps", "verify_args"), "225.5", ("calculator",), "math"),
        Task("t23", "Search 'rock albums', keep top 2, verify both exist, sum their years of release", ("select_tool", "track_state", "verify_evidence"), "3976", ("search", "calculator"), "multi"),
        Task("t24", "Convert 3.5 hours to minutes, verify against the table, then multiply by 2", ("complete_steps", "verify_evidence", "verify_args"), "420", ("convert", "calculator"), "multi"),
    ]
    return T


def heldout_suite(seed: int = 7) -> list[Task]:
    """Generated unseen tasks used to measure generalization (PS02 metric).

    Templated around the same six rules so held-out success measures
    transfer of learned strategies rather than memorization.
    """
    import hashlib

    tasks: list[Task] = []
    rules = ["select_tool", "verify_args", "plan_steps", "verify_evidence", "track_state", "complete_steps"]
    for i in range(12):
        h = int(hashlib.md5(f"heldout-{seed}-{i}".encode()).hexdigest(), 16)
        a, b = 10 + h % 80, 3 + (h >> 8) % 40
        combo = tuple(sorted({rules[h % 6], rules[(h >> 4) % 6]}))
        ans = str(a * b // 2)
        tasks.append(Task(f"h{i:02d}", f"Held-out computation {a} x {b} / 2 with full procedure", combo, ans, ("calculator",), "heldout"))
    return tasks


def split_tasks(tasks: list[Task], val_fraction: float = 0.3) -> tuple[list[Task], list[Task]]:
    """Deterministic split: training tasks (used by the optimizer) vs validation."""
    import hashlib

    train, val = [], []
    for t in tasks:
        h = int(hashlib.md5(t.id.encode()).hexdigest(), 16)
        (val if (h % 100) < val_fraction * 100 else train).append(t)
    return train, val
