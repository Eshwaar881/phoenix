"""Execution traces: full records of every attempt, stored as JSONL."""
from __future__ import annotations

import json
import time
from pathlib import Path


class TraceLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, record: dict) -> None:
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def run_benchmark(agent, tasks, rng, version: str, logger: TraceLogger) -> list[dict]:
    """Run the agent over every task, logging each trace."""
    traces = []
    for task in tasks:
        start = time.time()
        result = agent.attempt(task, rng=rng)
        record = {
            "version": version,
            "task_id": task.id,
            "description": task.description,
            "success": result["success"],
            "failure_class": result["failure_class"],
            "missing_rules": result["missing_rules"],
            "tool_calls": result["tool_calls"],
            "final_answer": result["final_answer"],
            "latency_ms": int((time.time() - start) * 1000),
        }
        logger.log(record)
        traces.append(record)
    return traces


def load_traces(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
