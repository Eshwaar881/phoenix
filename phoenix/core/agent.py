"""The Phoenix agent: system prompt + provider + tool registry + attempt logic."""
from __future__ import annotations

import json
import re

from .llm import MockProvider, Provider
from .tasks import RULE_FAILURE, Task
from ..tools.registry import TOOL_CATALOG

INITIAL_PROMPT = """You are a general-purpose assistant agent.
Answer the user's request. You may use tools when helpful.

Available tools:
""" + "\n".join(
    f"- {name}: {desc}" for name, desc in TOOL_CATALOG.items()
)

PROMPT_LIMIT = 1400  # above this the mock policy degrades (motivates compression fixes)


class Agent:
    """An agent = a system prompt + a provider + tools."""

    def __init__(self, system_prompt: str, provider: Provider):
        self.system_prompt = system_prompt
        self.provider = provider

    # ------------------------------------------------------------------ mock
    def attempt_mock(self, task: Task, rng) -> dict:
        """Deterministic simulated attempt: success requires the task's rules."""
        covered = [r for r in task.required_rules if f"[rule:{r}]" in self.system_prompt]
        missing = [r for r in task.required_rules if r not in covered]
        overlong = len(self.system_prompt) > PROMPT_LIMIT

        if missing:
            failure_class = RULE_FAILURE[missing[0]]
            success = rng.random() < 0.03  # rare fluke success
        else:
            failure_class = None
            success = rng.random() < 0.93
        if success and overlong:
            success = rng.random() < 0.75  # bloat penalty
            if not success:
                failure_class = "reasoning_error"

        return {
            "success": success,
            "failure_class": failure_class,
            "missing_rules": missing,
            "tool_calls": [{"tool": t, "ok": success} for t in task.tools],
            "final_answer": task.expected if success else "INCOMPLETE/WRONG",
        }

    # ------------------------------------------------------------------ live
    def attempt_live(self, task: Task) -> dict:
        """Minimal ReAct loop against a real LLM (live mode)."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task.description},
        ]
        tool_calls: list[dict] = []
        final = ""
        for _ in range(8):
            out = self.provider.complete(messages)
            m = re.search(r"```json\s*(\{.*?\})\s*```", out, re.S)
            if m:  # a tool call {"tool": ..., "args": {...}}
                try:
                    call = json.loads(m.group(1))
                    tool_calls.append({"tool": call.get("tool"), "ok": True})
                    messages.append({"role": "assistant", "content": out})
                    messages.append({"role": "user", "content": "Tool executed: ok"})
                    continue
                except Exception:
                    tool_calls.append({"tool": "?", "ok": False})
            final = out.strip()
            break
        success = task.expected.lower() in final.lower() if final else False
        return {
            "success": success,
            "failure_class": None if success else "reasoning_error",
            "missing_rules": [],
            "tool_calls": tool_calls,
            "final_answer": final,
        }

    def attempt(self, task: Task, rng=None) -> dict:
        if isinstance(self.provider, MockProvider):
            assert rng is not None
            return self.attempt_mock(task, rng)
        return self.attempt_live(task)


def prompt_tokens(text: str) -> int:
    """Rough token estimate (chars/4) used for the token-cost metric."""
    return max(1, len(text) // 4)
