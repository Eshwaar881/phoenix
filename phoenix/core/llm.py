"""LLM providers.

Two modes:

- ``MockProvider`` — a deterministic simulated agent policy. An attempt
  succeeds when every rule required by the task is present in the system
  prompt (as a ``[rule:<name>]`` marker). This makes the full
  evaluate-classify-optimize loop runnable offline, reproducibly, with no
  API keys — ideal for demos, CI and judge walkthroughs.

- ``OpenAICompatProvider`` — any OpenAI-compatible endpoint (OpenAI,
  Anthropic via proxy, vLLM, Ollama...). Used by the optional live mode.
"""
from __future__ import annotations

import random
from typing import Protocol


class Provider(Protocol):
    name: str

    def complete(self, messages: list[dict]) -> str:
        ...


class MockProvider:
    """Deterministic policy simulator (seeded, no network)."""

    name = "mock"

    def __init__(self, seed: int = 13):
        self.rng = random.Random(seed)

    def complete(self, messages: list[dict]) -> str:
        raise NotImplementedError(
            "MockProvider drives policy decisions via Agent.attempt(); it does not chat."
        )


class OpenAICompatProvider:
    """OpenAI-compatible chat provider for live mode."""

    name = "live"

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def complete(self, messages: list[dict]) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.2
        )
        return resp.choices[0].message.content or ""
