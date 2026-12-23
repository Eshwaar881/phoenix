"""Versioned agent history: every accepted/rolled-back modification is auditable."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Version:
    id: str
    parent: str | None
    status: str            # "accepted" | "rolled-back" | "baseline"
    change: str            # human-readable description of the patch
    system_prompt: str
    train_success: float
    val_success: float
    prompt_tokens: int
    failure_classes: dict


class History:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.versions: list[Version] = []
        if self.path.exists():
            self.versions = [Version(**v) for v in json.loads(self.path.read_text())]

    def add(self, v: Version) -> None:
        self.versions.append(v)
        self.path.write_text(json.dumps([asdict(x) for x in self.versions], indent=2))

    @property
    def current(self) -> Version | None:
        for v in reversed(self.versions):
            if v.status in ("accepted", "baseline"):
                return v
        return None

    def best(self) -> Version | None:
        acc = [v for v in self.versions if v.status in ("accepted", "baseline")]
        return max(acc, key=lambda v: v.val_success) if acc else None

    def events(self) -> list[dict]:
        return [
            {
                "version": v.id,
                "status": v.status,
                "change": v.change,
                "train_success": v.train_success,
                "val_success": v.val_success,
                "prompt_tokens": v.prompt_tokens,
            }
            for v in self.versions
        ]
