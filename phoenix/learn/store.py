"""Persistent memory: every question asked, the user's marks, lessons and quiz results."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

PUNCT = "?!.,;:\"'()[]{}<>"
STOPWORDS = {"a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on", "and", "or",
             "what", "who", "how", "why", "when", "where", "which", "do", "does", "did",
             "can", "you", "me", "i", "it", "for", "with", "about", "explain", "define"}


def normalize(question: str) -> str:
    """Key for 'same question'. Keeps inner symbols, so 2+2 and 2*2 stay different."""
    return " ".join(question.casefold().split()).rstrip("?!. ")


def keywords(text: str) -> set[str]:
    words = {w.strip(PUNCT) for w in text.casefold().split()}
    return words - STOPWORDS - {""}


class Memory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data = {"items": [], "lessons": [], "events": [], "round": 0}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: a crash never leaves half a file

    @property
    def items(self) -> list[dict]:
        return self.data["items"]

    def get(self, item_id: int) -> dict:
        return next(i for i in self.items if i["id"] == item_id)

    def find(self, question: str) -> dict | None:
        key = normalize(question)
        return next((i for i in self.items if normalize(i["question"]) == key), None)

    def add(self, question: str) -> dict:
        item = {"id": len(self.items) + 1, "question": question.strip(), "answer": "",
                "rejected": [], "verified": False, "self_score": None, "asked": 0,
                "mistakes": 0, "streak": 0, "needs_review": False, "last_round": 0}
        self.items.append(item)
        return item

    def similar(self, question: str, limit: int = 3, exclude: int | None = None) -> list[dict]:
        """Related past questions with a usable answer (keyword overlap)."""
        q = keywords(question)
        scored = []
        for item in self.items:
            k = keywords(item["question"])
            if item["id"] == exclude or not item["answer"] or not q or not k:
                continue
            score = len(q & k) / len(q | k)
            if score >= 0.25:
                scored.append((item["verified"], score, item))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [x[2] for x in scored[:limit]]

    def active_lessons(self) -> list[str]:
        return [l["text"] for l in self.data["lessons"] if l["status"] == "accepted"]

    def log(self, kind: str, item_id: int, correct: bool | None = None) -> None:
        self.data["events"].append({"t": int(time.time()), "kind": kind, "item": item_id,
                                    "correct": correct, "round": self.data["round"]})
