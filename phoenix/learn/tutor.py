"""Ask -> self-evaluate -> user marks -> learn -> quiz (mistakes first).

``provider`` is any object with ``complete(messages) -> str``. With ``None``
(offline mode) nothing is generated: the user teaches the answers.
"""
from __future__ import annotations

import json
import re

from .store import Memory

MAX_QUIZ = 10        # hard limit on quiz length
MASTERY_STREAK = 2   # consecutive correct quiz answers that clear a mistake
MAX_LESSONS = 10     # keeps the system prompt from bloating

BASE_PROMPT = ("You are a helpful tutor. Answer the question accurately and concisely. "
               "If you are not sure, say so.")


def parse_json(text: str) -> dict:
    """Read the first JSON object in a model reply; {} if there is none."""
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        value = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


class Tutor:
    def __init__(self, memory: Memory, provider=None):
        self.memory = memory
        self.provider = provider

    def _chat(self, system: str, user: str) -> str:
        return self.provider.complete([{"role": "system", "content": system},
                                       {"role": "user", "content": user}])

    # ------------------------------------------------------------ answering
    def _generate(self, question: str, lessons: list[str], exclude: int | None = None,
                  rejected: list[str] | None = None) -> str:
        system = BASE_PROMPT
        if lessons:
            system += "\nRules learned from past mistakes:\n" + "\n".join(f"- {l}" for l in lessons)
        known = [i for i in self.memory.similar(question, exclude=exclude) if i["verified"]]
        if known:
            system += "\nFacts the user has verified:\n" + "\n".join(
                f"Q: {i['question']}\nA: {i['answer']}" for i in known)
        if rejected:
            system += "\nThe user marked these answers WRONG, do not repeat them:\n" + "\n".join(rejected)
        return self._chat(system, question).strip()

    def grade(self, question: str, answer: str, reference: str = "") -> dict:
        """AI grading -> {"score": 0-10 or None, "problem": str}."""
        user = f"Question: {question}\nAnswer to grade: {answer}"
        if reference:
            user += f"\nCorrect reference answer: {reference}"
        out = parse_json(self._chat(
            'You are a strict examiner. Reply only with JSON: {"score": <0-10>, "problem": "<short>"}',
            user))
        score = out.get("score")
        return {"score": score if isinstance(score, (int, float)) else None,
                "problem": str(out.get("problem", ""))}

    def _answer_and_check(self, item: dict) -> None:
        """Generate, self-evaluate, and revise once if the self-score is low."""
        lessons = self.memory.active_lessons()
        answer = self._generate(item["question"], lessons, item["id"], item["rejected"])
        check = self.grade(item["question"], answer)
        if check["score"] is not None and check["score"] < 7:
            revised = self._generate(item["question"], lessons + [f"Fix this problem: {check['problem']}"],
                                     item["id"], item["rejected"])
            recheck = self.grade(item["question"], revised)
            if recheck["score"] is not None and recheck["score"] > check["score"]:
                answer, check = revised, recheck
        item["answer"], item["self_score"] = answer, check["score"]

    def ask(self, question: str) -> dict:
        item = self.memory.find(question) or self.memory.add(question)
        item["asked"] += 1
        if not item["answer"] and self.provider:
            self._answer_and_check(item)
        self.memory.log("ask", item["id"])
        self.memory.save()  # the question is remembered even without an answer
        return item

    # ------------------------------------------------------------- learning
    def teach(self, item_id: int, answer: str) -> None:
        item = self.memory.get(item_id)
        item.update(answer=answer.strip(), verified=True, self_score=None)
        self.memory.save()

    def mark(self, item_id: int, correct: bool, correction: str = "") -> str:
        """Record the user's verdict on a stored answer. Returns a status message."""
        item = self.memory.get(item_id)
        self.memory.log("mark", item_id, correct)
        if correct:
            item["verified"] = bool(item["answer"])
            self.memory.save()
            return "Saved as verified."

        old = item["answer"]
        if old:
            item["rejected"].append(old)
        item.update(mistakes=item["mistakes"] + 1, streak=0, needs_review=True,
                    verified=False, answer="", self_score=None)
        correction = correction.strip()
        if correction:
            item.update(answer=correction, verified=True)
        self.memory.save()  # keep the mistake even if a model call below fails
        if not self.provider:
            return "Mistake saved. It will lead your next quiz."
        if not correction:
            self._answer_and_check(item)
            self.memory.save()
            return "Mistake saved and a new answer generated. Please check it."
        return self._learn_lesson(item, old)

    def _learn_lesson(self, item: dict, wrong: str) -> str:
        """Propose a general rule and keep it only if it passes a sandbox re-test."""
        rule = self._chat(
            "Write ONE short, general rule that would prevent this kind of mistake. "
            "Do not include the specific answer. Reply with the rule only.",
            f"Question: {item['question']}\nWrong answer: {wrong}\nCorrect answer: {item['answer']}").strip()
        if not rule:
            return "Correction saved."
        trial = (self.memory.active_lessons() + [rule])[-MAX_LESSONS:]
        # Re-test the missed question (correction hidden) plus two verified ones.
        others = [i for i in self.memory.items if i["verified"] and i["id"] != item["id"]][-2:]
        passed = True
        for probe in [item] + others:
            answer = self._generate(probe["question"], trial, exclude=probe["id"])
            score = self.grade(probe["question"], answer, probe["answer"])["score"]
            if score is None or score < 7:
                passed = False
                break
        self.memory.data["lessons"].append(
            {"text": rule, "item": item["id"], "status": "accepted" if passed else "rolled-back"})
        accepted = [l for l in self.memory.data["lessons"] if l["status"] == "accepted"]
        for stale in accepted[:-MAX_LESSONS]:
            stale["status"] = "retired"
        self.memory.save()
        verdict = "passed the re-test and was kept" if passed else "failed the re-test and was rolled back"
        return f"Correction saved. New rule {verdict}: {rule}"

    # ----------------------------------------------------------------- quiz
    def build_quiz(self, size: int = 5) -> list[int]:
        """Item ids: open mistakes first, then least recently quizzed, then most asked."""
        size = max(1, min(size, MAX_QUIZ))
        pool = [i for i in self.memory.items if i["answer"] or i["needs_review"]]
        pool.sort(key=lambda i: (not i["needs_review"],
                                 -i["mistakes"] if i["needs_review"] else 0,
                                 i["last_round"], -i["asked"]))
        if pool:
            self.memory.data["round"] += 1
            self.memory.save()
        return [i["id"] for i in pool[:size]]

    def record_quiz(self, item_id: int, correct: bool) -> None:
        item = self.memory.get(item_id)
        item["last_round"] = self.memory.data["round"]
        if correct:
            item["streak"] += 1
            if item["streak"] >= MASTERY_STREAK:
                item["needs_review"] = False
        else:
            item.update(streak=0, mistakes=item["mistakes"] + 1, needs_review=True)
        self.memory.log("quiz", item_id, correct)
        self.memory.save()
