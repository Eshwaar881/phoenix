"""Streamlit screens for Ask & Learn, Quiz and Research data."""
from __future__ import annotations

import csv
import io

import streamlit as st

from .tutor import MASTERY_STREAK, MAX_QUIZ, Tutor


def _attempt(action):
    """Run a model-backed action and show failures instead of crashing."""
    try:
        with st.spinner("Working..."):
            return action()
    except Exception as exc:  # network, bad key, unknown model...
        st.error(f"Model request failed: {exc}")
        return None


def render_ask(tutor: Tutor) -> None:
    st.subheader("Ask the agent anything")
    if not tutor.provider:
        st.info("Offline mode: the agent only knows what you teach it. "
                "Choose 'live' in the sidebar for AI answers.")
    with st.form("ask_form", clear_on_submit=True):
        question = st.text_area("Your question")
        if st.form_submit_button("Ask", type="primary") and question.strip():
            item = _attempt(lambda: tutor.ask(question))
            if item:
                st.session_state["current_item"] = item["id"]
                st.session_state.pop("notice", None)

    if "current_item" not in st.session_state:
        return
    item = tutor.memory.get(st.session_state["current_item"])
    st.markdown("**Question:**")
    st.write(item["question"])
    if notice := st.session_state.get("notice"):
        st.success(notice)

    if item["answer"]:
        st.markdown("**Answer:**")
        st.write(item["answer"])
        if item["verified"]:
            st.caption("Verified by you")
        elif item["self_score"] is not None:
            st.caption(f"Agent's self-evaluation: {item['self_score']}/10 (not yet checked by you)")
        related = []
    else:
        st.warning("No answer yet.")
        related = tutor.memory.similar(item["question"], exclude=item["id"])
    for other in related:
        with st.expander(f"Related: {other['question']}"):
            st.write(other["answer"])

    key = f"{item['id']}_{item['mistakes']}"
    correction = st.text_area("Correct answer (to teach or correct the agent)", key=f"fix_{key}")
    c1, c2, c3 = st.columns(3)
    if c1.button("Answer is right", disabled=not item["answer"], key=f"ok_{key}"):
        st.session_state["notice"] = tutor.mark(item["id"], True)
        st.rerun()
    if c2.button("Answer is wrong", disabled=not item["answer"], key=f"bad_{key}"):
        message = _attempt(lambda: tutor.mark(item["id"], False, correction))
        if message:
            st.session_state["notice"] = message
            st.rerun()
    if c3.button("Teach this answer", disabled=bool(item["answer"]), key=f"teach_{key}"):
        if correction.strip():
            tutor.teach(item["id"], correction)
            st.session_state["notice"] = "Learned."
            st.rerun()
        else:
            st.error("Type the answer first.")


def render_quiz(tutor: Tutor) -> None:
    st.subheader("Quiz")
    open_mistakes = sum(i["needs_review"] for i in tutor.memory.items)
    st.caption(f"{len(tutor.memory.items)} questions asked so far, {open_mistakes} open mistakes. "
               f"Mistakes come first and clear after {MASTERY_STREAK} correct answers in a row.")
    size = st.slider("Questions in this quiz", 1, MAX_QUIZ, 5)
    if st.button("Start new quiz", type="primary"):
        st.session_state.update(quiz=tutor.build_quiz(size), quiz_pos=0, quiz_score=0, revealed=False)
        if not st.session_state["quiz"]:
            st.warning("Nothing to quiz on yet. Ask a question first and make sure it has an answer.")

    quiz = st.session_state.get("quiz")
    if not quiz:
        return
    pos = st.session_state["quiz_pos"]
    if pos >= len(quiz):
        st.success(f"Quiz finished: {st.session_state['quiz_score']} / {len(quiz)} correct.")
        return

    item = tutor.memory.get(quiz[pos])
    key = f"{tutor.memory.data['round']}_{pos}"
    st.progress(pos / len(quiz), text=f"Question {pos + 1} of {len(quiz)}")
    if item["needs_review"]:
        st.caption("Repeated because of an earlier mistake")
    st.write(item["question"])
    attempt = st.text_area("Your answer", key=f"attempt_{key}")
    if not st.session_state["revealed"]:
        if st.button("Check answer"):
            st.session_state["revealed"] = True
            st.session_state.pop("suggestion", None)
            if tutor.provider and attempt.strip() and item["answer"]:
                st.session_state["suggestion"] = _attempt(
                    lambda: tutor.grade(item["question"], attempt, item["answer"]))
            st.rerun()
        return

    st.markdown("**Stored answer:**")
    st.write(item["answer"] or "No correct answer stored yet. Add one below.")
    if item["answer"] and not item["verified"]:
        st.caption("Not yet verified by you; it could be wrong.")
    suggestion = st.session_state.get("suggestion")
    if suggestion and suggestion["score"] is not None:
        st.info(f"AI grade: {suggestion['score']}/10. {suggestion['problem']}  \nYou have the final say.")

    def advance(correct: bool) -> None:
        tutor.record_quiz(item["id"], correct)
        st.session_state["quiz_score"] += int(correct)
        st.session_state["quiz_pos"] += 1
        st.session_state["revealed"] = False
        st.rerun()

    c1, c2 = st.columns(2)
    if c1.button("I got it right", disabled=not item["answer"], key=f"r_{key}"):
        advance(True)
    if c2.button("I got it wrong", key=f"w_{key}"):
        advance(False)
    with st.expander("The stored answer is wrong or missing"):
        fix = st.text_area("Correct answer", key=f"quizfix_{key}")
        if st.button("Save correction", key=f"save_{key}") and fix.strip():
            # An agent mistake, not the user's: flag it and keep it for later quizzes.
            if _attempt(lambda: tutor.mark(item["id"], False, fix)):
                st.session_state["quiz"].pop(pos)
                st.session_state["revealed"] = False
                st.rerun()


def render_research(tutor: Tutor) -> None:
    st.subheader("Research data")
    events = tutor.memory.data["events"]
    marks = [e for e in events if e["kind"] == "mark"]
    quizzes = [e for e in events if e["kind"] == "quiz"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Questions asked", sum(e["kind"] == "ask" for e in events))
    c2.metric("Agent answers marked right",
              f"{sum(e['correct'] for e in marks) / len(marks):.0%}" if marks else "n/a")
    c3.metric("Quiz accuracy",
              f"{sum(e['correct'] for e in quizzes) / len(quizzes):.0%}" if quizzes else "n/a")

    rounds: dict[int, list[bool]] = {}
    for e in quizzes:
        rounds.setdefault(e["round"], []).append(e["correct"])
    if rounds:
        st.markdown("**Accuracy per quiz**")
        st.dataframe([{"quiz": r, "answered": len(v), "accuracy": round(sum(v) / len(v), 2)}
                      for r, v in sorted(rounds.items())])
    if tutor.memory.data["lessons"]:
        st.markdown("**Rules the agent proposed (kept or rolled back)**")
        st.dataframe(tutor.memory.data["lessons"])
    if events:
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)
        st.download_button("Download event log (CSV)", out.getvalue(), "events.csv", "text/csv")
