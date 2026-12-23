"""Streamlit dashboard: interactive Phoenix demo UI with login and live controls.

Run with:  python phoenix.py dashboard
Shows login authentication, interactive run configuration & task testing,
success-rate improvement curves, failure-class shrinkage, rollback events,
and the auditable version timeline.
"""
from __future__ import annotations

import hmac
import json
import os
import random
import re
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phoenix.core.agent import Agent
from phoenix.core.llm import MockProvider, OpenAICompatProvider
from phoenix.core.tasks import RULE_FAILURE, Task, builtin_suite, heldout_suite, split_tasks
from phoenix.core.trace import TraceLogger, run_benchmark
from phoenix.learn.store import Memory
from phoenix.learn.tutor import Tutor
from phoenix.learn.ui import render_ask, render_quiz, render_research
from phoenix.eval.scoring import score_traces, token_cost
from phoenix.optimize.engine import run_improvement_loop
from phoenix.tools.registry import TOOL_CATALOG

RESULTS = ROOT / "results"


def _configured_credentials() -> tuple[str, str, bool]:
    """Return (username, password, is_custom) from secrets/env or demo fallback."""
    try:
        auth = st.secrets.get("auth", {})
        if auth and auth.get("username") and auth.get("password"):
            return str(auth["username"]), str(auth["password"]), True
    except Exception:
        pass
    env_u, env_p = os.environ.get("PHOENIX_USER"), os.environ.get("PHOENIX_PASS")
    if env_u and env_p:
        return env_u, env_p, True
    return "admin", "phoenix123", False


def _render_login() -> None:
    """Render the login gate and halt until authenticated."""
    expected_user, expected_pass, is_custom = _configured_credentials()
    st.title("Phoenix — Sign In")
    st.caption("Authenticate to access the self-evaluating & self-improving AI agent dashboard.")

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")
        submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

    if not is_custom:
        st.info("Demo credentials — Username: `admin` | Password: `phoenix123` (override via Streamlit Secrets `[auth]` or `PHOENIX_USER`/`PHOENIX_PASS`).")

    if submitted:
        ok_u = hmac.compare_digest(username.strip(), expected_user)
        ok_p = hmac.compare_digest(password, expected_pass)
        if ok_u and ok_p:
            st.session_state["authenticated"] = True
            st.session_state["username"] = username.strip()
            st.rerun()
        else:
            st.error("Invalid username or password.")
    st.stop()


@st.cache_data
def load_saved_results() -> tuple[list[dict], dict]:
    history = json.loads((RESULTS / "history.json").read_text(encoding="utf-8"))
    summary_path = RESULTS / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return history, summary


def _build_provider(provider_kind: str, seed: int, model: str, base_url: str, api_key: str):
    if provider_kind == "live":
        return OpenAICompatProvider(model=model or "gpt-4o-mini", base_url=base_url or None, api_key=api_key)
    return MockProvider(seed=seed)


def _execute_run(provider_kind: str, iterations: int, seed: int, model: str, base_url: str, api_key: str) -> tuple[list[dict], dict]:
    """Run a fresh improvement + held-out evaluation loop in an isolated temp workspace."""
    provider = _build_provider(provider_kind, seed, model, base_url, api_key)

    train, val = split_tasks(builtin_suite())
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        history = run_improvement_loop(
            provider, train, val, iterations=iterations,
            trace_dir=str(tmp_path / "traces"),
            history_path=tmp_path / "history.json",
            seed=seed,
        )
        final = history.current
        rng = random.Random(seed)
        with TraceLogger(tmp_path / "traces" / "heldout.jsonl") as log:
            traces = run_benchmark(Agent(final.system_prompt, provider), heldout_suite(), rng, "heldout", log)

    held = score_traces(traces)
    base = history.versions[0]
    events = history.events()
    summary = {
        "baseline_train_success": base.train_success,
        "final_train_success": final.train_success,
        "final_val_success": final.val_success,
        "heldout_success": held["success_rate"],
        "generalization_delta": round(held["success_rate"] - base.train_success, 3),
        "versions": len(history.versions),
        "rollbacks": sum(1 for e in events if e["status"] == "rolled-back"),
        "token_cost": token_cost(final.system_prompt, traces),
        "final_failure_classes": final.failure_classes,
    }
    return [asdict(v) for v in history.versions], summary


def _render_sidebar() -> tuple[str, int]:
    """Render user session controls and interactive run inputs."""
    with st.sidebar:
        st.success(f"Signed in as **{st.session_state.get('username', 'user')}**")
        if st.button("Sign Out", use_container_width=True):
            st.session_state["authenticated"] = False
            st.rerun()

        st.divider()
        st.subheader("Run Configuration")
        provider_kind = st.radio("Provider", ["mock", "live"], horizontal=True)
        model = "gpt-4o-mini"
        base_url = ""
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if provider_kind == "live":
            api_key = st.text_input("OpenAI API Key", value=api_key, type="password")
            model = st.text_input("Model", value="gpt-4o-mini")
            base_url = st.text_input("Base URL (optional)", placeholder="https://api.openai.com/v1")

        iterations = st.slider("Iterations", min_value=1, max_value=10, value=8)
        seed = int(st.number_input("Random Seed", min_value=0, max_value=9999, value=13, step=1))

        col_run, col_reset = st.columns(2)
        if col_run.button("Run Loop", type="primary", use_container_width=True):
            if provider_kind == "live" and not api_key:
                st.error("Enter an API key for live mode.")
            else:
                with st.spinner("Running closed feedback loop..."):
                    h, s = _execute_run(provider_kind, iterations, seed, model, base_url, api_key)
                st.session_state["history"] = h
                st.session_state["summary"] = s
                st.rerun()
        if col_reset.button("Reset", use_container_width=True):
            st.session_state.pop("history", None)
            st.session_state.pop("summary", None)
            st.rerun()
    return {"kind": provider_kind, "seed": seed, "model": model, "base_url": base_url, "api_key": api_key}


def _render_charts(history: list[dict]) -> None:
    accepted = [h for h in history if h["status"] in ("baseline", "accepted")]
    try:
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_scatter(x=[h["id"] for h in accepted], y=[h["train_success"] for h in accepted],
                        name="train success", mode="lines+markers")
        fig.add_scatter(x=[h["id"] for h in accepted], y=[h["val_success"] for h in accepted],
                        name="validation success", mode="lines+markers")
        rollback_x = [h["id"] for h in history if h["status"] == "rolled-back"]
        if rollback_x:
            fig.add_scatter(x=rollback_x, y=[h["train_success"] for h in history if h["status"] == "rolled-back"],
                            name="ROLLED BACK", mode="markers", marker=dict(symbol="x", size=14))
        fig.update_layout(title="Success rate per version — the agent improving itself",
                          yaxis=dict(tickformat=".0%", range=[0, 1]))
        st.plotly_chart(fig, use_container_width=True)

        base_cls, final_cls = history[0]["failure_classes"], history[-1]["failure_classes"]
        classes = sorted(set(base_cls) | set(final_cls))
        fig2 = go.Figure([
            go.Bar(name="baseline", x=classes, y=[base_cls.get(c, 0) for c in classes]),
            go.Bar(name="final", x=classes, y=[final_cls.get(c, 0) for c in classes]),
        ])
        fig2.update_layout(barmode="group", title="Failure classes: baseline vs final (all six collapse)")
        st.plotly_chart(fig2, use_container_width=True)
    except ImportError:
        st.info("Install plotly for charts: pip install plotly")


def _render_interactive_tester(history: list[dict], provider_cfg: dict) -> None:
    st.subheader("Interactive Agent Sandbox")
    suite = builtin_suite()
    mode = st.radio("Task Source", ["Built-in benchmark task", "Custom task input"], horizontal=True)

    if mode == "Built-in benchmark task":
        task = st.selectbox("Choose a task", suite, format_func=lambda t: f"{t.id}: {t.description}")
    else:
        desc = st.text_area("Task description", value="Search catalog for 'Dune', verify the author, and compute 10% discount.")
        rules = st.multiselect("Required operating rules", list(RULE_FAILURE.keys()), default=["select_tool", "verify_evidence"])
        tools = st.multiselect("Tools expected", list(TOOL_CATALOG.keys()), default=["search", "calculator"])
        expected = st.text_input("Expected output", value="Frank Herbert")
        task = Task("custom", desc, tuple(rules), expected, tuple(tools) or ("calculator",), "custom")

    ver_ids = [h["id"] for h in history]
    selected_id = st.selectbox("Agent version to test", ver_ids, index=len(ver_ids) - 1)
    selected_ver = next(h for h in history if h["id"] == selected_id)

    if st.button("Test Selected Agent"):
        if provider_cfg["kind"] == "live" and not provider_cfg["api_key"]:
            st.error("Enter an API key in the sidebar for live mode.")
        else:
            provider = _build_provider(
                provider_cfg["kind"], provider_cfg["seed"],
                provider_cfg["model"], provider_cfg["base_url"], provider_cfg["api_key"],
            )
            result = Agent(selected_ver["system_prompt"], provider).attempt(
                task, rng=random.Random(provider_cfg["seed"])
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Outcome", "PASS" if result["success"] else "FAIL")
            c2.metric("Failure Class", result["failure_class"] or "none")
            c3.metric("Missing Rules", ", ".join(result["missing_rules"]) or "none")
            st.write("**Tool calls:**", result["tool_calls"])
            st.write("**Final answer:**", result["final_answer"])

    with st.expander(f"Inspect system prompt for {selected_id} ({selected_ver['status']})"):
        st.code(selected_ver["system_prompt"])


st.set_page_config(page_title="Phoenix — Self-Improving Agent", layout="wide")

if not st.session_state.get("authenticated"):
    _render_login()

provider_cfg = _render_sidebar()

def _render_benchmark() -> None:
    if "history" not in st.session_state:
        saved_history, saved_summary = load_saved_results()
        st.session_state["history"] = saved_history
        st.session_state["summary"] = saved_summary

    history = st.session_state["history"]
    summary = st.session_state["summary"]

    st.title("Phoenix: Self-Evaluating & Self-Improving AI Agent")
    st.caption("Closed feedback loop: execute → trace → classify failures → propose fixes → sandbox-test → accept / roll back")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Baseline success", f"{history[0]['train_success']:.0%}")
    col2.metric("Final success (train)", f"{history[-1]['train_success']:.0%}")
    col3.metric("Held-out success", f"{summary.get('heldout_success', 0):.0%}")
    col4.metric("Rollbacks prevented regressions", summary.get("rollbacks", 0))

    _render_charts(history)

    st.subheader("Version timeline (auditable)")
    st.dataframe([{k: h[k] for k in ("id", "status", "train_success", "val_success", "prompt_tokens", "change")}
                  for h in history], use_container_width=True)

    _render_interactive_tester(history, provider_cfg)


def _build_tutor() -> Tutor:
    user = re.sub(r"\W", "_", st.session_state.get("username", "user"))
    provider = None
    if provider_cfg["kind"] == "live":
        if provider_cfg["api_key"]:
            try:
                provider = _build_provider(**{"provider_kind": "live", "seed": provider_cfg["seed"],
                                              "model": provider_cfg["model"], "base_url": provider_cfg["base_url"],
                                              "api_key": provider_cfg["api_key"]})
            except ImportError:
                st.error("Live mode needs the openai package: pip install openai")
        else:
            st.warning("Enter an API key in the sidebar to use live mode.")
    return Tutor(Memory(ROOT / "data" / "memory" / f"{user}.json"), provider)


view = st.radio("View", ["Ask & Learn", "Quiz", "Research", "Benchmark"], horizontal=True)
if view == "Benchmark":
    _render_benchmark()
else:
    {"Ask & Learn": render_ask, "Quiz": render_quiz, "Research": render_research}[view](_build_tutor())
