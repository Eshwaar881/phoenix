"""Fix library: failure class -> candidate prompt/workflow patches.

Every fix is a *strategy* with multiple variants. The optimizer tests each
candidate in a sandbox (validation split) before accepting it — patches that
degrade performance are rolled back automatically.
"""
from __future__ import annotations

# The six operating rules the agent may learn.
RULES: dict[str, dict[str, str]] = {
    "select_tool": {
        "instruction": "Before calling a tool, name the subtask out loud and confirm the chosen tool actually matches that subtask.",
        "compact": "Match each subtask to the right tool before calling it.",
    },
    "verify_args": {
        "instruction": "Check every tool argument against the tool's schema and expected types before invoking the tool.",
        "compact": "Validate all tool arguments against the schema first.",
    },
    "plan_steps": {
        "instruction": "Break the objective into a short numbered plan and execute the steps in order.",
        "compact": "Plan numbered steps; execute in order.",
    },
    "verify_evidence": {
        "instruction": "Cross-check any retrieved evidence against a second source or the raw record before using it in your answer.",
        "compact": "Verify retrieved evidence before relying on it.",
    },
    "track_state": {
        "instruction": "After every tool call, write down the running state you need later (totals, selections, intermediate values).",
        "compact": "Note running state after each tool call.",
    },
    "complete_steps": {
        "instruction": "Maintain a checklist of required outputs and do not answer until every item is checked off.",
        "compact": "Answer only when the output checklist is complete.",
    },
}

# failure class -> the rule that fixes its root cause
CLASS_RULE: dict[str, str] = {
    "wrong_tool": "select_tool",
    "bad_args": "verify_args",
    "missing_instruction": "plan_steps",
    "skipped_verification": "verify_evidence",
    "context_loss": "track_state",
    "premature_answer": "complete_steps",
}

RULE_MARKER = lambda name: f"[rule:{name}]"  # noqa: E731


def rule_line(name: str, compact: bool = False) -> str:
    body = RULES[name]["compact" if compact else "instruction"]
    return f"- {RULE_MARKER(name)} {body}"


def has_rule(prompt: str, name: str) -> bool:
    return RULE_MARKER(name) in prompt


def add_rule(prompt: str, name: str, compact: bool = False) -> str:
    if has_rule(prompt, name):
        return prompt
    return prompt.rstrip() + "\n" + rule_line(name, compact)


def compress_rules(prompt: str) -> str:
    """Replace verbose rule lines with compact ones (markers preserved)."""
    out = []
    for line in prompt.splitlines():
        stripped = line.strip("- ").strip()
        for name, rule in RULES.items():
            if stripped.startswith(RULE_MARKER(name)):
                line = rule_line(name, compact=True)
                break
        out.append(line)
    return "\n".join(out)
