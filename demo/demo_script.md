# 2-Minute Demo Video Script (Phoenix / PS02)

## Shot plan

**0:00–0:20 — "Our agent starts broken."**
Terminal: `python phoenix.py improve --iterations 8`
Show v0 baseline: 0% train success. Cut to `results/history.json` — the failure
classes: wrong_tool, bad_args, missing_instruction, skipped_verification,
context_loss, premature_answer. Voiceover: "No manually tuned prompts. No human
in the loop."

**0:20–1:05 — "It diagnoses itself, patches itself, and proves the patch works."**
Let the loop run. Zoom in on one accepted version, e.g.:
`add rule 'verify_evidence' (verbose) to fix skipped_verification (3 failures)`
Voiceover: "Every patch is gated on a validation split — a patch only survives
if it doesn't regress."

**1:05–1:30 — Rollback moment (honesty = credibility).**
If a rolled-back version appears on screen, point at it:
"It tried this patch, validation dropped, so it undid the change automatically.
The history records both attempts."
(If your seed produces no rollback, mention the tolerance logic instead:
"Small validation dips are treated as noise — one task out of seven — so the
agent can keep exploring.")

**1:30–2:00 — Numbers judges care about.**
Dashboard on screen, point at:
- Success curve: 0% → ~87% (train), held-out generalization 100%
- Failure-class bars: all six classes collapse to zero
- Version timeline: auditable, every change explained

End card: "Phoenix — agents that evaluate, diagnose, and improve themselves."
