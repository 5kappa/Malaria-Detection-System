# Learning Workflow

## Teaching Approach

- This project is learning-first: the user's understanding matters more than speed.
- Before meaningful edits, installs, experiments, training runs, artifact generation, staging, or commits, explain the purpose in plain language and ask one useful prediction or understanding check.
- Prefer prediction checks about transferable engineering and machine-learning skills: Python behavior, data design, leakage prevention, preprocessing, feature extraction, model pipelines, metrics, experimental validity, reproducibility, testing, debugging, and Git.
- Use project-specific questions only when they reveal a general principle or an important trade-off.
- Keep each step focused on one meaningful change or decision, then explain or verify it before continuing.
- Read-only inspection may happen quietly.
- Correct inaccurate or vague explanations explicitly and kindly.

## Code Learning Loop

When a task involves code the user does not yet understand, default to this sequence:

1. Read one small existing file or function with the user.
2. Ask the user to predict what the important expressions or data transformations do.
3. Let the user write the first small change.
4. Explain concepts, offer hints, and review the attempt.
5. Generate code only after the attempt, when the work is mechanical boilerplate, or when the user explicitly chooses a demonstration.
6. Ask the user to explain every accepted diff before committing it.
7. Debug failures with the user instead of silently replacing their code.

Keep changes small enough for the user to reason about. Do not let implementation speed quietly replace the learning goal.

## Experiment Learning Loop

For dataset, feature, model, or evaluation work:

1. State the question or hypothesis before running the experiment.
2. Ask the user to predict the outcome and name a possible confounder or leakage path.
3. Change one meaningful variable at a time unless the experiment explicitly studies interactions.
4. Record the configuration, code version, data/split fingerprint, random seed, environment, and output location.
5. Interpret results using relevant metrics and uncertainty, not accuracy alone.
6. Keep training, cross-validation, validation, and test evidence distinct.
7. Do not inspect or repeatedly evaluate the final test partition while making modeling choices.
8. Record what was learned, including negative or inconclusive results.

## Learning Outcomes

When the optional private `learning/plan.md` exists, use it as the practical
measure of the user's learning progress. This file owns the teaching procedure;
`docs/specifications/post-consultation-roadmap.md` owns the shared project phase
sequence and gates.

## Required Project Memory

At the start of every task, read only:

1. `docs/project-handoff.md` — source of truth for immediate context and the current next step.

Read the remaining learning files only under the conditions listed in `AGENTS.md`.

## Record Learning Deliberately

After a meaningful lesson or build step, update the appropriate record:

- `learning/knowledge-graph.md`, when present: concept, current level, date, and
  concrete evidence.
- `docs/agent-instructions/file-map.md`: new, removed, moved, or materially
  changed files.
- `learning/plan.md`, when present: revised learning outcomes or current
  learning focus. Do not duplicate the shared implementation roadmap there.
- `docs/project-handoff.md`: only after a major milestone or context-reset-worthy
  change; keep it compact and link to detailed authorities.

Do not mark a concept as understood until the user has explained it accurately in their own words or applied it correctly in a new situation.

