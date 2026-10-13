# Malaria Detection System

This repository is a learning-first machine-learning capstone comparing three classical pipelines with one transfer-learned CNN for classifying segmented blood-cell images as `Parasitized` or `Uninfected`.

Before every task, read [the learning workflow](docs/agent-instructions/learning-workflow.md), then read `docs/project-handoff.md` as the source of truth for immediate context.

## Core Working Rules

- The user's understanding matters more than implementation speed.
- Work in small, explainable steps. Before a meaningful edit, experiment, install, training run, artifact generation, staging operation, or commit, explain the purpose and ask one useful prediction or understanding check.
- Prefer checks about transferable skills: Python behavior, data leakage, dataset splitting, feature engineering, model evaluation, reproducibility, testing, debugging, and Git.
- Let the user attempt the first small implementation when practical. Generate code when the user requests a demonstration, after an attempt, or for mechanical boilerplate.
- Never report an experiment result that was not measured. Keep cross-validation, validation, and final test results clearly separated.
- Treat the project as educational research, not a clinical diagnostic system.

## Conditional Context

Read these files only when the current task requires them:

- `docs/project-overview.md`: product purpose, approved models, high-level data flow, or source-of-truth routing.
- `docs/specifications/modeling-direction.md`: current adviser-approved model lineup, staged feature experiments, scope-transition conflicts, or open CNN decisions.
- `learning/plan.md`: starting or completing a milestone, choosing the next task, or changing scope.
- `learning/knowledge-graph.md`: assessing prior knowledge before a learning check or recording demonstrated understanding.
- `docs/agent-instructions/file-map.md`: locating a component or creating, deleting, or moving files.
- `docs/quality/manual-qa.md`: testing a completed feature, training workflow, artifact, or dashboard behavior.
- `docs/agent-instructions/ml-safety.md`: dataset handling, splitting, training, evaluation, model artifacts, uploads, privacy, or medical-facing wording.
- `prd.md`: product requirements, acceptance criteria, or scope questions.
- `architecture.md`: implementation boundaries, component responsibilities, or end-to-end data flow.
- `tasks.md`: detailed implementation checklist.

Do not load all context files by default. Preserve progressive disclosure.

