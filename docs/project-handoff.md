# Project Handoff

Last updated: 2026-10-17

Read this file for the current project state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; detailed decisions belong in the
tracked specifications; phase history and gates belong in the roadmap.

## Current position

- Active branch: `codex/phase1-classical-search-contracts`.
- Verified implementation baseline before the current slice: `ef07fe2`, whose
  preprocessing-contract suite measured 1,286 passed on 2026-10-16.
- Latest measured full suite: 1,346 passed on 2026-10-17. Ruff lint passed on
  the same validated working tree.
- The post-consultation Phase 1 contract migration is still in progress.
- Completed slices cover the four-model identity contract, leakage-safe outer
  grouping, five-fold `StratifiedGroupKFold` using merged
  `leakage_group_id`, separate classical and CNN preprocessing contracts,
  the 1,838-value classical feature contract, model-specific scaling and
  grouped-fold searches, native score semantics, tracked shared specifications,
  and commit-based access to the pre-consultation baseline at `72f4d56`.
- Remaining Phase 1 contracts cover trusted artifact types, compatibility
  fingerprints, and the one-model dashboard selector.

## Immediate next slice

Encode trusted artifact, compatibility-fingerprint, and dashboard-selection
contracts in configuration, validation, and focused tests:

1. allowlist the classical joblib-pipeline and CNN state-dictionary artifact
   types;
2. require feature, preprocessing, and transformation fingerprints for
   compatibility checks; and
3. require the dashboard to select and load exactly one model at a time and to
   describe its native score without treating every score as a probability.

This is a contract-only slice. Do not implement artifact loading, single-image
inference, dashboard UI behavior, artifact generation, or training.

## Workstation setup

- Pull the active branch to obtain the shared overview, roadmap, handoff, agent
  instructions, and quality checklist.
- Do not copy `.venv`. Create or activate a Python 3.11 environment, install
  the pinned requirements, run the built-in environment report to a
  workstation-specific ignored output, run `pip check`, and rerun the full test
  suite before implementation.
- Raw data is read-only and excluded from Git. Confirm its expected local path
  before Phase 2 work.
- `learning/plan.md` and `learning/knowledge-graph.md` remain optional private
  learning records and must be transferred separately if desired.

