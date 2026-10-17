# Project Handoff

Last updated: 2026-10-16

Read this file for the current project state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; detailed decisions belong in the
tracked specifications; phase history and gates belong in the roadmap.

## Current position

- Active branch: `codex/phase1-preprocessing-contracts`.
- Verified implementation baseline before the current slice: `fcc3f9f`.
- Latest measured full suite: 1,286 passed on 2026-10-16.
- The post-consultation Phase 1 contract migration is still in progress.
- Completed slices cover the four-model identity contract, leakage-safe outer
  grouping, five-fold `StratifiedGroupKFold` using merged
  `leakage_group_id`, separate classical and CNN preprocessing contracts,
  tracked shared specifications, and commit-based access to the
  pre-consultation baseline at `72f4d56`.
- Remaining Phase 1 contracts cover the classical feature/search protocols,
  artifact types, inference score semantics, and the dashboard.

## Immediate next slice

Encode the classical baseline and model-search contracts in configuration,
validation, and focused tests:

1. lock the 1,838-value HOG, LBP, then HSV feature order and dimensions;
2. require fold-local scaling for GNB and SVM, no scaling for Random Forest,
   and no PCA for any baseline candidate;
3. encode the seven-candidate exhaustive GNB search, seeded 30-candidate Random
   Forest search, and 21-candidate exhaustive SVM search on the same grouped
   folds; and
4. encode native model-score types and baseline decision boundaries.

This is a contract-only slice. Do not implement feature extraction, model
pipelines, search execution, artifact generation, or training.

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

