# Project Handoff

Last updated: 2026-10-18

Read this file for the current project state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; detailed decisions belong in the
tracked specifications; phase history and gates belong in the roadmap.

## Current position

- Active branch: `codex/phase1-artifact-dashboard-contracts`.
- Verified implementation baseline before the current slice: `d91b6b8`, the
  merged parent commit for PR #7.
- Latest measured full suite: 1,505 passed and 1 skipped on 2026-10-18. Ruff
  lint passed on the same branch (user-verified); `ruff format --check` was
  not run.
- The post-consultation Phase 1 contract migration is complete.
- Completed slices cover the four-model identity contract, leakage-safe outer
  grouping, five-fold `StratifiedGroupKFold` using merged
  `leakage_group_id`, separate classical and CNN preprocessing contracts,
  the 1,838-value classical feature contract, model-specific scaling and
  grouped-fold searches, native score semantics, tracked shared specifications,
  and commit-based access to the pre-consultation baseline at `72f4d56`.
- The completed artifact/dashboard slice allowlists trusted local scikit-learn
  Pipeline joblib artifacts and PyTorch weights-only CNN artifacts, requires
  family-specific compatibility identities (including model-specific classical
  feature-set fingerprint sources), and locks one-model dashboard selection
  without fallback or ensemble behavior.

## Immediate next slice

Begin Phase 2 dataset identity and leakage-safe partition work:

1. validate the official patient-to-cell mappings and canonical patient IDs;
2. derive SHA-256 duplicate groups and merged `leakage_group_id` components;
3. produce the fixed 70/15/15 partition assignment without opening held-out
   test data.

Keep raw data read-only and record the manifest and split fingerprints needed
for reproducibility.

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

