# Project Handoff

Last updated: 2026-10-13

Read this file for the current project state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; detailed decisions belong in the
tracked specifications; phase history and gates belong in the roadmap.

## Current position

- Active branch: `codex/post-consultation-migration`.
- Latest verified implementation commit: `fcc3f9f`.
- Latest measured full suite: 1,201 passed and 1 skipped on 2026-10-13.
- The post-consultation Phase 1 contract migration is still in progress.
- Completed slices cover the four-model identity contract, leakage-safe outer
  grouping, five-fold `StratifiedGroupKFold` using merged
  `leakage_group_id`, tracked shared specifications, and commit-based access to
  the pre-consultation baseline at `72f4d56`.
- Remaining Phase 1 contracts cover model-family preprocessing, the classical
  feature/search protocols, artifact types, inference score semantics, and the
  dashboard.

## Immediate next slice

First resolve any outstanding review finding on the current pull request. If
the review is clean, replace the legacy single image-preprocessing contract with
separate classical and CNN contracts in configuration, validation, and focused
tests:

1. preserve the classical 64 by 64 RGB contract;
2. add the CNN 128 by 128 aspect-preserving square black-padding and bilinear-
   resize contract, with normalization tied to the selected official
   Torchvision weight identifier; and
3. reject missing, cross-wired, or unsupported model-family settings.

This is a contract-only slice. Do not implement image transforms, install CNN
dependencies, extract features, generate the manifest, or begin training.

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

