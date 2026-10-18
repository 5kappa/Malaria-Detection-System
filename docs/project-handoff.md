# Project Handoff

Last updated: 2026-10-18

Read this file for the current project state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; detailed decisions belong in the
tracked specifications; phase history and gates belong in the roadmap.

## Current position

- Active branch: `codex/phase2-dataset-partitions`.
- Verified implementation baseline before the current slice:
  `590d7574a659fd5fa65d0e82f953262d4b3214b9`, the merge commit for PR #8.
- Latest measured full suite: 1,536 passed and 1 skipped on 2026-10-18. Ruff
  was run separately by the user; its exact output was not captured here.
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
- Phase 2 validated both official NLM patient mappings, canonicalized 200
  patients (including both `C47P8` acquisition keys), hashed and decoded all
  27,558 images, found no corrupt or exact-duplicate images, and generated the
  fixed leakage-safe assignment: 19,305 train, 4,157 validation, and 4,096
  sealed test images. No patient, SHA-256 group, or merged leakage component
  crosses a partition.
- The generated manifest fingerprint is
  `88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f`;
  the split fingerprint is
  `ca59c62b189155f766a648818966c8c3691d17c9cbc7b88a21c1a82051947320`.
- Manifest artifact writes fail closed when an existing CSV/sidecar pair is
  incomplete, internally inconsistent, or has a different manifest or split
  fingerprint. The writer recomputes incoming and persisted fingerprints and
  permits only identity-preserving, same-split regeneration. It also rejects
  identical, filesystem-equivalent, or nested CSV and JSON output paths before
  writing.
- Official patient-mapping parsing discards only trailing CSV padding; omitted
  list elements and other interior empty columns are rejected as malformed.
  Exact filename coverage is enforced without hard-coded patient-row counts.
- Dataset discovery fails on unexpected top-level class directories before
  mapping validation, hashing, or partition assignment begins.
- The manifest command reads its expected per-class image count, split
  fractions, and random seed from the validated pipeline configuration rather
  than duplicating those values.

## Immediate next slice

Begin Phase 3 shared preprocessing foundations. Centralize safe decoding and
RGB normalization, then implement and test the separate classical 64 by 64 and
CNN 128 by 128 aspect-preserving padded paths. Keep raw data read-only and do
not open or evaluate the sealed test partition.

## Workstation setup

- Pull the active branch to obtain the shared overview, roadmap, handoff, agent
  instructions, and quality checklist.
- Do not copy `.venv`. Create or activate a Python 3.11 environment, install
  the pinned requirements, run the built-in environment report to a
  workstation-specific ignored output, run `pip check`, and rerun the full test
  suite before implementation.
- Raw data is read-only and excluded from Git. Confirm its expected local path
  before any data-dependent work.
- `learning/plan.md` and `learning/knowledge-graph.md` remain optional private
  learning records and must be transferred separately if desired.

