# Current Work Checklist

Phase definitions, sequencing, completion evidence, and gates are owned by
`docs/specifications/post-consultation-roadmap.md`. This file intentionally
tracks only the active phase so it does not become a second roadmap.

## Completed baseline

- [x] Complete roadmap Phases 1 through 7.
- [x] Produce leakage-safe dataset partitions and authenticated experiment
  evidence while keeping the held-out test partition sealed.
- [x] Publish and reload development-demo artifacts for GNB, Random Forest,
  SVM, and CNN.
- [x] Verify one-model-at-a-time inference through the Streamlit dashboard.
- [x] Merge the Phase 7 baseline into `main`.

## Completed: Phase 8 scope gate

- [x] Review remaining time, final training cost, known defects, documentation
  status, and adviser expectations.
- [x] Decide whether the optional Phase 9 selected-classical ablation provides
  enough academic value to justify its cost.
- [x] Decline optional Phase 9 work because the remaining schedule cannot
  support it; freeze the common baseline and proceed
  directly to Phase 10 final evaluation.
- [x] Keep the held-out test partition sealed throughout the scope gate.
- [x] Record the Phase 8 decision and rationale before beginning further
  experiments or final refitting.

## Completed: Phase 10 final evaluation

All four frozen final pipelines were evaluated on 4,096 identical test images.
Predictions, metrics, latency, artifact size, and provenance were saved, and a
separate fresh-process replay verified every saved prediction. The required
gate is met. At original closeout, the optional patient-cluster bootstrap was
explicitly deferred; no uncertainty intervals were estimated then. Evidence is indexed in
`reports/experiments/phase10_final_evaluation_completion.json`.

## Completed: separately authorized descriptive bootstrap (2026-12-04)

- [x] Fix the patient-level resampling protocol, pooled-cell estimand, seed,
  repetitions, interval method, cohort choice and undefined-metric policy.
- [x] Authenticate primary/replay/prediction records and exact manifest/patient
  membership; reproduce original observed metrics before drawing samples.
- [x] Verify patient multiplicity, weighted/explicit-copy parity, undefined
  metrics, altered evidence and grouping rejection using synthetic tests.
- [x] Run 10,000 saved-prediction patient-cluster resamples for each pipeline;
  preserve separate source/protocol/environment/input/output provenance.
- [x] Verify all 24 intervals from the aggregate replicate CSV and selected
  resamples by explicit cell duplication; full suite: 2,093 passed, two known
  SVC warnings. No fitting, inference, replay, superiority tests or reselection.
- [x] Prepare separate aggregate JSON/SHA-256 and descriptive report at
  `reports/experiments/phase10_patient_bootstrap_2026-12-04.md`.
- [x] User reviewed the bootstrap implementation and derived report and
  authorized committing/pushing this separate feature branch on 2026-12-05.
- [x] Integrate the reviewed bootstrap through PR #36 at `8d58fe0` on
  2026-12-05 (Asia/Manila). No additional analysis is pending.

## Completed: Phase 11 technical gate and closeout documentation

- [x] Complete dataset/model cards, methodology diagrams, final comparison
  tables, limitations, and leakage-prevention explanation.
- [x] Review dataset/model cards at `docs/dataset-card.md` and
  `docs/model-cards.md` and methodology diagrams at `docs/methodology.md`.
- [x] Render and visually inspect both Mermaid diagrams and browser previews of
  both comparison SVGs; retain local previews and renderer provenance.
- [x] Review the generated final-comparison PNG/SVG figures and regeneration
  instructions at `docs/comparison-figures.md`; archive their CSV/provenance
  alongside the accepted exports.
- [x] Clearly distinguish training selection, validation diagnostics, and final
  test evidence; preserve the frozen choices and uncalibrated-score wording.
- [x] Review and accept the implemented final-artifact/dashboard evidence
  routing: selected-pair checksum binding, historical development validation
  labels, and saved final-test recall/F1/count (merged through PR #32 at
  `0118d1e`); manual release QA is separate.
- [x] Record user-reported interactive QA, including corrupted-upload rejection,
  recovery, and additional post-evaluation held-out-image access; see
  `docs/quality/phase11-manual-qa-2026-11-24.md` for coverage limits.
- [x] Record user-reported offline cold start: all four models worked after the
  user stopped Streamlit, disconnected, and restarted it offline in the existing
  environment.
- [x] Verify a fresh Python 3.11 environment on the same machine: installed pins,
  isolation, and `pip check` were checked directly; the user reported all four
  models producing class/score/details offline on port 8502. See the QA record
  for missing session logs and the boundary of this reproduction claim.
- [x] Confirm all 27,558 manifest images match the current approved-class inventory,
  recompute manifest/split fingerprints and disjointness, authenticate saved final
  artifact/evidence bytes, and verify Git exclusions; see `docs/release-evidence.md`
  for scope and the ignored local audit. No raw images were decoded or rehashed.
- [x] Complete release acceptance/review through merged PR #34; retain explicit limits on
  unreported manual edge cases and same-machine environment reproduction.
- [x] Archive configurations, fingerprints, environment records, preserved
  local final-test evidence, and capstone-ready figures against accepted commit
  `6ad08f9`; verify all 179 members and a second local copy under
  `D:\Coding\ML\Backup`. See `docs/quality/phase11-release-archive-2026-11-25.md`.
- [x] Confirm evaluator/closeout and capstone reviewer assessment using the
  completed Codex review receipts in PR #31 and PR #34 conversation comments.
- [x] Review, commit, and integrate the closeout documentation separately from
  the already accepted and archived source state (PR #35 at `677582a`).

## Post-release source organization

- [x] Inventory command, persistence, source identity, and bootstrap snapshot
  compatibility before moving modules.
- [x] Fix and test all three recursive raw-byte source scans separately.
- [x] Prepare report root discovery and implementation source paths separately.
- [x] Move dataset, classical, CNN, reporting (including bootstrap), and
  finalization modules in independently verified slices; retain filenames.
- [x] Preserve ten supported old CLI names with minimal forwarders; update
  implementation imports, current commands, architecture, and the file map.
- [x] Run focused checks and the full suite before accepting each slice; final
  result: 2,131 tests passed, two known SVC warnings, Ruff/whitespace passed.
  See `docs/quality/source-refactoring-2026-12-05.md` for compatibility evidence.
- Configuration-validation reduction and evidence-authentication consolidation
  remain separate future work. No unrelated cleanup or experiment changes are
  included in source organization.

## Later phases

- Phase 9 was intentionally skipped by the Phase 8 scope decision.
- Phase 11 completes capstone evidence, release checks, and archival.
