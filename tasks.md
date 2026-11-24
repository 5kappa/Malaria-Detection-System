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
gate is met. The optional patient-cluster bootstrap is explicitly deferred;
no uncertainty intervals were estimated. Evidence is indexed in
`reports/experiments/phase10_final_evaluation_completion.json`.

## Active: Phase 11 capstone evidence and release

- [ ] Complete dataset/model cards, methodology diagrams, final comparison
  tables, limitations, and leakage-prevention explanation.
- [ ] Clearly distinguish training selection, validation diagnostics, and final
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
  environment. Clean-environment reproduction is separate and pending.
- [ ] Complete release verification, including a clean-environment/offline
  dashboard check and confirmation that all 27,558 images are accounted for.
- [ ] Archive configurations, fingerprints, environment records, preserved
  local final-test evidence, and capstone-ready figures.
- [ ] Confirm reviewer assessment of the evaluator/closeout (integration is
  complete through PR #31 at `8bc6bcc`).

## Deferred maintenance

- Broad code-complexity refactoring is deferred until after the capstone
  release. The working baseline will not be redesigned before final evaluation.
- Potential future maintenance includes configuration-validation reduction,
  evidence-authentication consolidation, and removal of compatibility wrappers
  only after supported callers and historical workflows are traced.

## Later phases

- Phase 9 was intentionally skipped by the Phase 8 scope decision.
- Phase 11 completes capstone evidence, release checks, and archival.
