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

## Active: Phase 10 final evaluation

- [x] Verify and freeze every final preprocessing, feature, model, and decision
  contract before opening the held-out test partition.
- [x] Refit each frozen pipeline on training plus validation under its recorded
  protocol.
- [ ] Evaluate each final pipeline exactly once on the held-out test partition.
- [ ] Save final predictions, metrics, latency, artifact size, and provenance.
- [ ] Reload every final artifact in a fresh process and reproduce its saved
  predictions.

## Deferred maintenance

- Broad code-complexity refactoring is deferred until after the capstone
  release. The working baseline will not be redesigned before final evaluation.
- Potential future maintenance includes configuration-validation reduction,
  evidence-authentication consolidation, and removal of compatibility wrappers
  only after supported callers and historical workflows are traced.

## Later phases

- Phase 9 was intentionally skipped by the Phase 8 scope decision.
- Phase 11 completes capstone evidence, release checks, and archival.
