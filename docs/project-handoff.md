# Project Handoff

Last updated: 2026-11-23

This file records the current verified state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; modeling decisions belong in the
tracked specifications; phase definitions and gates belong only in
`docs/specifications/post-consultation-roadmap.md`.

## Current position

- Roadmap Phases 1 through 8 are complete.
- The Phase 7 baseline was merged into `main` at merge commit `621b353`.
- The Phase 8 scope gate concluded that the remaining schedule cannot support
  optional feature ablation. Phase 9 is intentionally skipped.
- Phase 10 final evaluation is active.
- The frozen GNB, Random Forest, SVM, and EfficientNetB0 pipelines have been
  refitted on all 23,462 training-plus-validation rows. Their authenticated
  final artifacts are locally available with zero test rows used for fitting.
- The held-out test partition remains sealed. No final-test metric has been
  produced or used to revise a model.
- The latest measured full suite is 1,994 passed with two known scikit-learn
  SVC deprecation warnings. Ruff and diff checks pass.
- Broad code-complexity refactoring is deferred until after the capstone
  release. The pre-Phase-8 cleanup is documentation-only.

## Verified baseline

### Dataset and leakage boundary

- The local dataset contains 27,558 images: 13,779 Parasitized and 13,779
  Uninfected.
- The fixed leakage-safe assignment contains 19,305 training, 4,157
  validation, and 4,096 sealed-test images.
- No canonical patient, exact SHA-256 duplicate group, or merged leakage group
  crosses a partition.
- Manifest fingerprint:
  `88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f`.
- Split fingerprint:
  `ca59c62b189155f766a648818966c8c3691d17c9cbc7b88a21c1a82051947320`.

### Classical baseline

- All three classical families consume the locked 1,838-value HOG/LBP/HSV
  representation and the same persisted leakage-grouped training folds.
- Frozen candidates are `gaussian_naive_bayes-06`, `random_forest-22`, and
  `svm-rbf-12`.
- The cross-family training-only selection advanced `svm-rbf-12`; validation
  later exposed its severe positive bias without changing the frozen selection.
- Authoritative selection and validation evidence remains under
  `reports/experiments/phase5_*`.

### CNN baseline

- EfficientNetB0 is the preselected CNN backbone; ResNet50 was retained only in
  hardware-feasibility evidence.
- Seeds 42, 43, and 44 completed the locked stability protocol using training
  and validation data only.
- The final refit protocol is frozen at seed 42, seven Stage-1 epochs, twenty
  Stage-2 epochs, and the native 0.5 decision boundary.
- The tracked review at
  `reports/experiments/phase6_cnn_stability_review.json` authenticates the raw
  stability report and local weights-only checkpoints.

### Artifacts, inference, and dashboard

- Development-demo artifacts exist for GNB, Random Forest, SVM, and CNN. The
  classical artifacts were fitted on training rows only; the CNN artifact is
  the reviewed seed-42 stability checkpoint, not a final refit.
- Separate final-refit artifacts exist under `models/final/` for all four model
  families. Their metadata binds the shared 23,462-row fit-ID fingerprint,
  records 19,305 training rows plus 4,157 validation rows, and records zero
  test rows fitted.
- `reports/experiments/phase10_final_refit_progress.json` records
  `complete_pending_test`. The completed ledger and a fresh-process resume both
  authenticate the final artifact set without opening the test partition; the
  resume also compares the final CNN bytes with the checksum committed in the
  completed ledger.
- Artifact metadata schema v3 binds each model to the manifest, split, model,
  preprocessing, lifecycle, and artifact-byte identities applicable to it.
- Trusted loaders fail closed on missing, altered, incompatible, or stale
  artifact pairs and do not fall back to another classifier.
- The Streamlit dashboard supports all four selectors, canonical image
  preprocessing, native uncalibrated score display, and selected-model
  validation metrics. All four choices were manually exercised without an
  application exception.
- Final-test fields remain explicitly unavailable while the test partition is
  sealed.

## Documentation ownership

- `README.md`: environment setup, commands, and ordinary usage.
- `docs/project-overview.md`: stable project identity and authority map.
- `architecture.md`: current component boundaries and technical data flow.
- `docs/specifications/modeling-direction.md`: approved experimental protocol.
- `docs/specifications/post-consultation-roadmap.md`: sole phase roadmap and
  gate authority.
- `tasks.md`: active-phase checklist only.
- Experiment reports: measured historical evidence.
- Git history: superseded implementation and planning history.

## Immediate next action

Merge the exact final-refit implementation and tracked completion ledger, then
prepare and verify the one-time final evaluator without opening the held-out
test partition during development. Once its contracts and output paths are
frozen, evaluate each final pipeline exactly once and preserve the resulting
predictions and evidence without model, feature, or threshold reselection.
