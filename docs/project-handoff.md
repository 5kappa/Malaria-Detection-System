# Project Handoff

Last updated: 2026-11-24

This file records the current verified state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; modeling decisions belong in the
tracked specifications; phase definitions and gates belong only in
`docs/specifications/post-consultation-roadmap.md`.

## Current position

- Roadmap Phases 1 through 8 are complete.
- The Phase 7 baseline was merged into `main` at merge commit `621b353`.
- The Phase 8 scope gate concluded that the remaining schedule cannot support
  optional feature ablation. Phase 9 is intentionally skipped.
- Phase 10 final evaluation is complete. Phase 11 capstone evidence and release
  is the next active phase; optional patient-cluster bootstrap is deferred.
- The frozen GNB, Random Forest, SVM, and EfficientNetB0 pipelines have been
  refitted on all 23,462 training-plus-validation rows. Their authenticated
  final artifacts are locally available with zero test rows used for fitting.
- All four final pipelines were evaluated once on the same 4,096 held-out images
  after explicit authorization. A separate process verified all saved decisions
  and scores within `1e-6`. No test result revised any pipeline.
- The aggregate completion record is
  `reports/experiments/phase10_final_evaluation_completion.json`; final metrics
  and interpretation are in `reports/experiments/README.md`. Per-image evidence
  remains local in the reserved `reports/experiments/phase10_final_evaluation/`
  directory. Never delete that directory to repeat evaluation or replay.
- The latest measured full suite is 2,058 passed with two known scikit-learn
  SVC deprecation warnings. Ruff and diff checks pass.
- Broad code-complexity refactoring is deferred until after the capstone
  release. The pre-Phase-8 cleanup is documentation-only.

## Verified baseline

### Dataset and leakage boundary

- The local dataset contains 27,558 images: 13,779 Parasitized and 13,779
  Uninfected.
- The fixed leakage-safe assignment contains 19,305 training, 4,157
  validation, and 4,096 final-test images. The assignment remains immutable.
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
  authenticated the final artifact set before opening the test partition; the
  resume also compares the final CNN bytes with the checksum committed in the
  completed ledger.
- That refit ledger and the original artifact metadata retain their historical
  pending-test lifecycle fields. The separate completion record and verified
  replay establish final evaluation completion; do not rewrite authenticated
  historical artifacts or configuration to change those labels.
- Artifact metadata schema v3 binds each model to the manifest, split, model,
  preprocessing, lifecycle, and artifact-byte identities applicable to it.
- Trusted loaders fail closed on missing, altered, incompatible, or stale
  artifact pairs and do not fall back to another classifier.
- The Streamlit dashboard supports all four selectors, canonical image
  preprocessing, native uncalibrated score display, and selected-model
  validation metrics. All four choices were manually exercised without an
  application exception.
- The dashboard still presents development/validation evidence; final-test
  results are available in experiment evidence and are not yet wired into the
  dashboard. Review final-evidence presentation during Phase 11.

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

The final-refit implementation is merged on `main` at `0533a0c`. The evaluator
implementation and Phase 10 closeout are prepared for review on the fresh
`codex/phase10-evaluation-closeout` branch, based on the freshly fetched matching
`origin/main`. Review and integrate that branch separately from Phase 11 work.
Execution evidence retains the original base commit plus the exact executed
source fingerprint; preserve those historical identities. Preserve the unrelated
untracked EDA notebook.

Continue Phase 11 using the roadmap and active checklist: dataset/model cards,
methodology, final comparison figures, limitations, release checks, and evidence
archival. Keep primary test evaluation and fixed-prediction replay distinct.
Bootstrap confidence intervals were not computed; any later bootstrap must use
the already saved patient-cluster predictions without new inference or fitting.
The user ran primary evaluation and fresh-process replay successfully; closeout
rechecked saved evidence checksums without rerunning inference.
