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
- The latest measured full suite is 2,079 passed with two known scikit-learn
  SVC deprecation warnings. Ruff and diff checks pass. Use the documented
  `PYTHONPATH=src` and a fresh `--basetemp` beneath ignored `.pytest_cache/`:
  evaluator fixtures rely on Git discovery from their temporary directories;
  temporary directories outside the checkout caused Git exit-128 failures.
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
- Phase 11 dashboard changes route all four selectors and their cache identities
  to final-refit artifacts using the historical `final_refit_pending_test`
  profile. Historical development validation metrics are explicitly separate.
- Final-test recall, F1, and count come from the checksum-pinned completion
  record. Each request verifies completion/replay, config, selected model and
  metadata bytes, and dataset identities before using the model cache.
- The Phase 7 development dashboard was manually exercised for all four models.
  Phase 11 user-reported interactive checks are recorded in
  `docs/quality/phase11-manual-qa-2026-11-24.md`: all four details panels,
  repeated-input consistency, corrupt-upload rejection, session recovery, and
  all four models working after an explicitly confirmed offline Streamlit restart.
  Earlier per-model interaction coverage and runtime environment were not captured.
- The user reported additional repeated manual inference on one held-out image
  after final evaluation; the QA record discloses this separately, with the image
  identifier kept in an ignored local note. No Phase 10 record was changed and
  the agent did not rerun final-test inference or replay. Offline cold start
  passed according to the user's report in the existing environment. A subsequent
  fresh Python 3.11.15 environment reproduced all pinned requirements with passing
  `pip check`, directly verified by the agent; the user reported all four models
  predicting offline on port 8502. This is same-machine Python-environment
  reproduction, not cross-machine portability; browser/session logs were not captured.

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

The evaluator implementation and Phase 10 closeout merged through PR #31 at
`8bc6bcc`. Dashboard routing/evidence and its documentation merged through PR #32
into `main` at `0118d1e`. Manual/offline QA documentation merged through PR #33
at `9243404`. The fresh-environment follow-up and capstone evidence are prepared
for PR review on `codex/phase11-capstone-evidence`. Preserve the Phase 10 review branch.
Existing and fresh Python environments both have user-reported four-model
offline passes; dependencies and isolation in the fresh environment were checked
directly. A dataset-card draft at `docs/dataset-card.md` summarizes the saved
audit and official source links, including the publisher-overview/local patient
count discrepancy. The four-model companion at `docs/model-cards.md` records
frozen protocols, evidence roles, final metrics, confusion counts, and limitations.
`docs/methodology.md` drafts the study sequence and dashboard evidence/cache flow.
`docs/comparison-figures.md` documents an aggregate-only plotting module and
local PNG/SVG exports under `reports/figures/phase11_final_comparison/`, with
plotted-value CSV and source/environment/output provenance. PNGs, both Mermaid
diagrams, and browser-rendered comparison SVGs were visually checked. The local
release audit authenticated 41 files, including final artifact pairs and
primary/replay/prediction evidence, recomputed manifest/split identities and
disjointness, matched all 27,558 current approved-class image paths, and checked
Git exclusions without decoding or rehashing raw images. `docs/release-evidence.md`
indexes the checks and archive inputs. Review the pending source/docs before
recording the accepted release commit and creating/verifying a local archive;
archive finalization and Phase 11 acceptance remain pending. No fitting or
final-test inference/replay was rerun.
The fresh-environment QA follow-up, cards, diagrams, and plotting module form
this review slice; final release acceptance and archival remain pending.
Source-folder refactoring
remains deferred until after the Phase 11 release and evidence archival.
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
