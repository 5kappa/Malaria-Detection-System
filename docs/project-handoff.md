# Project Handoff

Last updated: 2026-12-05

This file records the current verified state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; modeling decisions belong in the
tracked specifications; phase definitions and gates belong only in
`docs/specifications/post-consultation-roadmap.md`.

## Current position

- Roadmap Phases 1 through 8 are complete.
- The Phase 7 baseline was merged into `main` at merge commit `621b353`.
- The Phase 8 scope gate concluded that the remaining schedule cannot support
  optional feature ablation. Phase 9 is intentionally skipped.
- Phase 10 final evaluation and the required Phase 11 technical gate are complete.
  Release archive and secondary local copy are verified; closeout documentation
  merged through PR #35 at `677582a`. The separately authorized descriptive
  patient-cluster bootstrap ran on 2026-12-04 and merged through PR #36 at
  `8d58fe0` on 2026-12-05; its report is separate from original evidence.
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
- The original release full suite was 2,079 passed with two known scikit-learn
  SVC deprecation warnings. Ruff and diff checks pass. Use the documented
  `PYTHONPATH=src` and a fresh `--basetemp` beneath ignored `.pytest_cache/`:
  evaluator fixtures rely on Git discovery from their temporary directories;
  temporary directories outside the checkout caused Git exit-128 failures.
  The separate bootstrap slice now passes 2,093 tests with the same two warnings.
- Post-release source organization groups modules into `dataset`, `classical`,
  `cnn`, `reporting`, and `finalization`, retaining original filenames and ten
  supported CLI forwarders. Logic consolidation remains outside this slice.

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

Review the local `refactor/source-packages` maintenance branch based on
`4d75cd8`. Source organization and its prerequisites are complete in separate
verified slices. The final suite passed 2,131 tests with the same two SVC
warnings; Ruff/whitespace, ten CLI forwarding tests, safe CLI help checks, and
pre-move synthetic persistence loading passed. The bounded inventory, per-slice
results, and scope limits are in
`docs/quality/source-refactoring-2026-12-05.md`. No push or merge was performed.
No real training, final-test inference/replay, bootstrap analysis, or archive
regeneration ran. Historical evidence/configuration and the unrelated untracked
EDA notebook remain unchanged. The user temporarily paused learning checks for
implementation; do not record conceptual mastery from this maintenance work.

Bootstrap analysis and review are complete: PR #36 merged into `main` at
`8d58fe06a361143a0cc60d205f0dae280c7f8685` on 2026-12-05 (Asia/Manila).
No additional bootstrap run, inference, fitting or model selection is needed.
Protocol:
`docs/specifications/patient-cluster-bootstrap.md`; results:
`reports/experiments/phase10_patient_bootstrap_2026-12-04.md` and companion
JSON/SHA-256. The run used authenticated fixed saved predictions, 10,000
unstratified patient draws, seed 42 and pooled-cell percentile intervals for
each pipeline. All 24 intervals had 10,000 valid draws. Fourteen synthetic tests
and the full 2,093-test suite passed (two known SVC warnings); independent CSV,
explicit-copy and checksum checks passed. No fitting, inference, replay,
significance tests or model reselection ran. Historical completion/archives
remain unchanged; the original evidence root and untracked EDA notebook were
untouched. The user's explanation demonstrated multiplicity arithmetic and the
basic weighting intuition; remaining bootstrap concepts were not assessed
after the user requested skipping prediction questions. Do not mark mastery.

The closeout/deferral paragraphs below record the earlier release handoff;
current bootstrap status is the dated update above. Maintenance proceeds in a
separate chat/checkout and is independently reviewable. The bootstrap feature
commit is `9f547e9`; its parent was freshly fetched `origin/main` at `677582a`.
The historical execution base/source records remain unchanged. The user
authorized this documentation cleanup directly on `main` and retirement of the
execution worktree after preserving its ignored run. Local retention locations
and verification requirements are in the bootstrap protocol's reproduction
section. Do not remove an execution worktree before verifying those copies.

### Historical release handoff (2026-11-25)

The evaluator closeout merged through PR #31, dashboard routing through PR #32,
manual QA through PR #33, and capstone evidence through PR #34. Accepted source
is `6ad08f93df44d8c18e44382f80a727045d1ba230`. The required Phase 11 technical gate
is met, and `docs/quality/phase11-release-archive-2026-11-25.md` records the
verified 179-member archive, checksum, restore scope, review receipts, and paths.
Primary copy is under `reports/archives/malaria-phase11-6ad08f9-2026-11-25-v2/`;
the verified second copy is under `D:\Coding\ML\Backup` with the same folder name.
Both are on drive D. Raw images and the untracked EDA notebook were not copied.
Canonical Git source/history and exact runtime/evidence bytes were preserved
separately to retain original file/checksum identities despite line endings.

Review the closeout documentation and archive ignore rule on
`docs/phase11-release-archive`, then commit/integrate that housekeeping slice.
Original evaluation PIDs, lifecycle fields, checksums, source fingerprints, and
reservations remain unchanged; no training, final-test inference, or replay ran
during archival. Reviewer assessments are confirmed by completed Codex receipts
in PR #31/#34 conversation comments and the user's confirmation.
Execution evidence retains the original base commit plus the exact executed
source fingerprint; preserve those historical identities. Preserve the unrelated
untracked EDA notebook.

After closeout integration, choose post-release work explicitly: optional
saved-prediction bootstrap, a notebook walkthrough, or source-folder refactoring.
Keep primary test evaluation and fixed-prediction replay distinct.
Bootstrap confidence intervals were not computed; any later bootstrap must use
the already saved patient-cluster predictions without new inference or fitting.
The user ran primary evaluation and fresh-process replay successfully; closeout
rechecked saved evidence checksums without rerunning inference.
