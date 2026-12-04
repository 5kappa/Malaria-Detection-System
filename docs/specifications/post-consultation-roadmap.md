# Post-Consultation Implementation Roadmap

Status: Phases 1 through 8, Phase 10, and the required Phase 11 technical gate
are complete; Phase 9 was skipped. Final evaluation/replay and the local release
archive/secondary copy are verified. Closeout documentation merged through
PR #35 at `677582a`; the descriptive bootstrap ran on 2026-12-04 and merged
through PR #36 at `8d58fe0` on 2026-12-05 (Asia/Manila).
Created: 2026-10-12  
Phase and gate authority: this document
Modeling authority: `docs/specifications/modeling-direction.md`
Conflict inventory: `docs/specifications/post-consultation-conflicts.md`

## Objective

Migrate the existing five-classifier project into the finalized post-
consultation design, then implement and evaluate the four approved model
families without compromising patient isolation, reproducibility, or held-out
test integrity.

The working baseline now reaches from the authenticated dataset manifest to the
four-model dashboard. Phase 8 decides whether optional ablation earns its cost
or the common baseline should proceed directly to final refitting and the
single held-out test evaluation.

## Working principles

- Preserve working, non-conflicting code and tests; migrate rather than restart.
- Make one reviewable behavioral change at a time, beginning with a focused
  test or contract check.
- Keep the raw dataset read-only.
- Derive `leakage_group_id` from connected canonical-patient and exact-duplicate
  relationships, then preserve each component across holdout partitions and
  cross-validation folds.
- Keep the held-out test partition sealed until every model, feature, threshold,
  and optional-ablation decision is frozen.
- Treat the baseline as the required capstone and ablation/bootstrap as optional
  extensions.
- Record configurations, versions, seeds, folds, fingerprints, and measured
  results rather than relying on memory.

## Phase 1 — Migrate the legacy project contracts

Purpose: establish one consistent specification before adding new behavior.

- [x] Align `README.md`, `prd.md`, `architecture.md`, and `tasks.md` with the
  finalized four-family plan and move shared decisions into tracked
  `docs/specifications/` files.
- [x] Replace the executable model allowlist with GNB, Random Forest, SVM, and
  CNN, while rejecting the three removed model keys.
- [x] Require patient-plus-duplicate leakage constraints for outer partitions
  and merged `leakage_group_id` grouping for classical cross-validation.
- [x] Encode separate classical and CNN preprocessing contracts.
- [x] Encode the common 1,838-value classical baseline, model-specific scaling,
  model-specific grouped-CV searches, native decision boundaries, and score
  semantics.
- [x] Add configuration contracts for trusted classical and CNN artifact types,
  the one-model dashboard selector, and model-specific classical
  feature-set/CNN-transform fingerprints.
- [x] Add focused configuration tests for every completed migration slice.

Run the full existing suite after every small slice to prove that preserved
behavior remains intact.

Gate: documentation, configuration, validators, and tests agree on the new
model keys and contracts. No legacy model is still accepted by executable
configuration.

Current gate status: **met**. Configuration, validators, tests, and
documentation agree on the four approved model keys, trusted artifact routing,
family-specific compatibility identities, and one-model dashboard behavior.
Phase 2 subsequently met its gate; Phase 3 is next.

## Phase 2 — Establish dataset identity and leakage-safe partitions

Purpose: create the trusted data foundation used by every later experiment.

- [x] Preserve the existing recursive discovery and image-validation work.
- [x] Ingest and validate the two official patient-to-cell mapping files.
- [x] Canonicalize patient identifiers using the prefix before case-insensitive
   `thin`, including the two `C47P8` acquisition keys as one patient.
- [x] Compute SHA-256 checksums and identify exact-duplicate groups.
- [x] Derive `leakage_group_id` from connected same-patient and exact-duplicate
   relationships so no component can cross partitions or CV folds.
- [x] Produce a manifest covering all 27,558 images and reporting corrupt,
   missing, extra, and duplicate files.
- [x] Generate the fixed leakage-component-grouped 70/15/15
   train/validation/test assignment, preserving infected-patient and healthy-
   control representation.
- [x] Save split and manifest fingerprints and prove partition disjointness in
   tests.
- [x] Protect an existing sealed assignment from replacement unless its
  persisted split fingerprint matches the newly computed assignment.

Gate: every image has a canonical patient and fixed partition; no patient or
duplicate group crosses a boundary.

Current gate status: **met**. The official mappings cover all 27,558 images;
all images decoded; 200 canonical patients formed 200 leakage components; and
no exact-byte duplicate group was present. The fixed assignment contains
19,305 train, 4,157 validation, and 4,096 sealed test images. The manifest
fingerprint is `88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f`
and the split fingerprint is
`ca59c62b189155f766a648818966c8c3691d17c9cbc7b88a21c1a82051947320`.
Focused tests and the generated-manifest audit verify that canonical patients,
SHA-256 groups, and merged leakage components cross no partition boundary.

## Phase 3 — Build shared preprocessing foundations

Purpose: guarantee parity between training, evaluation, and uploaded-image
inference.

- [x] Centralize safe decoding, EXIF orientation, RGB conversion, validation, and
   error handling.
- [x] Implement the classical 64 by 64 aspect-preserving black-padding path.
- [x] Implement and audit the shared foreground-mask rule used by global/spatial
   histograms, morphology, and masked GLCM.
- [x] Implement the CNN 128 by 128 aspect-preserving black-padding path with the
   selected Torchvision weight normalization.
- [x] Audit source dimensions, aspect ratios, and CNN padding fractions by class
   and patient cohort.
- [x] Add deterministic parity tests showing that batch and single-image inference
   use identical non-augmentation transforms.

Gate: both preprocessing branches are deterministic, tested, and callable from
training and inference code.

## Phase 4 — Complete the classical baseline representation

Purpose: create the common input used for fair classical-model comparison.

- [x] Implement the locked HOG, global LBP, and global HSV extractors.
- [x] Enforce foreground-only normalized LBP/HSV histograms and fixed concatenation
   order.
- [x] Assert exactly 1,838 finite values per image.
- [x] Create feature and source fingerprints and a cache keyed to the immutable
   manifest.
- [x] Implement manifest-ordered batch extraction with source authentication and
   progress reporting.
- [x] Test normalization, dimensionality, repeatability, empty-mask handling, and
   cache invalidation.

Gate: the complete dataset can be converted reproducibly into the baseline
feature cache without accessing validation/test labels during fitting.

Gate evidence (2026-10-25): authenticated extraction converted all 27,558
manifest rows into a `(27558, 1838)` finite `float64` matrix in 5 minutes 11
seconds. An independent authenticated load verified exact manifest ID and label
order plus the source, feature, cache-key, and content fingerprints. Extraction
performed no fitting; the generated cache remains an ignored local artifact.

## Phase 5 — Train and select the classical baseline pipelines

Purpose: complete the equal baseline comparison and select the optional
ablation reference.

- [x] Implement the three-model registry and model-specific preprocessing:
   scaled GNB, unscaled Random Forest, and scaled SVM.
- [x] Run the locked grouped searches on the same five training folds: 7 GNB,
   30 seeded Random Forest, and 21 SVM candidates.
- [x] Save every candidate, fold score, selected parameters, duration, and
   convergence/error record.
- [x] Select the SVM kernel/configuration under its locked rule.
- [x] Select one advancing classical classifier under the locked recall-first
   grouped-CV rule; do not use validation or test performance for advancement.
- [x] Produce validation reports for the frozen classical baselines without
   opening the test set.

Gate: three reproducible baseline classical pipelines exist, and exactly one
advancing classifier is recorded for possible ablation.

Search evidence (2026-10-30): the authenticated training-only run completed all
58 locked candidates and all 290 fits over the persisted five-fold assignment
with no failed folds. The reviewed immutable result is tracked at
`reports/experiments/phase5_classical_search_results.json`; its SHA-256 is
`f7dd89b7e68bed9f6aa12bb7074b5fcce15cd58d3faa45707545e2f35cff8c0e`.
Validation and sealed-test results remain unopened.

Selection evidence (2026-11-06): fail-closed validation authenticated and
recomputed the complete result before selection. An exact grouped-CV tie between
two RBF candidates exposed an incomplete same-branch tie policy. The documented
training-CV-only clarification added ascending canonical parameters as the final
tie-breaker and selected `svm-rbf-12` (`C=10`, `gamma=0.01`). The immutable
decision record is `reports/experiments/phase5_svm_selection.json`. No validation
or held-out test evidence was consulted.

The seven GNB candidates also tied on all grouped-CV selection metrics. A locked
training-only latency/artifact benchmark selected `gaussian_naive_bayes-06`
(`var_smoothing=1e-7`); its small latency lead is workstation-specific and below
the observed timing variation, while its serialized artifact was also the
smallest. Random Forest resolved to `random_forest-22`. The cross-family rule
selected `svm-rbf-12` as the advancing classical baseline at the recall stage.
The complete decision is recorded in
`reports/experiments/phase5_classical_selection.json`.

Validation evidence (2026-11-07): before validation access, the report-only
investigation policy classified a one-class predictor as `degenerate` and a
nonconstant model as `severely_positive_biased` when specificity was below
`0.10` or the predicted-positive rate was above `0.90`. These labels were
frozen as diagnostic warnings with no authority to change candidates,
thresholds, or classical advancement. The authenticated run fit only the three
frozen winners on all 19,305 training rows and evaluated 4,157 validation rows;
zero sealed-test rows reached fitting, prediction, or native scoring.

Gaussian Naive Bayes produced recall `0.7507`, precision `0.7544`, F1 `0.7526`,
specificity `0.7631`, balanced accuracy `0.7569`, and ROC-AUC `0.8297`. Random
Forest produced recall `0.9575`, precision `0.9665`, F1 `0.9619`, specificity
`0.9678`, balanced accuracy `0.9626`, and ROC-AUC `0.9913`. The frozen SVM
produced recall `1.0000`, precision `0.5241`, F1 `0.6877`, specificity `0.1198`,
balanced accuracy `0.5599`, and ROC-AUC `0.7961`; it predicted Parasitized for
`93.91%` of validation rows and was therefore classified
`severely_positive_biased`, not constant-positive. This poor trade-off is a
measured limitation and does not replace `svm-rbf-12` as the advancing
training-selected classical baseline.

The immutable evidence is
`reports/experiments/phase5_classical_validation.json`, authenticated by
SHA-256
`088919699d25eb791185820191a7e55be000733e2856460268bc4292b62b1941`.
It transparently records one earlier interrupted, unreported attempt whose
model completion is unknown: no metric was observed, no artifact was written,
and no selection changed, but the completed reporting run may have re-evaluated
models completed in memory before interruption. The final report is therefore
the only completed report artifact, not a claim that validation was literally
accessed by only one process attempt.

## Phase 6 — Implement the transfer-learned CNN

Purpose: produce one reproducible CNN pipeline for the main four-model study.

- [x] Run the training-only RX 6600 feasibility check for EfficientNetB0 and
   ResNet50; record device, errors, memory, and time per batch.
- [x] Lock compatible PyTorch/Torchvision/DirectML versions and batch size from
   measured feasibility rather than assumption.
- [x] Implement seeded CNN-only horizontal/vertical flips and 90-degree
   rotations behind a training-only preprocessing API.
- [x] Implement the one-logit head, two-stage freeze/fine-tune schedule,
   `BCEWithLogitsLoss`, AdamW, and validation-loss early stopping.
- [x] Preselect ImageNet-pretrained EfficientNetB0 for scope and efficiency;
   retain ResNet50 only in the completed hardware-feasibility evidence.
- [x] Implement the authenticated, epoch-checkpointed three-seed stability
   runner with status/pause/resume controls and a non-training DirectML preflight.
- [x] Train EfficientNetB0 with seeds 42, 43, and 44 to characterize training
   stability without performing a predictive backbone comparison.
- [x] Save trusted weights-only checkpoints, metadata, training history, and
   transformation fingerprints.

Gate: complete. The preselected EfficientNetB0 backbone and training protocol
are frozen using non-test evidence.

Stability evidence (2026-11-09): all three predeclared EfficientNetB0 runs
completed using 19,305 training and 4,157 validation images while the 4,096-image
test partition remained sealed. Mean validation recall was `0.9487` with
standard deviation `0.0046`; mean F1 was `0.9569` with standard deviation
`0.0003`; and mean ROC-AUC was `0.9920` with standard deviation `0.0001`. No
favorable seed was selected and no predictive backbone comparison was
performed. The reviewed evidence is
`reports/experiments/phase6_cnn_stability_review.json`, which authenticates the
complete raw report and the three local weights-only checkpoints.

The final refit protocol is frozen at seed `42`, seven Stage-1 epochs, twenty
Stage-2 epochs, and the native `0.5` decision boundary. The epoch counts are the
median best epochs across seeds 42, 43, and 44. Seeds 42 and 44 reached their
lowest observed Stage-2 validation BCE at the predeclared twenty-epoch cap; the
cap remains frozen rather than being extended after inspecting validation
evidence.

## Phase 7 — Complete baseline artifacts, inference, and dashboard

Purpose: obtain a complete fallback capstone before optional expansion.

- [x] Implement the allowlisted artifact registry for three joblib pipelines and
   one CNN state dictionary.
- [x] Implement framework-independent single-image inference with native model
   scores and decision boundaries.
- [x] Verify offline CNN reconstruction and CPU inference without network access.
- [x] Build the one-model-at-a-time Streamlit selector, result display, expandable
   details, feature/configuration identity, and educational disclaimer.
- [x] Add parity, cache-invalidation, corrupt-artifact, missing-artifact, and
   dashboard smoke tests.
- [x] Demonstrate the entire project using development/validation evidence only;
   do not publish final-test metrics yet.

Gate: dataset-to-dashboard behavior works for all four model families and the
baseline project could be submitted if optional work is declined.

Current gate status: **met on 2026-11-18**. The three frozen classical winners
were fitted on 19,305 training rows with zero validation/test rows passed to
fit, and the reviewed seed-42 stability checkpoint was published only as a
training-only development-demo CNN artifact. All four fixed artifact pairs
freshly reloaded, and the Streamlit harness produced a result for every model
selector on one validation image with no application error or exception. The
held-out test partition remained sealed and no final-test metric was produced.
Artifact metadata schema v3 now binds each published model to both the immutable
manifest identity and the split-assignment identity. Reviewed CNN publication
rejects mismatched manifest, split, or transform provenance, and dashboard cache
invalidation includes both manifest files so a cached model cannot bypass fresh
dataset authentication.

## Phase 8 — Hold the scope gate

Purpose: protect completion and the held-out test.

- [x] Review actual remaining time, training cost, defects, documentation
  status, and adviser expectations.
- [x] Decide between freezing the stable baseline and authorizing Phase 9 based
  on remaining capacity; choose the frozen-baseline path when capacity is
  insufficient.
- [x] Keep the test partition sealed at this gate.
- [x] Record the decision and rationale in the experiment log.

Current gate status: **met on 2026-11-19**. The Phase 7 baseline is merged and
stable, but the remaining project schedule cannot support optional feature
ablation without putting final refitting, evaluation, and capstone evidence at
risk. The baseline feature scope, selected candidates, preprocessing, and
native decision rules are therefore frozen without consulting the held-out
test partition. Broad code-complexity refactoring remains deferred until after
the capstone release.

## Phase 9 — Optional selected-classical feature ablation

Purpose: test whether additional handcrafted information improves the strongest
baseline classical pipeline.

Status: **skipped by the Phase 8 scope decision on 2026-11-19**. Insufficient
remaining time made this optional extension lower priority than completing the
predeclared final refits, single held-out test evaluation, and capstone
evidence. No ablation experiment was run and no test evidence informed this
decision.

The following optional work was not authorized:

- Perform the training-only mask audit and freeze candidate-region thresholds.
- Independently test 2 by 2 spatial LBP/HSV, the 11-value morphology block,
  and the 15-value masked GLCM block.
- Apply the locked grouped-CV and validation retention rule to each addition.
- If multiple additions pass, test exactly one all-retained combination.
- Freeze the resulting selected-classical representation and update its
  metadata and dashboard details.
- Report conclusions only for the advancing classifier.

Gate: final feature scope is frozen without test evidence.

## Phase 10 — Final evaluation and optional uncertainty analysis

Purpose: obtain the final unbiased comparison.

Current status: **complete; closeout recorded on 2026-11-24**. All four frozen
final pipelines were evaluated once on the same 4,096 held-out images after
explicit authorization. A separate fresh-process replay reproduced every saved
decision and native score within absolute tolerance `1e-6`. No test result was
used to revise a model, feature, or decision rule.

The aggregate completion record is
`reports/experiments/phase10_final_evaluation_completion.json`; the measured
comparison and evidence interpretation are in `reports/experiments/README.md`.
Per-image predictions, membership, primary summary, and replay evidence remain
local under `reports/experiments/phase10_final_evaluation/`. Preserve the reserved
directory and its immutable records; do not repeat test evaluation.

- [x] Freeze every final preprocessing, feature, model, and decision contract.
- [x] Refit each final pipeline on training plus validation under its locked
   protocol.
- [x] Evaluate each final pipeline once on the held-out test partition.
- [x] Save per-image predictions, confusion matrices, recall, precision, F1,
   balanced accuracy, ROC-AUC, false negatives, latency, and artifact size.
- [x] Reload every artifact in a fresh process and reproduce saved predictions.

Optional patient-cluster bootstrap: **deferred, not run**. Close the required
evaluation work and prioritize Phase 11 evidence and release. No bootstrap
confidence intervals or statistical-significance claim are reported. Any future
uncertainty analysis must use fixed saved patient-cluster predictions without
new inference, fitting, or reselection; it is not a prerequisite for this gate.

Post-evaluation update, 2026-12-04: the separately authorized descriptive
patient-cluster bootstrap is complete under
[`patient-cluster-bootstrap.md`](patient-cluster-bootstrap.md). The
[derived report](../../reports/experiments/phase10_patient_bootstrap_2026-12-04.md)
provides intervals for each frozen pipeline without significance or ranking
tests. The deferral above and original completion record remain historical
facts; no original evidence or gate was replaced.

Gate: final results are complete, reproducible, and no test result has been
used to revise a pipeline.

Gate status: **met**, supported by checksum-verified primary evidence and the
separate `replay_verification/verified.json` record for four models and 4,096
images per model.

## Phase 11 — Capstone evidence and release

Purpose: make the work explainable, reproducible, and defensible.

Current status: **required technical gate met on 2026-11-25**. Capstone evidence
was accepted through PR #34 at `6ad08f9`; a 179-member local archive and the
user-selected second local copy were verified. The
`docs/quality/phase11-release-archive-2026-11-25.md` receipt records source identity,
checksums, locations, reviewer evidence, and scope. Closeout documentation is
merged separately through PR #35 at `677582a`; original source/evaluation
evidence is unchanged.

- [x] Complete dataset and model cards, methodology diagrams, experiment tables,
   limitations, and leakage-prevention explanation.
- [x] Clearly distinguish the common baseline comparison from any selected-
   classical optimization.
- [x] State that scores are uncalibrated and the application is educational, not
   diagnostic.
- [x] Run the full automated suite (2,079 passed) and record the user-reported
   same-machine fresh-environment/offline four-model dashboard pass.
- [x] Verify that all 27,558 images are accounted for and generated data/model
   binaries remain excluded from Git.
- [x] Archive the final configurations, fingerprints, environment report, and
   capstone-ready figures.

Gate: the repository, report, and demonstration tell the same methodological
story and reproduce the recorded results.

Gate status: **met within the recorded scope**. Same-machine fresh-environment
offline dashboard behavior is user-reported; dependency checks, dataset accounting,
artifact/evidence hashes, and archive/secondary-copy verification were directly
checked. This does not claim clinical validation, independent-device backup,
cross-machine portability, or a full restored-dashboard inference run.
