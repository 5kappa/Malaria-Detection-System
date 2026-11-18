# Implementation Checklist

## Phase 0 — Foundation

- [x] Confirm Python 3.11 as the target runtime.
- [x] Confirm the dataset path at `data/raw/cell_images/`.
- [x] Verify the local class counts: 13,779 Parasitized and 13,779 Uninfected.
- [x] Freeze the four-family allowlist to Gaussian Naive Bayes, Random Forest, Support Vector Machine, and Convolutional Neural Network.
- [x] Choose the initial handcrafted feature set: HOG, uniform-LBP histogram, and HSV histograms.
- [x] Choose Parasitized recall as the primary comparison metric and F1 as the secondary metric.
- [x] Create the initial project directories and foundational documentation.
- [x] Create and activate a Python 3.11 virtual environment.
- [x] Install `requirements-dev.txt` and record a successful environment check.
- [x] Initialize Git if this folder is not already a repository and make the foundation commit.

## Phase 1 — Post-consultation configuration and contract migration

- [x] Create `configs/pipeline.json` with paths, seed, split ratios, class map, image settings, feature parameters, and versioned contracts.
- [x] Implement configuration loading and validation in `src/malaria_detection/config.py`.
- [x] Define stable model keys and the four-model allowlist.
- [x] Define manifest, feature-cache, artifact, and metadata schema versions.
- [x] Add an environment-report command that records Python and package versions.
- [x] Add tests that reject invalid split ratios, class mappings, feature settings, and unknown model keys.
- [x] Require canonical-patient plus exact-duplicate constraints for the outer 70/15/15 partitions.
- [x] Require five-fold `StratifiedGroupKFold` using merged `leakage_group_id` for classical development.
- [x] Replace the single legacy preprocessing contract with separate classical and CNN contracts.
- [x] Encode the locked 1,838-value classical baseline, model-specific scaling, and model-specific search procedures.
- [x] Encode native score and decision-boundary semantics.
- [x] Encode trusted classical/CNN artifact types, feature/transform fingerprints, and the one-model dashboard contract.
- [x] Run the full suite and confirm the Phase 1 migration gate in `docs/specifications/post-consultation-roadmap.md` is complete.

## Phase 2 — Dataset audit and manifest

Phase 2 began only after every Phase 1 migration item above was complete.

- [x] Implement recursive discovery limited to the two expected class folders and supported image extensions.
- [x] Encode `Uninfected = 0` and `Parasitized = 1` in one shared constant.
- [x] Validate image readability, dimensions, channels, and file extension.
- [x] Derive and validate canonical patient IDs without treating patient identity as a model feature.
- [x] Compute SHA-256 checksums and identify exact duplicate groups separately from patient groups.
- [x] Derive `leakage_group_id` from connected same-patient and exact-duplicate relationships.
- [x] Summarize class balance, image dimensions, corrupt files, and duplicates.
- [x] Generate `data/interim/dataset_manifest.csv` using paths relative to the project root.
- [x] Implement approximately stratified 70/15/15 split assignment grouped by `leakage_group_id` with a fixed seed.
- [x] Save split assignments and a split fingerprint in the manifest.
- [x] Refuse incompatible replacement of an existing sealed split assignment.
- [x] Assert that partitions are disjoint and neither patients nor duplicate-group components cross partitions.
- [x] Add unit tests using a small synthetic image fixture set.

## Phase 3 — Shared image preprocessing

- [x] Implement safe byte/PIL/OpenCV decoding with EXIF-orientation correction.
- [x] Normalize all decoded inputs to RGB.
- [x] Implement the classical 64 by 64 aspect-preserving square black-padding
  and bilinear-resize path.
- [x] Implement the CNN 128 by 128 aspect-preserving square black-padding and bilinear-resize path.
- [x] Validate empty, corrupt, unsupported, and oversized inputs.
- [x] Ensure batch preprocessing and uploaded-image preprocessing call the same function.
- [x] Add deterministic preprocessing tests for RGB, grayscale, and RGBA inputs.

## Phase 4 — Feature extraction and cache

- [x] Implement grayscale HOG with centralized parameters.
- [x] Implement foreground-only uniform LBP as one 26-bin L1-normalized histogram.
- [x] Implement foreground-only per-channel HSV histograms as 48 L1-normalized values.
- [x] Concatenate HOG (1,764), LBP (26), then HSV (48) in a fixed documented order.
- [x] Validate finite values and the locked 1,838-value feature-vector length.
- [x] Generate a feature-configuration fingerprint.
- [x] Implement batch extraction with progress reporting.
- [x] Cache features and labels under `data/processed/` with manifest IDs.
- [x] Save cache metadata containing source and feature fingerprints.
- [x] Reject or rebuild stale/incompatible caches.
- [x] Add feature tests for shape, normalization, repeatability, and invalid images.

## Phase 5 — Model registry and pipelines

- [ ] Implement the closed registry for all four approved model families and their trusted artifact adapters.
- [x] Build the Gaussian Naive Bayes pipeline with fold-local StandardScaler and no PCA.
- [x] Build the Random Forest pipeline with bounded forest parameters and parallel CPU use.
- [x] Build the SVM pipeline with fold-local StandardScaler, LinearSVC/RBF-SVC branches, and probability estimation disabled.
- [x] Build the transfer-learning CNN path with the preselected EfficientNetB0 backbone and locked binary head.
- [x] Encode the locked seven-candidate GNB, 30-candidate Random Forest, and 21-candidate SVM search spaces.
- [x] Keep PCA out of every baseline pipeline.
- [x] Add tests proving the classical registry has exactly three entries and unknown keys fail; the CNN registry entry remains pending.
- [ ] Add a quick mode that trains on a small stratified subset for development checks.

## Phase 6 — Training and model selection

- [x] Load the fixed manifest and cached features rather than resplitting in memory.
- [x] Generate one shuffled five-fold `StratifiedGroupKFold` assignment on the training partition using `leakage_group_id` and seed 42.
- [x] Reuse those folds for exhaustive GNB search, seeded randomized Random Forest search, and exhaustive SVM search.
- [x] Run the training-only CNN hardware feasibility check for EfficientNetB0 and ResNet50.
- [x] Preselect EfficientNetB0 for scope and efficiency while retaining both backbones in the historical feasibility evidence.
- [x] Implement seeded training-only flips and quarter-turn rotations without augmenting validation, test, or inference images.
- [x] Implement the locked two-stage CNN schedule with validation-BCE early stopping and best-checkpoint restoration.
- [x] Implement the authenticated preflight and epoch-checkpointed status/pause/resume controls for the three-seed EfficientNetB0 stability runner.
- [x] Run the locked three-seed EfficientNetB0 stability protocol and freeze the final refit schedule at seed 42, seven Stage-1 epochs, and twenty Stage-2 epochs.
- [x] Persist fold-level scores, mean, standard deviation, chosen parameters, and training duration.
- [x] Report the frozen classical validation results without changing classical advancement and review the completed EfficientNetB0 stability evidence without selecting a favorable seed.
- [ ] Apply each predeclared recall-first/F1/variability ordering and review precision/false-positive trade-offs.
- [x] Select one classical baseline to advance using grouped-CV recall, the 0.005 recall window, F1, variability, latency, artifact size, then stable key.
- [ ] Hold the scheduled scope gate before optional ablation or final test evaluation.
- [ ] Freeze model configurations and native decision rules before opening the test partition.
- [ ] Refit each frozen model on the intended train-plus-validation data under its recorded protocol.

## Phase 7 — Final evaluation and artifacts

- [ ] Evaluate each frozen model once on the held-out test partition.
- [ ] Calculate recall, precision, F1, accuracy, balanced accuracy, specificity, ROC-AUC, and confusion matrix.
- [ ] Record false-negative and false-positive counts explicitly.
- [ ] Measure single-image inference latency and artifact size for every model.
- [ ] Export `reports/model_comparison.csv` and `reports/final_test_metrics.json`.
- [ ] Generate confusion-matrix, ROC, metric-comparison, and latency figures.
- [ ] Save each classical pipeline to its fixed `models/<model-key>/pipeline.joblib` path.
- [ ] Save the final CNN as `models/cnn/weights.pt` containing the complete weights-only state dictionary.
- [ ] Save and validate adjacent artifact metadata.
- [ ] Reload artifacts in a fresh process and reproduce saved predictions.
- [ ] Document actual results without claiming clinical validity.

## Phase 8 — Inference service

- [x] Implement trusted artifact discovery and loading.
- [x] Validate schema version, class order, artifact type, and the applicable feature or transform fingerprint and shape.
- [x] Implement a framework-independent single-image prediction function.
- [ ] Return class, native model score, score type, threshold or boundary, elapsed time, and model metadata.
- [x] Provide readable errors for missing, incompatible, or corrupt artifacts.
- [x] Add integration tests covering every model artifact.
- [x] Confirm no uploaded serialized object can be loaded.

## Phase 9 — Streamlit dashboard

- [x] Create `app/streamlit_app.py` with page title and educational-use disclaimer.
- [x] Add one selector containing the four approved trained models.
- [x] Add PNG/JPG/JPEG upload, file-size enforcement, and image preview.
- [x] Run inference only after input validation succeeds.
- [x] Display predicted class and native uncalibrated model score without calling it confidence or diagnostic probability.
- [x] Highlight a Parasitized result with appropriate educational wording.
- [x] Show selected-model validation/test recall and F1, score semantics, threshold or boundary, configuration identity, and inference latency under `Model details`.
- [x] Cache artifact loading while avoiding stale artifacts.
- [x] Handle missing models and invalid uploads without crashing.
- [x] Add a dashboard smoke test and manually verify all four model choices and both artifact formats.

## Roadmap Phase 7.5 — Whole-codebase complexity audit

The shared phase numbering and gate authority remain in
`docs/specifications/post-consultation-roadmap.md`. Complete this audit after
the roadmap's artifact, inference, and dashboard Phase 7 and before its Phase 8
scope gate.

- [ ] Inventory modules, CLI entry points, abstractions, validation layers,
  tests, configuration, documentation, dependencies, and duplicated checks
  across the entire repository.
- [ ] Trace direct and indirect callers, CLI execution, framework discovery,
  callbacks, dynamic imports, generated artifacts, and documented workflows
  before classifying anything as unused.
- [ ] Identify complexity that is not required for correctness,
  reproducibility, leakage prevention, artifact safety, or clear teaching.
- [ ] Simplify one behavior-preserving slice at a time with focused tests.
- [ ] Run focused checks after each slice, then the full suite, supported CLI
  checks, and dashboard checks before closing the audit.
- [ ] Record why each remaining nontrivial layer is retained.

## Phase 10 — Documentation and capstone evidence

- [ ] Expand the README with setup, audit, extraction, training, evaluation, and launch commands.
- [ ] Add a dataset card describing provenance, labels, class counts, limitations, and permitted use.
- [ ] Add a model card for each classifier with parameters, metrics, limitations, and intended use.
- [ ] Add methodology diagrams and cite the baseline repository and dataset source.
- [ ] Document how leakage was prevented and how the test set was protected.
- [ ] Document hardware, training time, inference latency, and dependency versions.
- [ ] Prepare result tables and figures for the capstone paper and defense.
- [ ] Review all text and UI for the educational/research-only disclaimer.

## Phase 11 — Final quality gate

- [ ] Run the complete automated test suite.
- [ ] Run a clean installation test in a new Python 3.11 environment.
- [ ] Rebuild the manifest and verify all 27,558 images are accounted for.
- [ ] Verify the four-model allowlist in training, artifacts, tests, and UI.
- [ ] Verify the final dashboard works offline from a fresh process.
- [ ] Verify generated data and model binaries are excluded from Git.
- [ ] Verify a valid image predicts in under the measured two-second target or document the limitation.
- [ ] Tag the reproducible capstone release.
