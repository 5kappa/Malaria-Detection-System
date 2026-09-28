# Implementation Checklist

## Phase 0 — Foundation

- [x] Confirm Python 3.11 as the target runtime.
- [x] Confirm the dataset path at `data/raw/cell_images/`.
- [x] Verify the local class counts: 13,779 Parasitized and 13,779 Uninfected.
- [x] Freeze the classifier allowlist to Logistic Regression, Decision Tree, k-NN, Gaussian Naive Bayes, and Random Forest.
- [x] Choose the initial handcrafted feature set: HOG, uniform-LBP histogram, and HSV histograms.
- [x] Choose Parasitized recall as the primary comparison metric and F1 as the secondary metric.
- [x] Create the initial project directories and foundational documentation.
- [x] Create and activate a Python 3.11 virtual environment.
- [x] Install `requirements-dev.txt` and record a successful environment check.
- [x] Initialize Git if this folder is not already a repository and make the foundation commit.

## Phase 1 — Configuration and contracts

- [x] Create `configs/pipeline.json` with paths, seed, split ratios, class map, image settings, feature parameters, and bounded search spaces.
- [x] Implement configuration loading and validation in `src/malaria_detection/config.py`.
- [x] Define stable model keys and the five-model allowlist.
- [x] Define manifest, feature-cache, artifact, and metadata schema versions.
- [ ] Add an environment-report command that records Python and package versions.
- [x] Add tests that reject invalid split ratios, class mappings, feature settings, and unknown model keys.

## Phase 2 — Dataset audit and manifest

- [ ] Implement recursive discovery limited to the two expected class folders and supported image extensions.
- [ ] Encode `Uninfected = 0` and `Parasitized = 1` in one shared constant.
- [ ] Validate image readability, dimensions, channels, and file extension.
- [ ] Compute SHA-256 checksums and identify exact duplicate groups.
- [ ] Summarize class balance, image dimensions, corrupt files, and duplicates.
- [ ] Generate `data/interim/dataset_manifest.csv` using paths relative to the project root.
- [ ] Implement grouped, stratified 70/15/15 split assignment with a fixed seed.
- [ ] Save split assignments and a split fingerprint in the manifest.
- [ ] Assert that partitions are disjoint and duplicate groups never cross partitions.
- [ ] Add unit tests using a small synthetic image fixture set.

## Phase 3 — Shared image preprocessing

- [ ] Implement safe byte/PIL/OpenCV decoding with EXIF-orientation correction.
- [ ] Normalize all decoded inputs to RGB.
- [ ] Resize to 64 by 64 using the configured interpolation method.
- [ ] Validate empty, corrupt, unsupported, and oversized inputs.
- [ ] Ensure batch preprocessing and uploaded-image preprocessing call the same function.
- [ ] Add deterministic preprocessing tests for RGB, grayscale, and RGBA inputs.

## Phase 4 — Feature extraction and cache

- [ ] Implement grayscale HOG with centralized parameters.
- [ ] Implement uniform LBP and convert codes to a normalized histogram.
- [ ] Implement normalized per-channel HSV histograms.
- [ ] Concatenate features in a fixed documented order.
- [ ] Validate finite values and a constant feature-vector length.
- [ ] Generate a feature-configuration fingerprint.
- [ ] Implement batch extraction with progress reporting.
- [ ] Cache features and labels under `data/processed/` with manifest IDs.
- [ ] Save cache metadata containing source and feature fingerprints.
- [ ] Reject or rebuild stale/incompatible caches.
- [ ] Add feature tests for shape, normalization, repeatability, and invalid images.

## Phase 5 — Model registry and pipelines

- [ ] Implement the closed registry for all five approved classifiers.
- [ ] Build the Logistic Regression pipeline with StandardScaler and optional PCA.
- [ ] Build the Decision Tree pipeline with bounded tree parameters.
- [ ] Build the k-NN pipeline with StandardScaler and optional PCA.
- [ ] Build the Gaussian Naive Bayes pipeline with StandardScaler and optional PCA.
- [ ] Build the Random Forest pipeline with bounded forest parameters and parallel CPU use.
- [ ] Define practical hyperparameter spaces suitable for the local machine.
- [ ] Put PCA inside each evaluated pipeline so it is fitted only within training folds.
- [ ] Add tests proving the registry has exactly five entries and unknown keys fail.
- [ ] Add a quick mode that trains on a small stratified subset for development checks.

## Phase 6 — Training and model selection

- [ ] Load the fixed manifest and cached features rather than resplitting in memory.
- [ ] Use stratified cross-validation on the training partition.
- [ ] Tune each model with the same scoring definitions and resource limits.
- [ ] Persist fold-level scores, mean, standard deviation, chosen parameters, and training duration.
- [ ] Evaluate tuned candidates on the validation partition.
- [ ] Rank by Parasitized recall, then F1, and review precision/false-positive trade-offs.
- [ ] Decide whether PCA improves each model based only on cross-validation and validation evidence.
- [ ] Freeze model configurations and decision thresholds before opening the test partition.
- [ ] Refit each frozen pipeline on the intended train-plus-validation data.

## Phase 7 — Final evaluation and artifacts

- [ ] Evaluate each frozen pipeline once on the held-out test partition.
- [ ] Calculate recall, precision, F1, accuracy, balanced accuracy, specificity, ROC-AUC, and confusion matrix.
- [ ] Record false-negative and false-positive counts explicitly.
- [ ] Measure single-image inference latency and artifact size for every model.
- [ ] Export `reports/model_comparison.csv` and `reports/final_test_metrics.json`.
- [ ] Generate confusion-matrix, ROC, metric-comparison, and latency figures.
- [ ] Save each complete pipeline to its fixed `models/<model-key>/pipeline.joblib` path.
- [ ] Save and validate adjacent artifact metadata.
- [ ] Reload artifacts in a fresh process and reproduce saved predictions.
- [ ] Document actual results without claiming clinical validity.

## Phase 8 — Inference service

- [ ] Implement trusted artifact discovery and loading.
- [ ] Validate schema version, class order, feature fingerprint, and expected feature count.
- [ ] Implement a framework-independent single-image prediction function.
- [ ] Return class, class probabilities, threshold, elapsed time, and model metadata.
- [ ] Provide readable errors for missing, incompatible, or corrupt artifacts.
- [ ] Add integration tests covering every model artifact.
- [ ] Confirm no uploaded serialized object can be loaded.

## Phase 9 — Streamlit dashboard

- [ ] Create `app/streamlit_app.py` with page title and educational-use disclaimer.
- [ ] Add a selector containing the five approved trained models.
- [ ] Add PNG/JPG/JPEG upload, file-size enforcement, and image preview.
- [ ] Run inference only after input validation succeeds.
- [ ] Display predicted class and both class probabilities without overstating certainty.
- [ ] Highlight a Parasitized result with appropriate educational wording.
- [ ] Show selected-model validation/test metrics, threshold, and inference latency.
- [ ] Cache artifact loading while avoiding stale artifacts.
- [ ] Handle missing models and invalid uploads without crashing.
- [ ] Add a dashboard smoke test and manually verify all five model choices.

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
- [ ] Verify the five-model allowlist in training, artifacts, tests, and UI.
- [ ] Verify the final dashboard works offline from a fresh process.
- [ ] Verify generated data and model binaries are excluded from Git.
- [ ] Verify a valid image predicts in under the measured two-second target or document the limitation.
- [ ] Tag the reproducible capstone release.
