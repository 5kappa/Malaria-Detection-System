# Product Requirements Document

## 1. Product summary

The Malaria Detection System is a local, educational decision-support application that classifies a single segmented blood-cell image as **Parasitized** or **Uninfected**. It compares three classical models using handcrafted image features with one transfer-learned CNN, then presents one selected model's prediction through a Streamlit dashboard.

The project uses the NIH Malaria Cell Images Dataset stored at `data/raw/cell_images/`. The local copy contains 27,558 PNG images divided evenly between 13,779 parasitized and 13,779 uninfected cells.

This system is a university capstone prototype. It is not a medical device and must not be presented as a substitute for microscopy review, laboratory confirmation, or clinical judgment.

## 2. Product objectives

1. Build a reproducible image-classification workflow using only the four adviser-approved model families.
2. Compare the model families using common patient-isolated partitions, predeclared model-appropriate protocols, and clearly identified representations.
3. Prioritize recall (sensitivity) for the Parasitized class so that false negatives are visible and minimized during model selection.
4. Save complete, reusable inference artifacts so training and prediction apply identical transformations.
5. Provide a simple local dashboard where a user can choose a trained model, upload one cell image, and receive an understandable result.
6. Produce capstone-ready evidence, including dataset checks, model metrics, confusion matrices, and reproducibility metadata.

## 3. Approved classifiers

The project shall implement exactly these model families:

1. Gaussian Naive Bayes (GNB)
2. Random Forest (RF)
3. Support Vector Machine (SVM)
4. Convolutional Neural Network (CNN)

LinearSVC and RBF-SVC are candidate configurations within the one SVM family. ImageNet-pretrained EfficientNetB0 is the preselected backbone for the one CNN family; ResNet50 appears only in the completed hardware-feasibility evidence. The project does not claim that EfficientNetB0 is the best CNN architecture. These decisions do not expand the four-model allowlist, and no classifier outside this allowlist is in scope.

## 4. Users and stakeholders

- **Primary user:** student or evaluator demonstrating the capstone locally.
- **Secondary user:** instructor or panel member comparing the behavior of the four approved model families.
- **Maintainer:** student developer who validates data, trains models, reviews metrics, and updates the application.

## 5. User stories

### Dataset and training

- As a developer, I want the dataset scanned and validated so that missing, corrupt, duplicate, or incorrectly labeled files are reported before training.
- As a developer, I want a deterministic stratified train/validation/test split so that every approved model is compared on the same observations.
- As a developer, I want features cached after extraction so that repeated experiments do not repeatedly process all 27,558 images.
- As a developer, I want preprocessing and model fitting contained in reusable pipelines so that validation and inference cannot use transformations fitted on test data.
- As a developer, I want each approved model trained with its predeclared, reproducible protocol on patient-isolated data so that the comparison is fair.
- As a developer, I want each saved model accompanied by metadata so that I can identify its feature settings, class mapping, training date, and measured performance.

### Dashboard

- As a dashboard user, I want to select any available approved model so that I can inspect its prediction.
- As a dashboard user, I want to upload a PNG, JPG, or JPEG cell image and preview it before inference.
- As a dashboard user, I want to see the predicted class and native model score with its score type and boundary so that the output is understandable without implying calibrated confidence.
- As a dashboard user, I want invalid or unreadable files to produce a clear message instead of an application crash.
- As a dashboard user, I want to see the selected model's held-out metrics so that a single prediction is presented with appropriate context.
- As a dashboard user, I want a visible educational-use disclaimer so that the prototype is not mistaken for a clinical diagnosis.

## 6. Functional requirements

### FR-1: Dataset discovery and validation

- Read labeled images from `data/raw/cell_images/Parasitized/` and `data/raw/cell_images/Uninfected/`.
- Assign `Parasitized` as the positive class with encoded label `1`; assign `Uninfected` label `0`.
- Verify class names, image counts, supported extensions, readability, dimensions, and color channels.
- Create a manifest containing relative path, label, dimensions, checksum, and validation status.
- Report corrupt files and exact duplicates. Duplicate groups must remain within one data split to prevent leakage.

### FR-2: Dataset splitting

- Use one fixed random seed stored in configuration.
- Create approximately stratified 70% training, 15% validation, and 15% test partitions grouped by canonical patient identity.
- Keep exact duplicate images in one partition even when patient metadata and checksums impose overlapping grouping constraints.
- Derive a `leakage_group_id` from the connected components of same-patient and exact-duplicate relationships, and preserve that component in both holdout splitting and cross-validation.
- Save the split assignment in a versioned manifest.
- Use the validation partition and cross-validation on training data for model development.
- Reserve the test partition for final evaluation after model and hyperparameter choices are frozen.

### FR-3: Image preprocessing

- Decode uploaded and dataset images consistently as RGB.
- Correct EXIF orientation when present.
- For classical models, preserve aspect ratio on a square black canvas and resize
  consistently to 64 by 64 RGB using bilinear interpolation.
- For the CNN, preserve aspect ratio on a square black canvas and resize to 128 by 128 RGB using bilinear interpolation and the selected official weight normalization.
- Reject files that cannot be decoded or that violate configured size/type limits.
- Do not apply transformations that require information from validation or test observations before the split.

### FR-4: Feature extraction

For every classical model, extract and concatenate a stable 1,838-value handcrafted feature vector composed of:

- 1,764 grayscale Histogram of Oriented Gradients (HOG) values,
- one 26-bin normalized uniform Local Binary Pattern (LBP) histogram over foreground pixels, and
- three 16-bin normalized HSV histograms over foreground pixels (48 values).

Feature parameters and output length must be centralized in configuration and reused without change during inference. Extracted matrices may be cached in `data/processed/` together with their manifest and configuration fingerprint.

### FR-5: Model preprocessing

- Gaussian Naive Bayes and SVM pipelines must include feature standardization fitted only inside each training fold or training partition.
- Random Forest must consume the unscaled baseline feature vector.
- PCA is not part of any baseline candidate.
- The CNN uses its official pretrained-weight pixel normalization and must not use scikit-learn feature scaling.
- Every fitted preprocessing step required for prediction must be saved with its classifier.

### FR-6: Model training and tuning

- Develop all four approved model families from the same patient-grouped training partition.
- Reuse the same five shuffled `StratifiedGroupKFold` folds, grouped by merged `leakage_group_id` with seed 42, for GNB, Random Forest, and SVM.
- Exhaustively evaluate the seven locked GNB `var_smoothing` candidates.
- Use the seeded 30-candidate Random Forest randomized search over the locked space.
- Exhaustively evaluate the locked 21-candidate LinearSVC/RBF-SVC grid with SVC probability estimation disabled.
- For the CNN, retain the completed training-only EfficientNetB0/ResNet50 hardware-feasibility evidence, then train only the preselected EfficientNetB0 backbone; the CNN does not use the classical hyperparameter-search process.
- Set and record random seeds wherever the estimator supports one.
- Prevent any unapproved estimator from being registered, trained, serialized, or displayed.
- Record candidate-level and fold-level scores, selected classical parameters, the preselected CNN backbone, duration, seeds, and reproducibility metadata required by each model protocol.

### FR-7: Evaluation

- Treat `Parasitized` as the positive class.
- Report recall, precision, F1 score, accuracy, balanced accuracy, specificity, ROC-AUC, and confusion matrix.
- Report cross-validation mean and standard deviation separately from validation and held-out test results.
- Apply the predeclared recall-first, within-0.005 F1, and variability ordering inside each selection protocol; use training grouped-CV results to select the one classical model eligible for optional ablation.
- Measure artifact size and single-image inference latency on the local machine.
- Export comparison results to machine-readable CSV/JSON and capstone-ready figures.

### FR-8: Artifact management

- Save each approved classical pipeline as a trusted local `pipeline.joblib` artifact.
- Save the selected CNN as a trusted local weights-only `weights.pt` state dictionary; reconstruct only its allowlisted backbone and head from metadata without a network download.
- Save adjacent metadata containing artifact type, model identity, schema version, class order, preprocessing or feature configuration, package versions, training timestamp, split fingerprint, selected settings, metrics, and native decision boundary.
- Refuse to load an artifact whose schema or feature configuration is incompatible with the application.
- Do not load model files supplied by dashboard users.

### FR-9: Streamlit inference dashboard

- Discover only the four known local model artifacts through an allowlisted model-key-to-loader registry.
- Provide a model selector with all available approved classifiers.
- Accept PNG, JPG, and JPEG uploads with a configurable maximum size.
- Show the image preview, chosen model, predicted class, and native model score.
- Display a prominent warning for a Parasitized prediction without making a clinical claim.
- Display the selected model's held-out recall/F1 context, score type, native threshold or boundary, latency, and configuration identity under `Model details`.
- State that native scores are uncalibrated and must not be compared numerically across model families.
- Handle missing artifacts, bad uploads, feature errors, and inference errors with user-readable messages.

## 7. Non-functional requirements

- **Reproducibility:** the split, feature configuration, tuning configuration, and environment versions must be recorded.
- **Consistency:** batch evaluation and dashboard inference must call the same image preprocessing and feature extraction code.
- **Performance:** after the application and artifact are loaded, a typical single-image prediction should complete within two seconds on the target local machine. The achieved latency must be measured rather than assumed.
- **Reliability:** one invalid upload must not terminate the Streamlit session.
- **Privacy:** images remain on the local machine and are not uploaded to an external service.
- **Maintainability:** data, features, training, evaluation, inference, and UI concerns must live in separate modules with tests around their public interfaces.
- **Traceability:** generated tables and artifacts must identify the configuration and split from which they were produced.
- **Usability:** a first-time user must be able to install, launch, choose a model, upload an image, and understand the result using the README alone.

## 8. Acceptance criteria

### Data acceptance

- [ ] A validation command finds 27,558 readable labeled images: 13,779 per class, or clearly reports any discrepancy.
- [ ] The manifest contains one unique record per discovered image and flags corrupt or duplicate files.
- [ ] Train, validation, and test manifests are disjoint, approximately stratified, reproducible, total the validated dataset, and contain no cross-partition patient or duplicate-group overlap.

### Training acceptance

- [ ] Exactly four baseline model-family results are produced: GNB, Random Forest, the selected SVM configuration, and the preselected EfficientNetB0 CNN.
- [ ] Every model uses the same saved patient partitions and its documented classical-feature or CNN-transform definition.
- [ ] No scaler or other learned preprocessing component is fitted using validation or test patients; PCA is absent from the baseline.
- [ ] Cross-validation, validation, and test metrics are labeled separately.
- [ ] The comparison documents every predeclared selection result and its recall, F1, precision, and false-positive trade-offs.
- [ ] Each model can be reloaded in a fresh Python process and reproduce its stored test predictions within deterministic tolerance.
- [ ] Performance claims report measured results; the project does not invent or guarantee a clinical accuracy threshold.

### Dashboard acceptance

- [ ] The dashboard launches locally with a documented command.
- [ ] The selector lists the four approved trained models and no additional classifiers.
- [ ] A valid cell image produces a class, native model score, score type, model name, and inference time.
- [ ] Switching models reruns inference with the selected artifact.
- [ ] Unsupported, oversized, empty, or corrupt uploads show a clear error and do not crash the app.
- [ ] The selected artifact's held-out metrics and educational-use disclaimer are visible.
- [ ] Automated smoke tests cover both artifact formats, valid inference, invalid upload handling, and all four model choices.

## 9. Success measures

- Complete and repeatable four-model-family experiment on the full validated dataset.
- Infected-cell recall used as the primary comparison criterion and reported alongside false negatives.
- All four artifacts usable from the same Streamlit interface through their allowlisted loaders.
- Measured inference latency meets the two-second local target or the limitation is documented.
- A clean rerun from the documented environment reproduces the saved split and materially identical evaluation results.

## 10. Out of scope for the initial capstone

- Clinical validation, regulatory approval, or diagnostic claims.
- Patient management, treatment recommendations, or integration with hospital systems.
- Whole-slide image segmentation or automatic extraction of cells from microscope slides.
- Multi-cell or batch uploads in the first dashboard release.
- Cloud deployment, user accounts, databases, and remote image storage.
- Any classifier not listed in Section 3.

## 11. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Duplicate or same-patient images cross data partitions | Inflated test performance | Group the outer split by canonical patient identity and separately constrain exact duplicate groups to one partition. |
| Train/inference transformation mismatch | Incorrect dashboard results | Centralize each model-family transform and serialize its fingerprint with every artifact. |
| Classical searches or CNN training exceed local resources | Incomplete experiments or unstable runtimes | Keep the locked bounded searches, record hardware measurements, and preselect the feasible EfficientNetB0 architecture before full CNN training. |
| A high overall accuracy hides infected false negatives | Unsafe interpretation | Make Parasitized recall and confusion-matrix false negatives primary review items. |
| Native model scores are mistaken for calibrated confidence | Misleading interpretation | Label the output as an uncalibrated model score, show its score type and native boundary, and avoid cross-family numeric comparisons. |
| New dependency versions change serialized-model behavior | Artifacts fail to load | Pin versions and record them in artifact metadata. |
| Educational prototype is mistaken for diagnosis | Misuse | Place a persistent disclaimer in the UI and documentation. |
