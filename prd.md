# Product Requirements Document

## 1. Product summary

The Malaria Detection System is a local, educational decision-support application that classifies a single segmented blood-cell image as **Parasitized** or **Uninfected**. It uses handcrafted image features and classical machine learning, then presents predictions through a Streamlit dashboard.

The project uses the NIH Malaria Cell Images Dataset stored at `data/raw/cell_images/`. The local copy contains 27,558 PNG images divided evenly between 13,779 parasitized and 13,779 uninfected cells.

This system is a university capstone prototype. It is not a medical device and must not be presented as a substitute for microscopy review, laboratory confirmation, or clinical judgment.

## 2. Product objectives

1. Build a reproducible image-classification workflow using only the five syllabus-approved classifiers.
2. Compare the classifiers using a common dataset split, feature definition, and evaluation protocol.
3. Prioritize recall (sensitivity) for the Parasitized class so that false negatives are visible and minimized during model selection.
4. Save complete, reusable inference artifacts so training and prediction apply identical transformations.
5. Provide a simple local dashboard where a user can choose a trained model, upload one cell image, and receive an understandable result.
6. Produce capstone-ready evidence, including dataset checks, model metrics, confusion matrices, and reproducibility metadata.

## 3. Approved classifiers

The project shall implement exactly these classifiers:

1. Logistic Regression
2. Decision Tree Classifier
3. k-Nearest Neighbors (k-NN)
4. Gaussian Naive Bayes
5. Random Forest

No classifier outside this allowlist is in scope. A model registry and all training configuration must enforce this constraint.

## 4. Users and stakeholders

- **Primary user:** student or evaluator demonstrating the capstone locally.
- **Secondary user:** instructor or panel member comparing the behavior of the five models.
- **Maintainer:** student developer who validates data, trains models, reviews metrics, and updates the application.

## 5. User stories

### Dataset and training

- As a developer, I want the dataset scanned and validated so that missing, corrupt, duplicate, or incorrectly labeled files are reported before training.
- As a developer, I want a deterministic stratified train/validation/test split so that every approved model is compared on the same observations.
- As a developer, I want features cached after extraction so that repeated experiments do not repeatedly process all 27,558 images.
- As a developer, I want preprocessing and model fitting contained in reusable pipelines so that validation and inference cannot use transformations fitted on test data.
- As a developer, I want the five approved models tuned and evaluated consistently so that the comparison is fair and reproducible.
- As a developer, I want each saved model accompanied by metadata so that I can identify its feature settings, class mapping, training date, and measured performance.

### Dashboard

- As a dashboard user, I want to select any of the five trained classifiers so that I can compare their predictions.
- As a dashboard user, I want to upload a PNG, JPG, or JPEG cell image and preview it before inference.
- As a dashboard user, I want to see the predicted class and class probabilities so that the output is easy to interpret.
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
- Create stratified 70% training, 15% validation, and 15% test partitions.
- Save the split assignment in a versioned manifest.
- Use the validation partition and cross-validation on training data for model development.
- Reserve the test partition for final evaluation after model and hyperparameter choices are frozen.

### FR-3: Image preprocessing

- Decode uploaded and dataset images consistently as RGB.
- Correct EXIF orientation when present.
- Resize images to 64 by 64 pixels using a documented interpolation method.
- Reject files that cannot be decoded or that violate configured size/type limits.
- Do not apply transformations that require information from validation or test observations before the split.

### FR-4: Feature extraction

Extract and concatenate a stable handcrafted feature vector composed of:

- grayscale Histogram of Oriented Gradients (HOG),
- a normalized uniform Local Binary Pattern (LBP) histogram, and
- normalized HSV color histograms.

Feature parameters and output length must be centralized in configuration and reused without change during inference. Extracted matrices may be cached in `data/processed/` together with their manifest and configuration fingerprint.

### FR-5: Model preprocessing

- Logistic Regression, k-NN, and Gaussian Naive Bayes pipelines must include feature standardization fitted only on training folds.
- Decision Tree and Random Forest pipelines may consume the unscaled feature vector.
- PCA may be evaluated as an optional pipeline step, fitted only on training folds. It must be retained only when validation evidence supports it.
- Every fitted preprocessing step required for prediction must be saved with its classifier.

### FR-6: Model training and tuning

- Train all five approved classifiers on the same training split.
- Use stratified cross-validation and bounded, documented hyperparameter grids.
- Set and record random seeds wherever the estimator supports one.
- Prevent any unapproved estimator from being registered, trained, serialized, or displayed.
- Record training duration and final hyperparameters for each classifier.

### FR-7: Evaluation

- Treat `Parasitized` as the positive class.
- Report recall, precision, F1 score, accuracy, balanced accuracy, specificity, ROC-AUC, and confusion matrix.
- Report cross-validation mean and standard deviation separately from validation and held-out test results.
- Rank models primarily by validation recall, then by F1 score, while showing the trade-off in precision and false positives.
- Measure artifact size and single-image inference latency on the local machine.
- Export comparison results to machine-readable CSV/JSON and capstone-ready figures.

### FR-8: Artifact management

- Save one complete inference artifact for each approved classifier using `joblib`.
- Save adjacent metadata containing model display name, schema version, class order, feature configuration, package versions, training timestamp, split fingerprint, hyperparameters, metrics, and decision threshold.
- Refuse to load an artifact whose schema or feature configuration is incompatible with the application.
- Do not load model files supplied by dashboard users.

### FR-9: Streamlit inference dashboard

- Discover only the five known local model artifacts.
- Provide a model selector with all available approved classifiers.
- Accept PNG, JPG, and JPEG uploads with a configurable maximum size.
- Show the image preview, chosen model, predicted class, and probability for each class.
- Display a prominent warning for a Parasitized prediction without making a clinical claim.
- Display the selected model's held-out metrics and decision threshold.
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
- [ ] Train, validation, and test manifests are disjoint, stratified, reproducible, and total the validated dataset.

### Training acceptance

- [ ] Exactly five classifier results are produced, one for each approved classifier.
- [ ] Every model uses the same saved split and base feature definition.
- [ ] No scaler, PCA transformer, or other learned preprocessing component is fitted using validation or test data.
- [ ] Cross-validation, validation, and test metrics are labeled separately.
- [ ] The comparison identifies the highest-validation-recall model and documents its precision/F1 trade-off.
- [ ] Each model can be reloaded in a fresh Python process and reproduce its stored test predictions within deterministic tolerance.
- [ ] Performance claims report measured results; the project does not invent or guarantee a clinical accuracy threshold.

### Dashboard acceptance

- [ ] The dashboard launches locally with a documented command.
- [ ] The selector lists all five trained models and no additional classifiers.
- [ ] A valid cell image produces a class, two probabilities, model name, and inference time.
- [ ] Switching models reruns inference with the selected artifact.
- [ ] Unsupported, oversized, empty, or corrupt uploads show a clear error and do not crash the app.
- [ ] The selected artifact's held-out metrics and educational-use disclaimer are visible.
- [ ] Automated smoke tests cover artifact loading, valid inference, invalid upload handling, and all five model choices.

## 9. Success measures

- Complete and repeatable five-model experiment on the full validated dataset.
- Infected-cell recall used as the primary comparison criterion and reported alongside false negatives.
- All five artifacts usable from the same Streamlit interface.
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
| Duplicate or related images cross data partitions | Inflated test performance | Hash images, group duplicates, then split groups rather than individual files. |
| Train/inference feature mismatch | Incorrect dashboard results | Centralize feature code and serialize configuration with every model. |
| High dimensionality slows k-NN and increases memory use | Poor training or inference latency | Use compact histograms, benchmark PCA, and measure artifact and latency costs. |
| A high overall accuracy hides infected false negatives | Unsafe interpretation | Make Parasitized recall and confusion-matrix false negatives primary review items. |
| Probability values are poorly calibrated | Misleading confidence display | Label values as model scores/probabilities and evaluate calibration before making confidence claims. |
| New dependency versions change serialized-model behavior | Artifacts fail to load | Pin versions and record them in artifact metadata. |
| Educational prototype is mistaken for diagnosis | Misuse | Place a persistent disclaimer in the UI and documentation. |
