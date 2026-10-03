# Technical Architecture

## 1. Architecture goals

The architecture separates offline experiment work from online inference while forcing both paths to reuse the same image and feature transformations. It supports exactly five classifiers: Logistic Regression, Decision Tree Classifier, k-Nearest Neighbors, Gaussian Naive Bayes, and Random Forest.

Key design properties are reproducibility, prevention of data leakage, fast local inference, auditable artifacts, and a small Streamlit surface that cannot instantiate arbitrary estimators.

## 2. System context

There are two execution paths:

1. **Offline training path:** validate images, assign fixed data splits, extract/cache features, tune five model pipelines, evaluate them, and persist artifacts plus reports.
2. **Online inference path:** load one selected trusted artifact, validate an uploaded image, apply the exact stored feature configuration, and show the prediction and model context.

The dashboard never trains models. Training scripts never depend on Streamlit.

## 3. End-to-end data flow

```text
NIH cell images
data/raw/cell_images/{Parasitized,Uninfected}
                |
                v
       Dataset validation + manifest
  (label, dimensions, checksum, duplicate group)
                |
                v
     Fixed grouped stratified split manifest
          70% train / 15% val / 15% test
                |
                v
       Shared image preprocessing (64 x 64 RGB)
                |
                v
   HOG + uniform-LBP histogram + HSV histograms
                |
                v
  Cached feature matrices + configuration fingerprint
                |
                v
      Five allowlisted scikit-learn pipelines
                |
                v
 CV/tuning -> validation selection -> one-time test evaluation
                |
                v
 joblib artifacts + metadata + metrics + figures
                |
                v
 Streamlit model selector -> image upload -> shared feature code
                |
                v
       class + probabilities + latency + disclaimer
```

## 4. Project layout

```text
Malaria Detection System/
|-- app/
|   `-- streamlit_app.py              # local inference dashboard
|-- configs/
|   `-- pipeline.json                 # data, features, models, evaluation, and UI settings
|-- data/
|   |-- raw/
|   |   |-- cell_images/
|   |   |   |-- Parasitized/
|   |   |   `-- Uninfected/
|   |   `-- dataset.zip               # original local archive; never committed
|   |-- interim/
|   |   `-- dataset_manifest.csv      # validation and split assignment
|   `-- processed/
|       |-- features.npz              # cached feature matrices
|       `-- feature_metadata.json     # schema/configuration fingerprint
|-- models/
|   |-- logistic_regression/
|   |-- decision_tree/
|   |-- knn/
|   |-- gaussian_naive_bayes/
|   `-- random_forest/                # pipeline.joblib + metadata.json each
|-- notebooks/                        # exploration only; no production logic
|-- reports/
|   |-- figures/
|   |-- environment.json
|   |-- model_comparison.csv
|   `-- final_test_metrics.json
|-- src/
|   `-- malaria_detection/
|       |-- __init__.py
|       |-- config.py
|       |-- environment_report.py
|       |-- data.py
|       |-- features.py
|       |-- registry.py
|       |-- train.py
|       |-- evaluate.py
|       |-- artifacts.py
|       `-- inference.py
|-- tests/
|   |-- test_config.py
|   |-- test_environment_report.py
|   |-- test_data.py
|   |-- test_features.py
|   |-- test_registry.py
|   |-- test_artifacts.py
|   `-- test_inference.py
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- requirements-dev.txt
|-- prd.md
|-- architecture.md
`-- tasks.md
```

The existing `data/raw/processed/` directory is not part of the proposed flow. Generated outputs belong in the top-level `data/processed/` directory so that raw inputs remain immutable.

## 5. Component responsibilities

### `config.py`

- Load and validate the JSON configuration.
- Define the canonical random seed, class mapping, paths, image size, feature parameters, split ratios, and schema version.
- Require 64 by 64 RGB as the canonical output for the current configuration schema. Supporting another output size requires an intentional schema change, a new feature fingerprint, cache invalidation, and model retraining.
- Reject unknown model keys and invalid feature settings.

### `environment_report.py`

- Record the observed Python runtime and installed versions of direct project dependencies.
- Write a human-readable JSON report to a caller-selected existing directory.
- Expose a `python -m malaria_detection.environment_report --output ...` command.

### `data.py`

- Discover images only from the two expected class directories.
- Decode images safely and collect dimensions/channel information.
- Compute a content checksum and duplicate-group identifier.
- Build the dataset manifest and grouped stratified split.
- Keep raw files read-only.

### `features.py`

- Convert an RGB image to the canonical 64 by 64 representation.
- Extract HOG from grayscale intensity structure.
- Convert uniform LBP codes into a normalized histogram rather than retaining one value per pixel.
- Extract normalized HSV histograms to capture staining/color distribution.
- Concatenate features in a fixed order and validate the final vector length.
- Calculate a fingerprint from every parameter that affects the vector.

Recommended initial feature settings:

| Feature | Initial setting | Purpose |
|---|---|---|
| HOG | 9 orientations, 8x8 pixels per cell, 2x2 cells per block, L2-Hys normalization | Cell-edge and parasite-shape texture |
| LBP | uniform method, radius 3, 24 sampling points, normalized histogram | Local texture pattern |
| HSV histogram | 16 bins per channel, normalized and concatenated | Stain and color distribution |

These are starting parameters, not claims of optimality. They must be finalized through validation experiments without using the test partition.

### `registry.py`

- Expose a closed mapping from five stable model keys to estimator factories and bounded search spaces.
- Apply standardization to Logistic Regression, k-NN, and Gaussian Naive Bayes.
- Leave Decision Tree and Random Forest unscaled unless an evaluated pipeline step requires otherwise.
- Offer PCA only as a configured `passthrough` versus fitted-pipeline option. PCA must never be fitted before cross-validation or on the full dataset prior to the final split.
- Fail fast if a requested key is not in the allowlist.

### `train.py`

- Load the saved manifest and cached features.
- Use the training partition for stratified cross-validation and parameter search.
- Refit the chosen configuration on train plus validation only after model choices are frozen.
- Persist training duration, selected parameters, seed, split fingerprint, and package versions.

### `evaluate.py`

- Compute metrics with `Parasitized`/`1` as the positive class.
- Keep cross-validation, validation, and test results explicitly separated.
- Generate per-model confusion matrices, ROC curves, and the comparison table.
- Rank validation results by recall, with F1 as the secondary criterion.
- Evaluate the held-out test set once for the frozen five pipelines.

### `artifacts.py`

- Save and load only local project artifacts.
- Validate artifact schema version, estimator key, class order, and feature fingerprint.
- Store each artifact under a fixed model directory with an adjacent JSON metadata file.
- Never deserialize a user-uploaded object.

### `inference.py`

- Accept decoded image bytes or a PIL image.
- Call the same preprocessing and feature extraction functions used for batch data.
- Load the selected pipeline, produce `predict` and `predict_proba` output, and record elapsed time.
- Return a typed result object without importing Streamlit.

### `app/streamlit_app.py`

- Cache trusted artifact loading with Streamlit resource caching.
- Render the five-model selector, uploader, preview, result, probabilities, metrics, latency, errors, and disclaimer.
- Contain presentation logic only; delegate prediction to `inference.py`.

## 6. Training design

### 6.1 Validation before splitting

The pipeline builds an image manifest first. Exact duplicate hashes are grouped before partition assignment. This avoids the same image content appearing in both training and evaluation sets. If patient/source identifiers become available, they should replace checksum groups as the preferred grouping key.

### 6.2 Fixed partitions

- Training: 70%, used for fitting and stratified cross-validation.
- Validation: 15%, used to compare final candidate configurations and select decision thresholds.
- Test: 15%, opened only after the experiment protocol is frozen.

The manifest, not an in-memory random split, is the source of truth for every model.

### 6.3 Feature cache

The processed cache contains feature rows keyed by manifest record ID. Its metadata includes:

- feature schema version,
- image size and interpolation,
- color conversion,
- HOG/LBP/HSV parameters,
- feature order and dimension,
- source-manifest checksum, and
- creation timestamp.

A mismatch invalidates the cache and requires re-extraction.

### 6.4 Model pipelines

| Model | Learned preprocessing | Initial tuning focus |
|---|---|---|
| Logistic Regression | StandardScaler; optional PCA | regularization strength, class weight |
| Decision Tree | optional PCA only if validated | depth, leaf size, split criterion, class weight |
| k-NN | StandardScaler; optional PCA | neighbor count, distance weighting, distance metric |
| Gaussian Naive Bayes | StandardScaler; optional PCA | variance smoothing |
| Random Forest | optional PCA only if validated | tree count, depth, leaf size, feature sampling, class weight |

All searches must be bounded so they are feasible on a local capstone machine. The project-wide data, feature, search, artifact, and dashboard settings are stored in `configs/pipeline.json`.

### 6.5 Selection and reporting

Model comparison is not reduced to a single accuracy value. For each model, report:

- Parasitized recall and false-negative count,
- precision and F1,
- specificity and false-positive count,
- accuracy and balanced accuracy,
- ROC-AUC,
- cross-validation variability,
- prediction latency, and
- artifact size.

The dashboard may expose each model even when it is not the best-ranked model. Metadata must clearly distinguish validation metrics from the final test metrics.

## 7. Inference sequence

1. Streamlit starts and reads metadata for the five known model keys.
2. The user chooses a model and uploads an image.
3. The UI checks extension and byte-size limits, then PIL verifies and decodes the image.
4. `inference.py` normalizes orientation and color mode and resizes to 64 by 64.
5. `features.py` produces a vector using the selected artifact's stored feature configuration.
6. The loader verifies the feature fingerprint and expected dimension.
7. The saved scikit-learn pipeline transforms the vector and calls `predict_proba` and `predict`.
8. The UI shows the class, probabilities, elapsed time, selected model metrics, and disclaimer.

## 8. Artifact contract

Each model directory contains:

```text
pipeline.joblib
metadata.json
```

Minimum metadata fields:

```json
{
  "schema_version": 1,
  "model_key": "logistic_regression",
  "display_name": "Logistic Regression",
  "classes": ["Uninfected", "Parasitized"],
  "positive_class": "Parasitized",
  "feature_fingerprint": "sha256:...",
  "expected_feature_count": 0,
  "split_fingerprint": "sha256:...",
  "decision_threshold": 0.5,
  "hyperparameters": {},
  "validation_metrics": {},
  "test_metrics": {},
  "package_versions": {},
  "trained_at_utc": "..."
}
```

The final feature count is populated by the extractor and must never be guessed in code or documentation.

## 9. Safety and failure handling

- Display `For educational and research use only — not a medical diagnosis` on every result screen.
- Use a conservative upload-size limit and decode images in memory.
- Reject unsupported modes after converting safe standard modes to RGB.
- Avoid displaying certainty language solely from an uncalibrated probability.
- If metadata is missing or incompatible, disable that model and explain how to retrain it.
- Log technical details locally while showing concise, non-sensitive errors to the user.
- Do not send images, predictions, or metrics to external services.

## 10. Testing strategy

- **Unit tests:** label mapping, image validation, deterministic feature dimension, histogram normalization, registry allowlist, metadata validation, and metric calculations.
- **Integration tests:** tiny fixture dataset through manifest, split, feature extraction, training, save/load, and inference.
- **Regression tests:** a fixed fixture image produces the same feature fingerprint and materially identical probabilities with the pinned environment.
- **UI smoke tests:** app starts, all five model choices render, valid upload predicts, and invalid upload shows an error.
- **Data assertions:** no row overlap between splits, all duplicate groups stay together, and positive-class encoding remains `Parasitized = 1`.

## 11. Reproducibility and operations

- Target Python 3.11.
- Install from pinned requirements in a project-local virtual environment.
- Store all paths relative to the repository root.
- Keep raw data, processed arrays, and model binaries out of Git.
- Save human-readable metadata and results to Git where file size permits.
- Train through command-line modules and launch the UI with `streamlit run app/streamlit_app.py`.
- Record the machine and timing information in the final experiment report.
